#The MPC controller: its weights and limits, and the QP that picks the rotor speeds.
#mpc_control builds the QP one horizon step at a time (easier to read);
#mpc_control_batched builds the exact same QP from stacked matrices (much faster), and solves it with Gurobi or HPIPM.

import gurobipy as gp
from gurobipy import GRB
import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_discrete_are
from scipy.special import expit
try:
    #HPIPM, the QP solver inside acados (QP_SOLVER = "hpipm"); its libraries load when it's first used
    from hpipm_python import hpipm_ocp_qp_dim, hpipm_ocp_qp, hpipm_ocp_qp_sol, hpipm_ocp_qp_solver_arg, hpipm_ocp_qp_solver
except ImportError:
    hpipm_ocp_qp_dim = None

from utilities import quat_error_map, to_np, calculate_contact_gate, timer, quat_to_rot_matrix_np


MOTOR_MIN = 0.0 #Rad/s
MOTOR_MAX = 1000.0 #Rad/s
#Limits and tolerances on how fast the commands change are per SECOND, so they hold for any MPC timestep;
#motor_change_limit(dt) and input_change_weight(dt) turn them into per-step values.
MOTOR_RATE_LIM = 10000.0 #Rad/s per second the commands may change (100 rad/s per 10 ms step)

CONTACT_MAX_DIST = 0.005 # meters
ROTOR_MIN_DIST = 0.05 # meters

ROLL_LIM = np.pi / 4 # radians, 45 degrees
PITCH_LIM = np.pi / 4 # radians, 45 degrees

POSITION_WEIGHT        = 1 / 0.02**2   # 2 cm
VELOCITY_WEIGHT        = 1 / 0.1**2    # 0.1 m/s
#Rod orientation, split along the wall's axes: yaw = the rod tilting sideways (along the wall), pitch = tilting
#up or down the wall. They're separate because pitch has to stay free (the rod is mounted ~8 deg tip-up, and the
#approach and the push both need body pitch), while yaw only swings the pad around on the wall.
ROD_YAW_WEIGHT         = 1 / 0.05**2    # 0.1 rad (~6 deg) sideways off the wall normal
ROD_PITCH_WEIGHT       = 1 / 0.1**2    # 0.1 rad (~6 deg) up or down off the wall normal
ANG_VEL_WEIGHT         = 1 / 0.5**2    # 0.5 rad/s
NORMAL_FORCE_WEIGHT    = 1 / 0.3**2    # 0.3 N
#Input cost: the rotors' thrust and roll, pitch and yaw moments away from hover, each axis with its own tolerance.
#Each axis's tolerance is set so it matches the old per-rotor cost (1/INPUT_TOLERANCE^2 per rotor): INPUT_TOLERANCE
#on each rotor, in the pattern that moves one axis, costs about what it did before. YAW_INPUT_FACTOR scales the yaw tolerance:
#yaw only gets the small k_m/k_f lever, so at 1 a useful yaw moment costs far more than a roll or pitch moment.
INPUT_TOLERANCE        = 100.0         # rad/s per rotor from hover
YAW_INPUT_FACTOR       = 3.0           # 3 makes a yaw moment 3x as large cost the same
INPUT_RATE_TOLERANCE   = 2000.0        # rad/s per second of command change (20 rad/s per 10 ms step)

#Proximal term: penalizes du, the change from the nominal (shifted) plan, not the input itself. It adds curvature in
#input directions the other costs barely see (stuck contact, where the stiff force rows dominate everything else),
#without pulling the inputs toward hover; it costs nothing once a plan stops changing. 0 turns it off.
PROXIMAL_WEIGHT        = 1 / 20**2     # 20 rad/s away from the nominal plan

#Pre-stabilized prediction (batched builder with Gurobi only; HPIPM doesn't need it): the QP chooses v with
#du_k = K_k dx_k + v_k, where K_k are LQR gains for the horizon's linearizations. Predictions then run on
#A_k + B_k K_k instead of A_k, so an unstable mode in the linearization (contact chatter) can't compound over the
#horizon. Same feasible plans, same optimum; only the solver's coordinates change. False gives the original formulation exactly.
PRESTABILIZE = True

#Terminal cost: an LQR cost-to-go on the error at the end of the horizon, standing in for everything after step N,
#so a short horizon still sees where its last state is heading. P solves the discrete algebraic Riccati equation for
#the last step's linearization (A_{N-1}, B_{N-1}) with the same weights as the pre-stabilizing gains: it's the cost of
#steering the terminal error to zero with LQR from there. See terminal_error for what the error is. 0 turns it off.
TERMINAL_WEIGHT = 1.0

#L1 (exact penalty) slacks: cost = weight * violation. Above a threshold weight the constraint holds exactly whenever
#it can, so these only need to be "big enough": 100 / tolerance makes one tolerance of violation cost as much as
#100 steps of being one tolerance off in a tracking cost. Contact distance is kept weak on purpose: enforced
#exactly, it makes the MPC tilt the pad so the closest node satisfies it (it limits the closest node, not the center).
#The rotor distance and the roll and pitch limits are hard constraints (no slack).
SLACK_WEIGHT_CONTACT_DISTANCE = 1 / 0.1      # per m too far off the wall (weak on purpose)
SLACK_WEIGHT_APPROACH = 100 / 0.02           # per m/s over the approach speed limit

#Approach speed limit: the pad's speed into the wall must stay under gap / APPROACH_TIME + TOUCH_SPEED,
#so it slows down as it closes in and touches at about TOUCH_SPEED. Far from the wall the limit is loose.
#It applies only at steps where the planned pad isn't touching (contact gate < 0.5, from the pad distance, not the
#contact flag): once touching, the wall stops the motion and the force cost takes over.
APPROACH_TIME = 0.2             # s, about the time to close the remaining gap at the allowed speed
TOUCH_SPEED   = 0.02            # m/s, allowed speed into the wall at contact

INPUT_TRUST_REGION = 100.0 # Rad/s per control step

#Breaking the pad loose: in contact, where the pad should move in-plane faster than the plan has it moving,
#the force the drone delivers AT THE PAD along that direction is pushed toward PUSH_MARGIN * mu * F_n
#(mu is the model's learned value). The push fades out as the planned speed reaches the wanted speed.
#"At the pad" means the sideways force comes with the torque that keeps the body from swinging around the pad,
#so the push and the rod orientation cost ask for the same thing instead of fighting (see stuck_push_rows).
PUSH_WEIGHT     = 1 / 0.1**2    # 0.1 N, for both the push force and the swing (as a force at the pad)
PUSH_MARGIN     = 2.0           # over the friction limit; the learned mu (~0.33) is below MuJoCo's 0.4, and the push is one
                                # cost among several, so the drone delivers less than the target
SLIDE_MIN_SPEED = 0.01          # m/s, wanted in-plane speed above this counts as a slide

#Pulling the pad off: where the reference releases (no contact, moving away from the wall) but the plan still has
#the pad touching, the force the drone applies away from the wall is pushed toward PULL_OFF_FORCE (weighted like the
#push). Only during a release: pulling off during the approach would delay the first touch. Linearized about a touching
#pad, the model can't predict leaving (easing off just lowers the contact force), so without this the pad can sit on
#the wall pressing lightly after a release. It fades out with the contact gate once the plan has the pad off the wall.
PULL_OFF_FORCE  = 0.2           # N, away from the wall
CATCH_UP_TIME   = 0.5          # s, the wanted speed includes closing the in-plane position error over this time



#Motor lag: each rotor's thrust follows its command through a first-order lag with this time constant (as in MuJoCo).
#The QP's decisions are the commands; the model takes the effective (lagged) rotor speed over each step, which is a
#weighted sum of the current command and the earlier ones. mpc_control writes that sum out (motor_map); the batched
#builder keeps the lag as a recursion with its own QP variables (motor_lag_rows), which is the same math but keeps the
#QP sparse. Keep it equal to the simulator's motor_tau (the run file passes this value to the simulator). 0 turns the lag off.
MOTOR_TAU = 0.025 # s


#Per-step versions of the per-second rate settings, for an MPC step of dt seconds
def motor_change_limit(dt):
    return MOTOR_RATE_LIM * dt

def input_change_weight(dt):
    return 1 / (INPUT_RATE_TOLERANCE * dt) ** 2


#Sets the state and input sizes for the MPC controller
STATE_SIZE = 19 #State: [position(3), velocity(3), quaternion(4), angular_velocity(3), velocity_km1(3), angular_velocity_km1(3)]
INPUT_SIZE = 4 #Input: [Rotor1rpm, Rotor2rpm, Rotor3rpm, Rotor4rpm]


#The QP is small, so extra Gurobi threads don't help it
gurobi_env = gp.Env(empty=True)
gurobi_env.setParam("OutputFlag", 0)
gurobi_env.setParam("Threads", 2)
gurobi_env.start()


#---------------------------------- Event log ----------------------------------------
#One line per thing that went wrong (failed or suboptimal solves, numerical trouble, slacks in use, rotors at their
#limits, the trust region hit), so a run can be reviewed from one dense file instead of the console.
#open_event_log(path) once per run, set_log_step(step, time) every step, log_event(...) anywhere.
_event_log = None
_log_step = (0, 0.0)

def open_event_log(path):
    global _event_log
    _event_log = open(path, "w", buffering=1)      #line buffered, so the file is complete even if the run crashes
    _event_log.write("step,time_s,event,details\n")

def set_log_step(step, time):
    global _log_step
    _log_step = (step, time)

def log_event(event, details=""):
    details = str(details).replace(",", ";")      #keeps every line at four CSV fields
    print(f"  [{event}] {details}")
    if _event_log is not None:
        _event_log.write(f"{_log_step[0]},{_log_step[1]:.2f},{event},{details}\n")


def value_range(values):
    #"min..max" of the nonzero magnitudes
    values = np.abs(np.asarray(values, dtype=float))
    values = values[values > 0]
    return f"{values.min():.1e}..{values.max():.1e}" if len(values) else "none"

def coefficient_ranges(mpc):
    #Ranges of the QP's constraint matrix, quadratic objective, right-hand sides, and finite bounds
    objective = mpc.getObjective()
    quadratic = [objective.getCoeff(i) for i in range(objective.size())]
    bounds = np.concatenate([mpc.getAttr("LB", mpc.getVars()), mpc.getAttr("UB", mpc.getVars())])
    bounds = bounds[np.abs(bounds) < GRB.INFINITY]
    return (f"matrix {value_range(mpc.getA().data)} | quadratic objective {value_range(quadratic)} | "
            f"rhs {value_range(mpc.getAttr('RHS', mpc.getConstrs()))} | bounds {value_range(bounds)}")


def log_solution(slack_maxes, first_input, first_du):
    #Logs the slacks in use, rotors at their limits, and a first step that hits the trust region
    over = [f"{name} {scale * value:.2f} {unit}" for name, value, limit, scale, unit in [
        ("contact", slack_maxes[0], 0.001, 1000, "mm"),
        ("approach", slack_maxes[1], 0.01, 100, "cm/s")] if value > limit]
    if over:
        log_event("slack", "; ".join(over))
    saturated = np.flatnonzero((first_input <= MOTOR_MIN + 1.0) | (first_input >= MOTOR_MAX - 1.0))
    if len(saturated):
        log_event("rotor_saturated", " ".join(f"rotor{j + 1}={first_input[j]:.0f}" for j in saturated))
    if np.any(np.abs(first_du) >= INPUT_TRUST_REGION - 1e-3):
        log_event("trust_region_hit", "du = " + " ".join(f"{v:.0f}" for v in first_du))


#---------------------------------- Motor lag ----------------------------------------
#Over one step of length dt with the command held, the squared rotor speed (thrust / k_f) goes from s0 toward the
#squared command c: at the end it is (1 - end) c + end s0, and its average over the step is (1 - average) c + average s0.
def motor_lag_factors(dt):
    if MOTOR_TAU <= 0:
        return 0.0, 0.0
    end = np.exp(-dt / MOTOR_TAU)
    average = MOTOR_TAU / dt * (1.0 - end)
    return end, average


def motor_step(speed_squared, command, dt):
    #Runs the motors one step from their squared speeds now (4,), holding the command (4,).
    #Returns the effective rotor speed over the step (the model's input) and the squared speed at the end.
    end, average = motor_lag_factors(dt)
    command_squared = np.asarray(command, dtype=float) ** 2
    effective = np.sqrt((1.0 - average) * command_squared + average * speed_squared)
    return effective, (1.0 - end) * command_squared + end * speed_squared


def motor_map(commands, speed_squared, dt):
    #Effective rotor speeds over a horizon of commands (N, 4), from the motors' squared speeds now (4,),
    #and the matrix M (N*4, N*4) with d(effective) = M d(command), linearized about these commands.
    #M is lower triangular: a step's speed depends on its own command and the earlier ones, less the older they are.
    commands = np.asarray(commands, dtype=float)
    N, nu = commands.shape
    end, average = motor_lag_factors(dt)

    effective = np.zeros((N, nu))
    for k in range(N):
        effective[k], speed_squared = motor_step(speed_squared, commands[k], dt)

    #Weight of command j's square in step k's effective squared speed (j <= k), then the chain rule through the squares
    k, j = np.tril_indices(N)
    weight = np.where(k == j, 1.0 - average, average * (1.0 - end) * end ** np.maximum(k - j - 1, 0))
    values = weight[:, None] * commands[j] / np.maximum(effective[k], 1.0)
    rotors = np.arange(nu)
    matrix = sp.csr_matrix((values.ravel(), ((k[:, None] * nu + rotors).ravel(), (j[:, None] * nu + rotors).ravel())),
                           shape=(N * nu, N * nu))
    return effective, drop_small(matrix)


def motor_lag_rows(commands, speed_squared, dt, scale):
    #The motor lag as a recursion for the QP, linearized about these commands (N, 4), from the squared speeds now (4,).
    #z_k is the deviation of the lag state (the squared speed at the start of step k), divided by scale (4,) so it's
    #in rad/s like the commands and the QP coefficients stay near 1:
    #   z_0 = 0,   z_{k+1} = end z_k + z_from_u_k du_k,   d_omega_k = omega_from_u_k du_k + omega_from_z_k z_k
    #Unrolled, this is exactly motor_map's matrix, but each step only involves its own du_k and z_k.
    #Returns the effective speeds (N, 4) and the per-step, per-rotor coefficients (each (N, 4)).
    commands = np.asarray(commands, dtype=float)
    end, average = motor_lag_factors(dt)
    effective = np.zeros_like(commands)
    for k in range(len(commands)):
        effective[k], speed_squared = motor_step(speed_squared, commands[k], dt)

    #omega^2 = (1 - average) u^2 + average s  ->  d_omega = (1 - average) u / omega du + average / (2 omega) ds
    #s_next = (1 - end) u^2 + end s           ->  ds_next = (1 - end) 2 u du + end ds,   with ds = scale z
    effective_safe = np.maximum(effective, 1.0)
    omega_from_u = (1.0 - average) * commands / effective_safe
    omega_from_z = average * scale / (2.0 * effective_safe)
    z_from_u = (1.0 - end) * 2.0 * commands / scale
    return effective, omega_from_u, omega_from_z, z_from_u


#Zeroes Jacobian entries that are float32 round-off: anything under JACOBIAN_ZERO times the largest entry in its row.
#The autograd Jacobians come out of float32 math, so entries around 1e-11 to 1e-13 are noise, but they stretch the
#QP's coefficient range across ~17 orders of magnitude, which is what Gurobi's numerical trouble comes from.
#Also zeroes anything under JACOBIAN_FLOOR outright: rows that should be exactly zero come out of autograd as pure
#round-off, and a row-relative test keeps those (the noise is its own row maximum). Nothing physical in these
#units is that small (the smallest real entries, position vs rotor speed over one step, are ~1e-6).
JACOBIAN_ZERO = 1e-6
JACOBIAN_FLOOR = 1e-9

def clean_jacobians(matrices):
    cleaned = []
    for matrix in matrices:
        matrix = np.array(matrix, dtype=float)
        row_max = np.abs(matrix).max(axis=-1, keepdims=True)
        matrix[(np.abs(matrix) < JACOBIAN_ZERO * row_max) | (np.abs(matrix) < JACOBIAN_FLOOR)] = 0.0
        cleaned.append(matrix)
    return cleaned


#Snaps gate values within GATE_SNAP of 0 or 1 to exactly 0 or 1. A sigmoid far from its center gives values like
#1e-20 or 1 - 1e-9; as cost weights (and through the tangent projection) those become tiny QP coefficients
#that only stretch the coefficient range, and change nothing a solver could resolve anyway.
GATE_SNAP = 1e-3

def snap_gate(values):
    values = np.asarray(values, dtype=float)
    return np.where(values < GATE_SNAP, 0.0, np.where(values > 1.0 - GATE_SNAP, 1.0, values))


#Drops entries smaller than JACOBIAN_ZERO times the largest entry in their row, from a sparse matrix built from
#products of the Jacobians (the projections and weightings can leave round-off behind)
def drop_small(matrix):
    matrix = sp.csr_matrix(matrix, dtype=float)
    if matrix.nnz == 0:
        return matrix
    row_max = abs(matrix).max(axis=1).toarray().ravel()
    rows = np.repeat(np.arange(matrix.shape[0]), np.diff(matrix.indptr))
    small = (np.abs(matrix.data) < JACOBIAN_ZERO * row_max[rows]) | (np.abs(matrix.data) < JACOBIAN_FLOOR)
    matrix.data[small] = 0.0
    matrix.eliminate_zeros()
    return matrix


#How unstable the linearized dynamics are over the horizon: the largest |eigenvalue| of any A_k (above 1 means a
#mode that grows every step), and how much the product A_{N-1} ... A_0 can amplify a deviation across the whole
#horizon (its largest singular value). A large horizon gain makes the QP badly conditioned whatever its scaling.
def horizon_growth(A, label="A"):
    radius = max(np.abs(np.linalg.eigvals(matrix)).max() for matrix in A)
    product = np.eye(A[0].shape[0])
    for matrix in A:
        product = matrix @ product
    return f"{label} eig max {radius:.3f} | horizon gain {np.linalg.norm(product, 2):.1e}"


#Gains for the pre-stabilized prediction: one K_k per horizon step, from the finite-horizon LQR (backward Riccati)
#recursion on the horizon's own linearizations, so each step is stabilized for the A_k it actually has (one gain
#from A_0 can destabilize later steps when contact changes along the horizon). The state weights are the tracking
#tolerances (history states get a token weight); the input weight is the input change weight, so the gains stay
#moderate. 50 small 4x4 solves, a few ms. An unstable mode the inputs can't reach stays in the closed-loop
#growth that the numeric_trouble log line reports.
def riccati_weights(nu, dt):
    state_weights = np.concatenate([np.full(3, POSITION_WEIGHT), np.full(3, VELOCITY_WEIGHT),
                                    np.full(3, ROD_PITCH_WEIGHT), np.full(3, ANG_VEL_WEIGHT),
                                    np.full(6, 1e-6)])
    return np.diag(state_weights), input_change_weight(dt) * np.eye(nu)


def prestabilizing_gains(A, B, dt):
    Q, R = riccati_weights(B[0].shape[1], dt)
    P = Q.copy()
    gains = [None] * len(A)
    for k in reversed(range(len(A))):
        K = -np.linalg.solve(R + B[k].T @ P @ B[k], B[k].T @ P @ A[k])
        gains[k] = K
        P = Q + A[k].T @ P @ (A[k] + B[k] @ K)
        P = 0.5 * (P + P.T)
    return gains


#Terminal cost factor L, with L^T L = TERMINAL_WEIGHT * P, so the terminal cost is ||L e||^2 (keeps the objective's
#Q matrix the identity). P is the LQR cost-to-go for the last step's linearization. None if the Riccati equation has
#no usable solution (an unstable mode the inputs can't reach, which can happen in contact): the step then runs
#without a terminal cost, and the event log says so.
def terminal_cost_factor(A_last, B_last, dt):
    Q, R = riccati_weights(B_last.shape[1], dt)
    try:
        P = solve_discrete_are(A_last, B_last, Q, R)
    except (np.linalg.LinAlgError, ValueError) as error:
        log_event("terminal_cost_skipped", f"no Riccati solution ({error})")
        return None
    if not np.all(np.isfinite(P)):
        log_event("terminal_cost_skipped", "Riccati solution is not finite")
        return None
    eigenvalues, vectors = np.linalg.eigh(0.5 * (P + P.T))
    keep = eigenvalues > 1e-12 * eigenvalues.max()
    return np.sqrt(TERMINAL_WEIGHT * eigenvalues[keep])[:, None] * vectors[:, keep].T


#The error at step N for the terminal cost, as e = c + S dx_N in the 18-number error state:
#   position: COM against the pad reference moved to the COM with the nominal attitude (p_ref - R pad_offset)
#   velocity: COM against the pad reference velocity
#   attitude: against the nominal plan's attitude (no attitude reference exists), so only changes to it cost
#   angular velocity: against zero;   history: changes only (their weight is a token)
#In contact (sigma), the wall-normal position and velocity are dropped, like in the tracking costs.
def terminal_error(nominal_state, reference_trajectory, sigma, n, pad_offset, N):
    x = nominal_state[N]
    R = quat_to_rot_matrix_np(x[6:10])
    projection = np.eye(3) - sigma * np.outer(n, n)
    com_reference = reference_trajectory["pad_position"][N] - R @ np.asarray(pad_offset, dtype=float)

    S = np.eye(STATE_SIZE - 1)
    S[0:3, 0:3] = projection
    S[3:6, 3:6] = projection
    c = np.zeros(STATE_SIZE - 1)
    c[0:3] = projection @ (x[0:3] - com_reference)
    c[3:6] = projection @ (x[3:6] - reference_trajectory["pad_velocity"][N])
    c[9:12] = x[10:13]
    return S, c


#Solves the QP once, with no retry. On numerical trouble (status 12), logs the model's coefficient ranges, which show
#what makes it badly scaled; the caller then falls back to the shifted previous plan.
def solve_qp(mpc, A, label="A"):
    mpc.optimize()
    if mpc.Status == GRB.NUMERIC:
        log_event("numeric_trouble", coefficient_ranges(mpc) + " | " + horizon_growth(A, label))

#Input cost rows, one 4-row block per step: (wrench(commands) - wrench(hover)) / tolerance, linearized about the
#nominal commands. wrench = mixer @ thrusts, thrust = k_f * omega^2, so d(wrench) = mixer @ diag(2 k_f omega) d(omega).
#mixer: (4, 4) rotor thrusts -> [thrust, roll, pitch, yaw moment] (model.thrust_mixer()).
#Returns the matrices (one (4, 4) per step) and the nominal values (one (4,) per step).
def input_wrench_rows(nominal_input, hover_input, params):
    mixer, k_f = np.asarray(params["mixer"], dtype=float), params["k_f"]
    #half the axis's wrench from INPUT_TOLERANCE on every rotor: that pattern then costs 4, like 4 rotors did before
    tolerance = np.abs(mixer) @ (k_f * hover_input * INPUT_TOLERANCE)
    tolerance[3] *= YAW_INPUT_FACTOR
    scaled_mixer = mixer / tolerance[:, None]
    matrices = [scaled_mixer * (2 * k_f * omega) for omega in nominal_input]
    values = [scaled_mixer @ (k_f * (omega ** 2 - hover_input ** 2)) for omega in nominal_input]
    return matrices, values


#Makes an error variable equal to the expression and returns its square.
#This keeps the objective's Q matrix diagonal, so Gurobi always sees a convex QP
def squared_error(mpc, expression, size):
    error = mpc.addMVar(size, lb=-GRB.INFINITY)
    mpc.addConstr(error == expression)
    return error @ error

#Push along the wanted slide direction at the steps where the pad should move faster than the nominal plan has it.
#Wanted in-plane velocity = reference velocity + in-plane position error / CATCH_UP_TIME, so a pad left behind
#(or stuck after the reference stops) still gets pushed. Each step's weight is scaled by how far the planned speed
#along that direction falls short of the wanted speed: 1 when stuck, 0 at the wanted speed (no on/off switching).
#
#Two rows per push step, both from the applied wrench (rotor thrust and moments + gravity; no contact or aero), so
#they're linear in the deviations without the model:
#   force:  direction . F - target,          F = T b3 + m g,  target = PUSH_MARGIN * mu * F_n
#   swing:  axis . M_pad / lever,             M_pad = R tau_rotors + (COM - pad) x F,  axis = n x direction
#M_pad is the moment of the applied wrench about the pad. A sideways force at the body with M_pad != 0 mostly swings
#the body around the stuck pad (the rod is long and the yaw/pitch inertia small) instead of loading the pad; with
#M_pad = 0 about the axis the push would swing it around, the whole force goes into the pad. For a sideways push that
#axis is vertical (yaw), for an up/down push it's along the wall (pitch). Dividing by the lever makes it a force at the pad.
#Derivatives: thrusts T_i = k_f omega_i^2, so dT_i = 2 k_f omega_i domega_i; the attitude error rotates R by dtheta x,
#so for any term a . (R v) the attitude gradient is (R v) x a.
#params: k_f, mass, gravity, mu, mixer, pad_offset from the model.
#Returns (k, g_theta (2, 3), g_u (2, 4), constant (2,), scale) per push step.
def stuck_push_rows(nominal_state, nominal_input, nominal_output, reference_trajectory, contact_sigma, n, params, N):
    in_plane = np.eye(3) - np.outer(n, n)
    weight = np.array([0.0, 0.0, -params["mass"] * params["gravity"]])
    k_f, mixer = params["k_f"], np.asarray(params["mixer"], dtype=float)
    pad_offset = np.asarray(params["pad_offset"], dtype=float)            # COM -> pad center, body frame
    lever = np.linalg.norm(pad_offset)
    e3 = np.array([0.0, 0.0, 1.0])

    #Body-frame moment about the pad per unit of each rotor's thrust: the rotor moments about the COM (mixer rows
    #1-3), plus the thrust (along body z at the COM) taken about the pad: (COM - pad) x e3 = -pad_offset x e3
    moment_per_thrust = mixer[1:4] - np.outer(np.cross(pad_offset, e3), np.ones(4))

    rows = []
    for k in range(N):
        position_error = reference_trajectory["pad_position"][k] - nominal_output[k][3:6]
        wanted_velocity = in_plane @ (reference_trajectory["pad_velocity"][k] + position_error / CATCH_UP_TIME)
        wanted_speed = np.linalg.norm(wanted_velocity)
        if contact_sigma[k] < 0.5 or wanted_speed < SLIDE_MIN_SPEED:
            continue

        direction = wanted_velocity / wanted_speed
        scale = np.clip(1.0 - direction @ nominal_output[k][6:9] / wanted_speed, 0.0, 1.0)
        if scale == 0.0:
            continue

        R = quat_to_rot_matrix_np(nominal_state[k][6:10])
        b3 = R[:, 2]
        omega = nominal_input[k]
        thrusts = k_f * omega ** 2
        thrust_per_speed = 2 * k_f * omega
        target = PUSH_MARGIN * params["mu"] * max(nominal_output[k][0], 0.0)

        #Force row: the applied force along the slide direction
        force_theta, force_u, force_value = applied_force_row(b3, omega, direction, params)
        force_constant = force_value - target

        #Swing row: moment about the pad, about the axis the push would swing the body around, as a force at the pad
        axis = np.cross(n, direction)
        body_moment = moment_per_thrust @ thrusts                  # rotor part + thrust part, body frame
        com_from_pad = -R @ pad_offset                             # world frame
        swing_constant = axis @ (R @ body_moment) + axis @ np.cross(com_from_pad, weight)
        #attitude: the body-frame part rotates with R; gravity's part through com_from_pad = -R pad_offset
        swing_theta = np.cross(R @ body_moment, axis) + np.cross(com_from_pad, np.cross(weight, axis))
        swing_u = (axis @ R @ moment_per_thrust) * thrust_per_speed

        rows.append((k, np.vstack([force_theta, swing_theta / lever]),
                     np.vstack([force_u, swing_u / lever]),
                     np.array([force_constant, swing_constant / lever]), scale))
    return rows

#The wall's in-plane axes: horizontal along the wall, and up the wall (same as the scenario generator and plots)
def wall_axes(wall_normal_vector):
    n = np.asarray(wall_normal_vector, dtype=float)
    along_wall = np.cross(n, [0.0, 0.0, 1.0])
    along_wall = along_wall / np.linalg.norm(along_wall)
    return along_wall, np.cross(along_wall, n)


#The applied force (thrust + gravity, no contact or aero) along a direction, and its gradients:
#   value = direction . (T b3 + m g),   d/d(omega) = (direction . b3) 2 k_f omega,   d/d(dtheta) = T (b3 x direction)
def applied_force_row(b3, omega, direction, params):
    thrust = params["k_f"] * np.sum(omega ** 2)
    weight = np.array([0.0, 0.0, -params["mass"] * params["gravity"]])
    return (thrust * np.cross(b3, direction), (direction @ b3) * 2 * params["k_f"] * omega,
            direction @ (thrust * b3 + weight))


#Pull-off rows at the steps where the reference says no contact, the reference pad is moving away from the wall
#(a release, not an approach: during the approach the reference moves toward the wall or holds at the standoff, and
#pulling off there would delay the first touch), and the plan has the pad touching (gate >= 0.5):
#the applied force away from the wall, minus PULL_OFF_FORCE, scaled by the gate (so it fades as the pad leaves).
#Returns (k, g_theta (3,), g_u (4,), constant, scale) per step.
def pull_off_rows(nominal_state, nominal_input, reference_trajectory, contact_gate, n, params, N):
    rows = []
    for k in range(N):
        releasing = (reference_trajectory["contact_flag"][k] < 0.5
                     and n @ reference_trajectory["pad_velocity"][k] > 0.0)
        if not releasing or contact_gate[k] < 0.5:
            continue
        b3 = quat_to_rot_matrix_np(nominal_state[k][6:10])[:, 2]
        g_theta, g_u, value = applied_force_row(b3, nominal_input[k], n, params)
        rows.append((k, g_theta, g_u, value - PULL_OFF_FORCE, contact_gate[k]))
    return rows


#Builds the full 19-number linearized state from the nominal state and the 18-number correction
def linearize_state(x_nom, dx_k):

    # Computes the quaternion error mapping matrix for the linearization
    # Converts small changes in euler angles to a quaternion perturbation
    G = quat_error_map(x_nom[6:10])
    return [x_nom[0:3]   + dx_k[0:3],          # position
            x_nom[3:6]   + dx_k[3:6],          # velocity
            x_nom[6:10]  + G @ dx_k[6:9],      # quaternion 
            x_nom[10:13] + dx_k[9:12],         # angular velocity
            x_nom[13:16] + dx_k[12:15],        # previous velocity
            x_nom[16:19] + dx_k[15:18]]        # previous angular velocity

#Performs MPC control using the Sequential Quadratic Programming (SQP) approach
def mpc_control(A,B,C,D,nominal_state,nominal_input,nominal_output,input_vector_current,reference_trajectory,hover_thrust_values,horizon_length,d0,tau, wall_normal_vector, model_params, motor_speed_squared):

    #Converts any torch tensors to numpy, since Gurobi only works with numpy
    nominal_state = [to_np(x) for x in nominal_state]
    nominal_output = [to_np(y) for y in nominal_output]
    nominal_input = to_np(nominal_input)
    hover_thrust_values = to_np(hover_thrust_values)
    input_vector_current = to_np(input_vector_current)

    #If the linearization produced NaN/inf anywhere, don't build the QP, fall back to the shifted plan
    for name, matrices in [("A", A), ("B", B), ("C", C), ("D", D), ("output", nominal_output), ("state", nominal_state)]:
        for k, matrix in enumerate(matrices):
            if not np.all(np.isfinite(matrix)):
                log_event("nan_linearization", f"{name}[{k}] - using the shifted previous plan")
                return nominal_input

    A, B, C, D = clean_jacobians(A), clean_jacobians(B), clean_jacobians(C), clean_jacobians(D)

    #Initializes the MPC optimization model using Gurobi
    build_start = timer()
    mpc = gp.Model("Aerial_Manipulator", env=gurobi_env)
    mpc.Params.OutputFlag = 0

    #Sets the time limit for the solver and specifies that the problem is non-convex
    mpc.Params.TimeLimit = 1.0
    mpc.Params.NonConvex = 0 
    #Barrier convergence tolerance: Gurobi's default (1e-8) is far tighter than an MPC step needs, and solves
    #that stall just short of it are what come back as numerical trouble (12) or suboptimal (13)
    mpc.Params.BarConvTol = 1e-6

    #Creates the decision variables for the state and input deviations
    #Sets limits for the input deviations based on the motor constraints
    dx = mpc.addMVar((horizon_length + 1, STATE_SIZE - 1), lb=-GRB.INFINITY, name="dx")
    du = mpc.addMVar((horizon_length, INPUT_SIZE), lb=MOTOR_MIN - nominal_input, ub=MOTOR_MAX - nominal_input, name="du")

    #Motor lag: du are changes to the commands; the model sees the change in the effective rotor speed,
    #effective_du[k] = rows k of M times all the command changes
    effective_input, motor_matrix = motor_map(nominal_input[:horizon_length], motor_speed_squared, model_params["dt"])
    du_all = du.reshape(-1)
    effective_du = [motor_matrix[k * INPUT_SIZE:(k + 1) * INPUT_SIZE] @ du_all for k in range(horizon_length)]
    slack_contact_distance = mpc.addMVar((horizon_length + 1,), lb=0, name="slack_contact_distance")
    slack_approach = mpc.addMVar((horizon_length + 1,), lb=0, name="slack_approach")

    #adds trust region constraints for the input deviations
    #this makes sure the solution stays within a reasonable bound so
    #the linearization remains valid
    mpc.addConstr(du <= INPUT_TRUST_REGION)
    mpc.addConstr(du >= -INPUT_TRUST_REGION)

    #Adds the constraint that the initial state deviation is zero
    mpc.addConstr(dx[0] == 0)

    
    #Extracts the reference trajectory components for the pad position, pad velocity, normal force, and contact flag
    pad_ref_position = reference_trajectory['pad_position']
    pad_ref_velocity = reference_trajectory['pad_velocity']
    normal_force_ref = reference_trajectory['normal_force']
    contact_flag = reference_trajectory['contact_flag']


    #Steps where the pad should slide but the plan has it stuck, and the push needed there
    sigma_all = [float(snap_gate(calculate_contact_gate(nominal_output[k][12], d0, tau))) * contact_flag[k]
                 for k in range(horizon_length + 1)]
    push_rows = {k: (g_theta, g_u, constant, scale) for k, g_theta, g_u, constant, scale in stuck_push_rows(
        nominal_state, effective_input, nominal_output, reference_trajectory, sigma_all,
        np.asarray(wall_normal_vector, dtype=float), model_params, horizon_length)}

    #Input cost: thrust and moments away from hover
    wrench_matrices, wrench_values = input_wrench_rows(nominal_input[:horizon_length], hover_thrust_values, model_params)

    #Steps where the pad should be off the wall but the plan has it touching, and the pull-off needed there
    gate_all = [float(snap_gate(calculate_contact_gate(nominal_output[k][12], d0, tau))) for k in range(horizon_length)]
    pull_rows = {k: (g_theta, g_u, constant, scale) for k, g_theta, g_u, constant, scale in pull_off_rows(
        nominal_state, effective_input, reference_trajectory, gate_all, np.asarray(wall_normal_vector, dtype=float),
        model_params, horizon_length)}

    #Initializes the cost function to zero
    cost = 0
    for k in range(horizon_length + 1):

        #Calculates the contact gate for the current time step
        contact_gate = float(snap_gate(calculate_contact_gate(nominal_output[k][12], d0, tau)))

        #Computes the contact sigma by multiplying the contact gate with the contact flag
        contact_sigma = contact_gate * contact_flag[k]


        #Computes the linearized output for the current time step
        #outputs dont depend on the input deviations in this linearization
        if k < horizon_length:
            dy = C[k] @ dx[k] + D[k] @ effective_du[k]
        else:
            dy = C[k] @ dx[k]
        linearized_output = nominal_output[k] + dy

        #extracts the individual components from the linearized output
        lin_roll = linearized_output[1]
        lin_pitch = linearized_output[2]
        lin_pad_pos = linearized_output[3:6]
        lin_pad_vel = linearized_output[6:9]
        lin_rod_unit = linearized_output[9:12]
        lin_pad_dist   = linearized_output[12]
        lin_rotor_dist = linearized_output[13:17]
        
        #All terms related to the input, and use k = 0 .. N-1
        if k < horizon_length:

            lin_normal_force = linearized_output[0:1]

            #Computes the linearized input for the current time step
            linearized_input = nominal_input[k] + du[k]

            #Computes the previous linearized input for the current time step
            previous_lin_input = nominal_input[k-1] + du[k-1] if k > 0 else input_vector_current

            #Adds the linearized system dynamics constraint for the current time step
            mpc.addConstr(dx[k + 1] == A[k] @ dx[k] + B[k] @ effective_du[k])

           

            #Input cost: thrust and moments away from hover, per axis
            cost += squared_error(mpc, wrench_matrices[k] @ du[k] + wrench_values[k], 4)
            #Proximal cost: change from the nominal plan
            if PROXIMAL_WEIGHT > 0:
                cost += PROXIMAL_WEIGHT * squared_error(mpc, du[k], 4)
            #Input change cost
            cost += input_change_weight(model_params["dt"]) * squared_error(mpc, linearized_input - previous_lin_input, 4)
            #Normal force error cost
            #Normal force error whenever the pad is at the wall, over the whole trajectory (the reference
            #force is 0 outside the contact phase, so touching the wall when it shouldn't costs the same everywhere)
            cost += contact_gate * NORMAL_FORCE_WEIGHT * squared_error(mpc, lin_normal_force - normal_force_ref[k], 1)
            #Push to break the pad loose (only at stuck steps of a slide)
            if k in push_rows:
                g_theta, g_u, constant, scale = push_rows[k]
                cost += scale * PUSH_WEIGHT * squared_error(mpc, g_theta @ dx[k][6:9] + g_u @ effective_du[k] + constant, 2)
            #Pull the pad off the wall (only where the reference says no contact but the plan has it touching)
            if k in pull_rows:
                g_theta, g_u, constant, scale = pull_rows[k]
                cost += scale * PUSH_WEIGHT * squared_error(mpc, g_theta[None] @ dx[k][6:9] + g_u[None] @ effective_du[k] + constant, 1)

            #Adds the constraints related to motor change limits for each rotor
            mpc.addConstr(linearized_input - previous_lin_input <= motor_change_limit(model_params["dt"]))
            mpc.addConstr(linearized_input - previous_lin_input >= -motor_change_limit(model_params["dt"]))


        #All terms related to the state, output, and input linearization, and use k = 1 .. N
        #dx_0 = 0, so k = 0 is a constant
        if k >= 1:

            #Computes the linearized state, output, and input for the current time step
            position, velocity, quaternion, angular_velocity, velocity_prev, angular_velocity_prev = linearize_state(nominal_state[k], dx[k])


            

            #Rod orientation error: the rod direction's components along the wall (yaw) and up the wall (pitch),
            #both zero when the rod points straight into the wall
            along_wall, up_wall = wall_axes(wall_normal_vector)
            rod_yaw, rod_pitch = along_wall @ lin_rod_unit, up_wall @ lin_rod_unit

            #Computes the tangent projection matrix based on the contact sigma and wall normal vector
            tangent_projection = np.eye(3) - contact_sigma * np.outer(wall_normal_vector, wall_normal_vector)

             #Slack variable cost
            cost += slack_contact_distance[k] * SLACK_WEIGHT_CONTACT_DISTANCE
            cost += slack_approach[k] * SLACK_WEIGHT_APPROACH
            
            #Position error cost
            cost += POSITION_WEIGHT * squared_error(mpc, tangent_projection @ (lin_pad_pos - pad_ref_position[k]), 3)
            #Velocity error cost
            cost += VELOCITY_WEIGHT * squared_error(mpc, tangent_projection @ (lin_pad_vel - pad_ref_velocity[k]), 3)
            #Rod orientation error cost
            cost += ROD_YAW_WEIGHT * squared_error(mpc, rod_yaw, 1)
            cost += ROD_PITCH_WEIGHT * squared_error(mpc, rod_pitch, 1)
            #Angular velocity error cost
            cost += ANG_VEL_WEIGHT * squared_error(mpc, angular_velocity, 3)

            #Addes constraints related to contact with the wall
            #and how the end effector should be within a certain distance from the wall during contact
            if contact_sigma >= 0.5:
                mpc.addConstr(lin_pad_dist <= CONTACT_MAX_DIST + slack_contact_distance[k])

            #Adds the constraint related to the minimum distance of the rotors from the wall
            mpc.addConstr(lin_rotor_dist >= ROTOR_MIN_DIST)

            #Approach speed limit: speed into the wall under gap / APPROACH_TIME + TOUCH_SPEED, while not touching
            if contact_gate < 0.5:
                speed_into_wall = -(wall_normal_vector @ lin_pad_vel)
                gap = lin_pad_dist - model_params["contact_radius"]
                mpc.addConstr(speed_into_wall - gap / APPROACH_TIME <= TOUCH_SPEED + slack_approach[k])

            #Adds the constraints related to roll and pitch limits
            mpc.addConstr(lin_roll <= ROLL_LIM)
            mpc.addConstr(lin_roll >= -ROLL_LIM)
            mpc.addConstr(lin_pitch <= PITCH_LIM)
            mpc.addConstr(lin_pitch >= -PITCH_LIM)



    #Terminal cost on the error at the end of the horizon
    if TERMINAL_WEIGHT > 0:
        L = terminal_cost_factor(A[horizon_length - 1], B[horizon_length - 1], model_params["dt"])
        if L is not None:
            S, c = terminal_error(nominal_state, reference_trajectory, sigma_all[horizon_length],
                                  np.asarray(wall_normal_vector, dtype=float), model_params["pad_offset"], horizon_length)
            cost += squared_error(mpc, L @ S @ dx[horizon_length] + L @ c, len(L))

    #Sets the objective as minimizing the total cost
    mpc.setObjective(cost, GRB.MINIMIZE)

    #Optimizes the MPC problem to find the optimal du input sequence
    solve_start = timer()
    try:
        solve_qp(mpc, A)
    except gp.GurobiError as error:
        log_event("solver_error", f"{error} - using the shifted previous plan")
        return nominal_input
    print(f"  QP build: {solve_start - build_start:.3f} s | QP solve: {timer() - solve_start:.3f} s")

    if mpc.Status == GRB.SUBOPTIMAL:
        log_event("solve_suboptimal", "using it anyway")
    elif mpc.Status != GRB.OPTIMAL:
        log_event("solve_failed", f"status {mpc.Status} - using the shifted previous plan")
        return nominal_input

    #Takes the optimized du input sequence and adds it to the nominal input to get the actual input sequence
    input_sequence = du.X + nominal_input
    log_solution([slack_contact_distance.X.max(), slack_approach.X.max()], input_sequence[0], du.X[0])

    return input_sequence


#Batched QP builder: the same MPC problem as mpc_control, but every cost and constraint is added
#for the whole horizon at once using stacked (block) matrices, instead of one horizon step at a time.
#
#Stacked variables:
#   dx: (N+1)*18 numbers  [dx_0, dx_1, ..., dx_N]
#   du:  N*4     numbers  [du_0, du_1, ..., du_{N-1}]
#   z:   N*4     numbers  [z_0, ..., z_{N-1}]           the motor lag state (motor_lag_rows), z_0 = 0
#Stacked outputs (17 per step, k = 0..N):   y = y_nominal + C_big @ dx + D_big @ d_omega,
#with the effective rotor speed change d_omega = omega_u @ du + omega_z @ z
#
#The QP is first written down as rows (QPRows), then handed to one of two solvers (QP_SOLVER in the run file):
#   "gurobi": a general sparse QP solver (barrier). Needs the pre-stabilization to stay well conditioned.
#   "hpipm":  the QP solver inside acados. It knows the problem is an MPC (each step only couples to the next) and
#             solves it with a Riccati recursion one step at a time, so its cost grows linearly with N and unstable
#             A_k don't hurt its conditioning (no pre-stabilization needed).
#Both get the exact same costs and constraints, so they give the same plan up to the solvers' tolerances.


#The QP as rows, the same for both solvers. Every cost is sum(weight * (Mx @ dx + Mu @ du + Mz @ z + c)^2), and
#every constraint is lower <= Mx @ dx + Mu @ du + Mz @ z <= upper (+-inf for a side that doesn't apply).
#A soft constraint (slack_weight > 0) gets one slack per row with an L1 cost of slack_weight per unit of violation.
class QPRows:
    def __init__(self, N, nx, nu):
        self.N, self.nx, self.nu = N, nx, nu
        self.costs, self.constraints = [], {}

    def z_part(self, Mz, rows):
        return sp.csr_matrix((rows, self.N * self.nu)) if Mz is None else sp.csr_matrix(Mz)

    def cost(self, weights, Mx, Mu, c, Mz=None):
        c = np.asarray(c, dtype=float)
        self.costs.append((np.broadcast_to(weights, c.shape).astype(float), sp.csr_matrix(Mx), sp.csr_matrix(Mu),
                           self.z_part(Mz, len(c)), c))

    def constraint(self, name, Mx, Mu, lower, upper, Mz=None, slack_weight=0.0):
        rows = Mx.shape[0]
        self.constraints[name] = (sp.csr_matrix(Mx), sp.csr_matrix(Mu), self.z_part(Mz, rows),
                                  np.broadcast_to(lower, rows).astype(float),
                                  np.broadcast_to(upper, rows).astype(float), slack_weight)

    def violation(self, name, dx, du, z):
        #Largest violation of a constraint at a solution (the slack it needed), 0 if it holds or doesn't exist
        if name not in self.constraints:
            return 0.0
        Mx, Mu, Mz, lower, upper, _ = self.constraints[name]
        value = Mx @ dx + Mu @ du + Mz @ z
        return max(0.0, np.max(value - upper), np.max(lower - value))


#Empty (N*nu, (N+1)*nx) matrix: the dx part of a row that only involves the inputs
def zeros_dx_(N, nx, nu):
    return sp.csr_matrix((N * nu, (N + 1) * nx))


#Sum of weight * (Mx @ dx + Mu @ du + c)^2 over every row, through one error variable per row.
#Each row is scaled by sqrt(weight) so the objective's Q matrix stays the identity (always convex).
def stacked_squared_error(mpc, weights, Mx, dx, Mu, du, c, Mz=None, z=None):
    scale = sp.diags(np.sqrt(weights))
    error = mpc.addMVar(len(c), lb=-GRB.INFINITY)
    expression = drop_small(scale @ Mx) @ dx + drop_small(scale @ Mu) @ du + scale @ c
    if Mz is not None:
        expression = expression + drop_small(scale @ Mz) @ z
    mpc.addConstr(error == expression)
    return error @ error


def mpc_control_batched(A, B, C, D, nominal_state, nominal_input, nominal_output, input_vector_current,
                        reference_trajectory, hover_thrust_values, horizon_length, d0, tau, wall_normal_vector,
                        model_params, motor_speed_squared, return_plan=False, qp_solver="gurobi"):
    #model_params: dict(k_f, mass, gravity, mu, contact_radius, dt, mixer, pad_offset) from the model, for the stuck push,
    #the approach speed, the motor lag (dt is the MPC step), and the input cost (mixer: rotor thrusts -> thrust and
    #moments; pad_offset: COM -> pad center, body frame)
    #motor_speed_squared: (4,) the rotors' squared speeds right now (from motor_step in the run file)
    #nominal_input: the nominal COMMANDS; A, B, C, D are linearized at the effective (lagged) speeds they give
    #return_plan=True also returns the planned outputs (N+1, 17): what the QP predicts the outputs
    #will be with its chosen inputs, y_nom + C dx + D du (the nominal outputs if the solve fails)
    #qp_solver: "gurobi" or "hpipm" (see above)

    #Converts any torch tensors to numpy
    nominal_state = [to_np(x) for x in nominal_state]
    nominal_output = [to_np(y) for y in nominal_output]
    nominal_input = to_np(nominal_input)
    hover_thrust_values = to_np(hover_thrust_values)
    input_vector_current = to_np(input_vector_current)

    #What to return when the solve doesn't work: the shifted previous plan, and its nominal outputs
    def fallback():
        return (nominal_input, np.array(nominal_output[:horizon_length + 1])) if return_plan else nominal_input

    #If the linearization produced NaN/inf anywhere, don't build the QP, fall back to the shifted plan
    for name, matrices in [("A", A), ("B", B), ("C", C), ("D", D), ("output", nominal_output), ("state", nominal_state)]:
        for k, matrix in enumerate(matrices):
            if not np.all(np.isfinite(matrix)):
                log_event("nan_linearization", f"{name}[{k}] - using the shifted previous plan")
                return fallback()

    A, B, C, D = clean_jacobians(A), clean_jacobians(B), clean_jacobians(C), clean_jacobians(D)

    build_start = timer()
    N = horizon_length
    nx, nu, ny = STATE_SIZE - 1, INPUT_SIZE, len(nominal_output[0])     # 18, 4, 17
    n = np.asarray(wall_normal_vector, dtype=float)
    dt = model_params["dt"]
    qp = QPRows(N, nx, nu)


    # ---------------- Stacked linear model ----------------

    #Motor lag: the model's input is the effective rotor speed, d_omega = omega_u @ du + omega_z @ z (motor_lag_rows).
    #Every place the model's input enters (B, D, and the push) acts on d_omega; the input costs and limits stay on
    #the commands. lag_scale (2 x hover speed) keeps z in rad/s.
    lag_scale = 2.0 * np.maximum(hover_thrust_values, 1.0)
    effective_input, omega_from_u, omega_from_z, z_from_u = motor_lag_rows(nominal_input[:N], motor_speed_squared, dt, lag_scale)
    lag_end, _ = motor_lag_factors(dt)
    omega_u = sp.diags(omega_from_u.ravel(), format="csr")
    omega_z = sp.diags(omega_from_z.ravel(), format="csr")

    def through_lag(M_omega):
        #(Mu, Mz) for M_omega @ d_omega: the same rows, split onto du and z
        return (M_omega @ omega_u).tocsr(), (M_omega @ omega_z).tocsr()

    #Outputs at every step k = 0..N. The last step has no input, so its D block is zeros.
    C_big = sp.block_diag(C[:N + 1], format="csr")                                          # ((N+1)*17, (N+1)*18)
    D_big = sp.vstack([sp.block_diag(D[:N]), sp.csr_matrix((ny, N * nu))], format="csr")     # ((N+1)*17, N*4), on d_omega
    D_u, D_z = through_lag(D_big)
    y_nominal = np.concatenate(nominal_output[:N + 1])                                       # ((N+1)*17,)

    def output_rows(output_indices, steps):
        #Row numbers in the stacked output for the given output entries at the given steps (step-major)
        return np.array([k * ny + j for k in steps for j in output_indices])

    #Contact gate at every step, from the nominal pad distance (output 12), times the contact flag
    pad_distance = y_nominal[output_rows([12], range(N + 1))]
    contact_gate = snap_gate(expit((d0 - pad_distance) / tau))    #expit = 1/(1+exp(-x)) without overflow
    contact_sigma = reference_trajectory["contact_flag"][:N + 1] * contact_gate

    #Steps 1..N carry the state and output costs (dx_0 = 0, so step 0 is a constant)
    later_steps = range(1, N + 1)

    zeros_du = lambda rows: sp.csr_matrix((rows, N * nu))
    zeros_dx = lambda rows: sp.csr_matrix((rows, (N + 1) * nx))

    #Input bounds: the motor limits and the trust region
    nominal_input_flat = nominal_input[:N].reshape(-1)
    du_lower = np.maximum(MOTOR_MIN - nominal_input_flat, -INPUT_TRUST_REGION)
    du_upper = np.minimum(MOTOR_MAX - nominal_input_flat, INPUT_TRUST_REGION)


    # ---------------- Input costs and constraints (k = 0..N-1) ----------------

    #Input cost: thrust and moments away from hover, per axis (the tolerances are already in the rows)
    wrench_matrices, wrench_values = input_wrench_rows(nominal_input[:N], hover_thrust_values, model_params)
    qp.cost(1.0, zeros_dx(N * nu), sp.block_diag(wrench_matrices, format="csr"), np.concatenate(wrench_values))

    #Proximal cost: change from the nominal plan (du itself)
    if PROXIMAL_WEIGHT > 0:
        qp.cost(PROXIMAL_WEIGHT, zeros_dx(N * nu), sp.eye(N * nu, format="csr"), np.zeros(N * nu))

    #Input change from one step to the next (step 0 is compared with the input applied right now), as a cost and,
    #within the motor change limit, a hard constraint
    previous_nominal_input = np.concatenate([input_vector_current, nominal_input_flat[:-nu]])
    input_difference = sp.eye(N * nu, format="csr") - sp.eye(N * nu, k=-nu, format="csr")
    nominal_change = nominal_input_flat - previous_nominal_input
    qp.cost(input_change_weight(dt), zeros_dx(N * nu), input_difference, nominal_change)
    qp.constraint("input_change", zeros_dx(N * nu), input_difference,
                  -motor_change_limit(dt) - nominal_change, motor_change_limit(dt) - nominal_change)

    #Normal force error whenever the pad is at the wall, over the whole trajectory (the reference
    #force is 0 outside the contact phase, so touching the wall when it shouldn't costs the same everywhere)
    rows = output_rows([0], range(N))
    qp.cost(NORMAL_FORCE_WEIGHT * contact_gate[:N], C_big[rows], D_u[rows],
            y_nominal[rows] - reference_trajectory["normal_force"][:N], D_z[rows])

    #Push to break the pad loose, at the steps where the pad should move faster than the plan has it moving
    push_rows = stuck_push_rows(nominal_state, effective_input, nominal_output, reference_trajectory,
                                contact_sigma, n, model_params, N)
    if push_rows:
        #Two rows per push step (force, swing): row 2i and 2i+1 for the i-th push step
        steps = [row[0] for row in push_rows]
        row_index = np.arange(2 * len(steps))
        push_dx = sp.csr_matrix((np.concatenate([row[1].ravel() for row in push_rows]),
                                 (np.repeat(row_index, 3), [k * nx + 6 + j for k in steps for _ in range(2) for j in range(3)])),
                                shape=(2 * len(steps), (N + 1) * nx))
        push_du, push_dz = through_lag(sp.csr_matrix((np.concatenate([row[2].ravel() for row in push_rows]),
                                 (np.repeat(row_index, nu), [k * nu + j for k in steps for _ in range(2) for j in range(nu)])),
                                shape=(2 * len(steps), N * nu)))
        scales = np.repeat([row[4] for row in push_rows], 2)
        qp.cost(PUSH_WEIGHT * scales, push_dx, push_du, np.concatenate([row[3] for row in push_rows]), push_dz)
        print(f"  push active at {len(steps)} of {N} steps (mean scale {scales.mean():.2f})")

    #Pull the pad off the wall, at the steps where the reference releases (no contact, moving away) but the plan has
    #the pad touching
    pull_rows = pull_off_rows(nominal_state, effective_input, reference_trajectory, contact_gate, n, model_params, N)
    if pull_rows:
        steps = [row[0] for row in pull_rows]
        row_index = np.arange(len(steps))
        pull_dx = sp.csr_matrix((np.concatenate([row[1] for row in pull_rows]),
                                 (np.repeat(row_index, 3), [k * nx + 6 + j for k in steps for j in range(3)])),
                                shape=(len(steps), (N + 1) * nx))
        pull_du, pull_dz = through_lag(sp.csr_matrix((np.concatenate([row[2] for row in pull_rows]),
                                 (np.repeat(row_index, nu), [k * nu + j for k in steps for j in range(nu)])),
                                shape=(len(steps), N * nu)))
        scales = np.array([row[4] for row in pull_rows])
        qp.cost(PUSH_WEIGHT * scales, pull_dx, pull_du, np.array([row[3] for row in pull_rows]), pull_dz)
        print(f"  pull-off active at {len(steps)} of {N} steps")


    # ---------------- State and output costs (k = 1..N) ----------------

    #Tangent projection at each step: removes the normal direction during contact
    projection = sp.block_diag([np.eye(3) - contact_sigma[k] * np.outer(n, n) for k in later_steps], format="csr")

    #Pad position and velocity errors, projected into the wall plane during contact
    for output_indices, reference_key, weight in [([3, 4, 5], "pad_position", POSITION_WEIGHT),
                                                  ([6, 7, 8], "pad_velocity", VELOCITY_WEIGHT)]:
        rows = output_rows(output_indices, later_steps)
        reference = reference_trajectory[reference_key][1:N + 1].reshape(-1)
        qp.cost(weight, projection @ C_big[rows], projection @ D_u[rows],
                projection @ (y_nominal[rows] - reference), projection @ D_z[rows])

    #Rod orientation error: the rod direction's components along the wall (yaw) and up the wall (pitch),
    #both zero when the rod points straight into the wall
    rod_rows = output_rows([9, 10, 11], later_steps)
    rod_axes = sp.kron(sp.eye(N), np.vstack(wall_axes(n)), format="csr")          # 2 rows per step: yaw, pitch
    qp.cost(np.tile([ROD_YAW_WEIGHT, ROD_PITCH_WEIGHT], N), rod_axes @ C_big[rod_rows], rod_axes @ D_u[rod_rows],
            rod_axes @ y_nominal[rod_rows], rod_axes @ D_z[rod_rows])

    #Angular velocity (state entries 10:13, error-state entries 9:12)
    angular_velocity_entries = [k * nx + i for k in later_steps for i in range(9, 12)]
    select_angular_velocity = sp.csr_matrix((np.ones(3 * N), (np.arange(3 * N), angular_velocity_entries)),
                                            shape=(3 * N, (N + 1) * nx))
    qp.cost(ANG_VEL_WEIGHT, select_angular_velocity, zeros_du(3 * N),
            np.concatenate([nominal_state[k][10:13] for k in later_steps]))

    #Terminal cost on the error at step N (see TERMINAL_WEIGHT)
    if TERMINAL_WEIGHT > 0:
        L = terminal_cost_factor(A[N - 1], B[N - 1], dt)
        if L is not None:
            S, c = terminal_error(nominal_state, reference_trajectory, contact_sigma[N], n, model_params["pad_offset"], N)
            last_state = sp.hstack([sp.csr_matrix((nx, N * nx)), sp.eye(nx)], format="csr")
            qp.cost(1.0, sp.csr_matrix(L @ S) @ last_state, zeros_du(len(L)), L @ c)


    # ---------------- Output constraints (k = 1..N) ----------------

    #Pad within CONTACT_MAX_DIST of the wall, only at steps where the gate says contact (soft)
    contact_steps = [k for k in later_steps if contact_sigma[k] >= 0.5]
    if contact_steps:
        rows = output_rows([12], contact_steps)
        qp.constraint("contact_distance", C_big[rows], D_u[rows], -np.inf, CONTACT_MAX_DIST - y_nominal[rows],
                      D_z[rows], slack_weight=SLACK_WEIGHT_CONTACT_DISTANCE)

    #Rotors at least ROTOR_MIN_DIST from the wall (hard)
    rows = output_rows([13, 14, 15, 16], later_steps)
    qp.constraint("rotor_distance", C_big[rows], D_u[rows], ROTOR_MIN_DIST - y_nominal[rows], np.inf, D_z[rows])

    #Approach speed limit: speed into the wall - gap / APPROACH_TIME <= TOUCH_SPEED, where
    #speed into the wall = -n . pad velocity (outputs 6:9) and gap = pad distance (output 12) - contact sphere radius
    #Only at steps where the planned pad isn't touching (contact gate < 0.5) (soft)
    approach_steps = [k for k in later_steps if contact_gate[k] < 0.5]
    if approach_steps:
        velocity_rows = output_rows([6, 7, 8], approach_steps)
        distance_rows = output_rows([12], approach_steps)
        into_wall = sp.kron(sp.eye(len(approach_steps)), -n[None, :], format="csr")
        approach_nominal = (into_wall @ y_nominal[velocity_rows]
                            - (y_nominal[distance_rows] - model_params["contact_radius"]) / APPROACH_TIME)
        qp.constraint("approach", into_wall @ C_big[velocity_rows] - C_big[distance_rows] / APPROACH_TIME,
                      into_wall @ D_u[velocity_rows] - D_u[distance_rows] / APPROACH_TIME,
                      -np.inf, TOUCH_SPEED - approach_nominal,
                      into_wall @ D_z[velocity_rows] - D_z[distance_rows] / APPROACH_TIME,
                      slack_weight=SLACK_WEIGHT_APPROACH)

    #Roll and pitch limits (hard)
    rows = output_rows([1, 2], later_steps)
    limits = np.tile([ROLL_LIM, PITCH_LIM], N)
    qp.constraint("tilt", C_big[rows], D_u[rows], -limits - y_nominal[rows], limits - y_nominal[rows], D_z[rows])


    # ---------------- Solve ----------------

    dynamics = (A[:N], B[:N], omega_from_u, omega_from_z, z_from_u, lag_end)
    solve_start = timer()
    if qp_solver == "hpipm":
        solution = solve_hpipm(qp, dynamics, du_lower, du_upper, solve_start - build_start)
    else:
        solution = solve_gurobi(qp, dynamics, du_lower, du_upper, dt, solve_start - build_start)
    if solution is None:
        return fallback()
    dx_value, du_value, z_value = solution

    slack_maxes = [qp.violation("contact_distance", dx_value, du_value, z_value),
                   qp.violation("approach", dx_value, du_value, z_value)]
    print(f"  max slack: contact {1000 * slack_maxes[0]:.2f} mm, approach {100 * slack_maxes[1]:.1f} cm/s")

    #Optimized input sequence = nominal + deviation
    input_sequence = du_value.reshape(N, nu) + nominal_input[:N]
    log_solution(slack_maxes, input_sequence[0], du_value[:nu])
    if not return_plan:
        return input_sequence

    #The outputs the QP planned on with those inputs
    planned_outputs = (y_nominal + C_big @ dx_value + D_big @ (omega_u @ du_value + omega_z @ z_value)).reshape(N + 1, ny)
    return input_sequence, planned_outputs


#Gurobi: the stacked QP as one sparse problem. Returns (dx, du, z) or None if the solve failed.
def solve_gurobi(qp, dynamics, du_lower, du_upper, dt, build_time):
    N, nx, nu = qp.N, qp.nx, qp.nu
    A, B, omega_from_u, omega_from_z, z_from_u, lag_end = dynamics
    build_start = timer()

    mpc = gp.Model("Aerial_Manipulator_batched", env=gurobi_env)
    mpc.Params.OutputFlag = 0
    mpc.Params.TimeLimit = 1.0
    mpc.Params.NonConvex = 0
    #Barrier convergence tolerance: Gurobi's default (1e-8) is far tighter than an MPC step needs, and solves
    #that stall just short of it are what come back as numerical trouble (12) or suboptimal (13)
    mpc.Params.BarConvTol = 1e-6

    dx = mpc.addMVar((N + 1) * nx, lb=-GRB.INFINITY, name="dx")
    z = mpc.addMVar(N * nu, lb=-GRB.INFINITY, name="motor_lag")

    #Pre-stabilization: du = K_big dx + v, with K_k applied to dx_k at every step k = 0..N-1 (K_big = 0 when off).
    #The gains ignore the motor lag (they're designed as if the command acted at once); that's fine, since they only
    #change the solver's coordinates, not which plans are feasible or optimal.
    #Every cost and constraint written as Mx @ dx + Mu @ du becomes (Mx + Mu K_big) @ dx + Mu @ v.
    gains = prestabilizing_gains(A, B, dt) if PRESTABILIZE else [np.zeros((nu, nx))] * N
    K_big = sp.hstack([sp.block_diag(gains), sp.csr_matrix((N * nu, nx))], format="csr")

    def fold(Mx, Mu):
        Mu = sp.csr_matrix(Mu)
        return (sp.csr_matrix(Mx) + Mu @ K_big).tocsr(), Mu

    def linear(Mx, Mu, Mz):
        #The linear expression Mx @ dx + Mu @ du + Mz @ z, in terms of dx, v and z
        Mx, Mu = fold(Mx, Mu)
        return drop_small(Mx) @ dx + drop_small(Mu) @ v + drop_small(Mz) @ z

    #Input bounds: simple bounds on v when not pre-stabilized, linear constraints on K dx + v when pre-stabilized
    if PRESTABILIZE:
        v = mpc.addMVar(N * nu, lb=-GRB.INFINITY, name="v")
        bounded_input = linear(sp.csr_matrix((N * nu, (N + 1) * nx)), sp.eye(N * nu), sp.csr_matrix((N * nu, N * nu)))
        mpc.addConstr(bounded_input >= du_lower)
        mpc.addConstr(bounded_input <= du_upper)
    else:
        v = mpc.addMVar(N * nu, lb=du_lower, ub=du_upper, name="du")

    #Initial state deviation is zero, and so is the motor lag state's (the motors' speeds now are known)
    mpc.addConstr(dx[:nx] == 0)
    mpc.addConstr(z[:nu] == 0)

    #Motor lag recursion: z_{k+1} - end z_k - z_from_u_k du_k = 0 for k = 0..N-2
    if N > 1:
        lag_next = sp.eye((N - 1) * nu, N * nu, k=nu) - lag_end * sp.eye((N - 1) * nu, N * nu)
        lag_input = -sp.eye((N - 1) * nu, N * nu) @ sp.diags(z_from_u.ravel())
        mpc.addConstr(linear(sp.csr_matrix(((N - 1) * nu, (N + 1) * nx)), lag_input, lag_next) == 0)

    #dx_{k+1} = A_k dx_k + B_k d_omega_k for every k, as one block equation:
    #   [ -A_0  I              ]          [ -B_0             ]
    #   [       -A_1  I        ] @ dx  +  [       -B_1       ] @ d_omega  = 0
    #   [             ...  ... ]          [             ...  ]
    next_state = sp.kron(sp.eye(N, N + 1, k=1), sp.eye(nx))
    current_state = sp.hstack([sp.block_diag(A), sp.csr_matrix((N * nx, nx))])
    minus_B = -sp.block_diag(B, format="csr")
    mpc.addConstr(linear(next_state - current_state, minus_B @ sp.diags(omega_from_u.ravel()),
                         minus_B @ sp.diags(omega_from_z.ravel())) == 0)

    #Costs
    cost = 0
    for weights, Mx, Mu, Mz, c in qp.costs:
        Mx, Mu = fold(Mx, Mu)
        cost += stacked_squared_error(mpc, weights, Mx, dx, Mu, v, c, Mz, z)

    #Constraints, each side only where it's finite; soft ones through one slack per row with an L1 cost
    for Mx, Mu, Mz, lower, upper, slack_weight in qp.constraints.values():
        slack = None
        if slack_weight > 0:
            slack = mpc.addMVar(len(lower), lb=0)
            cost += slack_weight * slack.sum()
        for bound, sign in [(upper, 1.0), (lower, -1.0)]:
            rows = np.flatnonzero(np.isfinite(bound))
            if len(rows) == 0:
                continue
            expression = sign * linear(Mx[rows], Mu[rows], Mz[rows])
            if slack is not None:
                expression = expression - sp.csr_matrix((np.ones(len(rows)), (np.arange(len(rows)), rows)),
                                                        shape=(len(rows), len(lower))) @ slack
            mpc.addConstr(expression <= sign * bound[rows])

    mpc.setObjective(cost, GRB.MINIMIZE)

    solve_start = timer()
    growth = [A[k] + B[k] @ gains[k] for k in range(N)] if PRESTABILIZE else A
    try:
        solve_qp(mpc, growth, "closed-loop A+BK" if PRESTABILIZE else "A")
    except gp.GurobiError as error:
        log_event("solver_error", f"{error} - using the shifted previous plan")
        return None
    print(f"  QP build: {build_time + solve_start - build_start:.3f} s | QP solve: {timer() - solve_start:.3f} s")

    if mpc.Status == GRB.SUBOPTIMAL:
        log_event("solve_suboptimal", "using it anyway")
    elif mpc.Status != GRB.OPTIMAL:
        log_event("solve_failed", f"status {mpc.Status} - using the shifted previous plan")
        return None
    return dx.X, K_big @ dx.X + v.X, z.X


#---------------------------------- HPIPM ----------------------------------------
#HPIPM solves the QP one step at a time, so each row has to belong to one step. Its state at step k is
#   [dx_k (18), z_k (4), du_{k-1} (4)]
#(the last input is carried as a state so the input change cost and limit only involve one step), and its input is
#du_k. A row belongs to the latest step it touches; a row's du_{k-1} entries go on that previous-input state.
#Step 0's state is known (all zeros: no deviation yet, the motors' speeds now are known, the input now is known),
#so it's eliminated and step 0 only has the input.
#HPIPM's stopping tolerances are absolute, so everything in rad/s (the input, the lag state, the previous input) is
#divided by HPIPM_INPUT_SCALE inside HPIPM: in rad/s the input cost's curvature is ~1e-2 against ~1e6 for the
#stiffest state costs, and the solver can't reach its tolerances across that range.
HPIPM_INPUT_SCALE = INPUT_TOLERANCE

def split_by_stage(Mx, Mu, Mz, nx, nu):
    #Rows (stacked over the horizon) -> each row's step (-1 if it has no coefficients) and its coefficients on that
    #step's [state (26), input (4)]
    rows = Mx.shape[0]
    state_size = nx + 2 * nu
    parts = []
    for matrix, width, offset in [(Mx, nx, 0), (Mz, nu, nx), (Mu, nu, None)]:
        matrix = matrix.tocoo()
        parts.append((matrix.row, matrix.col // width, matrix.col % width, matrix.data, offset))

    stage = np.full(rows, -1)
    for row, step, _, _, _ in parts:
        np.maximum.at(stage, row, step)

    local = np.zeros((rows, state_size + nu))
    for row, step, column, value, offset in parts:
        if offset is None:
            #Inputs: this step's go on the input, the step before's on the previous-input state
            current = step == stage[row]
            if not np.all(current | (step == stage[row] - 1)):
                raise ValueError("a QP row couples inputs more than one step apart")
            column = np.where(current, state_size + column, nx + nu + column)
        else:
            if not np.all(step == stage[row]):
                raise ValueError("a QP row couples states from different steps")
            column = offset + column
        np.add.at(local, (row, column), value)
    return stage, local


def solve_hpipm(qp, dynamics, du_lower, du_upper, build_time):
    #Returns (dx, du, z) or None if the solve failed
    if hpipm_ocp_qp_dim is None:
        raise ImportError("QP_SOLVER = 'hpipm' needs hpipm_python and libhpipm.so / libblasfeo.so on LD_LIBRARY_PATH")
    N, nx, nu = qp.N, qp.nx, qp.nu
    A, B, omega_from_u, omega_from_z, z_from_u, lag_end = dynamics
    state_size = nx + 2 * nu
    build_start = timer()

    #Column scaling of [state, input] (see HPIPM_INPUT_SCALE): coefficients on a rad/s entry are multiplied by the scale
    column_scale = np.concatenate([np.ones(nx), np.full(2 * nu + nu, HPIPM_INPUT_SCALE)])
    state_scale = column_scale[:state_size]

    #Every cost row and constraint row, split by step
    cost_parts = [split_by_stage(Mx, Mu, Mz, nx, nu) + (weights, c) for weights, Mx, Mu, Mz, c in qp.costs]
    cost_stage = np.concatenate([part[0] for part in cost_parts])
    cost_rows = np.vstack([part[1] for part in cost_parts]) * column_scale
    cost_weights = np.concatenate([part[2] for part in cost_parts])
    cost_constants = np.concatenate([part[3] for part in cost_parts])

    constraint_parts = [split_by_stage(Mx, Mu, Mz, nx, nu) + (lower, upper, np.full(len(lower), slack_weight))
                        for Mx, Mu, Mz, lower, upper, slack_weight in qp.constraints.values()]
    constraint_stage = np.concatenate([part[0] for part in constraint_parts])
    constraint_rows = np.vstack([part[1] for part in constraint_parts]) * column_scale
    lower = np.concatenate([part[2] for part in constraint_parts])
    upper = np.concatenate([part[3] for part in constraint_parts])
    slack_weight = np.concatenate([part[4] for part in constraint_parts])

    #Dimensions: no state at step 0, no input at step N
    constraint_steps = [np.flatnonzero(constraint_stage == k) for k in range(N + 1)]
    dim = hpipm_ocp_qp_dim(N)
    dim.set("nx", state_size, 1, N)
    dim.set("nu", nu, 0, N - 1)
    dim.set("nbu", nu, 0, N - 1)
    for k in range(N + 1):
        dim.set("ng", len(constraint_steps[k]), k)
        dim.set("ns", int(np.sum(slack_weight[constraint_steps[k]] > 0)), k)
    problem = hpipm_ocp_qp(dim)

    for k in range(N):
        #Dynamics: dx_{k+1} = A dx + B (omega_u du + omega_z z),  z_{k+1} = end z + z_from_u du,  previous input = du
        state_matrix = np.zeros((state_size, state_size))
        state_matrix[:nx, :nx] = A[k]
        state_matrix[:nx, nx:nx + nu] = B[k] * omega_from_z[k]
        state_matrix[nx:nx + nu, nx:nx + nu] = lag_end * np.eye(nu)
        input_matrix = np.vstack([B[k] * omega_from_u[k], np.diag(z_from_u[k]), np.eye(nu)])
        if k > 0:
            problem.set("A", state_matrix * state_scale / state_scale[:, None], k)
        problem.set("B", input_matrix * HPIPM_INPUT_SCALE / state_scale[:, None], k)
        problem.set("b", np.zeros(state_size), k)
        problem.set("idxbu", np.arange(nu), k)
        problem.set("lbu", du_lower[k * nu:(k + 1) * nu] / HPIPM_INPUT_SCALE, k)
        problem.set("ubu", du_upper[k * nu:(k + 1) * nu] / HPIPM_INPUT_SCALE, k)

    for k in range(N + 1):
        #Costs: sum w (L xi + c)^2 = xi^T (2 L^T W L) xi / 2 + (2 L^T W c)^T xi + const, xi = [state, input]
        rows = cost_stage == k
        weighted = cost_rows[rows] * cost_weights[rows, None]
        hessian = 2.0 * cost_rows[rows].T @ weighted
        gradient = 2.0 * weighted.T @ cost_constants[rows]
        if k > 0:
            problem.set("Q", hessian[:state_size, :state_size], k)
            problem.set("q", gradient[:state_size], k)
        if k < N:
            problem.set("R", hessian[state_size:, state_size:], k)
            problem.set("r", gradient[state_size:], k)
            if k > 0:
                problem.set("S", hessian[state_size:, :state_size], k)
        elif np.any(cost_rows[rows][:, state_size:]):
            raise ValueError("a QP cost row uses an input at the last step")

        #Constraints: lower <= C state + D input <= upper; a side at +-inf is masked out
        rows = constraint_steps[k]
        if len(rows) == 0:
            continue
        if k > 0:
            problem.set("C", constraint_rows[rows, :state_size], k)
        if k < N:
            problem.set("D", constraint_rows[rows, state_size:], k)
        problem.set("lg", np.where(np.isfinite(lower[rows]), lower[rows], 0.0), k)
        problem.set("ug", np.where(np.isfinite(upper[rows]), upper[rows], 0.0), k)
        problem.set("lg_mask", np.isfinite(lower[rows]).astype(float), k)
        problem.set("ug_mask", np.isfinite(upper[rows]).astype(float), k)

        #Soft constraints: slacks on the general constraints, which come after the input bounds
        soft = np.flatnonzero(slack_weight[rows] > 0)
        if len(soft):
            input_bounds = nu if k < N else 0
            problem.set("idxs", input_bounds + soft, k)
            problem.set("Zl", np.zeros(len(soft)), k)
            problem.set("Zu", np.zeros(len(soft)), k)
            problem.set("zl", slack_weight[rows][soft], k)
            problem.set("zu", slack_weight[rows][soft], k)

    arg = hpipm_ocp_qp_solver_arg(dim, "robust")
    arg.set("iter_max", 100)
    for tolerance in ["tol_stat", "tol_eq", "tol_ineq", "tol_comp"]:
        arg.set(tolerance, 1e-6)
    solution = hpipm_ocp_qp_sol(dim)
    solver = hpipm_ocp_qp_solver(dim, arg)

    solve_start = timer()
    solver.solve(problem, solution)
    status = solver.get("status")
    print(f"  QP build: {build_time + solve_start - build_start:.3f} s | QP solve: {timer() - solve_start:.3f} s"
          f" ({solver.get('iter')} iterations)")

    #0: solved, 1: hit the iteration limit, 2: step too small, 3: NaN
    if status == 1:
        log_event("solve_suboptimal", f"iteration limit (residuals: stationarity {solver.get('max_res_stat'):.1e}, "
                                      f"inequality {solver.get('max_res_ineq'):.1e}) - using it anyway")
    elif status != 0:
        log_event("solve_failed", f"hpipm status {status} - {horizon_growth(A)} - using the shifted previous plan")
        return None

    states = [solution.get("x", k).ravel() * state_scale for k in range(1, N + 1)]
    dx = np.concatenate([np.zeros(nx)] + [state[:nx] for state in states])
    z = np.concatenate([np.zeros(nu)] + [state[nx:nx + nu] for state in states[:N - 1]])
    du = np.concatenate([solution.get("u", k).ravel() for k in range(N)]) * HPIPM_INPUT_SCALE
    return dx, du, z
