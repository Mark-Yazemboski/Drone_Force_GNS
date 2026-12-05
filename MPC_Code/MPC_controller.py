#The MPC controller: its weights and limits, and the QP that picks the rotor speeds.
#mpc_control builds the QP one horizon step at a time (easier to read);
#mpc_control_batched builds the exact same QP from stacked matrices (much faster), and solves it with Gurobi or HPIPM.

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve_discrete_are
from scipy.special import expit
from ctypes import CDLL, byref, c_char_p, c_double, c_int, c_size_t, c_void_p, cast, create_string_buffer
try:
    #HPIPM, the QP solver inside acados (QP_SOLVER = "hpipm"); its libraries load when it's first used
    from hpipm_python import hpipm_ocp_qp_dim, hpipm_ocp_qp, hpipm_ocp_qp_sol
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
NORMAL_FORCE_WEIGHT    = 1 / 0.15**2   # 0.15 N (0.3 N let the force sag to ~0.45 N while stuck in the vertical slide)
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
#Which normal force sizes the push target: False = the plan's (nominal) normal force; True = the larger of that and
#the reference's. With the plan's, a sagging normal force shrinks the push with it: stuck in the vertical slide, the
#plan let F_n drift from 1.0 to ~0.45 N and the push target followed, so the pad stayed stuck and fell behind
PUSH_FORCE_FROM_REFERENCE = True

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


#Thrust + body rate commands (mpc_control_batched with rotor_commands; the run file's CONTROL_INPUT = "rates"):
#the QP's inputs are [collective thrust (N), p, q, r (rad/s, body)], and the inner loop (inner_loop.py) turns them into
#rotor speed commands. Tolerances and limits per input, in the order [thrust, p, q, r]:
#   COMMAND_TOLERANCE: input cost, thrust from hover and rates from 0
#   COMMAND_CHANGE_TOLERANCE, COMMAND_CHANGE_LIMIT: per second (cost, hard limit)
#   COMMAND_TRUST_REGION: per MPC step away from the nominal plan
#   RATE_LIMIT: body rate commands, rad/s; the thrust's limits come from the rotors' (MOTOR_MIN, MOTOR_MAX)
#The rotors' speed limits become constraints on the rotor commands the inner loop will give (linearized, soft with
#SLACK_WEIGHT_ROTOR per rad/s over).
COMMAND_TOLERANCE        = np.array([5.0, 1.0, 1.0, 1.0])
COMMAND_CHANGE_TOLERANCE = np.array([100.0, 30.0, 30.0, 30.0])
COMMAND_CHANGE_LIMIT     = np.array([500.0, 300.0, 300.0, 300.0])
COMMAND_TRUST_REGION     = np.array([5.0, 2.0, 2.0, 2.0])
RATE_LIMIT               = 6.0
SLACK_WEIGHT_ROTOR       = 100.0


#Per-step versions of the per-second rate settings, for an MPC step of dt seconds
def motor_change_limit(dt):
    return MOTOR_RATE_LIM * dt

def input_change_weight(dt):
    return 1 / (INPUT_RATE_TOLERANCE * dt) ** 2


#Sets the state and input sizes for the MPC controller
STATE_SIZE = 19 #State: [position(3), velocity(3), quaternion(4), angular_velocity(3), velocity_km1(3), angular_velocity_km1(3)]
INPUT_SIZE = 4 #Input: [Rotor1rpm, Rotor2rpm, Rotor3rpm, Rotor4rpm]


#Gurobi is only loaded when it's used (QP_SOLVER = "gurobi", or mpc_control), so HPIPM-only runs don't need
#gurobipy or a license
gp = GRB = gurobi_env = None

def load_gurobi():
    global gp, GRB, gurobi_env
    if gurobi_env is None:
        import gurobipy
        gp, GRB = gurobipy, gurobipy.GRB
        #The QP is small, so extra Gurobi threads don't help it
        gurobi_env = gp.Env(empty=True)
        gurobi_env.setParam("OutputFlag", 0)
        gurobi_env.setParam("Threads", 2)
        gurobi_env.start()


#Timing of the last mpc_control_batched call (s), for the run file to record:
#   qp_rows:  writing the costs and constraints (everything before the solver)
#   qp_setup: handing them to the solver (HPIPM: passing the numbers in; Gurobi: building its model)
#   qp_solve: the solver itself (qp_iterations: its iterations; HPIPM only)
#   qp_total: the whole call, including the checks before and the outputs after
last_timing = {}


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


def log_solution(slack_maxes, first_rotor_commands, first_du, trust_region):
    #Logs the slacks in use, rotors at their limits, and a first step that hits the trust region
    over = [f"{name} {scale * value:.2f} {unit}" for name, value, limit, scale, unit in [
        ("contact", slack_maxes[0], 0.001, 1000, "mm"),
        ("approach", slack_maxes[1], 0.01, 100, "cm/s")] if value > limit]
    if over:
        log_event("slack", "; ".join(over))
    saturated = np.flatnonzero((first_rotor_commands <= MOTOR_MIN + 1.0) | (first_rotor_commands >= MOTOR_MAX - 1.0))
    if len(saturated):
        log_event("rotor_saturated", " ".join(f"rotor{j + 1}={first_rotor_commands[j]:.0f}" for j in saturated))
    if np.any(np.abs(first_du) >= trust_region - 1e-3):
        log_event("trust_region_hit", "du = " + " ".join(f"{v:.3g}" for v in first_du))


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


def motor_effective_speeds(commands, speed_squared, dt):
    #The effective rotor speeds over a horizon of commands (N, 4), from the squared speeds now (4,): motor_step over
    #the whole horizon at once, with s_k = end^k s_0 + (1 - end) sum_{j<k} end^(k-1-j) u_j^2
    commands = np.asarray(commands, dtype=float)
    end, average = motor_lag_factors(dt)
    steps = np.arange(len(commands))
    age = steps[:, None] - 1 - steps[None, :]
    lag = np.where(age >= 0, end ** np.maximum(age, 0), 0.0)
    speeds_squared = (end ** steps)[:, None] * speed_squared + (1.0 - end) * lag @ commands ** 2
    return np.sqrt((1.0 - average) * commands ** 2 + average * speeds_squared)


def motor_lag_rows(commands, speed_squared, dt, scale):
    #The motor lag as a recursion for the QP, linearized about these commands (N, 4), from the squared speeds now (4,).
    #z_k is the deviation of the lag state (the squared speed at the start of step k), divided by scale (4,) so it's
    #in rad/s like the commands and the QP coefficients stay near 1:
    #   z_0 = 0,   z_{k+1} = end z_k + z_from_u_k du_k,   d_omega_k = omega_from_u_k du_k + omega_from_z_k z_k
    #Unrolled, this is exactly motor_map's matrix, but each step only involves its own du_k and z_k.
    #Returns the effective speeds (N, 4) and the per-step, per-rotor coefficients (each (N, 4)).
    commands = np.asarray(commands, dtype=float)
    end, average = motor_lag_factors(dt)
    effective = motor_effective_speeds(commands, speed_squared, dt)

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
    #All the horizon's matrices at once: (N, rows, columns)
    matrices = np.array(matrices, dtype=float)
    magnitude = np.abs(matrices)
    threshold = np.maximum(JACOBIAN_ZERO * magnitude.max(axis=-1, keepdims=True), JACOBIAN_FLOOR)
    matrices[magnitude < threshold] = 0.0
    return matrices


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
def riccati_weights(nu, dt, input_weights=None):
    #input_weights: per-input weights for the inputs' changes (default: the rotor commands')
    state_weights = np.concatenate([np.full(3, POSITION_WEIGHT), np.full(3, VELOCITY_WEIGHT),
                                    np.full(3, ROD_PITCH_WEIGHT), np.full(3, ANG_VEL_WEIGHT),
                                    np.full(6, 1e-6)])
    if input_weights is None:
        input_weights = np.full(nu, input_change_weight(dt))
    return np.diag(state_weights), np.diag(input_weights)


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
def riccati_doubling(A, B, Q, R, iterations=60, tolerance=1e-10):
    #The discrete Riccati equation's solution P by the doubling algorithm: each iteration doubles the horizon the
    #cost-to-go covers, so it converges in ~10 iterations (several times faster than solve_discrete_are's QZ
    #decomposition here, and as accurate). None if it doesn't converge.
    G = B @ np.linalg.solve(R, B.T)
    H = Q.copy()
    identity = np.eye(len(A))
    for _ in range(iterations):
        W = identity + G @ H
        solved = np.linalg.solve(W, np.hstack([A, G]))
        A_over_W, G_over_W = solved[:, :len(A)], solved[:, len(A):]
        G = G + A @ G_over_W @ A.T
        H_next = H + A_over_W.T @ H @ A
        A = A @ A_over_W
        if not np.all(np.isfinite(H_next)):
            return None
        if np.abs(H_next - H).max() <= tolerance * max(1.0, np.abs(H_next).max()):
            return 0.5 * (H_next + H_next.T)
        H = H_next
    return None


def terminal_cost_factor(A_last, B_last, dt, input_weights=None):
    Q, R = riccati_weights(B_last.shape[1], dt, input_weights)
    P = riccati_doubling(A_last, B_last, Q, R)
    if P is None:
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
def cross3(a, b):
    #np.cross for two 3-vectors, without np.cross's overhead (which is most of its cost on vectors this small)
    return np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])


def cross_rows(a, b):
    #np.cross along the last axis of (m, 3) arrays (either can be a single 3-vector), same overhead saving
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return np.stack([a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
                     a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]], axis=-1)


def quat_to_rot_matrix_batch(q):
    #(m, 4) [w, x, y, z] quaternions -> (m, 3, 3) rotation matrices (the same formula as quat_to_rot_matrix_np)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    return np.stack([w * w + x * x - y * y - z * z, 2 * (x * y - w * z), 2 * (x * z + w * y),
                     2 * (x * y + w * z), w * w - x * x + y * y - z * z, 2 * (y * z - w * x),
                     2 * (x * z - w * y), 2 * (y * z + w * x), w * w - x * x - y * y + z * z], axis=-1).reshape(-1, 3, 3)


def stuck_push_rows(nominal_state, nominal_input, nominal_output, reference_trajectory, contact_sigma, n, params, N):
    #One row pair per push step: (step, g_theta (2, 3), g_u (2, 4), constants (2,), scale)
    steps, g_theta, g_u, constants, scale = stuck_push_arrays(nominal_state, nominal_input, nominal_output,
                                                              reference_trajectory, contact_sigma, n, params, N)
    return [(int(k), g_theta[i], g_u[i], constants[i], float(scale[i])) for i, k in enumerate(steps)]


def stuck_push_arrays(nominal_state, nominal_input, nominal_output, reference_trajectory, contact_sigma, n, params, N):
    #All horizon steps at once. Returns the push steps (m,), and for each one the force and swing rows' attitude
    #gradients (m, 2, 3), input gradients (m, 2, 4) and constants (m, 2), and the push's scale (m,)
    in_plane = np.eye(3) - np.outer(n, n)
    weight = np.array([0.0, 0.0, -params["mass"] * params["gravity"]])
    k_f, mixer = params["k_f"], np.asarray(params["mixer"], dtype=float)
    pad_offset = np.asarray(params["pad_offset"], dtype=float)            # COM -> pad center, body frame
    lever = np.linalg.norm(pad_offset)
    e3 = np.array([0.0, 0.0, 1.0])

    #Body-frame moment about the pad per unit of each rotor's thrust: the rotor moments about the COM (mixer rows
    #1-3), plus the thrust (along body z at the COM) taken about the pad: (COM - pad) x e3 = -pad_offset x e3
    moment_per_thrust = mixer[1:4] - np.outer(cross3(pad_offset, e3), np.ones(4))

    #The steps that push: in contact, the reference wants the pad moving, and the plan has it moving slower
    outputs = np.asarray(nominal_output[:N], dtype=float)
    position_error = reference_trajectory["pad_position"][:N] - outputs[:, 3:6]
    wanted_velocity = (reference_trajectory["pad_velocity"][:N] + position_error / CATCH_UP_TIME) @ in_plane.T
    wanted_speed = np.linalg.norm(wanted_velocity, axis=1)
    steps = np.flatnonzero((np.asarray(contact_sigma[:N]) >= 0.5) & (wanted_speed >= SLIDE_MIN_SPEED))
    direction = wanted_velocity[steps] / wanted_speed[steps, None]
    scale = np.clip(1.0 - np.einsum("mi,mi->m", direction, outputs[steps, 6:9]) / wanted_speed[steps], 0.0, 1.0)
    keep = scale > 0.0
    steps, direction, scale = steps[keep], direction[keep], scale[keep]
    if len(steps) == 0:
        return steps, np.zeros((0, 2, 3)), np.zeros((0, 2, 4)), np.zeros((0, 2)), scale

    R = quat_to_rot_matrix_batch(np.asarray(nominal_state, dtype=float)[steps, 6:10])
    b3 = R[:, :, 2]
    omega = np.asarray(nominal_input, dtype=float)[steps]
    thrusts = k_f * omega ** 2
    thrust_per_speed = 2 * k_f * omega
    normal_force = np.maximum(outputs[steps, 0], 0.0)
    if PUSH_FORCE_FROM_REFERENCE:
        normal_force = np.maximum(normal_force, np.asarray(reference_trajectory["normal_force"][:N])[steps])
    target = PUSH_MARGIN * params["mu"] * normal_force

    #Force row: the applied force (thrust + gravity) along the slide direction, minus the target, and its gradients
    #(see applied_force_row)
    thrust = thrusts.sum(axis=1)
    force_theta = thrust[:, None] * cross_rows(b3, direction)
    force_u = np.einsum("mi,mi->m", direction, b3)[:, None] * thrust_per_speed
    force_constant = np.einsum("mi,mi->m", direction, thrust[:, None] * b3 + weight) - target

    #Swing row: moment about the pad, about the axis the push would swing the body around, as a force at the pad
    axis = cross_rows(n, direction)
    world_moment = np.einsum("mij,mj->mi", R, thrusts @ moment_per_thrust.T)    # rotor part + thrust part
    com_from_pad = -R @ pad_offset                                              # world frame
    swing_constant = (np.einsum("mi,mi->m", axis, world_moment)
                      + np.einsum("mi,mi->m", axis, cross_rows(com_from_pad, weight)))
    #attitude: the body-frame part rotates with R; gravity's part through com_from_pad = -R pad_offset
    swing_theta = cross_rows(world_moment, axis) + cross_rows(com_from_pad, cross_rows(weight, axis))
    swing_u = np.einsum("mi,mij,jk->mk", axis, R, moment_per_thrust) * thrust_per_speed

    return (steps, np.stack([force_theta, swing_theta / lever], axis=1), np.stack([force_u, swing_u / lever], axis=1),
            np.stack([force_constant, swing_constant / lever], axis=1), scale)

#The wall's in-plane axes: horizontal along the wall, and up the wall (same as the scenario generator and plots)
def wall_axes(wall_normal_vector):
    n = np.asarray(wall_normal_vector, dtype=float)
    along_wall = cross3(n, [0.0, 0.0, 1.0])
    along_wall = along_wall / np.linalg.norm(along_wall)
    return along_wall, cross3(along_wall, n)


#The applied force (thrust + gravity, no contact or aero) along a direction, and its gradients:
#   value = direction . (T b3 + m g),   d/d(omega) = (direction . b3) 2 k_f omega,   d/d(dtheta) = T (b3 x direction)
def applied_force_row(b3, omega, direction, params):
    thrust = params["k_f"] * np.sum(omega ** 2)
    weight = np.array([0.0, 0.0, -params["mass"] * params["gravity"]])
    return (thrust * cross3(b3, direction), (direction @ b3) * 2 * params["k_f"] * omega,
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

    load_gurobi()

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
    log_solution([slack_contact_distance.X.max(), slack_approach.X.max()], input_sequence[0], du.X[0],
                 np.full(INPUT_SIZE, INPUT_TRUST_REGION))

    return input_sequence


#Batched QP builder: the same MPC problem as mpc_control, but built for the whole horizon at once with arrays,
#instead of one horizon step at a time.
#
#Every cost and constraint row belongs to one horizon step k = 0..N and acts on that step's
#   xi_k = [dx_k (18), z_k (4), du_{k-1} (4), du_k (4)]
#z is the motor lag state (motor_lag_rows), z_0 = 0; du_{k-1} is only there for the input change from one step to
#the next. The outputs are y_k = y_nominal_k + C_k dx_k + D_k d_omega_k, with the effective rotor speed change
#d_omega_k = omega_u du_k + omega_z z_k, so each step's outputs are a (17, 30) matrix acting on xi_k.
#
#The QP is written down once as these rows (StageRows), then handed to one of two solvers (QP_SOLVER in the run file):
#   "hpipm":  the QP solver inside acados. It knows the problem is an MPC (each step only couples to the next) and
#             solves it with a Riccati recursion one step at a time, so its cost grows linearly with N and unstable
#             A_k don't hurt its conditioning (no pre-stabilization needed). Its problem has the same size every MPC
#             step (constraints that don't apply at a step are switched off, not removed), so it's set up once and
#             each step only passes in the new numbers.
#   "gurobi": a general sparse QP solver (barrier), on the same rows stacked over the horizon. Needs the
#             pre-stabilization to stay well conditioned.
#Both get the exact same costs and constraints, so they give the same plan up to the solvers' tolerances.

#Where each part of xi_k sits
DX, Z, PREVIOUS_DU, DU = slice(0, 18), slice(18, 22), slice(22, 26), slice(26, 30)
STAGE_WIDTH = 30


#The QP's rows. Every cost is sum(weight * (row @ xi_k + c)^2), and every constraint is lower <= row @ xi_k <= upper
#(+-inf for a side that doesn't apply). A constraint row that's inactive at this MPC step stays in (so the problem keeps
#the same size) but is ignored. A soft constraint (slack_weight > 0) gets one slack per row with an L1 cost of
#slack_weight per unit of violation.
class StageRows:
    def __init__(self):
        self.costs, self.constraints = [], {}

    def cost(self, steps, rows, c, weights):
        c = np.asarray(c, dtype=float).ravel()
        self.costs.append((np.asarray(steps).ravel(), rows.reshape(len(c), STAGE_WIDTH), c,
                           np.broadcast_to(weights, c.shape).astype(float)))

    def constraint(self, name, steps, rows, lower, upper, active=True, slack_weight=0.0):
        steps = np.asarray(steps).ravel()
        count = len(steps)
        self.constraints[name] = (steps, rows.reshape(count, STAGE_WIDTH),
                                  np.broadcast_to(lower, count).astype(float),
                                  np.broadcast_to(upper, count).astype(float),
                                  np.broadcast_to(active, count).astype(bool), slack_weight)

    def violation(self, name, xi):
        #Largest violation of an active constraint at a solution (the slack it needed), 0 if it holds
        steps, rows, lower, upper, active, _ = self.constraints[name]
        value = np.einsum("rc,rc->r", rows, xi[steps])
        return max(0.0, np.max(np.where(active, np.maximum(value - upper, lower - value), 0.0)))


def mpc_control_batched(A, B, C, D, nominal_state, nominal_input, nominal_output, input_vector_current,
                        reference_trajectory, hover_thrust_values, horizon_length, d0, tau, wall_normal_vector,
                        model_params, motor_speed_squared, return_plan=False, qp_solver="hpipm",
                        rotor_commands=None, command_jacobians=None, hover_command=None):
    #Two kinds of inputs:
    #   rotor speed commands (the default): nominal_input (N, 4) are the rotor commands themselves
    #   thrust + body rates (rotor_commands given): nominal_input (N, 4) are [thrust, p, q, r] commands, rotor_commands
    #     (N, 4) the rotor speed commands the inner loop gives for them along the nominal rollout, command_jacobians
    #     (from_state (N, 4, 18), from_command (N, 4, 4), unclipped (N, 4)) their derivatives
    #     (InnerLoop.speed_command_jacobians) and their values before the rotor limits, and hover_command (4,) the
    #     command at hover. Linearized, the rotor commands change by
    #     from_state dx + from_command du, and that replaces du wherever the rotor speeds enter.
    #model_params: dict(k_f, mass, gravity, mu, contact_radius, dt, mixer, pad_offset) from the model, for the stuck push,
    #the approach speed, the motor lag (dt is the MPC step), and the input cost (mixer: rotor thrusts -> thrust and
    #moments; pad_offset: COM -> pad center, body frame)
    #motor_speed_squared: (4,) the rotors' squared speeds right now (from motor_step in the run file)
    #nominal_input: the nominal COMMANDS; A, B, C, D are linearized at the effective (lagged) speeds they give
    #return_plan=True also returns the planned outputs (N+1, 17): what the QP predicts the outputs
    #will be with its chosen inputs, y_nom + C dx + D du (the nominal outputs if the solve fails)
    #qp_solver: "hpipm" or "gurobi" (see above)
    call_start = timer()
    last_timing.clear()

    #Converts any torch tensors to numpy
    nominal_state = [to_np(x) for x in nominal_state]
    nominal_output = [to_np(y) for y in nominal_output]
    nominal_input = to_np(nominal_input)
    hover_thrust_values = to_np(hover_thrust_values)
    input_vector_current = to_np(input_vector_current)
    rates = rotor_commands is not None
    if rates and qp_solver != "hpipm":
        raise ValueError("thrust + body rate commands are only set up for QP_SOLVER = 'hpipm'")

    #What to return when the solve doesn't work: the shifted previous plan, and its nominal outputs
    def fallback():
        return (nominal_input, np.array(nominal_output[:horizon_length + 1])) if return_plan else nominal_input

    #If the linearization produced NaN/inf anywhere, don't build the QP, fall back to the shifted plan
    arrays = dict(A=A, B=B, C=C, D=D, output=nominal_output, state=nominal_state)
    for name, matrices in arrays.items():
        arrays[name] = matrices = np.asarray(matrices, dtype=float)
        finite = np.isfinite(matrices).reshape(len(matrices), -1).all(axis=1)
        if not finite.all():
            log_event("nan_linearization", f"{name}[{int(np.argmin(finite))}] - using the shifted previous plan")
            last_timing["qp_total"] = timer() - call_start
            return fallback()

    A, B, C, D = (clean_jacobians(arrays[name]) for name in "ABCD")

    build_start = timer()
    N = horizon_length
    nu, ny = INPUT_SIZE, len(nominal_output[0])     # 4, 17
    n = np.asarray(wall_normal_vector, dtype=float)
    dt = model_params["dt"]
    qp = StageRows()
    input_steps = np.arange(N)            # steps with an input
    later_steps = np.arange(1, N + 1)     # steps with a state that can change (dx_0 = 0)

    def one_hot_rows(part, values):
        #Rows with the given values in one part of xi and zeros elsewhere
        rows = np.zeros(values.shape[:-1] + (STAGE_WIDTH,))
        rows[..., part] = values
        return rows


    # ---------------- Linear model ----------------

    #Motor lag: the model's input is the effective rotor speed, d_omega = omega_u du + omega_z z (motor_lag_rows).
    #Every place the model's input enters (B, D, and the push) acts on d_omega; the input costs and limits stay on
    #the commands. lag_scale (2 x hover speed) keeps z in rad/s.
    lag_scale = 2.0 * np.maximum(hover_thrust_values, 1.0)
    nominal_rotor = np.asarray(rotor_commands, dtype=float)[:N] if rates else nominal_input[:N]
    effective_input, omega_from_u, omega_from_z, z_from_u = motor_lag_rows(nominal_rotor, motor_speed_squared, dt, lag_scale)
    lag_end, _ = motor_lag_factors(dt)

    #The rotor commands' change: d_rotor = rotor_from_dx dx + rotor_from_du du (just du for rotor commands: None)
    rotor_from_dx = rotor_from_du = None
    if rates:
        rotor_from_dx, rotor_from_du, unclipped_rotor = (np.asarray(M, dtype=float)[:N] for M in command_jacobians)

    def through_rotors(steps, g):
        #Rows on xi_k for g (m, 4) d_omega_k: the effective speeds' change, d_omega = omega_u d_rotor + omega_z z
        g_rotor = g * omega_from_u[steps]
        rows = np.zeros(g.shape[:-1] + (STAGE_WIDTH,))
        rows[..., Z] = g * omega_from_z[steps]
        if rates:
            rows[..., DX] = np.einsum("...r,...rx->...x", g_rotor, rotor_from_dx[steps])
            rows[..., DU] = np.einsum("...r,...ru->...u", g_rotor, rotor_from_du[steps])
        else:
            rows[..., DU] = g_rotor
        return rows

    #Outputs at every step as rows on xi_k (the last step has no input, so no D part)
    outputs = np.zeros((N + 1, ny, STAGE_WIDTH))
    outputs[:N] = through_rotors(input_steps[:, None], np.array(D[:N]))
    outputs[:, :, DX] += np.array(C[:N + 1])
    y_nominal = np.array(nominal_output[:N + 1])                                  # (N+1, 17)

    #Contact gate at every step, from the nominal pad distance (output 12), times the contact flag
    contact_gate = snap_gate(expit((d0 - y_nominal[:, 12]) / tau))    #expit = 1/(1+exp(-x)) without overflow
    contact_sigma = reference_trajectory["contact_flag"][:N + 1] * contact_gate

    #Input bounds: the motor limits and the trust region (thrust + rates: the thrust the rotors can make, the rate limit,
    #and the trust region; the rotors' own limits are constraints below)
    if rates:
        k_f = model_params["k_f"]
        command_min = np.array([nu * k_f * MOTOR_MIN ** 2, -RATE_LIMIT, -RATE_LIMIT, -RATE_LIMIT])
        command_max = np.array([nu * k_f * MOTOR_MAX ** 2, RATE_LIMIT, RATE_LIMIT, RATE_LIMIT])
        trust_region = COMMAND_TRUST_REGION
    else:
        command_min, command_max, trust_region = MOTOR_MIN, MOTOR_MAX, np.full(nu, INPUT_TRUST_REGION)
    du_lower = np.maximum(command_min - nominal_input[:N], -trust_region)      # (N, 4)
    du_upper = np.minimum(command_max - nominal_input[:N], trust_region)


    # ---------------- Input costs and constraints (k = 0..N-1) ----------------

    #Input cost: thrust and moments away from hover, per axis (the tolerances are already in the rows); thrust + rates:
    #the commands away from hover, per input
    identity_rows = one_hot_rows(DU, np.tile(np.eye(nu), (N, 1)))
    if rates:
        qp.cost(np.repeat(input_steps, nu), identity_rows, (nominal_input[:N] - hover_command).ravel(),
                np.tile(1.0 / COMMAND_TOLERANCE ** 2, N))
    else:
        wrench_matrices, wrench_values = input_wrench_rows(nominal_input[:N], hover_thrust_values, model_params)
        qp.cost(np.repeat(input_steps, nu), one_hot_rows(DU, np.concatenate(wrench_matrices)),
                np.concatenate(wrench_values), 1.0)

    #Proximal cost: change from the nominal plan (du itself); for thrust + rates, scaled from the rotor commands' by
    #each input's trust region
    if PROXIMAL_WEIGHT > 0:
        proximal = PROXIMAL_WEIGHT * (INPUT_TRUST_REGION / trust_region) ** 2
        qp.cost(np.repeat(input_steps, nu), identity_rows, np.zeros(N * nu), np.tile(proximal, N))

    #Input change from one step to the next (step 0 is compared with the input applied right now), as a cost and,
    #within the motor change limit, a hard constraint
    change_rows = identity_rows.copy()
    change_rows[nu:, PREVIOUS_DU] = -np.tile(np.eye(nu), (N - 1, 1))
    previous_nominal_input = np.vstack([input_vector_current, nominal_input[:N - 1]])
    nominal_change = (nominal_input[:N] - previous_nominal_input).ravel()
    if rates:
        change_weight, change_limit = 1.0 / (COMMAND_CHANGE_TOLERANCE * dt) ** 2, COMMAND_CHANGE_LIMIT * dt
    else:
        change_weight, change_limit = np.full(nu, input_change_weight(dt)), np.full(nu, motor_change_limit(dt))
    qp.cost(np.repeat(input_steps, nu), change_rows, nominal_change, np.tile(change_weight, N))
    change_limit = np.tile(change_limit, N)
    qp.constraint("input_change", np.repeat(input_steps, nu), change_rows,
                  -change_limit - nominal_change, change_limit - nominal_change)

    #Thrust + rates: the rotor commands the inner loop will give stay within the rotors' limits (soft). On the commands
    #before the limits, so a plan that would saturate a rotor is seen as one (the inner loop's limiting is a backstop)
    if rates:
        rotor_rows = np.zeros((N, nu, STAGE_WIDTH))
        rotor_rows[:, :, DX] = rotor_from_dx
        rotor_rows[:, :, DU] = rotor_from_du
        qp.constraint("rotor_commands", np.repeat(input_steps, nu), rotor_rows.reshape(N * nu, STAGE_WIDTH),
                      (MOTOR_MIN - unclipped_rotor).ravel(), (MOTOR_MAX - unclipped_rotor).ravel(),
                      slack_weight=SLACK_WEIGHT_ROTOR)

    #Normal force error whenever the pad is at the wall, over the whole trajectory (the reference
    #force is 0 outside the contact phase, so touching the wall when it shouldn't costs the same everywhere)
    qp.cost(input_steps, outputs[:N, 0], y_nominal[:N, 0] - reference_trajectory["normal_force"][:N],
            NORMAL_FORCE_WEIGHT * contact_gate[:N])

    #Push to break the pad loose, at the steps where the pad should move faster than the plan has it moving,
    #and pull the pad off the wall where the reference releases but the plan has it touching. Both act on the
    #attitude (dx 6:9) and the effective rotor speeds.
    def wrench_rows(steps, g_theta, g_u):
        rows = through_rotors(steps, g_u)
        rows[:, 6:9] += g_theta
        return rows

    push_steps, push_theta, push_u, push_constants, push_scale = stuck_push_arrays(
        nominal_state, effective_input, nominal_output, reference_trajectory, contact_sigma, n, model_params, N)
    if len(push_steps):
        #Two rows per push step: force, swing
        steps = np.repeat(push_steps, 2)
        qp.cost(steps, wrench_rows(steps, push_theta.reshape(-1, 3), push_u.reshape(-1, 4)), push_constants.ravel(),
                PUSH_WEIGHT * np.repeat(push_scale, 2))
        print(f"  push active at {len(push_steps)} of {N} steps (mean scale {push_scale.mean():.2f})")

    pull_rows = pull_off_rows(nominal_state, effective_input, reference_trajectory, contact_gate, n, model_params, N)
    if pull_rows:
        steps = np.array([row[0] for row in pull_rows])
        qp.cost(steps, wrench_rows(steps, np.array([row[1] for row in pull_rows]), np.array([row[2] for row in pull_rows])),
                np.array([row[3] for row in pull_rows]), PUSH_WEIGHT * np.array([row[4] for row in pull_rows]))
        print(f"  pull-off active at {len(pull_rows)} of {N} steps")


    # ---------------- State and output costs (k = 1..N) ----------------

    #Pad position and velocity errors, projected into the wall plane during contact (removes the normal direction)
    projection = np.eye(3) - contact_sigma[later_steps, None, None] * np.outer(n, n)          # (N, 3, 3)
    for output_indices, reference_key, weight in [(slice(3, 6), "pad_position", POSITION_WEIGHT),
                                                  (slice(6, 9), "pad_velocity", VELOCITY_WEIGHT)]:
        error = y_nominal[later_steps, output_indices] - reference_trajectory[reference_key][1:N + 1]
        qp.cost(np.repeat(later_steps, 3), projection @ outputs[later_steps, output_indices],
                np.einsum("kij,kj->ki", projection, error), weight)

    #Rod orientation error: the rod direction's components along the wall (yaw) and up the wall (pitch),
    #both zero when the rod points straight into the wall
    rod_axes = np.vstack(wall_axes(n))                                                            # (2, 3)
    qp.cost(np.repeat(later_steps, 2), rod_axes @ outputs[later_steps, 9:12], y_nominal[later_steps, 9:12] @ rod_axes.T,
            np.tile([ROD_YAW_WEIGHT, ROD_PITCH_WEIGHT], N))

    #Angular velocity (state entries 10:13, error-state entries 9:12)
    angular_velocity_rows = np.zeros((N, 3, STAGE_WIDTH))
    angular_velocity_rows[:, :, 9:12] = np.eye(3)
    qp.cost(np.repeat(later_steps, 3), angular_velocity_rows,
            np.array([nominal_state[k][10:13] for k in later_steps]), ANG_VEL_WEIGHT)

    #Terminal cost on the error at step N (see TERMINAL_WEIGHT)
    if TERMINAL_WEIGHT > 0:
        #With thrust + rates, the inner loop's feedback is part of the last step's dynamics (the motor lag left out,
        #as it is for rotor commands: in steady state the rotors run at their commands)
        A_last, B_last = A[N - 1], B[N - 1]
        if rates:
            A_last, B_last = A_last + B_last @ rotor_from_dx[N - 1], B_last @ rotor_from_du[N - 1]
        L = terminal_cost_factor(A_last, B_last, dt, change_weight)
        if L is not None:
            S, c = terminal_error(nominal_state, reference_trajectory, contact_sigma[N], n, model_params["pad_offset"], N)
            qp.cost(np.full(len(L), N), one_hot_rows(DX, L @ S), L @ c, 1.0)


    # ---------------- Output constraints (k = 1..N) ----------------

    #Pad within CONTACT_MAX_DIST of the wall, only at steps where the gate says contact (soft)
    qp.constraint("contact_distance", later_steps, outputs[later_steps, 12], -np.inf,
                  CONTACT_MAX_DIST - y_nominal[later_steps, 12], active=contact_sigma[later_steps] >= 0.5,
                  slack_weight=SLACK_WEIGHT_CONTACT_DISTANCE)

    #Rotors at least ROTOR_MIN_DIST from the wall (hard)
    qp.constraint("rotor_distance", np.repeat(later_steps, 4), outputs[later_steps, 13:17],
                  (ROTOR_MIN_DIST - y_nominal[later_steps, 13:17]).ravel(), np.inf)

    #Approach speed limit: speed into the wall - gap / APPROACH_TIME <= TOUCH_SPEED, where
    #speed into the wall = -n . pad velocity (outputs 6:9) and gap = pad distance (output 12) - contact sphere radius
    #Only at steps where the planned pad isn't touching (contact gate < 0.5) (soft)
    approach_rows = -n @ outputs[later_steps, 6:9] - outputs[later_steps, 12] / APPROACH_TIME
    approach_nominal = (-y_nominal[later_steps, 6:9] @ n
                        - (y_nominal[later_steps, 12] - model_params["contact_radius"]) / APPROACH_TIME)
    qp.constraint("approach", later_steps, approach_rows, -np.inf, TOUCH_SPEED - approach_nominal,
                  active=contact_gate[later_steps] < 0.5, slack_weight=SLACK_WEIGHT_APPROACH)

    #Roll and pitch limits (hard)
    limits = np.array([ROLL_LIM, PITCH_LIM])
    qp.constraint("tilt", np.repeat(later_steps, 2), outputs[later_steps, 1:3],
                  (-limits - y_nominal[later_steps, 1:3]).ravel(), (limits - y_nominal[later_steps, 1:3]).ravel())


    # ---------------- Solve ----------------

    dynamics = (A[:N], B[:N], omega_from_u, omega_from_z, z_from_u, lag_end)
    last_timing["qp_rows"] = timer() - build_start
    if qp_solver == "hpipm":
        input_scale = COMMAND_TOLERANCE if rates else np.full(nu, HPIPM_INPUT_SCALE)
        xi = solve_hpipm(qp, N, dynamics + (rotor_from_dx, rotor_from_du), du_lower, du_upper, input_scale)
    else:
        xi = solve_gurobi(qp, N, dynamics, du_lower, du_upper, dt)
    if "qp_solve" in last_timing:
        print(f"  QP rows: {last_timing['qp_rows']:.3f} s | setup: {last_timing['qp_setup']:.3f} s | "
              f"solve: {last_timing['qp_solve']:.3f} s"
              + (f" ({last_timing['qp_iterations']} iterations)" if "qp_iterations" in last_timing else ""))
    if xi is None:
        last_timing["qp_total"] = timer() - call_start
        return fallback()

    slack_maxes = [qp.violation("contact_distance", xi), qp.violation("approach", xi)]
    print(f"  max slack: contact {1000 * slack_maxes[0]:.2f} mm, approach {100 * slack_maxes[1]:.1f} cm/s")

    #Optimized input sequence = nominal + deviation
    du = xi[:N, DU]
    input_sequence = du + nominal_input[:N]
    first_rotor_commands = unclipped_rotor[0] + rotor_from_du[0] @ du[0] if rates else nominal_rotor[0] + du[0]
    log_solution(slack_maxes, first_rotor_commands, du[0], trust_region)
    #The outputs the QP planned on with those inputs
    planned_outputs = y_nominal + np.einsum("kyc,kc->ky", outputs, xi)
    last_timing["qp_total"] = timer() - call_start
    return (input_sequence, planned_outputs) if return_plan else input_sequence


#Each step's xi_k from the solution's dx (N+1, 18), du (N, 4) and z (N, 4)
def stage_solution(dx, du, z):
    N = len(du)
    xi = np.zeros((N + 1, STAGE_WIDTH))
    xi[:, DX] = dx
    xi[:N, Z] = z
    xi[1:, PREVIOUS_DU] = du
    xi[:N, DU] = du
    return xi


#The rows stacked over the horizon, for Gurobi: each row as Mx @ dx + Mu @ du + Mz @ z over
#dx: (N+1)*18, du: N*4, z: N*4 (a row's du_{k-1} part goes on du's previous step)
def stacked(steps, rows, N):
    nx, nu = STATE_SIZE - 1, INPUT_SIZE
    count = len(steps)
    row_index = np.repeat(np.arange(count), nx)
    Mx = sp.csr_matrix((rows[:, DX].ravel(), (row_index, (steps[:, None] * nx + np.arange(nx)).ravel())),
                       shape=(count, (N + 1) * nx))
    def on_inputs(part, step_of_column):
        #Only the entries that exist (z and du stop at step N-1, du_{k-1} starts at step 1)
        values = rows[:, part]
        columns = step_of_column[:, None] * nu + np.arange(nu)
        keep = (step_of_column[:, None] >= 0) & (step_of_column[:, None] < N) & np.ones((1, nu), dtype=bool)
        if np.any(values[~keep] != 0):
            raise ValueError("a QP row uses an input or lag state outside the horizon")
        row_numbers = np.repeat(np.arange(count), nu).reshape(count, nu)
        return sp.csr_matrix((values[keep], (row_numbers[keep], columns[keep])), shape=(count, N * nu))
    Mu = on_inputs(DU, steps) + on_inputs(PREVIOUS_DU, steps - 1)
    Mz = on_inputs(Z, steps)
    return Mx, Mu, Mz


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


#Gurobi: the rows stacked over the horizon as one sparse problem. Returns each step's xi_k, or None if the solve failed.
def solve_gurobi(qp, N, dynamics, du_lower, du_upper, dt):
    load_gurobi()
    setup_start = timer()
    nx, nu = STATE_SIZE - 1, INPUT_SIZE
    A, B, omega_from_u, omega_from_z, z_from_u, lag_end = dynamics
    du_lower, du_upper = du_lower.ravel(), du_upper.ravel()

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
    for steps, rows, c, weights in qp.costs:
        Mx, Mu, Mz = stacked(steps, rows, N)
        Mx, Mu = fold(Mx, Mu)
        cost += stacked_squared_error(mpc, weights, Mx, dx, Mu, v, c, Mz, z)

    #Constraints, each side only where it's finite; soft ones through one slack per row with an L1 cost
    for steps, rows, lower, upper, active, slack_weight in qp.constraints.values():
        if not np.any(active):
            continue
        Mx, Mu, Mz = stacked(steps[active], rows[active], N)
        lower, upper = lower[active], upper[active]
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

    growth = [A[k] + B[k] @ gains[k] for k in range(N)] if PRESTABILIZE else A
    solve_start = timer()
    last_timing["qp_setup"] = solve_start - setup_start
    try:
        solve_qp(mpc, growth, "closed-loop A+BK" if PRESTABILIZE else "A")
    except gp.GurobiError as error:
        log_event("solver_error", f"{error} - using the shifted previous plan")
        return None
    finally:
        last_timing["qp_solve"] = timer() - solve_start

    if mpc.Status == GRB.SUBOPTIMAL:
        log_event("solve_suboptimal", "using it anyway")
    elif mpc.Status != GRB.OPTIMAL:
        log_event("solve_failed", f"status {mpc.Status} - using the shifted previous plan")
        return None
    return stage_solution(dx.X.reshape(N + 1, nx), (K_big @ dx.X + v.X).reshape(N, nu), z.X.reshape(N, nu))



#---------------------------------- HPIPM ----------------------------------------
#HPIPM's state at step k is the first 26 entries of xi_k, [dx_k, z_k, du_{k-1}] (the last input is carried as a state
#so the input change only involves one step), and its input is du_k. Step 0's state is known (all zeros: no deviation
#yet, the motors' speeds now are known, the input now is known), so it's eliminated and step 0 only has the input.
#HPIPM's stopping tolerances are absolute, so everything in rad/s (the input, the lag state, the previous input) is
#divided by HPIPM_INPUT_SCALE inside HPIPM: in rad/s the input cost's curvature is ~1e-2 against ~1e6 for the
#stiffest state costs, and the solver can't reach its tolerances across that range.
HPIPM_INPUT_SCALE = INPUT_TOLERANCE
HPIPM_STATE_SIZE = 26

#HPIPM's problem, solution and solver objects, kept between MPC steps. They only depend on the problem's size (the
#horizon, and how many constraints and slacks each step has, which doesn't change from one MPC step to the next), so
#they're made on the first step and each step after only passes in the new numbers.
hpipm_objects = {}

#How HPIPM solves (the run file sets these):
#   HPIPM_MODE: "robust" (the default), "balance", "speed" or "speed_abs", HPIPM's presets for its interior point
#     method (robust is the most careful about ill-conditioned steps; speed takes cheaper ones)
#   HPIPM_PARTIAL_CONDENSING: 0 for off, or the number of blocks to condense the horizon into (e.g. 5: 25 steps become
#     5 blocks of 5). Each block's inputs are stacked and its states eliminated, so the solver runs a shorter
#     recursion on bigger matrices, which suits the blocked linear algebra better. Same QP, same solution
#   HPIPM_WARM_START: start each solve from the last one's solution (inputs, states and multipliers). The QP is in
#     deviations from the shifted previous plan, so the last solution is close; mostly the multipliers carry over
#Whatever these are, a solve that fails is retried once from a cold start in robust mode before giving up.
HPIPM_MODE = "robust"
HPIPM_PARTIAL_CONDENSING = 0
HPIPM_WARM_START = False
HPIPM_MODES = dict(speed_abs=0, speed=1, balance=2, robust=3)


class HpipmCalls:
    #Passes numbers into an HPIPM problem, and reads its solution, through HPIPM's C functions directly (the Python
    #wrapper's set()/get() do several conversions and checks per call, and there would be ~400 calls per MPC step)
    def __init__(self, problem, solution):
        library = CDLL("libhpipm.so")
        self.get_functions = dict(x=library.d_ocp_qp_sol_get_x, u=library.d_ocp_qp_sol_get_u)
        for function in self.get_functions.values():
            function.argtypes = [c_int, c_void_p, c_void_p]
        self.set_all_function = library.d_ocp_qp_set_all_rowmaj
        self.set_all_function.argtypes = [c_void_p] * 27
        self.lg_mask_function, self.ug_mask_function = library.d_ocp_qp_set_lg_mask, library.d_ocp_qp_set_ug_mask
        for function in (self.lg_mask_function, self.ug_mask_function):
            function.argtypes = [c_int, c_void_p, c_void_p]
        self.problem, self.solution = problem.qp_struct, solution.qp_sol_struct

    def get(self, field, k, size):
        value = np.empty(size)
        self.get_functions[field](k, self.solution, value.ctypes.data)
        return value

    def set_all(self, A, B, lbu, ubu, Q, S, R, q, r, C, D, lg, ug, lg_mask, ug_mask, zl, constraint_counts,
                soft_counts):
        #Every step's numbers in one call (d_ocp_qp_set_all_rowmaj) instead of ~400 set() calls, plus the constraint
        #masks, which it doesn't cover. Each field is one array with the steps stacked (row-major), and HPIPM gets a
        #pointer to each step's part. A, B, lbu, ubu: steps 0..N-1; Q, S, R, q, r: steps 0..N; C, D, lg, ug and the
        #masks: all constraint rows in step order (constraint_counts per step); zl: the soft rows' weights
        #(soft_counts per step). Parts a step doesn't have (no state at step 0, no input at step N) aren't read
        N = len(A)
        steps = N + 1
        ns, nu = Q.shape[1], R.shape[1]
        rows, softs = np.asarray(constraint_counts), np.asarray(soft_counts)
        kept = []    #every array HPIPM reads from has to stay alive until the call

        def per_step(array, sizes):
            #Pointers to each step's part of a stacked array. sizes: each step's number of entries
            array = np.ascontiguousarray(array, dtype=np.float64)
            offsets = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.uint64)
            pointers = np.uint64(array.ctypes.data) + np.uint64(8) * offsets
            kept.extend([array, pointers])
            return pointers

        def same(array):
            #A pointer to the same array for every step
            pointers = np.full(steps, array.ctypes.data, dtype=np.uint64)
            kept.extend([array, pointers])
            return pointers

        zeros = np.zeros(max(ns, softs.max(initial=0)))
        no_bounds = np.zeros(1, dtype=np.int32)
        inputs = np.arange(nu, dtype=np.int32)
        fields = [per_step(A, np.full(N, ns * ns)), per_step(B, np.full(N, ns * nu)), same(zeros),
                  per_step(Q, np.full(steps, ns * ns)), per_step(S, np.full(steps, nu * ns)),
                  per_step(R, np.full(steps, nu * nu)), per_step(q, np.full(steps, ns)), per_step(r, np.full(steps, nu)),
                  same(no_bounds), same(zeros), same(zeros),                     #no state bounds
                  same(inputs), per_step(lbu, np.full(N, nu)), per_step(ubu, np.full(N, nu)),
                  per_step(C, rows * ns), per_step(D, rows * nu), per_step(lg, rows), per_step(ug, rows),
                  same(zeros), same(zeros), per_step(zl, softs), per_step(zl, softs)]
        #idxs and idxs_rev: None keeps the soft rows set up in hpipm_setup; then the slacks' lower bounds (zero)
        self.set_all_function(*[pointers.ctypes.data for pointers in fields], None, None,
                              same(zeros).ctypes.data, same(zeros).ctypes.data, self.problem)

        lg_mask_pointers, ug_mask_pointers = per_step(lg_mask, rows), per_step(ug_mask, rows)
        for k in np.flatnonzero(rows):
            self.lg_mask_function(int(k), int(lg_mask_pointers[k]), self.problem)
            self.ug_mask_function(int(k), int(ug_mask_pointers[k]), self.problem)


class HpipmSolver:
    #HPIPM's interior point solver, called through its C functions so the mode, partial condensing and warm start
    #can be set (the Python wrapper has no partial condensing). problem/solution: the full horizon's QP and solution
    def __init__(self, dim, problem, solution, N):
        self.library = library = CDLL("libhpipm.so")
        for name in ["d_ocp_qp_dim_strsize", "d_ocp_qp_dim_memsize", "d_ocp_qp_strsize", "d_ocp_qp_memsize",
                     "d_ocp_qp_sol_strsize", "d_ocp_qp_sol_memsize", "d_ocp_qp_ipm_arg_strsize",
                     "d_ocp_qp_ipm_arg_memsize", "d_ocp_qp_ipm_ws_strsize", "d_ocp_qp_ipm_ws_memsize",
                     "d_part_cond_qp_arg_memsize", "d_part_cond_qp_ws_memsize"]:
            getattr(library, name).restype = c_size_t
        self.buffers = []    #keeps HPIPM's memory alive
        self.problem, self.solution = problem.qp_struct, solution.qp_sol_struct
        self.blocks = HPIPM_PARTIAL_CONDENSING if 0 < HPIPM_PARTIAL_CONDENSING < N else 0

        if self.blocks:
            blocks = self.blocks
            self.block_size = (c_int * (blocks + 1))()
            library.d_part_cond_qp_compute_block_size(N, blocks, self.block_size)
            solve_dim = self.allocate(library.d_ocp_qp_dim_strsize())
            library.d_ocp_qp_dim_create(blocks, solve_dim, self.allocate(library.d_ocp_qp_dim_memsize(blocks)))
            library.d_part_cond_qp_compute_dim(dim.dim_struct, self.block_size, solve_dim)
            self.condense_arg = self.allocate(64)
            library.d_part_cond_qp_arg_create(blocks, self.condense_arg,
                                              self.allocate(library.d_part_cond_qp_arg_memsize(blocks)))
            library.d_part_cond_qp_arg_set_default(self.condense_arg)
            self.condense_ws = self.allocate(64)
            size = library.d_part_cond_qp_ws_memsize(dim.dim_struct, self.block_size, solve_dim, self.condense_arg)
            library.d_part_cond_qp_ws_create(dim.dim_struct, self.block_size, solve_dim, self.condense_arg,
                                             self.condense_ws, self.allocate(size))
            self.solve_problem = self.allocate(library.d_ocp_qp_strsize())
            library.d_ocp_qp_create(solve_dim, self.solve_problem, self.allocate(library.d_ocp_qp_memsize(solve_dim)))
            self.solve_solution = self.allocate(library.d_ocp_qp_sol_strsize())
            library.d_ocp_qp_sol_create(solve_dim, self.solve_solution,
                                        self.allocate(library.d_ocp_qp_sol_memsize(solve_dim)))
        else:
            solve_dim, self.solve_problem, self.solve_solution = dim.dim_struct, self.problem, self.solution

        #The chosen settings, and the cold robust start the retry uses
        self.main = self.ipm(solve_dim, HPIPM_MODE, 2 if HPIPM_WARM_START else 0)
        self.fallback = self.ipm(solve_dim, "robust", 0)
        self.has_solution = False

    def allocate(self, size):
        buffer = create_string_buffer(size)
        self.buffers.append(buffer)
        return cast(buffer, c_void_p)

    def ipm(self, solve_dim, mode, warm_start):
        library = self.library
        arg = self.allocate(library.d_ocp_qp_ipm_arg_strsize())
        library.d_ocp_qp_ipm_arg_create(solve_dim, arg, self.allocate(library.d_ocp_qp_ipm_arg_memsize(solve_dim)))
        library.d_ocp_qp_ipm_arg_set_default(HPIPM_MODES[mode], arg)
        settings = dict(iter_max=c_int(100), warm_start=c_int(warm_start))
        settings.update({name: c_double(1e-6) for name in ["tol_stat", "tol_eq", "tol_ineq", "tol_comp"]})
        for name, value in settings.items():
            library.d_ocp_qp_ipm_arg_set(c_char_p(name.encode()), byref(value), arg)
        workspace = self.allocate(library.d_ocp_qp_ipm_ws_strsize())
        library.d_ocp_qp_ipm_ws_create(solve_dim, arg, workspace,
                                       self.allocate(library.d_ocp_qp_ipm_ws_memsize(solve_dim, arg)))
        return arg, workspace

    def run(self, arg, workspace):
        self.library.d_ocp_qp_ipm_solve(self.solve_problem, self.solve_solution, arg, workspace)
        status, iterations = c_int(), c_int()
        self.library.d_ocp_qp_ipm_get_status(workspace, byref(status))
        self.library.d_ocp_qp_ipm_get_iter(workspace, byref(iterations))
        return status.value, iterations.value

    def solve(self):
        #Returns HPIPM's status (0: solved, 1: hit the iteration limit, 2: step too small, 3: NaN) and its iterations
        #(both tries' if it retried)
        if self.blocks:
            self.library.d_part_cond_qp_cond(self.problem, self.solve_problem, self.condense_arg, self.condense_ws)
        #A warm start needs a previous solution: the first solve, and the one after a failure, start cold
        first_try = self.main if self.has_solution or not HPIPM_WARM_START else self.fallback
        status, iterations = self.run(*first_try)
        self.workspace = first_try[1]
        if status >= 2 and first_try is not self.fallback:
            log_event("solve_retry", f"hpipm status {status} ({HPIPM_MODE}, warm start {HPIPM_WARM_START}) - "
                                     f"retrying from a cold start in robust mode")
            status, retry_iterations = self.run(*self.fallback)
            iterations += retry_iterations
            self.workspace = self.fallback[1]
        self.has_solution = status < 2
        if self.blocks and status < 2:
            self.library.d_part_cond_qp_expand_sol(self.problem, self.solve_solution, self.solution,
                                                   self.condense_arg, self.condense_ws)
        return status, iterations

    def residual(self, name):
        value = c_double()
        getattr(self.library, f"d_ocp_qp_ipm_get_max_res_{name}")(self.workspace, byref(value))
        return value.value


def hpipm_setup(N, constraint_counts, soft_rows):
    key = (N, tuple(constraint_counts), tuple(tuple(rows) for rows in soft_rows), HPIPM_MODE, HPIPM_PARTIAL_CONDENSING,
           HPIPM_WARM_START)
    if key in hpipm_objects:
        return hpipm_objects[key]
    if hpipm_ocp_qp_dim is None:
        raise ImportError("QP_SOLVER = 'hpipm' needs hpipm_python (see install_hpipm.sh)")
    try:
        dim = hpipm_ocp_qp_dim(N)
    except OSError as error:
        raise OSError(f"{error} - HPIPM's and BLASFEO's lib folders have to be on LD_LIBRARY_PATH before Python "
                      "starts (the export line install_hpipm.sh printed)") from None

    #No state at step 0, no input at step N
    nu = INPUT_SIZE
    dim.set("nx", HPIPM_STATE_SIZE, 1, N)
    dim.set("nu", nu, 0, N - 1)
    dim.set("nbu", nu, 0, N - 1)
    for k in range(N + 1):
        dim.set("ng", constraint_counts[k], k)
        dim.set("ns", len(soft_rows[k]), k)
    problem = hpipm_ocp_qp(dim)

    #The parts that never change: which inputs are bounded (all), no constant term in the dynamics, and which
    #constraints are soft (slacks index the input bounds first, then the general constraints)
    for k in range(N):
        problem.set("idxbu", np.arange(nu), k)
        problem.set("b", np.zeros(HPIPM_STATE_SIZE), k)
    for k in range(N + 1):
        if len(soft_rows[k]):
            problem.set("idxs", (nu if k < N else 0) + np.asarray(soft_rows[k]), k)
            problem.set("Zl", np.zeros(len(soft_rows[k])), k)
            problem.set("Zu", np.zeros(len(soft_rows[k])), k)

    hpipm_objects.clear()
    solution = hpipm_ocp_qp_sol(dim)
    hpipm_objects[key] = (HpipmCalls(problem, solution), HpipmSolver(dim, problem, solution, N), problem, solution)
    return hpipm_objects[key]


def by_step(steps, N):
    #Row indices of each step 0..N, keeping the rows' order within a step
    order = np.argsort(steps, kind="stable")
    boundaries = np.searchsorted(steps[order], np.arange(N + 2))
    return [order[boundaries[k]:boundaries[k + 1]] for k in range(N + 1)]


#Returns each step's xi_k, or None if the solve failed
def solve_hpipm(qp, N, dynamics, du_lower, du_upper, input_scale):
    #dynamics: (A, B, omega_from_u, omega_from_z, z_from_u, lag_end, rotor_from_dx, rotor_from_du), see
    #mpc_control_batched (the last two None for rotor commands); input_scale (4,): what the inputs (and the previous inputs) are divided by inside HPIPM
    setup_start = timer()
    A, B, omega_from_u, omega_from_z, z_from_u, lag_end, rotor_from_dx, rotor_from_du = dynamics
    nu, ns = INPUT_SIZE, HPIPM_STATE_SIZE
    column_scale = np.concatenate([np.ones(18), np.full(nu, HPIPM_INPUT_SCALE), input_scale, input_scale])
    state_scale = column_scale[:ns]

    #All cost rows and all constraint rows, in HPIPM's scaled coordinates, grouped by step
    cost_steps = np.concatenate([group[0] for group in qp.costs])
    cost_rows = np.vstack([group[1] for group in qp.costs]) * column_scale
    cost_constants = np.concatenate([group[2] for group in qp.costs])
    weighted_rows = cost_rows * np.concatenate([group[3] for group in qp.costs])[:, None]
    cost_by_step = by_step(cost_steps, N)

    groups = list(qp.constraints.values())
    constraint_steps = np.concatenate([group[0] for group in groups])
    constraint_rows = np.vstack([group[1] for group in groups]) * column_scale
    lower = np.concatenate([group[2] for group in groups])
    upper = np.concatenate([group[3] for group in groups])
    active = np.concatenate([group[4] for group in groups])
    slack_weight = np.concatenate([np.full(len(group[0]), group[5]) for group in groups])
    constraint_by_step = by_step(constraint_steps, N)
    soft_rows = [np.flatnonzero(slack_weight[rows] > 0) for rows in constraint_by_step]

    calls, solver, problem, solution = hpipm_setup(N, [len(rows) for rows in constraint_by_step], soft_rows)

    #Dynamics, with the rotor commands' change d_rotor = rotor_from_dx dx + rotor_from_du du (du itself for rotor
    #commands): dx_{k+1} = A dx + B (omega_u d_rotor + omega_z z),  z_{k+1} = end z + z_from_u d_rotor,
    #previous input = du
    B_rotor = np.array(B) * omega_from_u[:, None, :]
    state_matrix = np.zeros((N, ns, ns))
    state_matrix[:, DX, DX] = A
    state_matrix[:, DX, Z] = np.array(B) * omega_from_z[:, None, :]
    state_matrix[:, Z, Z] = lag_end * np.eye(nu)
    input_matrix = np.zeros((N, ns, nu))
    input_matrix[:, PREVIOUS_DU] = np.eye(nu)
    if rotor_from_dx is None:
        input_matrix[:, DX] = B_rotor
        input_matrix[:, Z] = z_from_u[:, :, None] * np.eye(nu)
    else:
        state_matrix[:, DX, DX] += B_rotor @ rotor_from_dx
        state_matrix[:, Z, DX] = z_from_u[:, :, None] * rotor_from_dx
        input_matrix[:, DX] = B_rotor @ rotor_from_du
        input_matrix[:, Z] = z_from_u[:, :, None] * rotor_from_du
    state_matrix *= state_scale / state_scale[:, None]
    input_matrix *= input_scale / state_scale[:, None]
    #Costs: sum w (row xi + c)^2 = xi^T (2 R^T W R) xi / 2 + (2 R^T W c)^T xi + const, per step
    hessian = np.empty((N + 1, STAGE_WIDTH, STAGE_WIDTH))
    gradient = np.empty((N + 1, STAGE_WIDTH))
    for k, rows in enumerate(cost_by_step):
        hessian[k] = 2.0 * cost_rows[rows].T @ weighted_rows[rows]
        gradient[k] = 2.0 * weighted_rows[rows].T @ cost_constants[rows]

    #Constraints: lower <= C state + D input <= upper, with a side switched off where it's +-inf or the row
    #doesn't apply at this MPC step. Rows in step order, so each step's rows sit together
    rows = np.concatenate(constraint_by_step)
    lower_on = np.isfinite(lower[rows]) & active[rows]
    upper_on = np.isfinite(upper[rows]) & active[rows]
    soft = slack_weight[rows] > 0

    calls.set_all(
        A=state_matrix, B=input_matrix, lbu=du_lower / input_scale, ubu=du_upper / input_scale,
        Q=hessian[:, :ns, :ns], S=hessian[:, DU, :ns], R=hessian[:, DU, DU], q=gradient[:, :ns], r=gradient[:, DU],
        C=constraint_rows[rows, :ns], D=constraint_rows[rows][:, DU],
        lg=np.where(lower_on, lower[rows], 0.0), ug=np.where(upper_on, upper[rows], 0.0),
        lg_mask=lower_on.astype(float), ug_mask=upper_on.astype(float), zl=slack_weight[rows][soft],
        constraint_counts=[len(rows) for rows in constraint_by_step], soft_counts=[len(rows) for rows in soft_rows])

    solve_start = timer()
    last_timing["qp_setup"] = solve_start - setup_start
    status, last_timing["qp_iterations"] = solver.solve()
    last_timing["qp_solve"] = timer() - solve_start

    #0: solved, 1: hit the iteration limit, 2: step too small, 3: NaN
    if status == 1:
        log_event("solve_suboptimal", f"iteration limit (residuals: stationarity {solver.residual('stat'):.1e}, "
                                      f"inequality {solver.residual('ineq'):.1e}) - using it anyway")
    elif status != 0:
        log_event("solve_failed", f"hpipm status {status} - {horizon_growth(A)} - using the shifted previous plan")
        return None

    xi = np.zeros((N + 1, STAGE_WIDTH))
    for k in range(N + 1):
        if k > 0:
            xi[k, :ns] = calls.get("x", k, ns) * state_scale
        if k < N:
            xi[k, DU] = calls.get("u", k, nu) * input_scale
    return xi
