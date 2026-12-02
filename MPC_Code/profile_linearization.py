"""
Where the time goes in the MPC's GNN work: the nominal rollout and the horizon Jacobians.

Measures, for the horizon length given:
  1. Time and op count of one rollout step (batch of 1) and of the whole horizon's Jacobians, split into
     the parts of one model step (features + aero GNN, contact GNN, integrator, outputs, ...)
  2. How many GPU kernel launches each takes (the GPU is limited by launch overhead, so this is the number to cut)
  3. Three ways to compute the same Jacobians, checked against the current one:
       current   - what the MPC runs now (model.horizon_jacobians: a nominal pass, then jacrev)
       no_nominal - the same jacrev, without the nominal pass (the rollout already has those states)
       forward    - forward mode instead of reverse (22 directions instead of 35, no backward pass)

Run (from the MPC_Code folder, on a GPU node):
    python profile_linearization.py MPC_Model/diff_rate_20ms_final_multi_4.pt --horizon 25
Without a GPU it runs on the CPU (op counts are the same, times aren't comparable).
"""

import argparse
import time
from collections import Counter

import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity, record_function

from model import Drone_Dynamics


parser = argparse.ArgumentParser()
parser.add_argument("model_path")
parser.add_argument("--horizon", type=int, default=25)
parser.add_argument("--repeats", type=int, default=20)
parser.add_argument("--cpu", action="store_true", help="run on the CPU even if there's a GPU")
args = parser.parse_args()

device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
N = args.horizon


def sync():
    if device.type == "cuda":
        torch.cuda.synchronize()


def timed(function, repeats=args.repeats):
    #Median time of a call (s), after two warm-up calls
    for _ in range(2):
        function()
    times = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        function()
        sync()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def counted(function):
    #(ops, GPU kernels) of one call, and the ops/kernels inside each labeled part
    function()
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device.type == "cuda" else [])
    with profile(activities=activities) as prof:
        function()
        sync()
    events = prof.events()
    kernels = sum(1 for e in events if e.device_type == torch.autograd.DeviceType.CUDA)
    launches = sum(1 for e in events if e.name in ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC"))
    #Ops as called (an aten op not inside another aten op), by the labeled part they're in; ops in the backward
    #pass run in autograd's engine, outside every label
    parts = Counter()
    for e in events:
        if not e.name.startswith("aten::") or (e.cpu_parent is not None and e.cpu_parent.name.startswith("aten::")):
            continue
        ancestor, label = e.cpu_parent, "other (features, history, glue)"
        while ancestor is not None:
            if ancestor.name.startswith("part:"):
                label = ancestor.name[5:]
                break
            if ancestor.name.startswith("autograd::engine"):
                label = "backward pass"
                break
            ancestor = ancestor.cpu_parent
        parts[label] += 1
    return sum(parts.values()), kernels, launches, parts


#A wall in front of the drone, no wind; the pad 4 mm from the wall (touching) so the contact GNN is active
wall_normal = np.array([-1.0, 0.0, 0.0])
wall_center = np.array([1.0, 0.0, 1.0])
model = Drone_Dynamics(device, args.model_path, wall_normal_vector=wall_normal, wall_center_point=wall_center,
                       wind_vector=np.zeros(3), contact_cutoff_gap=0.001)
pad_offset = model.pad_offset.cpu().numpy()
pad = wall_center + wall_normal * (model.cfg.pad_contact_radius + 0.0005)
state = np.zeros(19)
state[0:3] = pad - pad_offset
state[6] = 1.0
state = torch.as_tensor(state, dtype=torch.float32, device=device)
hover = model.calculate_hover_inputs().to(device)
inputs = hover.expand(N, 4).contiguous() * 1.01

#Labels each part of one model step, so the op counts can be split by part
for name in ["get_propulsion_force", "get_aero_force", "get_non_contact_accel", "get_contact_forces",
             "rigid_body_integrator_euler", "outputs", "perturb", "state_error"]:
    original = getattr(model, name)
    def labeled(*a, _original=original, _name=name, **k):
        with record_function("part:" + _name):
            return _original(*a, **k)
    setattr(model, name, labeled)

with torch.no_grad():
    nominal_states = model.rollout(state, inputs, 1)
states_now = nominal_states[:-1].contiguous()


def jacobians_no_nominal(mode):
    #Same Jacobians as model.horizon_jacobians, but without the separate nominal pass: the nominal next state is
    #the perturbed one with the gradient cut, which is the same value at dx = 0 and gives the same derivatives
    def g(dx, du):
        perturbed_state = model.perturb(states_now, dx)
        x_next, R_next, info = model.propagate_multi(perturbed_state, inputs + du, 1)
        state_diff = model.state_error(x_next, x_next.detach(), R_next, R_next.detach())
        return torch.cat([state_diff, model.outputs(perturbed_state, info["F_n"])], dim=-1).sum(0)
    transform = torch.func.jacrev if mode == "jacrev" else torch.func.jacfwd
    Jx, Ju = transform(g, argnums=(0, 1))(torch.zeros(N, 18, device=device), torch.zeros(N, 4, device=device))
    Jx, Ju = Jx.permute(1, 0, 2), Ju.permute(1, 0, 2)
    return Jx[:, :18], Ju[:, :18], Jx[:, 18:], Ju[:, 18:]


def jacobians_forward():
    #Forward mode, one direction per state/input entry (22), applied to every horizon step at once: the steps are
    #independent, so pushing the same direction through all of them gives each step's own Jacobian column.
    #(torch.func.jacfwd on the whole horizon would push 22 x N directions instead.)
    def g(dx, du):
        perturbed_state = model.perturb(states_now, dx)
        x_next, R_next, info = model.propagate_multi(perturbed_state, inputs + du, 1)
        state_diff = model.state_error(x_next, x_next.detach(), R_next, R_next.detach())
        return torch.cat([state_diff, model.outputs(perturbed_state, info["F_n"])], dim=-1)      # (N, 35)
    directions = torch.eye(22, device=device)
    tangents_dx = directions[:, None, :18].expand(22, N, 18)
    tangents_du = directions[:, None, 18:].expand(22, N, 4)
    zeros = (torch.zeros(N, 18, device=device), torch.zeros(N, 4, device=device))
    columns = torch.func.vmap(lambda tx, tu: torch.func.jvp(g, zeros, (tx, tu))[1])(tangents_dx, tangents_du)  # (22, N, 35)
    J = columns.permute(1, 2, 0)                                                                                  # (N, 35, 22)
    return J[:, :18, :18], J[:, :18, 18:], J[:, 18:, :18], J[:, 18:, 18:]


def nominal_pass():
    with torch.no_grad():
        x_next, _, info = model.propagate_multi(states_now, inputs, 1)
        model.outputs(states_now, info["F_n"])


def rollout_step():
    with torch.no_grad():
        model.rollout_step(states_now[:1], inputs[:1], 1)


variants = {
    "current": lambda: model.horizon_jacobians(states_now, inputs, 1)[:4],
    "no_nominal": lambda: jacobians_no_nominal("jacrev"),
    "forward": jacobians_forward,
}

print(f"\ndevice: {device} | horizon N = {N} | parameters: {sum(p.numel() for p in model.model.parameters()):,}")

#Correctness: every variant against the current Jacobians
reference = variants["current"]()
print("\nJacobians vs current (max |difference| / max |value|, per matrix A, B, C, D):")
for name, function in variants.items():
    result = function()
    errors = [float((r - c).abs().max() / c.abs().max().clamp_min(1e-12)) for r, c in zip(result, reference)]
    print(f"  {name:>10s}: " + ", ".join(f"{e:.1e}" for e in errors))

print("\nTiming (median of %d) and op counts:" % args.repeats)
print(f"  {'':>24s} {'time ms':>9s} {'ops':>7s} {'kernels':>8s} {'launches':>9s}")
rows = [("rollout step (batch 1)", rollout_step), (f"nominal pass (batch {N})", nominal_pass)] + \
       [(f"Jacobians: {name}", function) for name, function in variants.items()]
parts_by_row = {}
for label, function in rows:
    seconds = timed(function)
    ops, kernels, launches, parts = counted(function)
    parts_by_row[label] = parts
    print(f"  {label:>24s} {1000 * seconds:9.2f} {ops:7d} {kernels:8d} {launches:9d}")
print(f"  (full rollout over the horizon is about N x the rollout step: {N} x)")

print("\nOps by part of one model step (the backward pass of the Jacobians isn't split by part):")
names = sorted({name for parts in parts_by_row.values() for name in parts})
print(f"  {'part':>28s} " + " ".join(f"{label[:14]:>14s}" for label in parts_by_row))
for name in names:
    print(f"  {name:>28s} " + " ".join(f"{parts_by_row[label][name]:14d}" for label in parts_by_row))
