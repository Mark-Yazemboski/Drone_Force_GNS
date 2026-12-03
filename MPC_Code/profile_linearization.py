"""
Speed of the MPC's GNN work (the nominal rollout and the horizon Jacobians), each way it can run:
    Jacobians:  normal (GPU)  |  CUDA graph (GPU)  |  analytic, normal and CUDA graph (GPU)
    Rollout:    normal (GPU)  |  compiled CUDA graph (GPU)  |  compiled (CPU, 1 thread)
Each faster version is checked against the normal one first. For each, prints the median time and the number of
GPU kernel launches (on the GPU, time is ~20 us per launch from Python; a CUDA graph is one launch).

Run (from the MPC_Code folder, on a GPU node):
    python profile_linearization.py MPC_Model/diff_rate_20ms_final_multi_4.pt --horizon 25
"""

import argparse
import time

import numpy as np
import torch
from torch.profiler import profile, ProfilerActivity

from model import Drone_Dynamics


parser = argparse.ArgumentParser()
parser.add_argument("model_path")
parser.add_argument("--horizon", type=int, default=25)
parser.add_argument("--repeats", type=int, default=20)
parser.add_argument("--no-cpu-rollout", action="store_true", help="skip the compiled CPU rollout (it compiles ~1 min)")
args = parser.parse_args()

if not torch.cuda.is_available():
    raise SystemExit("This compares GPU versions; run it on a GPU node")
device = torch.device("cuda")
N = args.horizon


def timed(function, sync=True):
    #Median time of a call (s), after two warm-up calls
    for _ in range(2):
        function()
    times = []
    for _ in range(args.repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return float(np.median(times))


def launches(function):
    #GPU kernel launches (and graph launches) in one call
    with profile(activities=[ProfilerActivity.CPU]) as prof:
        function()
        torch.cuda.synchronize()
    names = ("cudaLaunchKernel", "cuLaunchKernel", "cudaLaunchKernelExC", "cudaGraphLaunch")
    return sum(1 for e in prof.events() if e.name in names)


#A wall in front of the drone, no wind; the pad 0.5 mm from touching, so the contact GNN is active
wall_normal = np.array([-1.0, 0.0, 0.0])
wall_center = np.array([1.0, 0.0, 1.0])
setup = dict(wall_normal_vector=wall_normal, wall_center_point=wall_center, wind_vector=np.zeros(3),
             contact_cutoff_gap=0.001)
model = Drone_Dynamics(device, args.model_path, **setup)
pad = wall_center + wall_normal * (model.cfg.pad_contact_radius + 0.0005)
state = np.zeros(19)
state[0:3] = pad - model.pad_offset.cpu().numpy()
state[6] = 1.0
state = torch.as_tensor(state, dtype=torch.float32, device=device)
inputs = model.calculate_hover_inputs().to(device).expand(N, 4).contiguous() * 1.01
nominal_states, _ = model.rollout_plain(state, inputs, 1)
print(f"\nhorizon N = {N} | parameters: {sum(p.numel() for p in model.model.parameters()):,}\n")

#Normal versions first, then the CUDA graphs (recorded and checked against the normal versions on the first call)
jacobians_normal = lambda: model.horizon_jacobians(nominal_states, inputs, 1, True)
rollout_normal = lambda: model.rollout_plain(state, inputs, 1)
rows = [("Jacobians, normal", jacobians_normal), ("Rollout, normal (GPU)", rollout_normal)]
model.enable_cuda_graphs(jacobians=True, rollout=True, compile_rollout=True)
graphed = lambda function: model.run_graphed("jacobians", function, (nominal_states, inputs), (1, True))
graphed(model.horizon_jacobians)
model.rollout(state, inputs, 1, with_outputs=True)
rows += [("Jacobians, CUDA graph", lambda: graphed(model.horizon_jacobians)),
         ("Rollout, compiled graph", lambda: model.rollout(state, inputs, 1, with_outputs=True))]

#Analytic derivatives: checked against autograd once, then normal and as a CUDA graph
from model import matches_reference
matches_reference("analytic Jacobians", model.horizon_jacobians_analytic(nominal_states, inputs, 1, True),
                  model.horizon_jacobians(nominal_states, inputs, 1, True))
graphed(model.horizon_jacobians_analytic)
rows += [("Jacobians, analytic", lambda: model.horizon_jacobians_analytic(nominal_states, inputs, 1, True)),
         ("Jacobians, analytic graph", lambda: graphed(model.horizon_jacobians_analytic))]

if not args.no_cpu_rollout:
    #The MPC's current rollout: compiled, on the CPU, one thread
    torch.set_num_threads(1)
    model_cpu = Drone_Dynamics(torch.device("cpu"), args.model_path, **setup)
    model_cpu.enable_compile(rollout=True, jacobians=False)
    state_cpu, inputs_cpu = state.cpu(), inputs.cpu()
    model_cpu.rollout(state_cpu, inputs_cpu, 1, with_outputs=True)          #compiles and checks
    rows.append(("Rollout, compiled (CPU)", lambda: model_cpu.rollout(state_cpu, inputs_cpu, 1, with_outputs=True)))

print(f"\n{'':>26s} {'time ms':>9s} {'launches':>9s}")
for label, function in rows:
    print(f"{label:>26s} {1000 * timed(function):9.2f} {launches(function):9d}")
