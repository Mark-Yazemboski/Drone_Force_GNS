"""
Online friction scale for the MPC's model: real friction ~ theta x the friction the contact GNN predicts.

Each MPC step it runs the model one step from the last measured state, with the rotor speeds the motors actually ran
at, and compares that with the state measured now. The difference, turned into a wrench (mass x velocity error / dt,
inertia x rate error / dt), is regressed on the model's learned friction wrench g, which is exactly how the model's
wrench changes per unit of friction scale:
    residual ~ (theta - theta_used) g   ->   y = residual + theta_used g ~ theta g
theta is a least squares fit of y on g with forgetting (recent sliding counts most), pulled weakly toward its
starting value. theta follows that fit at a limited rate, inside a sane range, so the plan's friction can't swing
from one step to the next (a real wall's friction jumps step to step with stick-slip, and a fast theta chased it:
horizontal seed 42 went 0.90 -> 1.18 -> 0.92 in 0.4 s and crashed).

When it updates:
    - Only while the pad slides in steady contact. That's the only time friction = mu F_n, so the only time theta shows
      up in the motion (in the air there's no friction, and a stuck pad's friction is whatever holds it). It holds its
      value otherwise, so it carries from one slide to the next.
    - Not for a few steps after contact starts, so the impact doesn't count.
    - Not while a rotor is pinned at a limit (the drone is off-nominal and the residual is mostly not friction).
    - Not for a step whose residual is mostly something friction can't explain at any theta (the part of y off the
      direction of g, several times its usual size).
    - Off the wall, the residual is all the model's non-friction error (thrust, aero). It's averaged there as a bias
      and taken out of the residual in contact, so that error doesn't end up in theta.

It also tracks the friction coefficient the model predicts while sliding (learned friction / normal force), so
friction_coefficient = theta x that is the friction the MPC plans with, for anything sized by mu (the yaw-limited
normal force). Before the first slide it's the model's learned mu.

update() is split from start() so the run file can hand it the step's data first and run it while the CPU waits on
the GPU (it's one CPU model step, ~5 ms).
"""

import numpy as np
import torch


class FrictionScaleEstimator:

    def __init__(self, model, rotor_limits, initial=1.0, time_constant=1.0, bias_time_constant=0.5, prior_weight=0.3,
                 limits=(0.5, 2.0), max_rate=1.0, saturation_margin=0.03, outlier_factor=3.0, min_slide_speed=0.02,
                 min_normal_force=0.3, settle_steps=3, off_wall_gap=0.01):
        #model: the CPU model (its friction scale is set to theta after each update)
        #rotor_limits: (min, max) rotor speed, rad/s
        #time_constant: how long sliding data is remembered, s
        #bias_time_constant: the same for the off-wall bias, s
        #prior_weight: pull toward the starting value, N^2 (~one step of sliding with 1 N of friction)
        #limits: theta's range
        #max_rate: fastest theta can change, 1/s
        #saturation_margin: a rotor whose mean speed is within this fraction of the speed range of a limit is pinned
        #outlier_factor: a step whose unexplained residual is this many times its usual size is skipped
        #min_slide_speed: pad speed along the wall that counts as sliding, m/s
        #min_normal_force: model normal force that counts as contact, N
        #settle_steps: MPC steps after contact starts before it counts
        #off_wall_gap: pad distance from the wall past which no contact is possible (bias updates there), m
        self.model = model
        self.dt = model.dt
        self.initial = self.theta = float(initial)
        self.forget = np.exp(-self.dt / time_constant)
        self.bias_forget = np.exp(-self.dt / bias_time_constant)
        self.prior_weight = prior_weight
        self.limits = limits
        self.max_step = max_rate * self.dt
        speed_margin = saturation_margin * (rotor_limits[1] - rotor_limits[0])
        self.speed_band = (rotor_limits[0] + speed_margin, rotor_limits[1] - speed_margin)
        self.outlier_factor = outlier_factor
        self.min_slide_speed = min_slide_speed
        self.min_normal_force = min_normal_force
        self.settle_steps = settle_steps
        self.off_wall_gap = off_wall_gap

        #Torques are divided by the pad's lever arm, so they count like forces at the pad
        self.lever = float(torch.linalg.norm(model.pad_offset))

        self.sum_gg = 0.0
        self.sum_gy = 0.0
        self.bias = np.zeros(6)
        self.unexplained_scale = None   #the usual size of the residual off the direction of g (running RMS)
        self.contact_steps = 0
        self.model_mu = model.friction_mu   #the model's sliding friction / normal force, averaged while sliding
        self.updated = False        #whether the last update changed theta (sliding), for the logs
        self.pending = None
        model.set_friction_scale(self.theta)

    def start(self, previous_state, rotor_speeds, state):
        #This step's data: the state at the last MPC step, the rotor speeds the motors ran at since (mean thrust / k_f),
        #and the state now
        self.pending = (previous_state, rotor_speeds, state)

    def update(self):
        #Updates theta from the data given to start() (does nothing if there is none). Returns theta.
        if self.pending is None:
            return self.theta
        previous_state, rotor_speeds, state = self.pending
        self.pending = None
        self.updated = False
        if not (np.all(np.isfinite(previous_state)) and np.all(np.isfinite(state))):
            return self.theta

        model = self.model
        with torch.no_grad():
            x_previous = torch.as_tensor(previous_state, dtype=torch.float32).unsqueeze(0)
            x_now = torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
            speeds = torch.as_tensor(rotor_speeds, dtype=torch.float32).unsqueeze(0)
            scale_used = float(model.friction_scale)
            predicted, R, info = model.propagate_state(x_previous, speeds)

            #How the wrench changes per unit of friction scale: the learned friction, summed over the pad's nodes
            friction, offsets = info["friction_learned"][0], info["node_offsets"][0]
            g = torch.cat([friction.sum(0), torch.linalg.cross(offsets, friction, dim=-1).sum(0) / self.lever])

            #The wrench the model is missing: the measured velocity and rate changes it didn't predict
            J_world = R[0] @ model.I_body @ R[0].T
            residual = torch.cat([model.mass * (x_now[0, 3:6] - predicted[0, 3:6]),
                                  J_world @ (x_now[0, 10:13] - predicted[0, 10:13]) / self.lever]) / self.dt

            normal_force = float(info["F_n"][0])
            pad_gap = float(model.get_wall_distances(x_now)[0][0])
            slide_speed = min(self.pad_slide_speed(x_previous), self.pad_slide_speed(x_now))
        g, residual = g.numpy().astype(float), residual.numpy().astype(float)

        self.contact_steps = self.contact_steps + 1 if normal_force > self.min_normal_force else 0
        rotor_pinned = np.any((rotor_speeds < self.speed_band[0]) | (rotor_speeds > self.speed_band[1]))
        if pad_gap > self.off_wall_gap:
            self.bias = self.bias_forget * self.bias + (1.0 - self.bias_forget) * residual
        elif self.contact_steps > self.settle_steps and slide_speed > self.min_slide_speed and not rotor_pinned:
            y = residual - self.bias + scale_used * g
            gg = g @ g + 1e-9
            unexplained = np.linalg.norm(y - (g @ y) / gg * g)
            if self.unexplained_scale is None:
                self.unexplained_scale = max(unexplained, np.sqrt(gg))
            cutoff = self.outlier_factor * self.unexplained_scale
            #The usual size follows every step, an outlier counted at the cutoff: a lasting rise in the residual (a
            #sticking pad, a stiffer wall) raises it in ~0.2 s instead of locking the estimator out for good
            self.unexplained_scale = np.sqrt(self.forget * self.unexplained_scale ** 2
                                             + (1.0 - self.forget) * min(unexplained, cutoff) ** 2)
            if unexplained < cutoff:
                first_slide = self.sum_gg == 0.0
                self.sum_gg = self.forget * self.sum_gg + gg
                self.sum_gy = self.forget * self.sum_gy + g @ y
                fit = (self.sum_gy + self.prior_weight * self.initial) / (self.sum_gg + self.prior_weight)
                fit = np.clip(fit, self.theta - self.max_step, self.theta + self.max_step)
                self.theta = float(np.clip(fit, *self.limits))
                model_mu = np.linalg.norm(g[:3]) / normal_force
                self.model_mu = model_mu if first_slide else self.forget * self.model_mu + (1.0 - self.forget) * model_mu
                self.updated = True

        model.set_friction_scale(self.theta)
        return self.theta

    @property
    def friction_coefficient(self):
        #The friction coefficient the MPC plans with: theta x the model's
        return self.theta * self.model_mu

    def pad_slide_speed(self, state):
        #The pad's speed along the wall, m/s
        _, pad_velocity, _ = self.model.get_pad_values(state)
        n = self.model.wall_normal_vector
        return float(torch.linalg.norm(pad_velocity[0] - (pad_velocity[0] @ n) * n))
