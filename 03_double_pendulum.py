"""System Identification — 3-DOF Double Pendulum on Cart
==========================================================
Identifies five physical parameters of a cart carrying two serially-linked
hanging pendulums from multi-sine force excitation data.

Sim-to-Real Workflow
--------------------
In a real robotics pipeline there are two models:

  TRUE model  — represents the physical world (or a high-fidelity ground-truth
                simulation).  Its parameters are exact but unknown to the
                engineer.

  WRONG model — the engineer's initial simulation model.  It shares the same
                kinematic structure as the true model but its inertial and
                dissipative parameters are incorrect (manufacturing tolerances,
                unmodelled friction, etc.).

sysid drives the WRONG model's parameters toward the TRUE model by minimising
the least-squares residual between simulated and measured sensor trajectories.

System
------
A cart on a frictionless rail carries two serially-connected rigid rods that
hang below their pivot points (stable equilibrium).  The 3-DOF state vector
is [x, θ₁, θ₂].

Equations of motion (linearised about θ₁ = θ₂ = 0 for intuition):

  M_eff(θ) q̈ + C(θ, θ̇) θ̇ + B θ̇ + K_grav(θ) = [F, 0, 0]ᵀ

Both pendulum natural frequencies are near 1 Hz (see below); the multi-sine
excitation covers both modes.

Approximate natural frequencies (uncoupled, hanging configuration)
  ω₁ ≈ √(g / l₁) = √(9.81 / 0.25) ≈ 6.26 rad/s ≈ 1.00 Hz
  ω₂ ≈ √(g / l₂) = √(9.81 / 0.20) ≈ 7.00 rad/s ≈ 1.11 Hz

Parameters to identify (5 total)
---------------------------------
  pole1_mass      [kg]            true: 0.40   init: 0.70  (+75 %)
  pole2_mass      [kg]            true: 0.25   init: 0.45  (+80 %)
  cart_damping    [N·s/m]         true: 0.20   init: 0.42  (+110 %)
  hinge1_damping  [N·m·s/rad]     true: 0.06   init: 0.12  (+100 %)
  hinge2_damping  [N·m·s/rad]     true: 0.03   init: 0.06  (+100 %)

Identifiability strategy
------------------------
Five unknowns require five independent equations.  Three trajectories with
different initial (θ₁₀, θ₂₀) values provide distinct dynamic regimes:
  • Traj 1  θ₁₀ =  0.15 rad, θ₂₀ =  0.10 rad  — small, in-phase
  • Traj 2  θ₁₀ =  0.45 rad, θ₂₀ = -0.25 rad  — large, out-of-phase
  • Traj 3  θ₁₀ = -0.20 rad, θ₂₀ =  0.40 rad  — reversed, asymmetric
"""

import os

import matplotlib.pyplot as plt
import mujoco
import mujoco.rollout as rollout
import numpy as np
from absl import logging
from mujoco import sysid

logging.set_verbosity("INFO")
os.makedirs("outputs", exist_ok=True)

# ---------------------------------------------------------------------------
# Model
# Both rods hang *downward* — COM coordinates are negative z in each body
# frame.  The hinge axes are y-axis (planar motion).
# ---------------------------------------------------------------------------
DOUBLE_PENDULUM_XML = """\
<mujoco model="double_cart_pendulum">
  <option timestep="0.005" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>
  <worldbody>
    <body name="cart" pos="0 0 1.2">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <joint name="slider" type="slide" axis="1 0 0" damping="0.20"/>
      <geom type="box" size="0.15 0.08 0.05"/>
      <body name="pole1" pos="0 0 0">
        <inertial pos="0 0 -0.25" mass="0.40" diaginertia="0.003 0.003 0.0001"/>
        <joint name="hinge1" type="hinge" axis="0 1 0" damping="0.06"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.5" size="0.025"/>
        <body name="pole2" pos="0 0 -0.5">
          <inertial pos="0 0 -0.20" mass="0.25" diaginertia="0.001 0.001 0.0001"/>
          <joint name="hinge2" type="hinge" axis="0 1 0" damping="0.03"/>
          <geom type="capsule" fromto="0 0 0 0 0 -0.4" size="0.018"/>
        </body>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="force" joint="slider"/>
  </actuator>
  <sensor>
    <jointpos name="cart_pos" joint="slider"/>
    <jointpos name="angle1"   joint="hinge1"/>
    <jointpos name="angle2"   joint="hinge2"/>
    <jointvel name="cart_vel" joint="slider"/>
    <jointvel name="omega1"   joint="hinge1"/>
    <jointvel name="omega2"   joint="hinge2"/>
  </sensor>
</mujoco>
"""

# ---------------------------------------------------------------------------
# True model parameters  (the "real world")
# ---------------------------------------------------------------------------
TRUE_PARAMS: dict[str, float] = {
    "pole1_mass":     0.40,
    "pole2_mass":     0.25,
    "cart_damping":   0.20,
    "hinge1_damping": 0.06,
    "hinge2_damping": 0.03,
}

# Wrong model parameters  (the engineer's initial guess)
INIT_PARAMS: dict[str, float] = {
    "pole1_mass":     0.70,   # +75 %
    "pole2_mass":     0.45,   # +80 %
    "cart_damping":   0.42,   # +110 %
    "hinge1_damping": 0.12,   # +100 %
    "hinge2_damping": 0.06,   # +100 %
}

# Excitation design: covers sub-resonance, both modes, and super-resonance
# ω₁ ≈ 1.00 Hz,  ω₂ ≈ 1.11 Hz
_FREQS = [0.35, 0.80, 1.00, 1.15, 2.00]   # Hz
_AMPS  = [3.0,  2.5,  2.0,  2.0,  1.5]    # N

# Three initial conditions that excite different mode combinations
TRAJECTORIES = [
    {"theta1":  0.15, "theta2":  0.10, "seed": 0},  # small, in-phase
    {"theta1":  0.45, "theta2": -0.25, "seed": 1},  # large, out-of-phase
    {"theta1": -0.20, "theta2":  0.40, "seed": 2},  # reversed, asymmetric
]

DURATION = 2.0   # s — short keeps FD Jacobians accurate far from truth

# ---------------------------------------------------------------------------
# Data generation helpers
# ---------------------------------------------------------------------------
spec  = mujoco.MjSpec.from_string(DOUBLE_PENDULUM_XML)
model = spec.compile()

def make_ctrl(n_steps: int, dt: float, seed: int) -> np.ndarray:
    """Multi-sine force signal with random phases to decorrelate trajectories."""
    t   = np.arange(n_steps) * dt
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.0, 2 * np.pi, len(_FREQS))
    return sum(
        a * np.sin(2 * np.pi * f * t + p)
        for a, f, p in zip(_AMPS, _FREQS, phi)
    ).reshape(-1, 1)


def make_trajectory(
    spec: mujoco.MjSpec,
    theta1_0: float,
    theta2_0: float,
    duration: float,
    seed: int,
) -> tuple[sysid.TimeSeries, sysid.TimeSeries, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Roll out the true double-cart-pendulum from given initial angles.

    Returns
    -------
    ctrl_ts    : TimeSeries of control inputs
    sensor_ts  : TimeSeries of sensor measurements
    init_state : packed MuJoCo state vector
    raw_sensor : (T, 6) sensor array for plotting
    times      : sensor timestamps
    ctrl_arr   : (n_steps, 1) control array for comparison simulations
    """
    m  = spec.compile()
    d  = mujoco.MjData(m)
    dt = m.opt.timestep
    n  = int(duration / dt)

    ctrl = make_ctrl(n, dt, seed)
    t    = np.arange(n) * dt

    d.qpos[1] = theta1_0
    d.qpos[2] = theta2_0
    mujoco.mj_forward(m, d)
    init_state = sysid.create_initial_state(
        m, d.qpos.copy(), d.qvel.copy(), d.act.copy()
    )

    state, sensor = rollout.rollout(m, d, init_state, ctrl[:-1])
    state  = np.squeeze(state,  0)
    sensor = np.squeeze(sensor, 0)
    times  = state[:, 0]

    ctrl_ts   = sysid.TimeSeries(t, ctrl)
    sensor_ts = sysid.TimeSeries.from_names(times, sensor, m)
    return ctrl_ts, sensor_ts, init_state, sensor, times, ctrl


# ---------------------------------------------------------------------------
# Generate measurement data from the TRUE model
# ---------------------------------------------------------------------------
print("Generating measurement data from the TRUE model ...")
trajs = []
for cfg in TRAJECTORIES:
    result = make_trajectory(
        spec, cfg["theta1"], cfg["theta2"], DURATION, cfg["seed"]
    )
    trajs.append(result)
    print(f"  θ₁₀ = {cfg['theta1']:+.2f} rad, θ₂₀ = {cfg['theta2']:+.2f} rad "
          f": {len(result[4])} steps")

ctrl_ts_list   = [t[0] for t in trajs]
sensor_ts_list = [t[1] for t in trajs]
init_list      = [t[2] for t in trajs]
raw_list       = [t[3] for t in trajs]
times_list     = [t[4] for t in trajs]
ctrl_arr_list  = [t[5] for t in trajs]

# ---------------------------------------------------------------------------
# Parameter modifiers  (applied to MjSpec by the optimiser)
# ---------------------------------------------------------------------------
def mod_pole1_mass(spec: mujoco.MjSpec, param: sysid.Parameter) -> None:
    spec.body("pole1").mass       = param.value[0]


def mod_pole2_mass(spec: mujoco.MjSpec, param: sysid.Parameter) -> None:
    spec.body("pole2").mass       = param.value[0]


def mod_cart_damping(spec: mujoco.MjSpec, param: sysid.Parameter) -> None:
    spec.joint("slider").damping  = param.value[0]


def mod_hinge1_damping(spec: mujoco.MjSpec, param: sysid.Parameter) -> None:
    spec.joint("hinge1").damping  = param.value[0]


def mod_hinge2_damping(spec: mujoco.MjSpec, param: sysid.Parameter) -> None:
    spec.joint("hinge2").damping  = param.value[0]


# ---------------------------------------------------------------------------
# Parameter dict  (WRONG model — initial guesses)
# ---------------------------------------------------------------------------
_PARAM_SPEC: dict[str, tuple] = {
    # name               nominal                     lo      hi    modifier
    "pole1_mass":     (TRUE_PARAMS["pole1_mass"],     0.05,  2.00, mod_pole1_mass),
    "pole2_mass":     (TRUE_PARAMS["pole2_mass"],     0.05,  2.00, mod_pole2_mass),
    "cart_damping":   (TRUE_PARAMS["cart_damping"],   0.01,  3.00, mod_cart_damping),
    "hinge1_damping": (TRUE_PARAMS["hinge1_damping"], 0.001, 1.00, mod_hinge1_damping),
    "hinge2_damping": (TRUE_PARAMS["hinge2_damping"], 0.001, 1.00, mod_hinge2_damping),
}

parameters = sysid.ParameterDict()
for name, (nominal, lo, hi, modifier) in _PARAM_SPEC.items():
    parameters.add(sysid.Parameter(
        name, nominal=nominal, min_value=lo, max_value=hi, modifier=modifier,
    ))
    parameters[name].value[:] = INIT_PARAMS[name]

print(f"\n{'Parameter':<18} {'True':>8} {'Initial':>10}  {'Error':>8}")
print("─" * 50)
for name in TRUE_PARAMS:
    tv  = TRUE_PARAMS[name]
    iv  = INIT_PARAMS[name]
    err = (iv - tv) / tv * 100
    print(f"  {name:<16} {tv:>8.4f} {iv:>10.4f}  {err:>+7.1f} %")

# ---------------------------------------------------------------------------
# Optimise simultaneously over all three trajectories
# ---------------------------------------------------------------------------
traj_names = ["traj_small", "traj_large", "traj_asym"]

ms = sysid.ModelSequences(
    "double_cart_pendulum", spec,
    traj_names,
    init_list,
    ctrl_ts_list,
    sensor_ts_list,
)
residual_fn = sysid.build_residual_fn(models_sequences=[ms])

print("\nOptimising (WRONG model → TRUE model) ...")
opt_params, _ = sysid.optimize(
    initial_params=parameters,
    residual_fn=residual_fn,
    optimizer="mujoco",
    verbose=True,
)

# ---------------------------------------------------------------------------
# Results table
# ---------------------------------------------------------------------------
opt_vals: dict[str, float] = {n: opt_params[n].value[0] for n in TRUE_PARAMS}

print(f"\n{'Parameter':<18} {'True':>8} {'Initial':>10} {'Identified':>12} {'Error %':>9}")
print("─" * 62)
for name, tv in TRUE_PARAMS.items():
    iv  = INIT_PARAMS[name]
    ov  = opt_vals[name]
    err = abs(ov - tv) / tv * 100
    print(f"  {name:<16} {tv:>8.4f} {iv:>10.4f} {ov:>12.6f} {err:>8.3f} %")

# ---------------------------------------------------------------------------
# Comparison simulation (initial vs identified vs true)
# ---------------------------------------------------------------------------
def simulate(
    param_vals: dict[str, float],
    init_state: np.ndarray,
    ctrl_arr: np.ndarray,
) -> np.ndarray:
    """Rollout with given parameters; return sensor array."""
    s = mujoco.MjSpec.from_string(DOUBLE_PENDULUM_XML)
    s.body("pole1").mass       = param_vals["pole1_mass"]
    s.body("pole2").mass       = param_vals["pole2_mass"]
    s.joint("slider").damping  = param_vals["cart_damping"]
    s.joint("hinge1").damping  = param_vals["hinge1_damping"]
    s.joint("hinge2").damping  = param_vals["hinge2_damping"]
    m = s.compile()
    d = mujoco.MjData(m)
    _, sens = rollout.rollout(m, d, init_state, ctrl_arr[:-1])
    return np.squeeze(sens, 0)


# Use trajectory 2 (large, out-of-phase — most nonlinear) for plotting
idx_plot = 1
sens_init = simulate(INIT_PARAMS, init_list[idx_plot], ctrl_arr_list[idx_plot])
sens_opt  = simulate(opt_vals,    init_list[idx_plot], ctrl_arr_list[idx_plot])
raw       = raw_list[idx_plot]
times     = times_list[idx_plot]

# ---------------------------------------------------------------------------
# Figure 1: 6-channel sensor comparison (3 rows × 2 columns)
# ---------------------------------------------------------------------------
CH_LABELS = [
    "Cart position (m)",
    "Pole 1 angle  θ₁ (rad)",
    "Pole 2 angle  θ₂ (rad)",
    "Cart velocity (m/s)",
    "Pole 1 ang. vel.  ω₁ (rad/s)",
    "Pole 2 ang. vel.  ω₂ (rad/s)",
]

fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True)
for ax, ch, ylabel in zip(axes.flat, range(6), CH_LABELS):
    ax.plot(times, sens_init[:, ch], color="tomato",         ls="--", lw=1.4,
            label="Wrong model (initial)")
    ax.plot(times, sens_opt[:, ch],  color="steelblue",      ls="-",  lw=2.0,
            label="Identified model")
    ax.plot(times, raw[:, ch],       color="mediumseagreen", ls=":",  lw=1.4,
            label="True model (ground truth)")
    ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(alpha=0.3)
    if ch == 0:
        ax.legend(fontsize=7, loc="upper right")

for ax in axes[2]:
    ax.set_xlabel("Time (s)")

traj_cfg = TRAJECTORIES[idx_plot]
fig.suptitle(
    "Double Cart-Pendulum — Sim-to-Real Identification\n"
    f"Trajectory: θ₁₀ = {traj_cfg['theta1']:+.2f} rad,  "
    f"θ₂₀ = {traj_cfg['theta2']:+.2f} rad  (large, out-of-phase)\n"
    f"pole1_mass = {opt_vals['pole1_mass']:.4f} kg  |  "
    f"pole2_mass = {opt_vals['pole2_mass']:.4f} kg  |  "
    f"cart_damp = {opt_vals['cart_damping']:.4f}  |  "
    f"h1_damp = {opt_vals['hinge1_damping']:.4f}  |  "
    f"h2_damp = {opt_vals['hinge2_damping']:.4f}",
    fontsize=9,
)
plt.tight_layout()
plt.savefig("outputs/03_double_pendulum_sensors.png", dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# Figure 2: parameter bar chart
# ---------------------------------------------------------------------------
param_keys  = list(TRUE_PARAMS.keys())
param_units = ["kg", "kg", "N·s/m", "N·m·s/rad", "N·m·s/rad"]
x_pos       = np.arange(len(param_keys))
bar_width   = 0.25

fig2, ax2 = plt.subplots(figsize=(10, 4))
ax2.bar(x_pos - bar_width, [INIT_PARAMS[n] for n in param_keys], bar_width,
        label="Wrong model (initial)", color="tomato",         alpha=0.85)
ax2.bar(x_pos,              [opt_vals[n]    for n in param_keys], bar_width,
        label="Identified",            color="steelblue",      alpha=0.85)
ax2.bar(x_pos + bar_width,  [TRUE_PARAMS[n] for n in param_keys], bar_width,
        label="True (ground truth)",   color="mediumseagreen", alpha=0.85)

ax2.set_xticks(x_pos)
ax2.set_xticklabels([
    f"{k}\n({u})" for k, u in zip(param_keys, param_units)
], fontsize=8)
ax2.set_title("Double Cart-Pendulum — Parameter Recovery (Wrong → Identified → True)")
ax2.set_ylabel("Value")
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("outputs/03_double_pendulum_params.png", dpi=120)
plt.show()

print("\nSaved: outputs/03_double_pendulum_sensors.png")
print("Saved: outputs/03_double_pendulum_params.png")
