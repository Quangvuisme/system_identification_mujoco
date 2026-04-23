"""System Identification — 2-DOF Cart-Pendulum (Nonlinear)
==========================================================
Identifies three physical parameters of a cart carrying a hanging pendulum
from multi-sine force excitation data.

System
------
The cart-pendulum (pendulum hanging *below* the pivot) is a stable, 2-DOF
nonlinear system.  Equations of motion (small-angle linearisation shown for
reference; full nonlinear model is used in simulation):

  (M + m) x'' + b_c x' - m l cosθ · θ'' + m l sinθ · θ'^2 = F
  (I + ml²) θ'' + b_p θ' - mgl sinθ - ml cosθ · x''        = 0

where
  M   = 1.0 kg   — cart mass (known)
  m   = pole mass (to identify)
  l   = 0.3 m    — distance from hinge to pole COM (known)
  b_c = cart joint damping (to identify)
  b_p = hinge damping (to identify)
  I   = moment of inertia of pole about its COM (from XML)

Pendulum natural frequency (linearised):
  ω₀ = √(g / l) = √(9.81 / 0.3) ≈ 5.72 rad/s  ≈ 0.91 Hz

Parameters to identify
----------------------
  pole_mass    [kg]         true: 0.50   init: 0.85  (+70 %)
  cart_damping [N·s/m]      true: 0.30   init: 0.55  (+83 %)
  pole_damping [N·m·s/rad]  true: 0.08   init: 0.18  (+125 %)

Strategy
--------
Two independent trajectories with different initial pole angles (0.15 rad
and 0.55 rad) are generated from the true model.  The optimiser minimises
the sum of squared sensor residuals over both trajectories simultaneously,
which jointly constrains all three parameters.

Short trajectories (2 s) are used to keep the finite-difference Jacobians
well-conditioned even when the initial parameter guess is far from truth.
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
# Pole hangs downward (geom fromto 0→−0.6 m); equilibrium θ = 0 is stable.
# ---------------------------------------------------------------------------
CART_PENDULUM_XML = """\
<mujoco model="cart_pendulum">
  <option timestep="0.005" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>
  <worldbody>
    <body name="cart" pos="0 0 0.8">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <joint name="slider" type="slide" axis="1 0 0" damping="0.30"/>
      <geom type="box" size="0.15 0.08 0.05"/>
      <body name="pole" pos="0 0 0">
        <inertial pos="0 0 -0.3" mass="0.5" diaginertia="0.001 0.001 0.0001"/>
        <joint name="hinge" type="hinge" axis="0 1 0" damping="0.08"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.6" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="force" joint="slider"/>
  </actuator>
  <sensor>
    <jointpos name="cart_pos"   joint="slider"/>
    <jointpos name="pole_angle" joint="hinge"/>
    <jointvel name="cart_vel"   joint="slider"/>
    <jointvel name="pole_vel"   joint="hinge"/>
  </sensor>
</mujoco>
"""

TRUE_PARAMS: dict[str, float] = {
    "pole_mass":    0.50,
    "cart_damping": 0.30,
    "pole_damping": 0.08,
}

INIT_PARAMS: dict[str, float] = {
    "pole_mass":    0.85,   # +70 % over-estimate
    "cart_damping": 0.55,   # +83 % over-estimate
    "pole_damping": 0.18,   # +125 % over-estimate
}

# Excitation design: frequencies below, at, and above ω₀ ≈ 0.91 Hz
_FREQS  = [0.40, 0.91, 2.10]   # [Hz] — covers sub-, at-, super-resonance
_AMPS   = [3.5,  2.5,  1.5]    # [N]
DURATION = 2.0                  # [s] — short keeps FD Jacobians well-conditioned

# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------
def make_trajectory(
    spec: mujoco.MjSpec,
    theta0: float,
    duration: float = DURATION,
    seed: int = 0,
) -> tuple[sysid.TimeSeries, sysid.TimeSeries, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Roll out the true cart-pendulum from initial pole angle *theta0*.

    A multi-sine force profile is applied to the cart.  Random phases
    decorrelate the two trajectories.

    Returns
    -------
    ctrl_ts    : TimeSeries  — control inputs (shape: n_steps × 1)
    sensor_ts  : TimeSeries  — sensor measurements
    init_state : ndarray     — packed MuJoCo state vector
    raw_sensor : ndarray     — (n_steps-1, 4) sensor array for plotting
    times      : ndarray     — sensor timestamps
    ctrl_arr   : ndarray     — (n_steps, 1) control array for comparison sims
    """
    model = spec.compile()
    data  = mujoco.MjData(model)
    dt    = model.opt.timestep
    n     = int(duration / dt)
    t     = np.arange(n) * dt

    rng    = np.random.default_rng(seed)
    phases = rng.uniform(0.0, 2 * np.pi, len(_FREQS))
    ctrl   = sum(
        a * np.sin(2 * np.pi * f * t + phi)
        for a, f, phi in zip(_AMPS, _FREQS, phases)
    ).reshape(-1, 1)

    data.qpos[1] = theta0
    mujoco.mj_forward(model, data)
    init_state = sysid.create_initial_state(
        model, data.qpos.copy(), data.qvel.copy(), data.act.copy()
    )

    state, sensor = rollout.rollout(model, data, init_state, ctrl[:-1])
    state  = np.squeeze(state,  0)
    sensor = np.squeeze(sensor, 0)
    times  = state[:, 0]

    ctrl_ts   = sysid.TimeSeries(t, ctrl)
    sensor_ts = sysid.TimeSeries.from_names(times, sensor, model)
    return ctrl_ts, sensor_ts, init_state, sensor, times, ctrl


spec = mujoco.MjSpec.from_string(CART_PENDULUM_XML)

print("Generating measurement data ...")
ctrl_ts1, sens_ts1, init1, raw1, times1, ctrl_arr1 = make_trajectory(
    spec, theta0=0.15, seed=0
)
ctrl_ts2, sens_ts2, init2, raw2, times2, ctrl_arr2 = make_trajectory(
    spec, theta0=0.55, seed=1
)
print(f"  Trajectory 1  θ₀ = 0.15 rad : {len(times1)} steps")
print(f"  Trajectory 2  θ₀ = 0.55 rad : {len(times2)} steps")

# ---------------------------------------------------------------------------
# Parameter modifiers
# ---------------------------------------------------------------------------
def mod_pole_mass(spec: mujoco.MjSpec, param: sysid.Parameter) -> None:
    spec.body("pole").mass       = param.value[0]


def mod_cart_damping(spec: mujoco.MjSpec, param: sysid.Parameter) -> None:
    spec.joint("slider").damping = param.value[0]


def mod_pole_damping(spec: mujoco.MjSpec, param: sysid.Parameter) -> None:
    spec.joint("hinge").damping  = param.value[0]


# ---------------------------------------------------------------------------
# Parameter dict
# ---------------------------------------------------------------------------
_PARAM_SPEC: dict[str, tuple] = {
    # name            nominal                   lo     hi    modifier
    "pole_mass":    (TRUE_PARAMS["pole_mass"],   0.05, 2.00, mod_pole_mass),
    "cart_damping": (TRUE_PARAMS["cart_damping"],0.01, 3.00, mod_cart_damping),
    "pole_damping": (TRUE_PARAMS["pole_damping"],0.001, 1.00, mod_pole_damping),
}

parameters = sysid.ParameterDict()
for name, (nominal, lo, hi, modifier) in _PARAM_SPEC.items():
    parameters.add(sysid.Parameter(
        name, nominal=nominal, min_value=lo, max_value=hi, modifier=modifier,
    ))
    parameters[name].value[:] = INIT_PARAMS[name]

print("\nInitial parameter vector :", parameters.as_vector())
print("True parameter vector    :", list(TRUE_PARAMS.values()))

# ---------------------------------------------------------------------------
# Optimise over both trajectories simultaneously
# ---------------------------------------------------------------------------
ms = sysid.ModelSequences(
    "cart_pendulum", spec,
    ["traj_small", "traj_large"],
    [init1,     init2],
    [ctrl_ts1,  ctrl_ts2],
    [sens_ts1,  sens_ts2],
)
residual_fn = sysid.build_residual_fn(models_sequences=[ms])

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

print(f"\n{'Parameter':<16} {'Initial':>10} {'Identified':>12} {'True':>8} {'Error %':>9}")
print("─" * 59)
for name, tv in TRUE_PARAMS.items():
    iv  = INIT_PARAMS[name]
    ov  = opt_vals[name]
    err = abs(ov - tv) / tv * 100
    print(f"  {name:<14} {iv:>10.4f} {ov:>12.6f} {tv:>8.4f} {err:>8.2f} %")

# ---------------------------------------------------------------------------
# Reproduce trajectories with initial and identified parameters
# ---------------------------------------------------------------------------
def simulate(
    param_vals: dict[str, float],
    init_state: np.ndarray,
    ctrl_arr: np.ndarray,
) -> np.ndarray:
    """Return sensor array for given parameters rolled out from *init_state*."""
    s = mujoco.MjSpec.from_string(CART_PENDULUM_XML)
    s.body("pole").mass        = param_vals["pole_mass"]
    s.joint("slider").damping  = param_vals["cart_damping"]
    s.joint("hinge").damping   = param_vals["pole_damping"]
    m = s.compile()
    d = mujoco.MjData(m)
    _, sens = rollout.rollout(m, d, init_state, ctrl_arr[:-1])
    return np.squeeze(sens, 0)


# Use trajectory 2 (large angle — more nonlinear) for the comparison plot
sens_init2 = simulate(INIT_PARAMS, init2, ctrl_arr2)
sens_opt2  = simulate(opt_vals,    init2, ctrl_arr2)

# ---------------------------------------------------------------------------
# Figure 1: 4-panel sensor comparison (trajectory 2)
# ---------------------------------------------------------------------------
CH_LABELS = [
    "Cart position (m)",
    "Pole angle (rad)",
    "Cart velocity (m/s)",
    "Pole angular vel. (rad/s)",
]

fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
for ax, ch, ylabel in zip(axes.flat, range(4), CH_LABELS):
    ax.plot(times2, sens_init2[:, ch], color="tomato",         ls="--", lw=1.5,
            label="Initial")
    ax.plot(times2, sens_opt2[:, ch],  color="steelblue",      ls="-",  lw=2.0,
            label="Identified")
    ax.plot(times2, raw2[:, ch],       color="mediumseagreen", ls=":",  lw=1.5,
            label="True")
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(alpha=0.3)
    if ch == 0:
        ax.legend(fontsize=8)

for ax in axes[1]:
    ax.set_xlabel("Time (s)")

fig.suptitle(
    "Cart-Pendulum System Identification — Sensor Comparison  (θ₀ = 0.55 rad)\n"
    f"pole_mass = {opt_vals['pole_mass']:.4f} kg  |  "
    f"cart_damping = {opt_vals['cart_damping']:.4f} N·s/m  |  "
    f"pole_damping = {opt_vals['pole_damping']:.4f} N·m·s/rad",
    fontsize=10,
)
plt.tight_layout()
plt.savefig("outputs/02_cart_pendulum_sensors.png", dpi=120)
plt.show()

# ---------------------------------------------------------------------------
# Figure 2: parameter bar chart
# ---------------------------------------------------------------------------
param_keys   = list(TRUE_PARAMS.keys())
x_pos        = np.arange(len(param_keys))
bar_width    = 0.25

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.bar(x_pos - bar_width, [INIT_PARAMS[n] for n in param_keys], bar_width,
        label="Initial guess",  color="tomato",         alpha=0.85)
ax2.bar(x_pos,              [opt_vals[n]    for n in param_keys], bar_width,
        label="Identified",     color="steelblue",      alpha=0.85)
ax2.bar(x_pos + bar_width,  [TRUE_PARAMS[n] for n in param_keys], bar_width,
        label="True",           color="mediumseagreen", alpha=0.85)

ax2.set_xticks(x_pos)
ax2.set_xticklabels([
    "pole_mass\n(kg)",
    "cart_damping\n(N·s/m)",
    "pole_damping\n(N·m·s/rad)",
])
ax2.set_title("Parameter Recovery — Cart-Pendulum System Identification")
ax2.set_ylabel("Value")
ax2.legend()
ax2.grid(alpha=0.3, axis="y")
plt.tight_layout()
plt.savefig("outputs/02_cart_pendulum_params.png", dpi=120)
plt.show()

print("\nSaved: outputs/02_cart_pendulum_sensors.png")
print("Saved: outputs/02_cart_pendulum_params.png")
