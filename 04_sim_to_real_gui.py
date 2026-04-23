#!/usr/bin/env python3
"""
04_sim_to_real_gui.py  —  Sim-to-Real System Identification Pipeline
=====================================================================

Mirrors the full real-world workflow:

  TRUE MODEL    — the physical hardware.  Exposed ONLY via a step-by-step
                  black-box interface: reset() / step() / read sensors.
                  Internal parameters are hidden (like a real robot).

  WRONG MODEL   — the engineer's initial simulation.  Same kinematic
                  structure as the true model; parameter values are wrong
                  (manufacturing tolerances, rough analytical estimates).

  IDENTIFIED    — wrong model after sysid.  Parameters tuned so that its
                  simulated trajectories match the real-world recordings.

Pipeline
--------
  STEP 1  Real-world data collection   │  MuJoCo viewer  (green pendulum)
  STEP 2  Wrong model vs measurements  │  matplotlib
  STEP 3  System identification        │  console + sysid optimizer
  STEP 4  Identified model comparison  │  matplotlib
  STEP 5  Live 3-way comparison        │  MuJoCo viewer  (green | red | blue)

Key design choice
-----------------
Data is collected by calling env.step() one timestep at a time — identical
to what you would do with real hardware via an SDK or ROS interface.
mujoco.rollout is NOT used for data collection; it is only used later for
running the forward simulations needed by the sysid optimizer itself.

True model parameters (hidden from the engineer)
  pole_mass    = 0.50 kg
  cart_damping = 0.30 N·s/m
  pole_damping = 0.08 N·m·s/rad

Engineer's initial (wrong) estimates
  pole_mass    = 0.80 kg         (+60 %)
  cart_damping = 0.60 N·s/m      (+100 %)
  pole_damping = 0.20 N·m·s/rad  (+150 %)
"""

import argparse
import os
import time

import mujoco
import mujoco.viewer
import mujoco.rollout as rollout
import numpy as np
import matplotlib.pyplot as plt
from absl import logging
from mujoco import sysid

logging.set_verbosity("INFO")
os.makedirs("outputs", exist_ok=True)

# ─── Configuration ────────────────────────────────────────────────────────────

TRUE_PARAMS: dict[str, float] = {
    "pole_mass":    0.50,
    "cart_damping": 0.30,
    "pole_damping": 0.08,
}

INIT_PARAMS: dict[str, float] = {
    "pole_mass":    0.80,   # +60 %
    "cart_damping": 0.60,   # +100 %
    "pole_damping": 0.20,   # +150 %
}

DT       = 0.005   # simulation timestep [s]
DURATION = 2.0     # trajectory duration  [s]

# Excitation design: sub-resonance, at-resonance (ω₀ ≈ 0.91 Hz), super-resonance
_FREQS = [0.40, 0.91, 2.10]   # Hz
_AMPS  = [3.5,  2.5,  1.5]    # N

# Three trajectories — required to jointly constrain all three parameters
TRAJ_CONFIGS = [
    {"theta0":  0.15, "seed": 0},
    {"theta0":  0.45, "seed": 1},
    {"theta0": -0.25, "seed": 2},
]

BANNER = "═" * 66

# ─── Runtime flags ───────────────────────────────────────────────────────────
_parser = argparse.ArgumentParser(description="Sim-to-Real SysID Pipeline")
_parser.add_argument(
    "--realtime", action="store_true",
    help=(
        "Pace STEP 1 data collection and STEP 5 viewer to actual wall-clock "
        "speed so the GUI renders at real physical speed (1× time)."
    ),
)
ARGS = _parser.parse_args()

if ARGS.realtime:
    print("  [realtime mode ON]  simulation will run at 1× wall-clock speed")

# ─── XML builders ─────────────────────────────────────────────────────────────

def _cartpole_xml(
    pole_mass:    float,
    cart_damping: float,
    pole_damping: float,
    rgba: str = "0.55 0.55 0.55 1.0",
) -> str:
    """Parameterised cart-pendulum XML (pendulum hangs downward — stable)."""
    return f"""\
<mujoco model="cartpole">
  <option timestep="{DT}" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>
  <visual>
    <headlight ambient="0.4 0.4 0.4" diffuse="0.6 0.6 0.6"/>
  </visual>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom type="plane" size="5 5 0.1" pos="0 0 0" rgba="0.85 0.85 0.85 1"/>
    <body name="cart" pos="0 0 0.8">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <joint name="slider" type="slide" axis="1 0 0" damping="{cart_damping}"/>
      <geom type="box" size="0.15 0.08 0.05" rgba="{rgba}"/>
      <body name="pole" pos="0 0 0">
        <inertial pos="0 0 -0.3" mass="{pole_mass}"
                  diaginertia="0.001 0.001 0.0001"/>
        <joint name="hinge" type="hinge" axis="0 1 0" damping="{pole_damping}"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.6" size="0.02" rgba="{rgba}"/>
        <geom type="sphere"  size="0.035" pos="0 0 -0.6"          rgba="{rgba}"/>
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
</mujoco>"""


def _combined_xml(
    params_list: list[dict[str, float]],
    rgba_list:   list[str],
    y_offsets:   list[float],
) -> str:
    """N cart-pendulums in one model, separated along the y-axis.

    All carts share the same x-axis slider but start at different y positions,
    so they appear side by side in the viewer.
    """
    bodies = actuators = sensors = ""
    for i, (p, rgba, y) in enumerate(zip(params_list, rgba_list, y_offsets)):
        n = i + 1
        bodies += f"""
    <light pos="0 {y:.2f} 3" dir="0 0 -1" diffuse="0.7 0.7 0.7"/>
    <body name="cart{n}" pos="0 {y:.2f} 0.8">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.05 0.05 0.05"/>
      <joint name="slider{n}" type="slide" axis="1 0 0"
             damping="{p['cart_damping']}"/>
      <geom type="box" size="0.15 0.08 0.05" rgba="{rgba}"/>
      <body name="pole{n}" pos="0 0 0">
        <inertial pos="0 0 -0.3" mass="{p['pole_mass']}"
                  diaginertia="0.001 0.001 0.0001"/>
        <joint name="hinge{n}" type="hinge" axis="0 1 0"
               damping="{p['pole_damping']}"/>
        <geom type="capsule" fromto="0 0 0 0 0 -0.6" size="0.02" rgba="{rgba}"/>
        <geom type="sphere"  size="0.035" pos="0 0 -0.6"          rgba="{rgba}"/>
      </body>
    </body>"""
        actuators += f'\n    <motor name="force{n}" joint="slider{n}"/>'
        sensors   += f'\n    <jointpos name="pos{n}" joint="slider{n}"/>'
        sensors   += f'\n    <jointpos name="ang{n}" joint="hinge{n}"/>'

    return f"""\
<mujoco model="comparison">
  <option timestep="{DT}" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>
  <visual>
    <headlight ambient="0.3 0.3 0.3" diffuse="0.5 0.5 0.5"/>
  </visual>
  <worldbody>
    <geom type="plane" size="8 8 0.1" pos="0 0 0" rgba="0.85 0.85 0.85 1"/>
{bodies}
  </worldbody>
  <actuator>{actuators}
  </actuator>
  <sensor>{sensors}
  </sensor>
</mujoco>"""


# ─── Real-world environment (black-box hardware interface) ────────────────────

class RealEnvironment:
    """Step-by-step black-box interface to the physical world.

    Public interface — identical to what you would use with real hardware:

      reset(qpos)   — move robot to a known initial joint configuration
      step(u)       — apply force [N], advance one timestep, return sensors
      sensor_names  — ordered list of sensor channel names

    Internal model parameters (masses, damping) are NOT accessible.
    The only information available is what comes out of the sensors.
    """

    def __init__(self, params: dict[str, float]) -> None:
        xml          = _cartpole_xml(**params, rgba="0.2 0.8 0.2 1.0")
        self._model  = mujoco.MjModel.from_xml_string(xml)
        self._data   = mujoco.MjData(self._model)
        self.dt           = self._model.opt.timestep
        self.nsensor      = self._model.nsensor
        self.sensor_names = [
            self._model.sensor(i).name for i in range(self._model.nsensor)
        ]

    def reset(self, qpos: np.ndarray) -> None:
        """Reset joint positions; velocities zeroed."""
        mujoco.mj_resetData(self._model, self._data)
        self._data.qpos[:len(qpos)] = qpos
        mujoco.mj_forward(self._model, self._data)

    def step(self, u: float) -> np.ndarray:
        """Apply control u [N], advance one timestep, return sensor readings."""
        self._data.ctrl[0] = float(u)
        mujoco.mj_step(self._model, self._data)
        return self._data.sensordata.copy()

    def initial_state(self) -> np.ndarray:
        """Packed (qpos, qvel, act) — observable from encoders on real hardware."""
        return sysid.create_initial_state(
            self._model,
            self._data.qpos.copy(),
            self._data.qvel.copy(),
            self._data.act.copy(),
        )

    def make_sensor_timeseries(
        self, times: np.ndarray, sensors: np.ndarray
    ) -> sysid.TimeSeries:
        """Wrap recorded sensor data into a sysid-compatible TimeSeries."""
        return sysid.TimeSeries.from_names(times, sensors, self._model)

    def viewer_refs(self) -> tuple:
        """Return (model, data) for the passive viewer — no parameter access."""
        return self._model, self._data


# ─── Helpers ──────────────────────────────────────────────────────────────────

def make_ctrl(n_steps: int, seed: int) -> np.ndarray:
    """Multi-sine force excitation covering pendulum resonance ≈ 0.91 Hz."""
    t   = np.arange(n_steps) * DT
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.0, 2 * np.pi, len(_FREQS))
    return sum(
        a * np.sin(2 * np.pi * f * t + p)
        for a, f, p in zip(_AMPS, _FREQS, phi)
    )


def rollout_model(
    params: dict[str, float],
    init_state: np.ndarray,
    ctrl: np.ndarray,
    rgba: str = "0.6 0.6 0.6 1.0",
) -> np.ndarray:
    """Forward-simulate a model with given params; return sensor array (T, 4)."""
    xml  = _cartpole_xml(**params, rgba=rgba)
    m    = mujoco.MjModel.from_xml_string(xml)
    d    = mujoco.MjData(m)
    _, s = rollout.rollout(m, d, init_state, ctrl[:-1].reshape(-1, 1))
    return np.squeeze(s, 0)


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def _joint_qposadr(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return model.jnt_qposadr[jid]


def _joint_dofadr(model: mujoco.MjModel, name: str) -> int:
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    return model.jnt_dofadr[jid]


def sensor_comparison_figure(
    times:       np.ndarray,
    sens_wrong:  np.ndarray,
    sens_opt:    np.ndarray,
    sens_true:   np.ndarray,
    rmse_wrong:  float,
    rmse_opt:    float,
    theta0:      float,
    save_path:   str,
) -> None:
    CH_LABELS = [
        "Cart position (m)",
        "Pole angle (rad)",
        "Cart velocity (m/s)",
        "Pole ang. vel. (rad/s)",
    ]
    improvement = (1.0 - rmse_opt / rmse_wrong) * 100

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for ax, ch, label in zip(axes.flat, range(4), CH_LABELS):
        ax.plot(times, sens_wrong[:, ch], color="tomato",         ls="--", lw=1.5,
                label=f"Wrong model  (RMSE = {rmse_wrong:.4f})")
        ax.plot(times, sens_opt[:, ch],   color="steelblue",      ls="-",  lw=2.0,
                label=f"Identified   (RMSE = {rmse_opt:.6f})")
        ax.plot(times, sens_true[:, ch],  color="mediumseagreen", ls=":",  lw=1.5,
                label="Real world (ground truth)")
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3)
        if ch == 0:
            ax.legend(fontsize=8)

    for ax in axes[1]:
        ax.set_xlabel("Time (s)")

    fig.suptitle(
        f"Sim-to-Real Identification — Cart-Pendulum  (θ₀ = {theta0:+.2f} rad)\n"
        f"RMSE: {rmse_wrong:.4f}  →  {rmse_opt:.6f}   ({improvement:.1f} % reduction)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.show()


def parameter_bar_figure(
    opt_vals:  dict[str, float],
    save_path: str,
) -> None:
    keys   = list(TRUE_PARAMS.keys())
    units  = ["kg", "N·s/m", "N·m·s/rad"]
    x      = np.arange(len(keys))
    w      = 0.25

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(x - w, [INIT_PARAMS[k] for k in keys], w,
           label="Wrong model (initial)",  color="tomato",         alpha=0.85)
    ax.bar(x,     [opt_vals[k]    for k in keys], w,
           label="Identified",             color="steelblue",      alpha=0.85)
    ax.bar(x + w, [TRUE_PARAMS[k] for k in keys], w,
           label="True (ground truth)",    color="mediumseagreen", alpha=0.85)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n({u})" for k, u in zip(keys, units)], fontsize=9)
    ax.set_title("Sim-to-Real — Parameter Recovery")
    ax.set_ylabel("Value")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1  —  Real-world data collection  (MuJoCo viewer — green)
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{BANNER}")
print("STEP 1  │  REAL WORLD DATA COLLECTION  [MuJoCo viewer — green]")
print(f"        │  {len(TRAJ_CONFIGS)} trajectories × {DURATION:.1f} s")
print("        │  Interface: RealEnvironment.step()  (no parameter access)")
print(BANNER)

env     = RealEnvironment(TRUE_PARAMS)
n_steps = int(DURATION / env.dt)
collected: list = []

real_model, real_data = env.viewer_refs()

with mujoco.viewer.launch_passive(real_model, real_data) as viewer:
    viewer.cam.distance  = 3.2
    viewer.cam.elevation = -18
    viewer.cam.azimuth   = 90

    for k, cfg in enumerate(TRAJ_CONFIGS):
        theta0 = cfg["theta0"]
        ctrl   = make_ctrl(n_steps, cfg["seed"])

        env.reset(np.array([0.0, theta0]))
        init_state = env.initial_state()

        sensors: list[np.ndarray] = []
        print(f"  [{k+1}/{len(TRAJ_CONFIGS)}]  θ₀ = {theta0:+.2f} rad  ...",
              end=" ", flush=True)

        t0_wall = time.perf_counter()
        for i in range(n_steps - 1):
            s = env.step(ctrl[i])
            sensors.append(s)
            if ARGS.realtime:
                # pace to wall-clock: sleep the remainder of this timestep
                t_target = (i + 1) * env.dt
                t_sleep  = t_target - (time.perf_counter() - t0_wall)
                if t_sleep > 0.0:
                    time.sleep(t_sleep)
            if i % 5 == 0:       # render at ~40 Hz
                viewer.sync()

        times_k     = (np.arange(len(sensors)) + 1) * env.dt
        ctrl_ts_k   = sysid.TimeSeries(
            np.arange(n_steps) * env.dt, ctrl.reshape(-1, 1)
        )
        sensor_ts_k = env.make_sensor_timeseries(times_k, np.array(sensors))

        collected.append((
            ctrl_ts_k, sensor_ts_k, init_state,
            np.array(sensors), times_k, ctrl,
        ))
        print(f"{len(times_k)} steps recorded.")
        time.sleep(1.0)   # pause so viewer shows the settled final state

print(f"\n  ✓  Data collection complete.\n")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 2  —  Wrong model vs measurements  (matplotlib)
# ══════════════════════════════════════════════════════════════════════════════
print(f"{BANNER}")
print("STEP 2  │  WRONG MODEL  vs  REAL MEASUREMENTS  [matplotlib]")
print(f"        │  Red = wrong model prediction  |  Green = real sensor data")
print(BANNER)

PLOT_IDX = 1   # trajectory 2: largest angle, most nonlinear dynamics
_, _, init_p, raw_p, times_p, ctrl_p = collected[PLOT_IDX]

sens_wrong = rollout_model(INIT_PARAMS, init_p, ctrl_p, rgba="1.0 0.2 0.2 1.0")
rmse_wrong = rmse(sens_wrong, raw_p)
print(f"  RMSE (wrong model) : {rmse_wrong:.4f}\n")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 3  —  System identification  (sysid optimizer)
# ══════════════════════════════════════════════════════════════════════════════
print(f"{BANNER}")
print("STEP 3  │  SYSTEM IDENTIFICATION")
print("        │  Optimising WRONG model parameters to match real measurements")
print(f"        │  Using all {len(TRAJ_CONFIGS)} recorded trajectories simultaneously")
print(f"{BANNER}\n")

wrong_spec = mujoco.MjSpec.from_string(
    _cartpole_xml(**INIT_PARAMS, rgba="1.0 0.2 0.2 1.0")
)

def _mod_pole_mass(s: mujoco.MjSpec, p: sysid.Parameter) -> None:
    s.body("pole").mass        = p.value[0]

def _mod_cart_damp(s: mujoco.MjSpec, p: sysid.Parameter) -> None:
    s.joint("slider").damping  = p.value[0]

def _mod_pole_damp(s: mujoco.MjSpec, p: sysid.Parameter) -> None:
    s.joint("hinge").damping   = p.value[0]

_PARAM_SPEC = {
    "pole_mass":    (TRUE_PARAMS["pole_mass"],    0.05, 2.0,  _mod_pole_mass),
    "cart_damping": (TRUE_PARAMS["cart_damping"], 0.01, 3.0,  _mod_cart_damp),
    "pole_damping": (TRUE_PARAMS["pole_damping"], 0.001, 1.0, _mod_pole_damp),
}

parameters = sysid.ParameterDict()
for name, (nominal, lo, hi, modifier) in _PARAM_SPEC.items():
    parameters.add(sysid.Parameter(
        name, nominal=nominal, min_value=lo, max_value=hi, modifier=modifier,
    ))
    parameters[name].value[:] = INIT_PARAMS[name]

ms = sysid.ModelSequences(
    "cartpole", wrong_spec,
    [f"traj_{k}" for k in range(len(collected))],
    [c[2] for c in collected],
    [c[0] for c in collected],
    [c[1] for c in collected],
)
residual_fn = sysid.build_residual_fn(models_sequences=[ms])

opt_params, _ = sysid.optimize(
    initial_params=parameters,
    residual_fn=residual_fn,
    optimizer="mujoco",
    verbose=True,
)

opt_vals: dict[str, float] = {n: opt_params[n].value[0] for n in TRUE_PARAMS}

print(f"\n{'Parameter':<16} {'True':>8} {'Initial':>10} {'Identified':>12} {'Error %':>9}")
print("─" * 59)
for name, tv in TRUE_PARAMS.items():
    iv  = INIT_PARAMS[name]
    ov  = opt_vals[name]
    err = abs(ov - tv) / tv * 100
    print(f"  {name:<14} {tv:>8.4f} {iv:>10.4f} {ov:>12.6f} {err:>8.3f} %")

# ══════════════════════════════════════════════════════════════════════════════
# STEP 4  —  Sensor comparison figure  (matplotlib)
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{BANNER}")
print("STEP 4  │  IDENTIFIED MODEL  vs  REAL MEASUREMENTS  [matplotlib]")
print(BANNER)

sens_opt  = rollout_model(opt_vals, init_p, ctrl_p, rgba="0.2 0.4 1.0 1.0")
rmse_opt  = rmse(sens_opt, raw_p)
improvement = (1.0 - rmse_opt / rmse_wrong) * 100

print(f"  RMSE wrong      : {rmse_wrong:.4f}")
print(f"  RMSE identified : {rmse_opt:.8f}")
print(f"  Improvement     : {improvement:.1f} %\n")

theta0_plot = TRAJ_CONFIGS[PLOT_IDX]["theta0"]
sensor_comparison_figure(
    times_p, sens_wrong, sens_opt, raw_p,
    rmse_wrong, rmse_opt, theta0_plot,
    save_path="outputs/04_sim_to_real_sensors.png",
)
parameter_bar_figure(
    opt_vals,
    save_path="outputs/04_sim_to_real_params.png",
)

# ══════════════════════════════════════════════════════════════════════════════
# STEP 5  —  Live 3-way comparison viewer  (MuJoCo viewer)
# ══════════════════════════════════════════════════════════════════════════════
print(f"{BANNER}")
print("STEP 5  │  LIVE 3-WAY COMPARISON VIEWER  [MuJoCo viewer]")
print("        │  y = -1.2 m  ·  GREEN   = True model   (ground truth)")
print("        │  y =  0.0 m  ·  RED     = Wrong model  (before sysid)")
print("        │  y = +1.2 m  ·  BLUE    = Identified   (after sysid)")
print("        │  All three are driven with the same force signal.")
print("        │  Close the viewer window to exit.")
print(BANNER)

# Build combined model with three cart-pendulums side by side
params_3 = [TRUE_PARAMS, INIT_PARAMS, opt_vals]
rgba_3   = ["0.2 0.8 0.2 1.0", "1.0 0.2 0.2 1.0", "0.2 0.4 1.0 1.0"]
y_3      = [-1.2, 0.0, 1.2]

comp_model = mujoco.MjModel.from_xml_string(_combined_xml(params_3, rgba_3, y_3))
comp_data  = mujoco.MjData(comp_model)

# Precompute qpos / qvel addresses in the combined model
cart_qa = [_joint_qposadr(comp_model, f"slider{n}") for n in range(1, 4)]
pole_qa = [_joint_qposadr(comp_model, f"hinge{n}")  for n in range(1, 4)]
cart_va = [_joint_dofadr(comp_model,  f"slider{n}") for n in range(1, 4)]
pole_va = [_joint_dofadr(comp_model,  f"hinge{n}")  for n in range(1, 4)]

# Three individual models stepped in lock-step
ind_models = [
    mujoco.MjModel.from_xml_string(_cartpole_xml(**p, rgba=r))
    for p, r in zip(params_3, rgba_3)
]
ind_datas = [mujoco.MjData(m) for m in ind_models]

# Initial condition: moderate angle so differences are visible
theta0_demo = 0.35
for m, d in zip(ind_models, ind_datas):
    mujoco.mj_resetData(m, d)
    d.qpos[1] = theta0_demo
    mujoco.mj_forward(m, d)

# Seed combined model
for j in range(3):
    comp_data.qpos[cart_qa[j]] = 0.0
    comp_data.qpos[pole_qa[j]] = theta0_demo
    comp_data.qvel[cart_va[j]] = 0.0
    comp_data.qvel[pole_va[j]] = 0.0
mujoco.mj_forward(comp_model, comp_data)

# Looping demo control (6 s, then repeats)
N_DEMO    = int(6.0 / DT)
ctrl_demo = make_ctrl(N_DEMO, seed=42)

with mujoco.viewer.launch_passive(comp_model, comp_data) as viewer:
    viewer.cam.lookat   = np.array([0.0, 0.0, 0.8])
    viewer.cam.distance = 5.8
    viewer.cam.elevation = -15
    viewer.cam.azimuth   = 90

    loop_step  = 0   # position within the current demo loop [0, N_DEMO)
    total_step = 0   # monotonically increasing (for sync cadence)
    t0_wall    = time.perf_counter()
    while viewer.is_running():
        u = ctrl_demo[loop_step]

        # Advance each individual model one step
        for m, d in zip(ind_models, ind_datas):
            d.ctrl[0] = u
            mujoco.mj_step(m, d)

        # Mirror state into combined model (no integration — pure rendering)
        for j, d in enumerate(ind_datas):
            comp_data.qpos[cart_qa[j]] = d.qpos[0]
            comp_data.qpos[pole_qa[j]] = d.qpos[1]
            comp_data.qvel[cart_va[j]] = d.qvel[0]
            comp_data.qvel[pole_va[j]] = d.qvel[1]
        mujoco.mj_forward(comp_model, comp_data)

        if ARGS.realtime:
            # pace to wall-clock speed: sleep the remainder of this timestep
            t_target = (loop_step + 1) * DT
            t_sleep  = t_target - (time.perf_counter() - t0_wall)
            if t_sleep > 0.0:
                time.sleep(t_sleep)

        if total_step % 5 == 0:   # render at ~40 Hz
            viewer.sync()

        loop_step  += 1
        total_step += 1
        if loop_step >= N_DEMO:
            # restart demo loop — reset models and wall clock
            loop_step = 0
            t0_wall   = time.perf_counter()
            for m, d in zip(ind_models, ind_datas):
                mujoco.mj_resetData(m, d)
                d.qpos[1] = theta0_demo
                mujoco.mj_forward(m, d)

print("\n  ✓  Done.  Outputs saved to outputs/")
print("     outputs/04_sim_to_real_sensors.png")
print("     outputs/04_sim_to_real_params.png")
