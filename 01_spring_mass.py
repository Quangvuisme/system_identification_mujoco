"""System Identification — 1-DOF Mass-Spring-Damper
=====================================================
Estimates the mass of a spring-mounted block from position and velocity
sensor data. Spring stiffness and damping are assumed known.

Problem
-------
  min_m  (1/2) || y_sim(m) - y_meas ||^2   subject to  0.3 <= m <= 3.0

Optimizer : MuJoCo Gauss-Newton / Levenberg-Marquardt
True mass : 1.0 kg
Init guess: 2.0 kg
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
# ---------------------------------------------------------------------------
SPRING_MASS_XML = """\
<mujoco model="spring_mass">
  <option timestep="0.002">
    <flag contact="disable"/>
  </option>
  <worldbody>
    <body name="ball" pos="0 0 0.1">
      <inertial pos="0 0 0" mass="1.0" diaginertia="0.001 0.001 0.001"/>
      <joint name="slide" type="slide" axis="1 0 0"
             stiffness="100" damping="5.0"/>
      <geom type="box" size="0.05 0.05 0.05"/>
    </body>
  </worldbody>
  <actuator>
    <motor name="push" joint="slide"/>
  </actuator>
  <sensor>
    <jointpos name="position" joint="slide"/>
    <jointvel name="velocity" joint="slide"/>
  </sensor>
</mujoco>
"""

TRUE_MASS: float = 1.0
INIT_MASS: float = 2.0

# ---------------------------------------------------------------------------
# Generate measurement data from the true model
# ---------------------------------------------------------------------------
spec  = mujoco.MjSpec.from_string(SPRING_MASS_XML)
model = spec.compile()
data  = mujoco.MjData(model)

duration = 3.0
n_steps  = int(duration / model.opt.timestep)
t        = np.arange(n_steps) * model.opt.timestep

# Multi-sine excitation — two incommensurate frequencies
ctrl = (
    5.0 * np.sin(2 * np.pi * 1.5 * t)
    + 3.0 * np.sin(2 * np.pi * 3.7 * t)
).reshape(-1, 1)

init_state    = sysid.create_initial_state(model, data.qpos, data.qvel, data.act)
state, sensor = rollout.rollout(model, data, init_state, ctrl[:-1])
state  = np.squeeze(state,  0)
sensor = np.squeeze(sensor, 0)
times  = state[:, 0]

control_ts = sysid.TimeSeries(t, ctrl)
sensor_ts  = sysid.TimeSeries.from_names(times, sensor, model)

print(f"Data: {len(times)} timesteps, {model.nsensor} sensor channels "
      f"({', '.join(model.sensor(i).name for i in range(model.nsensor))})")

# ---------------------------------------------------------------------------
# Parameter definition
# ---------------------------------------------------------------------------
def set_mass(spec: mujoco.MjSpec, param: sysid.Parameter) -> None:
    spec.body("ball").mass = param.value[0]


parameters = sysid.ParameterDict()
parameters.add(sysid.Parameter(
    "mass",
    nominal=TRUE_MASS,
    min_value=0.3,
    max_value=3.0,
    modifier=set_mass,
))
parameters["mass"].value[:] = INIT_MASS

print(f"\nInitial guess : {INIT_MASS:.2f} kg   True : {TRUE_MASS:.2f} kg")

# ---------------------------------------------------------------------------
# Build residual function and optimise
# ---------------------------------------------------------------------------
ms = sysid.ModelSequences(
    "spring_mass", spec, "measurement", init_state, control_ts, sensor_ts,
)
residual_fn = sysid.build_residual_fn(models_sequences=[ms])

opt_params, _ = sysid.optimize(
    initial_params=parameters,
    residual_fn=residual_fn,
    optimizer="mujoco",
    verbose=True,
)

recovered = opt_params["mass"].value[0]
print(f"\nRecovered mass : {recovered:.6f} kg  "
      f"(true: {TRUE_MASS} kg,  error: {abs(recovered - TRUE_MASS) / TRUE_MASS * 100:.4f} %)")

# ---------------------------------------------------------------------------
# Reproduce trajectories for comparison plot
# ---------------------------------------------------------------------------
def rollout_with_mass(mass_val: float) -> np.ndarray:
    s = mujoco.MjSpec.from_string(SPRING_MASS_XML)
    s.body("ball").mass = mass_val
    m = s.compile()
    d = mujoco.MjData(m)
    init = sysid.create_initial_state(m, d.qpos, d.qvel, d.act)
    _, sens = rollout.rollout(m, d, init, ctrl[:-1])
    return np.squeeze(sens, 0)


sens_init = rollout_with_mass(INIT_MASS)
sens_opt  = rollout_with_mass(recovered)

# ---------------------------------------------------------------------------
# Figure: sensor comparison
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(3, 1, figsize=(9, 6), sharex=True,
                         gridspec_kw={"height_ratios": [2, 2, 1]})

for ax, col, ylabel in zip(
    axes[:2], range(2), ["Position (m)", "Velocity (m/s)"]
):
    ax.plot(times, sens_init[:, col], color="tomato",       ls="--", lw=1.5,
            label=f"Initial  ({INIT_MASS:.1f} kg)")
    ax.plot(times, sens_opt[:, col],  color="steelblue",    ls="-",  lw=2.0,
            label=f"Identified  ({recovered:.4f} kg)")
    ax.plot(times, sensor[:, col],    color="mediumseagreen", ls=":", lw=1.5,
            label=f"True  ({TRUE_MASS:.1f} kg)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper right")

axes[2].plot(t, ctrl[:, 0], color="0.4", lw=0.8)
axes[2].set_ylabel("Force (N)")
axes[2].set_xlabel("Time (s)")
axes[2].grid(alpha=0.3)

fig.suptitle(
    f"Spring-Mass System Identification\n"
    f"Recovered mass = {recovered:.6f} kg  (true = {TRUE_MASS} kg)",
    fontsize=11,
)
plt.tight_layout()
plt.savefig("outputs/01_spring_mass.png", dpi=120)
plt.show()
print("Saved: outputs/01_spring_mass.png")
