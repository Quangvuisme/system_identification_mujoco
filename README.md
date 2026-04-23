# MuJoCo System Identification — Local Examples

Self-contained examples of **gray-box system identification** using
[MuJoCo's `sysid` module](https://mujoco.readthedocs.io/en/stable/python.html#system-identification).

---

## The Sim-to-Real Identification Workflow

Every robotics project has a **sim-to-real gap**: the simulation model and
the physical hardware disagree, often because inertial or dissipative
parameters are unknown (manufacturing tolerances, unmodelled friction, etc.).
System identification closes this gap.

```
┌─────────────────────────────────────────────────────────────┐
│                   Sim-to-Real Pipeline                      │
│                                                             │
│   TRUE model                        WRONG model            │
│  (real world /            ──►      (engineer's initial      │
│   ground-truth sim)                 simulation)             │
│                                                             │
│   Exact parameters          Parameters are incorrect:       │
│   — unknown to engineer     • wrong masses                  │
│                             • wrong damping                 │
│                             • wrong inertia                 │
│                                                             │
│         ↓  Record y (sensor trajectories)                   │
│                                                             │
│   sysid optimises θ so that ȳ(θ) ≈ y                       │
│                                                             │
│   WRONG model  ──(sysid)──►  IDENTIFIED model ≈ TRUE model  │
└─────────────────────────────────────────────────────────────┘
```

| Role | What it is | Parameters |
|------|------------|------------|
| **TRUE model** | Simulates the real world.  Sensor recordings `y` come from here. | Exact, but unknown to the engineer |
| **WRONG model** | The engineer's initial simulation.  Same kinematic structure, wrong parameter values. | Incorrect initial guesses |
| **IDENTIFIED model** | The WRONG model after sysid.  Parameters have been optimised so its trajectories match the TRUE model's recordings. | Recovered by sysid ✓ |

---

## Mathematical Formulation

The `sysid` framework solves a box-constrained nonlinear least-squares problem:

$$\min_\theta \; \frac{1}{2} \| W \bigl( \bar{y}(\theta) - y \bigr) \|^2
\quad \text{s.t.} \quad l \preceq \theta \preceq u$$

where $\bar{y}(\theta)$ are sensor predictions from a parameterised forward
rollout and $y$ are the measured sensor trajectories.  The solver uses a
Gauss-Newton / Levenberg-Marquardt algorithm; each Jacobian column is a
finite-difference perturbation of a full trajectory rollout, parallelised
over CPU threads via `mujoco.rollout`.

---

## Examples

| Script | System | DOF | Params | Trajectories | Nonlinear | GUI |
|--------|--------|:---:|:------:|:------------:|:---------:|:---:|
| `01_spring_mass.py` | Mass-spring-damper | 1 | 1 | 1 | No | — |
| `02_cart_pendulum.py` | Cart + single hanging pendulum | 2 | 3 | 2 | Yes | — |
| `03_double_pendulum.py` | Cart + double hanging pendulum | 3 | 5 | 3 | Yes | — |
| `04_sim_to_real_gui.py` | **Full sim-to-real pipeline** | 2 | 3 | 3 | Yes | ✓ |

---

### `01_spring_mass.py` — 1-DOF Linear Baseline

A spring-mounted block driven by a multi-sine force.  Stiffness and damping
are assumed known; only the mass must be identified.

| Parameter | True | Initial | Identified | Error |
|-----------|------|---------|------------|-------|
| `mass` (kg) | 1.00 | 2.00 | 1.000000 | 0.000 % |

Converges in **5 iterations** (< 200 ms).

---

### `02_cart_pendulum.py` — 2-DOF Nonlinear System

A cart carrying a single pendulum hanging *below* the pivot (stable
equilibrium).  Three parameters are identified simultaneously.

Pendulum natural frequency: $\omega_0 = \sqrt{g/l} \approx 0.91\,\text{Hz}$.
The excitation covers sub-resonance, resonance, and super-resonance bands.

| Parameter | True | Initial | Error at start | Identified | Final error |
|-----------|------|---------|---------------|------------|-------------|
| `pole_mass` (kg) | 0.50 | 0.85 | +70 % | 0.500000 | 0.000 % |
| `cart_damping` (N·s/m) | 0.30 | 0.55 | +83 % | 0.300000 | 0.000 % |
| `pole_damping` (N·m·s/rad) | 0.08 | 0.18 | +125 % | 0.080000 | 0.000 % |

**Why two trajectories?**  With a single trajectory the three parameters
may not be jointly identifiable — their effects are partially correlated.
A second trajectory with a different initial angle provides an independent
equation set that resolves the ambiguity.

Converges in **5 iterations** (< 300 ms).

---

### `03_double_pendulum.py` — 3-DOF Nonlinear System (5 Parameters)

A cart carrying two serially-linked pendulums hanging below their pivots.
This is the hardest example: five parameters, two coupled nonlinear modes,
and a more complex identifiability structure.

Natural frequencies (uncoupled estimates):
- $\omega_1 \approx \sqrt{g/l_1} \approx 1.00\,\text{Hz}$
- $\omega_2 \approx \sqrt{g/l_2} \approx 1.11\,\text{Hz}$

The excitation covers $[0.35, 0.80, 1.00, 1.15, 2.00]$ Hz to excite both modes.

| Parameter | True | Initial | Error at start | Identified | Final error |
|-----------|------|---------|---------------|------------|-------------|
| `pole1_mass` (kg) | 0.40 | 0.70 | +75 % | 0.400000 | 0.000 % |
| `pole2_mass` (kg) | 0.25 | 0.45 | +80 % | 0.250000 | 0.000 % |
| `cart_damping` (N·s/m) | 0.20 | 0.42 | +110 % | 0.200000 | 0.000 % |
| `hinge1_damping` (N·m·s/rad) | 0.06 | 0.12 | +100 % | 0.060000 | 0.000 % |
| `hinge2_damping` (N·m·s/rad) | 0.03 | 0.06 | +100 % | 0.030000 | 0.000 % |

**Why three trajectories?**  Five unknowns require five independent
equations.  Three trajectories with different initial pendulum angles
(small in-phase, large out-of-phase, reversed asymmetric) jointly constrain
all five parameters by exciting the two natural modes in different ratios.

Converges in **6 iterations** (< 1 s).

---

### `04_sim_to_real_gui.py` — Full Sim-to-Real Pipeline with MuJoCo GUI

The most realistic example.  The pipeline mirrors how sysid works with a
real robot:

```
STEP 1 │ REAL WORLD DATA COLLECTION  [MuJoCo viewer — green pendulum]
        │ Data is collected step-by-step via a black-box RealEnvironment
        │ interface: reset() / step() / read sensors.
        │ Internal parameters are hidden — identical to real hardware.

STEP 2 │ WRONG MODEL vs MEASUREMENTS  [matplotlib]
        │ Forward-simulate the engineer's wrong model with the same controls.
        │ Sensor predictions diverge significantly from real measurements.

STEP 3 │ SYSTEM IDENTIFICATION  [sysid optimizer — console]
        │ Tune the wrong model's parameters to match the recorded data.
        │ All 3 trajectories are used simultaneously.

STEP 4 │ IDENTIFIED MODEL vs MEASUREMENTS  [matplotlib]
        │ After sysid the identified model's predictions overlap perfectly
        │ with the real measurements.

STEP 5 │ LIVE 3-WAY COMPARISON VIEWER  [MuJoCo viewer]
        │ Three pendulums animated simultaneously side by side:
        │   GREEN  y = -1.2 m   True model   (ground truth)
        │   RED    y =  0.0 m   Wrong model  (before sysid)
        │   BLUE   y = +1.2 m   Identified   (after sysid)
        │ True and Identified move identically; Wrong clearly diverges.
```

| Parameter | True | Initial | Error at start | Identified | Final error |
|-----------|------|---------|---------------|------------|-------------|
| `pole_mass` (kg) | 0.50 | 0.80 | +60 % | 0.500000 | 0.000 % |
| `cart_damping` (N·s/m) | 0.30 | 0.60 | +100 % | 0.300000 | 0.000 % |
| `pole_damping` (N·m·s/rad) | 0.08 | 0.20 | +150 % | 0.080000 | 0.000 % |

RMSE: **0.2710 → 0.000000** (100 % improvement).  Converges in **8 iterations**.

**Key implementation detail:** `mujoco.rollout` is **not** used for data
collection.  The `RealEnvironment` class exposes only `reset()` and `step()`
— the same interface you would use with a real robot via an SDK or ROS topic.
`mujoco.rollout` is only used internally by the sysid optimizer when it needs
to run the *simulation model* forward to evaluate the residual.

The STEP 5 viewer uses a **combined model** with three separate cart-pendulums
offset along the y-axis.  Each is stepped individually each timestep and their
states are mirrored into the combined model via `mj_forward` for rendering.

---

## Design Principles

**Short trajectories** (2 s) keep the finite-difference Jacobians
well-conditioned when the initial guess is far from truth.  Long
trajectories accumulate rollout divergence and degrade Jacobian accuracy.

**Excitation at natural frequencies** maximises the sensitivity of sensor
residuals to parameter perturbations.  Flat-spectrum excitation that misses
the resonant modes produces flat cost landscapes and slow convergence.

**Multiple trajectories** resolve structural identifiability: parameters
whose effects are correlated in one dynamic regime become decorrelated in
another.

---

## Repository Structure

```
sysid/
├── README.md
├── 01_spring_mass.py          # 1-DOF linear        — 1 parameter,  1 trajectory
├── 02_cart_pendulum.py        # 2-DOF nonlinear     — 3 parameters, 2 trajectories
├── 03_double_pendulum.py      # 3-DOF nonlinear     — 5 parameters, 3 trajectories
├── 04_sim_to_real_gui.py      # full pipeline + GUI — 3 parameters, 3 trajectories
└── outputs/                   # auto-generated plots (not committed)
    ├── 01_spring_mass.png
    ├── 02_cart_pendulum_sensors.png
    ├── 02_cart_pendulum_params.png
    ├── 03_double_pendulum_sensors.png
    ├── 03_double_pendulum_params.png
    ├── 04_sim_to_real_sensors.png
    └── 04_sim_to_real_params.png
```

---

## Requirements

```
mujoco >= 3.6.0    # includes mujoco.sysid and mujoco.rollout
numpy
matplotlib
absl-py
```

## Usage

```bash
python 01_spring_mass.py        # ~0.2 s,  no GUI
python 02_cart_pendulum.py      # ~0.3 s,  no GUI
python 03_double_pendulum.py    # ~1.0 s,  no GUI
python 04_sim_to_real_gui.py    # ~5-10 s, MuJoCo viewer required
python 04_sim_to_real_gui.py --realtime #realtime mujoco gui

```

Output plots are written to `outputs/`.

---

## References

- [MuJoCo system identification documentation](https://mujoco.readthedocs.io/en/stable/python.html#system-identification)
- [MuJoCo sysid notebook (Google DeepMind)](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/mujoco/sysid/sysid.ipynb)
- [Least-squares & LM algorithm notebook](https://colab.research.google.com/github/google-deepmind/mujoco/blob/main/python/least_squares.ipynb)
- Ljung, *System Identification: Theory for the User*, 2nd ed., Prentice Hall, 1999
- Åström & Wittenmark, *Adaptive Control*, 2nd ed., Addison-Wesley, 1995
- Khalil, *Nonlinear Systems*, 3rd ed., Prentice Hall, 2002
