#!/usr/bin/env python3
"""
05_udp_sysid.py  —  Real-time UDP System Identification
=======================================================

Connects to the MuJoCo simulate bridge via UDP and performs system
identification on the LIVE system — identical to what you would do with
real hardware.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 HOW TRAJECTORIES ARE GENERATED FOR SYSID
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Sysid needs to observe the SYSTEM DYNAMICS — how the cart and pole
respond to known forces.  A trajectory that is too quiet (pole barely
moving) gives no information about the mass or damping; the optimizer
cannot distinguish between a light and a heavy pole if neither is
accelerating.

For each of the 3 trajectories we follow this sequence:

  1. RESET  →  send CMD_FLAG_RESET over UDP.
     The C++ bridge sets sim->pending_.reset = true, which is identical
     to pressing Backspace in the MuJoCo GUI.  Simulate::Sync() picks
     this up under its mutex and calls mj_resetData() + mj_forward().
     The pole is back at its resting position, velocities = 0.

  2. SETTLE  (2 s, zero force)  →  let any residual oscillation die out.
     After the reset the pole may still have a small transient.  Two
     seconds of zero force ensures we start from a clean equilibrium.

  3. PRE-EXCITE  (trajectories 2 & 3 only)  →  apply a resonant sine
     force at ω₀ ≈ 0.70 Hz for 1.5 s to build up pole oscillation.
     This gives different effective initial conditions (different θ₀)
     for each trajectory, which is essential for identifiability:
     - If every trajectory starts at the same (cart=0, pole=0) the
       optimizer sees the same Jacobian rows and cannot separate
       cart_mass from cart_damping or pole_mass from hinge_damping.
     - With diverse starting angles the system explores different
       regions of phase space and each parameter has a unique signature.

  4. RECORD  (2 s, multi-sine excitation)  →  apply a sum of sines
     covering sub-, at-, and super-resonance frequencies:
       [0.30, 0.70, 1.50] Hz  with amplitudes [3.0, 2.0, 1.5] N
     This broadband excitation ensures all modes are stimulated and
     every parameter has visible effect on the recorded sensor signal.

  5. BUILD TimeSeries  →  forces at 500 Hz (DT_HW = 2 ms) are expanded
     to 1000 Hz (ZOH: each force applied twice) because the sysid model
     timestep is DT_SIM = 1 ms.  The sensor readings stay at 500 Hz.

Multiple shooting: each 2-second trajectory is split into 50-step
(0.1 s) segments.  The MEASURED sensor state re-initialises the model
at every segment boundary, so integration errors from the wrong model
cannot accumulate and corrupt the Jacobian estimate.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 UDP PACKET PROTOCOL
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  CartPoleState   (24 bytes, little-endian)
      float32  cart_pos        [m]
      float32  pole_angle      [rad]
      float32  cart_vel        [m/s]
      float32  pole_anglevel   [rad/s]
      float32  timestamp       [s]
      uint32   crc32           (CRC32 over the first 20 bytes)

  CartPoleCommand (16 bytes, little-endian)
      float32  force           [N]
      float32  timestamp       [s]
      uint32   flags           bit 0 = CMD_FLAG_RESET (trigger Backspace)
      uint32   crc32           (CRC32 over the first 12 bytes)

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
 PIPELINE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  STEP 1  Live data collection        — UDP 500 Hz, real wall-clock time
  STEP 2  Wrong model vs measurements — matplotlib
  STEP 3  System identification       — mujoco.sysid optimizer
  STEP 4  Parameter recovery results  — matplotlib

Start the real-time simulator first:
    cd simulate/build && ./sysid_mujoco cartpole

Then run this script:
    python3 05_udp_sysid.py

True model parameters (from scene_cartpole_real.xml — hidden from engineer):
    cart_mass     = 2.00 kg
    pole_mass     = 0.20 kg
    cart_damping  = 1.00 N·s/m      (τ = M/b = 2 s  → identifiable in 4 s)
    hinge_damping = 0.05 N·m·s/rad  (τ ≈ 2 s          → identifiable in 4 s)

Engineer's initial (wrong) estimates:
    cart_mass     = 1.50 kg         (−25 %)
    pole_mass     = 0.35 kg         (+75 %)
    cart_damping  = 2.00 N·s/m      (+100 %)
    hinge_damping = 0.10 N·m·s/rad  (+100 %)

Identifiability note
    For a pendulum with I_body ∝ mass (uniform rigid body), the natural
    frequency ω₀ = √(g/l) is MASS-INDEPENDENT.  Two consequences:
      1. pole_mass and hinge_damping are only jointly observable as b_h/m.
      2. If cart_mass is ALSO unknown, (M+m) is the only cart observable,
         and M and m cannot be separated — the system is rank-deficient.
    Fixes applied here:
      A. diaginertia = 0.01667 kg·m² (I = m·L²/12, uniform rod) →
         I_eff = 0.01667 + m·l² is NOT proportional to m, so ω₀ shifts
         5 % per 60 % mass change → pole_mass identifiable from frequency.
      B. FREE DECAY trajectories (zero force during recording) give the
         optimizer a clean view of ω₀ and log-decrement without the
         driven response masking the free oscillation signal.
         → pole_mass and hinge_damping independently identified.
      C. With pole_mass well-constrained by free decay, cart_mass is
         identifiable from the driven trajectories via (M+m)äx coupling.
"""

import os
import socket
import struct
import time
import zlib

import mujoco
import mujoco.rollout as rollout
import numpy as np
import matplotlib.pyplot as plt
from absl import logging
from mujoco import sysid

logging.set_verbosity("INFO")
os.makedirs("outputs", exist_ok=True)

# ─── UDP constants ─────────────────────────────────────────────────────────────
STATE_HOST  = "127.0.0.1"
STATE_PORT  = 9001          # we LISTEN here (sim sends state TO this port)
CMD_HOST    = "127.0.0.1"
CMD_PORT    = 9002          # we SEND commands TO this port (sim listens here)

STATE_FMT   = "<5fI"        # cart_pos, pole_angle, cart_vel, pole_anglevel,
                            # timestamp [5×float32], crc32 [uint32]
STATE_SIZE  = struct.calcsize(STATE_FMT)   # 24 bytes

CMD_FMT     = "<2fII"       # force, timestamp [float32×2], flags [uint32], crc32 [uint32]
CMD_SIZE    = struct.calcsize(CMD_FMT)     # 16 bytes

# CartPoleCommand flag bits — must match cartpole_bridge.h
_CMD_FLAG_RESET = 0x00000001   # trigger pending_.reset in Simulate (= Backspace)

# ─── Timing ────────────────────────────────────────────────────────────────────
DT_SIM      = 0.001         # physics timestep [s] — must match scene_cartpole_real.xml
DT_HW       = 0.002         # state publish period [s] = 1 / 500 Hz
DURATION    = 4.0           # excitation trajectory duration [s]
SETTLE_TIME = 2.0           # zero-force settling time [s]

# ─── Model parameters ──────────────────────────────────────────────────────────
# True parameters (from scene_cartpole_real.xml — hidden from engineer)
TRUE_PARAMS = {
    "cart_mass":     2.00,
    "pole_mass":     0.20,
    "cart_damping":  1.00,   # τ_cart = M/b = 2.0/1.0 = 2 s  → identifiable in 4 s
    "hinge_damping": 0.05,   # τ_hinge = I/(b/2) ≈ 2 s        → identifiable in 4 s
}
# Engineer's wrong initial guess
INIT_PARAMS = {
    "cart_mass":     1.50,   # −25 %  (engineer's estimate; true = 2.0)
    "pole_mass":     0.35,   # +75 %
    "cart_damping":  2.00,   # +100 %
    "hinge_damping": 0.10,   # +100 %
}

# Excitation frequencies [Hz] — sub-resonance, at-resonance (≈0.61 Hz), super
# Pendulum natural freq with physically correct rod inertia:
#   I_eff = I_body + m·l² = 0.01667 + 0.2·0.5² = 0.06667 kg·m²
#   ω₀ = √(m·g·l_com / I_eff) = √(0.2·9.81·0.5 / 0.06667) ≈ 3.84 rad/s ≈ 0.61 Hz
_FREQS = [0.25, 0.61, 1.30]   # Hz
_AMPS  = [4.0,  4.0,  2.0]    # N  — larger to overcome heavier damping

# Trajectory configurations:
#   Traj 1  no pre-excitation, broadband         → small θ₀, linear regime
#   Traj 2  resonant kick +, broadband            → large θ₀, nonlinear coupling
#   Traj 3  resonant kick −, broadband            → large θ₀ opposite sign
#   Traj 4  resonant kick +, FREE DECAY           → clean ω₀ + log-decrement
#   Traj 5  resonant kick −, FREE DECAY           → anti-symmetric free decay
#
# Free-decay recording uses ZERO FORCE (not PD hold).
# Key insight: with zero control, both the real system and the sysid model
# receive identical input.  Residuals then come ONLY from parameter errors,
# not from force-replay mismatch caused by wrong cart_mass.
# The cart drifts slightly (driven by pole coupling and residual velocity after
# braking), but both models predict the same drift direction — so the optimizer
# sees a clean, well-conditioned gradient for pole_mass (via ω₀) and
# hinge_damping (via log-decrement) without cross-contamination from cart_mass.
#
# Braking (post_settle) is still applied BEFORE recording to stop the cart;
# only the recording phase itself uses zero force.
TRAJ_CONFIGS = [
    # ── broadband (diverse θ₀) — constrains cart_mass, cart_damping, pole_mass ─
    {"seed": 0, "pre_amp":  0.0, "pre_dur": 0.0, "post_settle": 0.0, "free_decay": False, "duration": 4.0},
    {"seed": 1, "pre_amp": +5.0, "pre_dur": 4.0, "post_settle": 0.3, "free_decay": False, "duration": 4.0},
    {"seed": 2, "pre_amp": -5.0, "pre_dur": 4.0, "post_settle": 0.3, "free_decay": False, "duration": 4.0},
    # ── free-decay, ZERO force during recording — constrains ω₀ (→ pole_mass) ──
    # and log-decrement (→ hinge_damping) without sensitivity to cart_mass.
    # pre_amp = 5 N (not 10): enough to reach θ₀≈0.4 rad while keeping cart
    # velocity moderate → less energy to dissipate during braking → larger θ₀
    # after brake.  K_BRAKE = 1 N·s/m (light brake): stops cart slowly but
    # preserves pole amplitude.  τ_brake = M/(b_c+K) = 2/(1+1) = 1.0 s.
    # After post_settle=2.5s: cart_vel ≈ exp(-2.5)·v_max ≈ 8% of peak.
    # θ₀ target ≥ 0.35 rad → SNR stays good for full 8s.
    {"seed": 3, "pre_amp": +5.0, "pre_dur": 4.0, "post_settle": 2.5, "free_decay": True,  "duration": 8.0},
    {"seed": 4, "pre_amp": -5.0, "pre_dur": 4.0, "post_settle": 2.5, "free_decay": True,  "duration": 8.0},
    {"seed": 6, "pre_amp": +5.0, "pre_dur": 6.0, "post_settle": 2.5, "free_decay": True,  "duration": 8.0},
]

BANNER = "═" * 66


# ─── CRC32 helper ──────────────────────────────────────────────────────────────

def _crc32(data: bytes) -> int:
    """Compute CRC32 identical to the C++ cartpole_crc32 (zlib/ISO-HDLC)."""
    return zlib.crc32(data) & 0xFFFFFFFF


# ─── UDP Client ────────────────────────────────────────────────────────────────

class CartPoleUDPClient:
    """UDP interface to the CartPole bridge (real robot or real-time sim).

    Mirrors the hardware interface: only force commands go in, only
    [cart_pos, pole_angle, cart_vel, pole_anglevel] come out.
    Internal model parameters are NOT accessible.
    """

    def __init__(self) -> None:
        # RX socket — receives state published by the bridge to STATE_PORT
        self._sock_rx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock_rx.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        # Reduce buffer to avoid reading stale packets
        self._sock_rx.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        self._sock_rx.bind(("0.0.0.0", STATE_PORT))

        # TX socket — sends commands to CMD_PORT where the bridge listens
        self._sock_tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._addr_cmd = (CMD_HOST, CMD_PORT)

        self._t_send = 0.0   # monotonic send timestamp

    # ── transmit ──────────────────────────────────────────────────────────────

    def send_force(self, force: float) -> None:
        """Send one CartPoleCommand packet (flags = 0)."""
        self._t_send += DT_HW
        payload = struct.pack("<2fI", float(force), self._t_send, 0)
        crc     = _crc32(payload)
        packet  = payload + struct.pack("<I", crc)
        self._sock_tx.sendto(packet, self._addr_cmd)

    def send_reset(self) -> None:
        """Send CMD_FLAG_RESET to trigger a MuJoCo reset (same as Backspace).

        The C++ bridge sets sim->pending_.reset = true.  Simulate::Sync()
        handles it under its mutex: calls mj_resetData() + mj_forward().
        Force is set to 0 simultaneously so the cart does not drift.
        """
        self._t_send += DT_HW
        payload = struct.pack("<2fI", 0.0, self._t_send, _CMD_FLAG_RESET)
        crc     = _crc32(payload)
        packet  = payload + struct.pack("<I", crc)
        self._sock_tx.sendto(packet, self._addr_cmd)

    # ── receive ───────────────────────────────────────────────────────────────

    def recv_state(self, timeout: float = DT_HW * 2) -> dict | None:
        """Receive one CartPoleState packet (blocking up to timeout [s]).

        Returns dict with keys cart_pos, pole_angle, cart_vel, pole_anglevel,
        timestamp — or None on timeout / CRC mismatch.
        """
        self._sock_rx.settimeout(timeout)
        try:
            data, _ = self._sock_rx.recvfrom(64)
        except socket.timeout:
            return None

        if len(data) != STATE_SIZE:
            return None

        cart_pos, pole_angle, cart_vel, pole_anglevel, ts, rx_crc = \
            struct.unpack(STATE_FMT, data)

        # CRC check
        calc_crc = _crc32(data[: STATE_SIZE - 4])
        if calc_crc != rx_crc:
            return None

        return {
            "cart_pos":       cart_pos,
            "pole_angle":     pole_angle,
            "cart_vel":       cart_vel,
            "pole_anglevel":  pole_anglevel,
            "timestamp":      ts,
        }

    def drain(self, duration: float = 0.1) -> int:
        """Drain stale packets from the RX buffer. Returns number drained."""
        self._sock_rx.settimeout(0.001)
        count = 0
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < duration:
            try:
                self._sock_rx.recvfrom(64)
                count += 1
            except socket.timeout:
                break
        return count

    def close(self) -> None:
        self._sock_rx.close()
        self._sock_tx.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


# ─── Wrong model XML ───────────────────────────────────────────────────────────

def _wrong_model_xml(p: dict) -> str:
    """Parameterised cart-pendulum XML matching the real system structure.

    Uses DT_SIM = 1 ms — MUST match the physics timestep of
    scene_cartpole_real.xml to avoid integration error accumulation.
    Sensor names match exactly what the bridge reports.
    Pole hangs UPWARD (stable equilibrium at θ = π, unstable at θ = 0).
    """
    return f"""\
<mujoco model="cartpole_sysid">
  <option timestep="{DT_SIM}" gravity="0 0 -9.81">
    <flag contact="disable"/>
  </option>
  <worldbody>
    <body name="cart" pos="0 0 1.5">
      <inertial pos="0 0 0" mass="{p['cart_mass']}" diaginertia="0.01 0.01 0.01"/>
      <joint name="slider" type="slide" axis="1 0 0" damping="{p['cart_damping']}"/>
      <geom type="box" size="0.15 0.1 0.05"/>
      <body name="pole" pos="0 0 0.05" quat="0 1 0 0">
        <inertial pos="0 0 0.5" mass="{p['pole_mass']}"
                  diaginertia="0.01667 0.01667 0.0001"/>
        <joint name="hinge" type="hinge" axis="0 1 0"
               damping="{p['hinge_damping']}"/>
        <geom type="capsule" fromto="0 0 0 0 0 1.0" size="0.02"/>
      </body>
    </body>
  </worldbody>
  <actuator>
    <motor name="slide_force" joint="slider"/>
  </actuator>
  <sensor>
    <jointpos name="cart_pos"      joint="slider"/>
    <jointpos name="pole_angle"    joint="hinge"/>
    <jointvel name="cart_vel"      joint="slider"/>
    <jointvel name="pole_anglevel" joint="hinge"/>
  </sensor>
</mujoco>"""


# ─── Excitation signal ─────────────────────────────────────────────────────────

def make_excitation(n_steps: int, seed: int) -> np.ndarray:
    """Multi-sine force covering sub-, at-, and super-resonance."""
    t   = np.arange(n_steps) * DT_HW
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0.0, 2 * np.pi, len(_FREQS))
    return np.clip(
        sum(a * np.sin(2 * np.pi * f * t + p)
            for a, f, p in zip(_AMPS, _FREQS, phi)),
        -10.0, 10.0,   # respect ctrlrange of the real sim
    )


def _pace_step(
    client: "CartPoleUDPClient",
    force:  float,
    step:   int,
    t0:     float,
) -> dict | None:
    """Send force, receive state, pace to real-time. Returns state or None."""
    client.send_force(force)
    state   = client.recv_state(timeout=DT_HW * 3)
    t_sleep = t0 + (step + 1) * DT_HW - time.perf_counter()
    if t_sleep > 0:
        time.sleep(t_sleep)
    return state


# ─── Real-time data collection ─────────────────────────────────────────────────

def collect_trajectory(
    client:      "CartPoleUDPClient",
    wrong_model: mujoco.MjModel,
    forces:      np.ndarray,
    cfg:         dict,
) -> tuple:
    """Collect one real-time trajectory at 500 Hz via UDP.

    Protocol:
      1. [Optional] Pre-excite at resonance to build pole oscillation amplitude,
         giving different effective initial pole angle per trajectory.
         This resolves the identifiability problem caused by identical initial
         conditions when always starting from the same settled equilibrium.
      2. Brief zero-force pause (post_settle) — oscillation not fully damped,
         so the initial state recorded in step 3 has a non-zero pole angle.
      3. Record initial state (qpos, qvel) for sysid.
      4. Apply excitation forces; record sensor at each 2 ms step.
      5. Expand ctrl from 500 Hz → 1000 Hz (ZOH) to match DT_SIM = 1 ms so
         the sysid model integrates with the same timestep as the real sim.

    Returns:
      (ctrl_ts, sensor_ts, init_state, raw_sensors, times, forces)
    """
    n_steps      = len(forces)
    pre_amp      = cfg.get("pre_amp",      0.0)
    pre_dur      = cfg.get("pre_dur",      0.0)
    post_settle  = cfg.get("post_settle",  0.0)

    # ─── Phase 1: RESET via UDP (identical to pressing Backspace in MuJoCo GUI) ───
    # CMD_FLAG_RESET sets sim->pending_.reset = true in the C++ bridge.
    # Simulate::Sync() calls mj_resetData() + mj_forward() under the sim mutex.
    print(f"      reset ...", end=" ", flush=True)
    client.send_reset()
    time.sleep(0.1)          # give Sync() one render frame (~50 ms) to apply reset
    client.drain(0.05)       # discard state packets sent before the reset

    # ─── Phase 2: SETTLE (zero force, 2 s) ───────────────────────────────
    # Let any residual transient die out before recording the initial state.
    print(f"settling ({SETTLE_TIME:.1f} s) ...", end=" ", flush=True)
    settle_steps = int(SETTLE_TIME / DT_HW)
    t0 = time.perf_counter()
    for i in range(settle_steps):
        _pace_step(client, 0.0, i, t0)
    client.drain(0.02)

    # ─── Phase 3: PRE-EXCITE at resonance (trajectories 2 & 3 only) ─────────
    # Apply a sine at ω₀ ≈ 0.70 Hz to build up pole oscillation so that
    # each trajectory starts with a DIFFERENT effective initial angle θ₀.
    # Without diverse initial conditions the 3 trajectories look identical
    # and cart_mass / pole_mass cannot be separated by the optimizer.
    if pre_amp != 0.0:
        print(f"pre-excite ({pre_dur:.1f} s) ...", end=" ", flush=True)
        pre_steps = int(pre_dur / DT_HW)
        t = np.arange(pre_steps) * DT_HW
        pre_forces = np.clip(
            pre_amp * np.sin(2 * np.pi * 0.61 * t), -10.0, 10.0
        )
        t0 = time.perf_counter()
        for i, f in enumerate(pre_forces):
            _pace_step(client, f, i, t0)

        # Post-settle phase: either active braking (free decay) or zero force (broadband).
        # FREE DECAY: apply F = -K_brake * cart_vel to stop the cart quickly.
        #   τ_brake = M/(b_c + K_brake) = 2/(1+3) = 0.5 s
        #   After 2.5 s: cart_vel ≈ exp(-5) < 0.7% of initial → clean free oscillation.
        # BROADBAND: brief zero-force pause so the pole is still swinging.
        ps_steps = int(post_settle / DT_HW)
        free_decay = cfg.get("free_decay", False)
        if ps_steps > 0:
            if free_decay:
                K_BRAKE = 1.0   # N·s/m — light brake: stops cart while preserving pole amplitude
                # τ_brake = M/(b_c+K) = 2/(1+1) = 1.0 s.  After post_settle=2.5s:
                # cart_vel ≈ exp(-2.5)·v_max ≈ 8% of peak.  θ₀ stays ≥ 0.35 rad.
                print(f"braking cart ({post_settle:.1f} s) ...", end=" ", flush=True)
                prev_cart_vel = 0.0
                t0 = time.perf_counter()
                for i in range(ps_steps):
                    F_brake = float(np.clip(-K_BRAKE * prev_cart_vel, -10.0, 10.0))
                    state_b = _pace_step(client, F_brake, i, t0)
                    if state_b is not None:
                        prev_cart_vel = state_b["cart_vel"]
            else:
                t0 = time.perf_counter()
                for i in range(ps_steps):
                    _pace_step(client, 0.0, i, t0)
        client.drain(0.02)

    # ─── Phase 4: record initial state ──────────────────────────────────
    # Read qpos and qvel from the sensor packet at this exact instant.
    # This becomes init_state for the sysid model, so the model and the
    # real system start from the SAME initial condition.
    state0 = None
    for _ in range(10):
        state0 = client.recv_state(timeout=0.02)
        if state0 is not None:
            break
    if state0 is None:
        raise RuntimeError("No state packet received for initial state.")

    qpos0 = np.array([state0["cart_pos"],  state0["pole_angle"]])
    qvel0 = np.array([state0["cart_vel"],  state0["pole_anglevel"]])
    init_state = sysid.create_initial_state(wrong_model, qpos0, qvel0, np.array([]))

    print(
        f"θ₀ = {state0['pole_angle']:.3f} rad  "
        f"(Δθ = {state0['pole_angle']:+.3f} from zero) ...",
        end=" ", flush=True,
    )

    # ─── Phase 5: EXCITATION + SENSOR RECORDING ────────────────────────
    # BROADBAND: apply multi-sine forces and record sensors.
    # FREE DECAY: send ZERO force.  Both real system and sysid model receive
    #   identical input → residuals come ONLY from parameter errors, not from
    #   force-replay mismatch caused by wrong cart_mass.  The cart drifts
    #   freely (pole-cart coupling + residual velocity), but both models
    #   predict the same drift — giving the optimizer clean gradients for ω₀
    #   (→ pole_mass) and log-decrement (→ hinge_damping).
    sensors:       list[np.ndarray] = []
    actual_forces: list[float]      = []   # recorded forces
    missed = 0
    t0     = time.perf_counter()

    free_decay_rec = cfg.get("free_decay", False)
    if free_decay_rec:
        for i in range(n_steps - 1):
            actual_forces.append(0.0)          # zero force → pure free-decay
            s = _pace_step(client, 0.0, i, t0)
            if s is not None:
                sensors.append(np.array([s["cart_pos"], s["pole_angle"],
                                         s["cart_vel"], s["pole_anglevel"]]))
            else:
                missed += 1
                sensors.append(sensors[-1].copy() if sensors else np.zeros(4))
    else:
        for i in range(n_steps - 1):
            actual_forces.append(forces[i])
            s = _pace_step(client, forces[i], i, t0)
            if s is not None:
                sensors.append(np.array([s["cart_pos"], s["pole_angle"],
                                         s["cart_vel"], s["pole_anglevel"]]))
            else:
                missed += 1
                sensors.append(sensors[-1].copy() if sensors else np.zeros(4))

    if missed:
        print(f"\n      WARNING: {missed}/{n_steps-1} packets missed.", flush=True)

    # ─── Phase 6: build TimeSeries at DT_SIM = 1 ms resolution ─────────
    # Forces were sent at 500 Hz (DT_HW = 2 ms).  The sysid model timestep
    # is 1 ms.  Zero-Order Hold (ZOH): repeat each force value twice so the
    # control sequence has the same time resolution as the model integration.
    # For free-decay trajectories, actual_forces contains zeros —
    # zero force input makes free-decay fully model-driven (no force-replay
    # mismatch), giving the optimizer the cleanest possible signal.
    forces_used  = np.array(actual_forces)
    forces_1ms   = np.repeat(forces_used, 2)                    # 500 Hz → 1000 Hz
    ctrl_times   = np.arange(len(forces_1ms)) * DT_SIM
    sensor_times = (np.arange(len(sensors)) + 1) * DT_HW

    ctrl_ts   = sysid.TimeSeries(ctrl_times, forces_1ms.reshape(-1, 1))
    sensor_ts = sysid.TimeSeries.from_names(
        sensor_times, np.array(sensors), wrong_model
    )

    return ctrl_ts, sensor_ts, init_state, qpos0, qvel0, np.array(sensors), sensor_times, forces_used


# ─── Rollout helper ────────────────────────────────────────────────────────────

def rollout_model(
    params:     dict,
    init_state: np.ndarray,
    forces:     np.ndarray,
) -> np.ndarray:
    """Forward-simulate a model with given params; return sensor array (T, 4).

    Forces are at 500 Hz; expanded to 1000 Hz (ZOH) to match DT_SIM.
    Output is subsampled back to 500 Hz so it aligns with UDP sensor readings.
    """
    m = mujoco.MjModel.from_xml_string(_wrong_model_xml(params))
    d = mujoco.MjData(m)
    # forces already has n_steps-1 entries (one per recorded sensor step).
    # ZOH: 500 Hz → 1000 Hz.  rollout produces one output per step;
    # subsample [1::2] aligns t=0.002, 0.004, … with UDP sensor times.
    forces_1ms = np.repeat(forces, 2)
    _, s = rollout.rollout(m, d, init_state, forces_1ms.reshape(-1, 1))
    # Subsample to 500 Hz: take every 2nd reading starting at index 1
    # (step 0 → t=0.001, step 1 → t=0.002 ← matches UDP sensor at t=0.002)
    return np.squeeze(s, 0)[1::2]


def rmse(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.sqrt(np.mean((pred - true) ** 2)))


# ─── Plot helpers ──────────────────────────────────────────────────────────────

def sensor_comparison_figure(
    times:      np.ndarray,
    sens_wrong: np.ndarray,
    sens_id:    np.ndarray,
    sens_real:  np.ndarray,
    rmse_wrong: float,
    rmse_id:    float,
    save_path:  str,
) -> None:
    ch_labels = [
        "Cart position (m)",
        "Pole angle (rad)",
        "Cart velocity (m/s)",
        "Pole ang. vel. (rad/s)",
    ]
    improvement = (1.0 - rmse_id / rmse_wrong) * 100.0

    fig, axes = plt.subplots(2, 2, figsize=(13, 7), sharex=True)
    for ax, ch, label in zip(axes.flat, range(4), ch_labels):
        ax.plot(times, sens_wrong[:, ch], color="tomato",         ls="--", lw=1.5,
                label=f"Wrong model  (RMSE = {rmse_wrong:.4f})")
        ax.plot(times, sens_id[:, ch],   color="steelblue",      ls="-",  lw=2.0,
                label=f"Identified   (RMSE = {rmse_id:.6f})")
        ax.plot(times, sens_real[:, ch], color="mediumseagreen", ls=":",  lw=1.5,
                label="Real (UDP measurements)")
        ax.set_ylabel(label, fontsize=9)
        ax.grid(alpha=0.3)
        if ch == 0:
            ax.legend(fontsize=8)
    for ax in axes[1]:
        ax.set_xlabel("Time (s)")
    fig.suptitle(
        f"Sim-to-Real  —  UDP Real-time Identification\n"
        f"RMSE: {rmse_wrong:.4f}  →  {rmse_id:.6f}   ({improvement:.1f} % reduction)",
        fontsize=11,
    )
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.show()
    print(f"  Saved: {save_path}")


def parameter_bar_figure(
    opt_vals:  dict,
    save_path: str,
) -> None:
    keys  = list(INIT_PARAMS.keys())   # all 4 identified params
    units = ["kg", "kg", "N·s/m", "N·m·s/rad"]
    x = np.arange(len(keys))
    w = 0.25

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.bar(x - w, [INIT_PARAMS[k] for k in keys], w,
           label="Wrong model (initial)",  color="tomato",         alpha=0.85)
    ax.bar(x,     [opt_vals[k]    for k in keys], w,
           label="Identified",             color="steelblue",      alpha=0.85)
    ax.bar(x + w, [TRUE_PARAMS[k] for k in keys], w,
           label="True (ground truth)",    color="mediumseagreen", alpha=0.85)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k}\n({u})" for k, u in zip(keys, units)], fontsize=9)
    ax.set_title("UDP Real-time Identification — Parameter Recovery")
    ax.set_ylabel("Value")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.show()
    print(f"  Saved: {save_path}")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1  —  Real-time data collection via UDP
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{BANNER}")
print("STEP 1  │  REAL-TIME DATA COLLECTION  [UDP 500 Hz]")
print(f"        │  {len(TRAJ_CONFIGS)} trajectories  (3 broadband × 4 s  +  3 free-decay × 8 s)")
print(f"        │  Free-decay: brake cart, then ZERO force recording (clean model-driven signal)")
print(f"        │  Settle {SETTLE_TIME:.1f} s between trajectories")
print(f"        │  Listening on port {STATE_PORT}, commanding on port {CMD_PORT}")
print(BANNER)

# Build wrong model once (for TimeSeries.from_names sensor-name lookup)
wrong_model = mujoco.MjModel.from_xml_string(_wrong_model_xml(INIT_PARAMS))

collected: list = []

with CartPoleUDPClient() as client:
    # Check that the bridge is alive
    print("\n  Waiting for first state packet from bridge ...", end=" ", flush=True)
    alive = client.recv_state(timeout=3.0)
    if alive is None:
        raise RuntimeError(
            "No state packet received within 3 s.\n"
            "Is the simulator running?  cd simulate/build && ./sysid_mujoco cartpole"
        )
    print(f"OK  (timestamp = {alive['timestamp']:.3f} s)\n")

    for k, cfg in enumerate(TRAJ_CONFIGS):
        free_decay = cfg.get("free_decay", False)
        traj_dur   = cfg.get("duration", DURATION)
        n_steps    = int(traj_dur / DT_HW)
        label = "FREE DECAY" if free_decay else "broadband"
        print(f"  [{k+1}/{len(TRAJ_CONFIGS)}] Trajectory {k+1}  [{label}, {traj_dur:.0f} s]")
        forces = np.zeros(n_steps) if free_decay else make_excitation(n_steps, cfg["seed"])

        t_traj_start = time.perf_counter()
        result = collect_trajectory(client, wrong_model, forces, cfg)
        t_elapsed = time.perf_counter() - t_traj_start

        _, _, _, _, _, raw, times, _ = result
        collected.append(result)
        print(f"      done — {len(times)} steps  ({t_elapsed:.2f} s wall-clock)")

print(f"\n  ✓  Data collection complete ({len(collected)} trajectories).\n")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2  —  Wrong model vs real measurements
# ══════════════════════════════════════════════════════════════════════════════
print(f"{BANNER}")
print("STEP 2  │  WRONG MODEL  vs  REAL MEASUREMENTS")
print(BANNER)

PLOT_IDX = 0
ctrl_ts_p, sensor_ts_p, init_p, qpos0_p, qvel0_p, raw_p, times_p, forces_p = collected[PLOT_IDX]

sens_wrong = rollout_model(INIT_PARAMS, init_p, forces_p)
rmse_wrong = rmse(sens_wrong, raw_p)
print(f"\n  Trajectory {PLOT_IDX+1}  RMSE (wrong model): {rmse_wrong:.4f}\n")

# ─── Per-trajectory RMSE breakdown (wrong model) ─────────────────────────────
# This isolates which trajectories are hard to fit and what channels dominate.
CH_NAMES = ["cart_pos", "pole_angle", "cart_vel", "pole_anglevel"]
print(f"  {'Traj':<6} {'Type':<12} {'θ₀(rad)':>8} {'RMSE_total':>11}", end="")
for ch in CH_NAMES:
    print(f"  {ch:>12}", end="")
print()
print("  " + "-" * (6+12+8+11+4 + 14*4))

for k, (result, cfg) in enumerate(zip(collected, TRAJ_CONFIGS)):
    _, _, init_k, _, _, raw_k, _, forces_k = result
    pred_k  = rollout_model(INIT_PARAMS, init_k, forces_k)
    rmse_k  = rmse(pred_k, raw_k)
    theta0  = result[3][1]   # qpos0[1] = pole_angle at t=0
    kind    = "free-decay" if cfg.get("free_decay") else "broadband"
    print(f"  {k+1:<6} {kind:<12} {theta0:>+8.3f} {rmse_k:>11.4f}", end="")
    for ch in range(4):
        print(f"  {rmse(pred_k[:,ch], raw_k[:,ch]):>12.4f}", end="")
    print()
print()


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3  —  System identification
# ══════════════════════════════════════════════════════════════════════════════
print(f"{BANNER}")
n_broad = sum(1 for c in TRAJ_CONFIGS if not c.get("free_decay"))
n_free  = sum(1 for c in TRAJ_CONFIGS if c.get("free_decay"))
print("STEP 3  │  SYSTEM IDENTIFICATION  [full multiple shooting]")
print(f"        │  Broadband ({n_broad} trajs): MULTIPLE shooting 1.0s segments")
print(f"        │    → re-init from measured state every 1s → RMSE balanced with free-decay")
print(f"        │    → cart_damping still visible: exp(-0.5)=61% decay in 1s")
print(f"        │  Free-decay ({n_free} trajs): MULTIPLE shooting 0.5s segments")
print(f"        │    → re-init every 0.5s → no phase accumulation")
print(f"{BANNER}\n")

# ── Why full multiple shooting? ───────────────────────────────────────────────
# ROOT CAUSE fixed here:
#   Broadband single-shot RMSE ~ 0.4, free-decay RMSE ~ 0.07  →  ratio 5:1.
#   In the squared loss, broadband contributes 25x more than free-decay.
#   The optimizer's gradient is dominated by broadband → pole_mass / hinge_damping
#   (which are well-constrained by free-decay) get pulled to wrong values.
#
#   Fix: apply multiple shooting to broadband too (1s segments).
#   - Each 1s segment re-inits from measured state → integration error bounded.
#   - Broadband RMSE per segment drops to ~0.03-0.05 → balanced with free-decay.
#   - cart_damping (τ=2s) is still identifiable: exp(-1s/2s) = 0.61, 39% decay.
#   - Segment 1s >> 0.5s so the slow decay envelope is visible per segment.
#
# FREE-DECAY — 0.5s segments (unchanged):
#   Δφ_max = 0.29 × 0.5 ≈ 0.15 rad per segment → clean ω₀ + decay gradient.
# ──────────────────────────────────────────────────────────────────────────────

SEG_DUR_FREE  = 0.5   # s — free-decay segment length
SEG_DUR_BROAD = 1.0   # s — broadband segment length


def _make_ms_segments(traj_result: tuple, seg_dur: float, wrong_m) -> list:
    """Split one collected trajectory into multiple-shooting segments.

    Each segment of length seg_dur seconds gets its own:
      - init_state   from the MEASURED sensor state at the segment boundary
      - ctrl_ts      ZOH-expanded forces for this segment
      - sensor_ts    measured sensors for this segment (relative times)

    By re-initialising from measured data at every boundary the optimizer never
    accumulates more than seg_dur seconds of integration error per segment.

    Returns list of (ctrl_ts, sensor_ts, init_state) tuples.
    """
    _, _, _, qpos0, qvel0, sensors, _, forces_used = traj_result
    # sensors[i] = state AFTER step i  (at absolute time (i+1)*DT_HW)
    # forces_used[i] = force applied at step i
    steps_per_seg = int(seg_dur / DT_HW)
    n = len(forces_used)   # = n_steps - 1

    segs = []
    i = 0
    while i + steps_per_seg <= n:
        # State at the START of this segment = sensors[i-1] for i>0
        if i == 0:
            sq = qpos0.copy()
            sv = qvel0.copy()
        else:
            sq = sensors[i - 1, :2].copy()   # [cart_pos, pole_angle]
            sv = sensors[i - 1, 2:].copy()   # [cart_vel, pole_anglevel]

        seg_init = sysid.create_initial_state(wrong_m, sq, sv, np.array([]))

        # Controls: ZOH 500 Hz → 1000 Hz
        seg_f     = forces_used[i : i + steps_per_seg]
        seg_f_1ms = np.repeat(seg_f, 2)
        seg_ctrl_ts = sysid.TimeSeries(
            np.arange(len(seg_f_1ms)) * DT_SIM,
            seg_f_1ms.reshape(-1, 1),
        )

        # Sensors: relative timestamps 1·DT_HW … steps_per_seg·DT_HW
        seg_s = sensors[i : i + steps_per_seg]
        seg_sensor_ts = sysid.TimeSeries.from_names(
            (np.arange(steps_per_seg) + 1) * DT_HW,
            seg_s,
            wrong_m,
        )

        segs.append((seg_ctrl_ts, seg_sensor_ts, seg_init))
        i += steps_per_seg

    return segs


wrong_spec = mujoco.MjSpec.from_string(_wrong_model_xml(INIT_PARAMS))


def _mod_cart_mass(s: mujoco.MjSpec, p: sysid.Parameter) -> None:
    s.body("cart").mass = p.value[0]

def _mod_pole_mass(s: mujoco.MjSpec, p: sysid.Parameter) -> None:
    s.body("pole").mass = p.value[0]

def _mod_cart_damp(s: mujoco.MjSpec, p: sysid.Parameter) -> None:
    s.joint("slider").damping = p.value[0]

def _mod_hinge_damp(s: mujoco.MjSpec, p: sysid.Parameter) -> None:
    s.joint("hinge").damping = p.value[0]


_PARAM_SPEC = {
    "cart_mass":     (TRUE_PARAMS["cart_mass"],     0.20, 10.0, _mod_cart_mass),
    "pole_mass":     (TRUE_PARAMS["pole_mass"],     0.05,  2.0, _mod_pole_mass),
    "cart_damping":  (TRUE_PARAMS["cart_damping"],  0.10, 10.0, _mod_cart_damp),
    "hinge_damping": (TRUE_PARAMS["hinge_damping"], 0.005, 2.0, _mod_hinge_damp),
}

parameters = sysid.ParameterDict()
for name, (nominal, lo, hi, modifier) in _PARAM_SPEC.items():
    parameters.add(sysid.Parameter(
        name, nominal=nominal, min_value=lo, max_value=hi, modifier=modifier,
    ))
    parameters[name].value[:] = INIT_PARAMS[name]

# ── Build unified sequence list (hybrid: single-shot broadband + multi-shot free-decay) ──
all_names: list[str]       = []
all_init:  list            = []
all_ctrl:  list            = []
all_sens:  list            = []

for k, (result, cfg) in enumerate(zip(collected, TRAJ_CONFIGS)):
    if cfg.get("free_decay"):
        segs = _make_ms_segments(result, SEG_DUR_FREE, wrong_model)
        for j, (c_ts, s_ts, init) in enumerate(segs):
            all_names.append(f"fd{k}_s{j}")
            all_init.append(init)
            all_ctrl.append(c_ts)
            all_sens.append(s_ts)
        print(f"  traj {k+1} (free-decay, {cfg['duration']:.0f}s): "
              f"{len(segs)} segments × {SEG_DUR_FREE}s  "
              f"[Δφ_max ≈ {0.29*SEG_DUR_FREE:.2f} rad/seg]")
    else:
        segs = _make_ms_segments(result, SEG_DUR_BROAD, wrong_model)
        for j, (c_ts, s_ts, init) in enumerate(segs):
            all_names.append(f"bb{k}_s{j}")
            all_init.append(init)
            all_ctrl.append(c_ts)
            all_sens.append(s_ts)
        print(f"  traj {k+1} (broadband,  {cfg['duration']:.0f}s): "
              f"{len(segs)} segments × {SEG_DUR_BROAD}s  "
              f"[cart_damping decay/seg ≈ {(1-np.exp(-SEG_DUR_BROAD/2.0))*100:.0f}%]" )

print()
ms = sysid.ModelSequences(
    "cartpole", wrong_spec,
    all_names, all_init, all_ctrl, all_sens,
)
residual_fn = sysid.build_residual_fn(models_sequences=[ms])

opt_params, _ = sysid.optimize(
    initial_params=parameters,
    residual_fn=residual_fn,
    optimizer="mujoco",
    verbose=True,
)

opt_vals: dict[str, float] = {n: opt_params[n].value[0] for n in INIT_PARAMS}

print(f"\n{'Parameter':<16} {'True':>8} {'Initial':>10} {'Identified':>12} {'Error %':>9}")
print("─" * 59)
for name, iv in INIT_PARAMS.items():
    tv  = TRUE_PARAMS[name]
    ov  = opt_vals[name]
    err = abs(ov - tv) / tv * 100
    print(f"  {name:<14} {tv:>8.4f} {iv:>10.4f} {ov:>12.6f} {err:>8.3f} %")


# ══════════════════════════════════════════════════════════════════════════════
# STEP 4  —  Results
# ══════════════════════════════════════════════════════════════════════════════
print(f"\n{BANNER}")
print("STEP 4  │  IDENTIFIED MODEL  vs  REAL MEASUREMENTS  [matplotlib]")
print(BANNER)

sens_id  = rollout_model(opt_vals, init_p, forces_p)
rmse_id  = rmse(sens_id, raw_p)
improvement = (1.0 - rmse_id / rmse_wrong) * 100.0

print(f"\n  RMSE wrong      : {rmse_wrong:.4f}")
print(f"  RMSE identified : {rmse_id:.8f}")
print(f"  Improvement     : {improvement:.1f} %\n")

# ─── Per-trajectory RMSE breakdown (identified model) ────────────────────────
print(f"  {'Traj':<6} {'Type':<12} {'θ₀(rad)':>8} {'RMSE_wrong':>11} {'RMSE_id':>10} {'Improv%':>8}")
print("  " + "-" * 63)
for k, (result, cfg) in enumerate(zip(collected, TRAJ_CONFIGS)):
    _, _, init_k, _, _, raw_k, _, forces_k = result
    pred_wrong_k = rollout_model(INIT_PARAMS, init_k, forces_k)
    pred_id_k    = rollout_model(opt_vals,    init_k, forces_k)
    rw = rmse(pred_wrong_k, raw_k)
    ri = rmse(pred_id_k,    raw_k)
    theta0 = result[3][1]
    kind   = "free-decay" if cfg.get("free_decay") else "broadband"
    impr   = (1 - ri / rw) * 100 if rw > 0 else 0.0
    print(f"  {k+1:<6} {kind:<12} {theta0:>+8.3f} {rw:>11.4f} {ri:>10.6f} {impr:>7.1f}%")
print()

sensor_comparison_figure(
    times_p, sens_wrong, sens_id, raw_p,
    rmse_wrong, rmse_id,
    save_path="outputs/05_udp_sysid_sensors.png",
)
parameter_bar_figure(
    opt_vals,
    save_path="outputs/05_udp_sysid_params.png",
)

print(f"\n{BANNER}")
print("  ✓  Done.")
print("     outputs/05_udp_sysid_sensors.png")
print("     outputs/05_udp_sysid_params.png")
print(BANNER)
