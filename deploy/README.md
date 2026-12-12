# Emelia Deployment (`sim2sim` & Real Unitree G1)

This folder provides a clean, self-contained deployment package for **Emelia** (`GR_e16000.onnx`), supporting:
1. **MuJoCo Sim2Sim (`sim2sim.py`)** — runs on any laptop/workstation with **no Isaac Gym, no PyTorch, and no separate SONIC runtime** (the frozen SONIC decoder is already fused inside `GR_e16000.onnx`).
2. **Real Unitree G1 Hardware (`real/`)** — the verified 50 Hz onboard TensorRT + OptiTrack Mocap + SONIC handover stack used in our hardware experiments (`122/128`, 95.3% success, 0 falls).

---

## Directory Structure

```text
deploy/
├── sim2sim.py             # Standalone MuJoCo sim2sim (headless MP4 by default, or --viewer)
├── download_models.py     # Download GR_e16000.onnx from Hugging Face
├── requirements.txt       # Python dependencies for sim2sim
├── hrsi_deploy/           # Shared observation builder, ONNX/TensorRT runtime & G1 contract
├── real/                  # Verified real-robot G1 deployment stack (conductor, mocap, TRT, bridge)
├── assets/                # Unitree G1 MJCF + meshes & 3 training object meshes
└── models/                # Place downloaded GR_e16000.onnx here
```

---

## 1. MuJoCo Sim2Sim (PC Quickstart)

### Install Dependencies
```bash
pip install -r deploy/requirements.txt
```

### Download Checkpoint (`GR_e16000.onnx`, 198 MB)
```bash
python deploy/download_models.py
```
*(Or manually download `GR_e16000.onnx` from Hugging Face `Nangongyeee/Emelia` into `deploy/models/GR_e16000.onnx`.)*

### Run Headless & Render MuJoCo Video (Default)
Specify a task and a target goal `(x, y)` in meters (robot start frame, `+x` forward, `+y` left):

```bash
# Large box carry
python deploy/sim2sim.py --task largebox_carry --goal 1.2 0.3 --out largebox_carry.mp4

# Small box carry
python deploy/sim2sim.py --task smallbox_carry --goal 1.1 -0.3 --out smallbox_carry.mp4

# Plastic crate push
python deploy/sim2sim.py --task plasticbox_push --goal 1.0 0.2 --out plasticbox_push.mp4

# Large box push
python deploy/sim2sim.py --task largebox_push --goal 1.0 -0.2 --out largebox_push.mp4

# Plastic crate carry
python deploy/sim2sim.py --task plasticbox_carry --goal 1.3 0.4 --out plasticbox_carry.mp4
```

To open the interactive MuJoCo 3D viewer instead of rendering headless video:
```bash
python deploy/sim2sim.py --task largebox_carry --goal 1.2 0.3 --viewer
```

### Supported Tasks & Recommended Goal Ranges

| Task (`--task`) | Intent | Object | Recommended Goal Radius (`m`) |
| --- | --- | --- | --- |
| `largebox_carry` | `0` (carry) | Large box (`47×46×41 cm`, `0.95 kg`) | `0.45 – 2.40` |
| `smallbox_carry` | `0` (carry) | Small box (`38×44×24 cm`, `0.32 kg`) | `0.45 – 2.20` |
| `plasticbox_push` | `1` (push) | Plastic crate (`56×28×39 cm`, `1.29 kg`) | `0.45 – 1.80` |
| `largebox_push` | `1` (push) | Large box (`47×46×41 cm`, `0.95 kg`) | `0.45 – 1.70` |
| `plasticbox_carry` | `0` (carry) | Plastic crate (`56×28×39 cm`, `1.29 kg`) | `0.45 – 2.60` |

> **Headless Linux servers**: set `MUJOCO_GL=egl` (GPU) or `MUJOCO_GL=osmesa` (CPU) before running `sim2sim.py`.

---

## 2. Real-Robot Deployment on Unitree G1 (`real/`)

Our hardware stack uses **GEAR-SONIC** for walking/standing and smooth handover into the **Emelia (`GR_e16000`)** TensorRT policy at 50 Hz, with OptiTrack (NatNet) providing robot pelvis (`anchor`), object (`box`), and optional floor-marker (`goalpose`) poses.

### Prerequisites on Unitree G1 Onboard Computer (Jetson Orin)
1. **GEAR-SONIC Runtime**:
   Follow the official [GR00T-WholeBodyControl / GEAR-SONIC](https://github.com/NVlabs/GR00T-WholeBodyControl) repository to install the C++ `g1_deploy_onnx_ref` binary and SONIC TensorRT models (`planner_sonic`, `model_encoder`, `model_decoder`), then set `SONIC_ROOT` to your SONIC deployment directory.
2. **Build the Safety Handover Bridge**:
   ```bash
   cd deploy
   bash real/bridge/build.sh sonic
   ```
3. **Compile `GR_e16000.onnx` to a Jetson TensorRT Engine (`.plan`)**:
   ```bash
   cd deploy
   python3 real/build_engine.py models/GR_e16000.onnx models/GR_e16000.plan models/GR_e16000.parity.npz
   ```
4. **Configure Network & Mocap**:
   Edit `real/config.json` (defaults to `config_goal_marker_GR.json`, `show_intent=true`) or pass environment variables to `real/run.sh`:
   - `SONIC_ROOT`: path to your GEAR-SONIC installation
   - `HRSI_BRIDGE`: path to the built `utol_g1_active_bridge` binary
   - `G1_IFACE`: Unitree low-level Ethernet interface (default `enP8p1s0`)
   - `MOCAP_SERVER_IP` / `MOCAP_LOCAL_IP`: OptiTrack Motive server and G1 local IP

### Staged Launch (Always Test in Order!)
```bash
cd deploy
bash real/run.sh calib   # 1. OptiTrack box calibration (robot untouched)
bash real/run.sh remote  # 2. Verify Unitree remote buttons & mocap (READ_ONLY)
bash real/run.sh infer   # 3. Shadow policy inference with live state/mocap (READ_ONLY)
bash real/run.sh pose    # 4. Suspended test: SONIC stand + handover pose transition
bash real/run.sh full    # 5. Full closed-loop deployment (operator holds Select for E-stop)
```

> **Safety**: Pressing **Select** on the Unitree remote or `Ctrl+C` in the terminal immediately latches the bridge into **DAMPING** mode and cleanly shuts down all child processes.
