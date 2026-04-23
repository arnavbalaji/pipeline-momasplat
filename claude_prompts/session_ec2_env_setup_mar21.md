# Session: EC2 Environment Setup & Pipeline Run (Mar 21, 2026)

## Context
First run of `render_cam_delta_nvs.py` on the EC2 instance. All data previously at `/data/sateesh/` is now on `/mnt/efs/`. Repos and conda at `/home/ec2-user/`.

## Environment

| Resource | Path |
|---|---|
| Data | `/mnt/efs/27th_feb_exp3_processed/` |
| IK demo data | `/mnt/efs/27th_feb_exp3/` |
| Render conda env | `gsplat_wg` |
| IK conda env | `behavior` |
| object-gsplat examples | `/home/ec2-user/object-gsplat/examples` |
| 3dmoma-action-generation | `/home/ec2-user/3dmoma-action-generation` |
| miniconda | `/home/ec2-user/miniconda3` |

## Path Fixes Applied

### `render_cam_delta_nvs.py`
- `sys.path.insert(0, ...)` → `/home/ec2-user/object-gsplat/examples`

### `processing_utils/ik_utils.py`
- `IK_BASE_DIR` → `/home/ec2-user/3dmoma-action-generation`
- `conda` path → `/home/ec2-user/miniconda3/bin/conda`

### `configs/config_cam_delta_mar20_test.yaml`
- All `/data/sateesh/3D-moma/27th_feb_exp3_processed/` → `/mnt/efs/27th_feb_exp3_processed/`
- `ik_data_dir` → `/mnt/efs/27th_feb_exp3`
- `cam_deltas_json` → `/mnt/efs/27th_feb_exp3_processed/circular_traj_deltas.json`
- `cam_extrinsics_json` → `/home/ec2-user/3dmoma-action-generation/cam_extrinsics/cam_extrinsics_jan_28.json`
- `cam_offset_json` → `/home/ec2-user/3dmoma-action-generation/cam_offsets/cam_offset_26th_feb.json`

## Dependencies Installed in `gsplat_wg`
```
opencv-python-headless, h5py, scipy, tqdm, imageio, imageio-ffmpeg,
nerfbaselines, tyro, viser, scikit-learn, torchmetrics, tensorly,
pyyaml, splines, pycolmap (from git), fused-ssim (from git),
omegaconf, simple_knn (--no-build-isolation from submodule),
diff_gaussian_rasterization (--no-build-isolation from submodule)
```

## RPC Server Setup

### Bug: `og_rpc_server.py` — `real_scene` default
- Changed `--real_scene` argparse default to `True` so it loads the real scene by default without needing to pass the flag.

### Bug: conda run output not visible in tmux
- **Cause**: `conda run` without `--no-capture-output` buffers all subprocess stdout/stderr and only flushes at process exit.
- **Fix**: Always use `--no-capture-output` for `conda run` commands in tmux sessions.
- Applied to: RPC server launch command, IK subprocess in `ik_utils.py`.

### IK Subprocess Logging
- `ik_utils.py` now redirects IK subprocess stdout/stderr to `<ik_root_out_dir>/logs/ik_subprocess.log`.
- Log written with `subprocess.run(..., stdout=log_f, stderr=log_f)`.

## tmux Sessions
- `rpc_server`: OmniGibson RPC server — `conda run --no-capture-output -n behavior python og_rpc_server.py --host 127.0.0.1 --port 5556`
- `render`: Main render pipeline — `conda run --no-capture-output -n gsplat_wg python render_cam_delta_nvs.py --config configs/config_cam_delta_mar20_test.yaml`

## Bugs Fixed

### 1. RPC `TimeoutError` not retried
- **Problem**: `ik_pipeline_rpc.py` retry loop catches `ConnectionRefusedError` but not `TimeoutError`. When the server was busy reinitializing after a client disconnect, connections timed out instead of being refused and the loop didn't retry.
- **Status**: Switched to `ik_pipeline.py` (non-RPC) to avoid this entirely.

### 2. `circular_traj_deltas.json` is per-demo format
- The JSON has structure `{demo_name: {base_deltas, cam_deltas, centroid_world, centroid_sim}}`.
- `render_cam_delta_nvs.py` (post git pull) already handles this: creates a flat temp JSON per demo before calling the IK pipeline.
- `ik_pipeline_rpc.py` line 280: added `demo_entry = poses_json.get(demo_stem, poses_json)` to handle both formats.

## Final Working Config (`config_cam_delta_mar20_test.yaml`)
```yaml
use_rpc: false          # use ik_pipeline.py (local OmniGibson, not RPC)
ik_overwrite: true      # overwrite existing partial IK output
ik_single_frame: true   # one frame per delta (fast verification)
render_robot: true
```

## Run Command
```bash
# Terminal 1 (rpc_server session) — only needed if use_rpc: true
cd /home/ec2-user/3dmoma-action-generation
conda run --no-capture-output -n behavior python og_rpc_server.py --host 127.0.0.1 --port 5556

# Terminal 2 (render session)
cd /home/ec2-user/pipeline-momasplat
conda run --no-capture-output -n gsplat_wg python render_cam_delta_nvs.py --config configs/config_cam_delta_mar20_test.yaml
```

## Status at Session End
- IK pipeline (`ik_pipeline.py`) running, ~3.8s/frame, ~97 frames for demo_21 (~6 min remaining).
- NVS render will follow automatically once IK completes.
- Output: `/mnt/efs/27th_feb_exp3_processed/ik_pipeline_test_mar20_v2/frames/demo_21/`
