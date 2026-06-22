# `colmap-env` Conda Environment Setup

The COLMAP / Structure-from-Motion environment used by the scene-reconstruction stage
(`run_scene_gsplat_with_gsam.py`, the epic-fields COLMAP step) and by the object-alignment
Sim3 step. It provides the `colmap` CLI, the `pycolmap` Python bindings, and the small set
of Python helpers the pipeline's COLMAP/utility scripts import.

**Key versions (as installed on this box):**
- Python 3.11
- COLMAP 4.0.4 (conda-forge, CUDA build)
- pycolmap 4.0.4
- numpy 2.x (this env is independent of the gsplat/OmniGibson `numpy<2` pin)

> This is a separate, lightweight env from `gsplat_wg_og`
> ([conda_env.md](conda_env.md)). COLMAP is installed from conda-forge, which bundles its
> own CUDA runtime + all native deps (Ceres, Eigen, FLANN, Qt, etc.), so it does **not**
> need a matching system CUDA toolkit.

---

## Prerequisites

- Miniconda installed (`/home/ec2-user/miniconda3`)
- conda-forge reachable
- An NVIDIA GPU + driver (the conda-forge COLMAP is a CUDA build; it also runs CPU-only if
  no GPU is present, just slower)
- The epic-fields code checked out (the scene config points at it via
  `paths.epic_fields_code_dir`), e.g. `/home/ec2-user/epic-fields-code`

---

## Step 1 — Create the environment

```bash
conda create -n colmap-env python=3.11 -y
```

---

## Step 2 — Install COLMAP + pycolmap from conda-forge

This single command pulls COLMAP and its entire native dependency stack
(Ceres 2.2, Eigen, FLANN, FreeImage, gflags/glog, Boost, METIS, Qt5, SQLite) plus the
matching `pycolmap` bindings:

```bash
conda install -n colmap-env -c conda-forge colmap=4.0.4 pycolmap=4.0.4 -y
```

Verify the binary and bindings:

```bash
conda run -n colmap-env colmap -h | head -3        # COLMAP 4.0.4 ... with CUDA
conda run -n colmap-env python -c "import pycolmap; print('pycolmap', pycolmap.__version__)"
```

---

## Step 3 — Install the Python helpers

The pipeline's COLMAP/epic-fields and utility scripts import these:

```bash
conda run -n colmap-env pip install \
    numpy scipy opencv-python-headless pillow tqdm PyYAML \
    ConfigArgParse pyquaternion matplotlib \
    open3d moviepy imageio-ffmpeg plotly pandas scikit-learn
```

- `ConfigArgParse`, `PyYAML` — config parsing for the epic-fields / pipeline scripts
- `pycolmap` (Step 2), `numpy`, `scipy`, `pyquaternion` — reading/transforming the sparse model
- `opencv-python-headless`, `pillow`, `imageio-ffmpeg`, `moviepy` — frame/video I/O
- `open3d`, `plotly`, `matplotlib` — point-cloud / camera visualization sanity checks

---

## Step 4 — Verify

```bash
conda run -n colmap-env python -c "
import pycolmap; print('pycolmap:', pycolmap.__version__)
import numpy as np; print('numpy:', np.__version__)
import cv2; print('opencv:', cv2.__version__)
import open3d; print('open3d: OK')
import configargparse, yaml, scipy, pyquaternion
print('ALL OK')
"
conda run -n colmap-env colmap -h | head -1
```

Expected:
```
pycolmap: 4.0.4
numpy: 2.x
opencv: 4.x
open3d: OK
ALL OK
COLMAP 4.0.4 -- Structure-from-Motion and Multi-View Stereo
```

---

## Usage in the pipeline

Referenced by the scene config as `env.colmap_env: "colmap-env"` (see
`configs/scene_pipeline_conf.yaml`). The scene script shells COLMAP out through this env
during the `colmap` sub-stage:

```bash
python run_scene_gsplat_with_gsam.py --config configs/scene_<scene>.yaml
```

---

## Known pitfalls

| Issue | Cause | Fix |
|-------|-------|-----|
| `colmap: command not found` | running outside the env | prefix with `conda run -n colmap-env` (or activate it) |
| COLMAP runs on CPU only / very slow | no usable GPU visible | check `nvidia-smi`; the conda-forge build still works CPU-only |
| `pycolmap` import / model-read errors | `pycolmap` version ≠ `colmap` that wrote the model | keep both pinned to 4.0.4 (Step 2 installs the matching pair) |
| Qt / `xcb` plugin errors on a headless box | COLMAP GUI deps need a display | use only the CLI sub-commands (the pipeline does); set `QT_QPA_PLATFORM=offscreen` if a tool forces Qt init |
