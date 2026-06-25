# `fastvggt` Conda Environment Setup

The structure-estimation environment used by **Step 3 (object reconstruction)**. It runs the
VGGT/FastVGGT structure step (`vggt_script_dir`) and the Sim3 alignment
(`estimate_sim3_from_cameras.py`) — both `run_object_gsplat.py` invokes under the `fastvggt`
env. Grounded in the env actually installed on this machine.

**Key versions:**
- Python 3.10
- torch 2.3.1 / torchvision 0.18.1 (CUDA build)
- numpy 1.26.x (< 2.0)
- pycolmap 3.10.0 + pyceres

---

## Prerequisites

- Miniconda installed
- CUDA available for the torch 2.3.1 build (cu121)
- The **pipeline FastVGGT fork** cloned (this is `vggt_script_dir` in your object config):
  `/home/ec2-user/Fastvggt` — https://github.com/SateeshKumar21/Fastvggt
  > **Use the fork, not upstream `mystorm16/FastVGGT`.** Only the fork's
  > `eval/eval_custom_colmap.py` accepts the args `run_object_gsplat.py` passes
  > (`--wandb_name`, `--demo_names_json`, `--use_center_crop`, `--start_end_frames`,
  > `--intrinsics_json`, `--min_conf_thresh`, `--reference_frame_idx`) and ships
  > `vggt/dependency/np_to_pycolmap.py`. Upstream lacks both and the VGGT stage fails.
  > ```bash
  > git clone git@github.com:SateeshKumar21/Fastvggt.git /home/ec2-user/Fastvggt
  > ```

---

## Step 1 — Create the environment

```bash
conda create -n fastvggt python=3.10 -y
```

## Step 2 — Install requirements

The fork ships a pinned `requirements.txt`:

```bash
cd /home/ec2-user/Fastvggt
conda run -n fastvggt pip install -r requirements.txt
```

This installs (pinned): `torch==2.3.1`, `torchvision==0.18.1`, `numpy==1.26.1`,
`pycolmap==3.10.0`, `pyceres`, `trimesh`, `open3d`, `opencv-python`, `scikit-image`, `scipy`,
`evo`, `matplotlib`, `tqdm`, `Pillow`, `einops`, `safetensors`, `huggingface_hub` — plus the
two **fork extras** the eval needs: **`wandb`** (it logs runs; the VGGT stage fails with
`module 'wandb' has no attribute 'init'` without it) and **`lightglue`** from the VGGSfM fork
(`git+https://github.com/jytime/LightGlue.git`, which provides the `invalid_mask` support BA
uses).

> If `torch==2.3.1` resolves to a CPU build, install the CUDA wheel explicitly:
> ```bash
> conda run -n fastvggt pip install torch==2.3.1 torchvision==0.18.1 \
>   --index-url https://download.pytorch.org/whl/cu121
> ```

## Step 3 — Download the VGGT checkpoint

The structure step needs the VGGT weights (~5 GB). Place them where the FastVGGT runner
expects (`Fastvggt/ckpt/`):

```bash
mkdir -p /home/ec2-user/Fastvggt/ckpt
cd /home/ec2-user/Fastvggt/ckpt
wget https://huggingface.co/facebook/VGGT_tracker_fixed/resolve/main/model_tracker_fixed_e20.pt
```

## Step 4 — Verify

```bash
conda run -n fastvggt python -c "
import torch; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available())
import numpy as np; print('numpy', np.__version__)
import pycolmap, pyceres, einops, trimesh
print('pycolmap', pycolmap.__version__, '| ALL OK')
"
```

Expected: `torch 2.3.1+cu121 | CUDA True`, `numpy 1.26.x`, `ALL OK`.

---

## Usage in the pipeline

`run_object_gsplat.py` (Step 3) runs two stages in this env:
- **VGGT/COLMAP** — the structure step at `vggt_script_dir` (the FastVGGT repo), logged to
  `<output>/pipeline_logs/02_vggt_colmap.log`.
- **Sim3** — `estimate_sim3_from_cameras.py` (in this repo, `sim3_script_dir`), logged to
  `05_estimate_sim3.log`.

Both pick up `env_cfg`/`script_dirs` from `configs/base_obj_config.yaml` (the
`object_milk_idx0.yaml` example inherits it). Make sure `script_dirs.vggt_script_dir` points
at your FastVGGT checkout.

---

## Known pitfalls

| Issue | Cause | Fix |
|-------|-------|-----|
| `numpy` 2.x pulled in | a dep upgraded numpy | `pip install "numpy<2"` (FastVGGT needs 1.26.x) |
| torch is CPU-only | wheel resolved without CUDA | reinstall from the cu121 index (Step 2 note) |
| VGGT ckpt not found | weights missing / wrong path | re-download into `Fastvggt/ckpt/` (Step 3) |
| `pycolmap` model read errors | version skew | keep `pycolmap==3.10.0` in this env (distinct from `colmap-env`'s 4.0.4) |
