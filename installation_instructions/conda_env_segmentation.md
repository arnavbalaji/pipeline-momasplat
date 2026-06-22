# Segmentation Environments Setup — `gsam2` + `sam2`

The segmentation stage (**Step 1**, `run_segmentation_parallel.py`) uses **two** conda envs
and **two** external repos:

- **`gsam2`** — [Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2): turns the
  `class_name` text prompt into an initial box/mask (GroundingDINO 1.5 + SAM2).
- **`sam2`** — [SAM 2](https://github.com/facebookresearch/sam2): propagates the click/box
  through each demo video and does mask post-processing.

> **Note on grounding.** Unlike the other env docs, these two envs are **not installed on
> this machine** — `run_segmentation_parallel.py` hardcodes their repo paths at the top of
> the file (edit them for your setup):
> ```python
> GSAM_SCRIPT   = ".../Grounded-SAM-2/grounded_sam2_gd1.5_demo.py"
> GSAM_WORK_DIR = ".../Grounded-SAM-2"
> SAM2_WORK_DIR = ".../sam2"
> ```
> The env *names* come from the config (`env.gsam_env`, `env.sam2_env`). The steps below are
> the upstream install recipes plus the project-specific scripts the pipeline calls; adjust
> versions to your CUDA.

---

## `sam2` env (SAM 2)

```bash
git clone https://github.com/facebookresearch/sam2.git   # -> SAM2_WORK_DIR
cd sam2
conda create -n sam2 python=3.10 -y
conda run -n sam2 pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
conda run -n sam2 pip install -e .
# extra deps used by the pipeline's parallel scripts
conda run -n sam2 pip install opencv-python pillow numpy tqdm natsort
# checkpoints
cd checkpoints && ./download_ckpts.sh && cd ..
```

**Project-specific scripts** the pipeline expects to live *inside* `SAM2_WORK_DIR` (they are
not part of upstream SAM2 — copy them in from this project / the original machine):
- `notebooks/run_sam_video_parallel.py` — SAM2 video propagation across demos
- `generate_masked_rgb_parallel.py` — writes `masked_rgb_*` from masks
- (the pipeline also calls `segmentation_utils/sam2_sanity_check.py` from *this* repo)

Verify:
```bash
conda run -n sam2 python -c "import torch, sam2; print('sam2 OK', torch.cuda.is_available())"
```

---

## `gsam2` env (Grounded-SAM-2)

```bash
git clone https://github.com/IDEA-Research/Grounded-SAM-2.git   # -> GSAM_WORK_DIR
cd Grounded-SAM-2
conda create -n gsam2 python=3.10 -y
conda run -n gsam2 pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
# SAM2 (vendored) + Grounding DINO deps, per the repo README
conda run -n gsam2 pip install -e .
conda run -n gsam2 pip install --no-build-isolation -e grounding_dino
conda run -n gsam2 pip install opencv-python supervision pycocotools transformers addict yapf timm dds-cloudapi-sdk
# download SAM2 + GroundingDINO checkpoints per the repo's checkpoints/ + gdino_checkpoints/ scripts
```

The pipeline calls `grounded_sam2_gd1.5_demo.py` (the **GroundingDINO 1.5** variant), which
uses the DDS cloud API — set your token:
```bash
export DDS_API_TOKEN=<your_token>   # required by the gd1.5 demo
```
(If you prefer a fully local model, switch `GSAM_SCRIPT` to the repo's local
`grounded_sam2_local_demo.py` / HF variant and download those weights instead.)

Verify:
```bash
conda run -n gsam2 python -c "import torch, sam2, groundingdino; print('gsam2 OK', torch.cuda.is_available())"
```

---

## Wiring it into the pipeline

In your segmentation config (e.g. `example_configs/milk_bottle/segmentation_milk.yaml`):
```yaml
env:
  gsam_env: "gsam2"
  sam2_env: "sam2"
```
and set `GSAM_SCRIPT` / `GSAM_WORK_DIR` / `SAM2_WORK_DIR` at the top of
`run_segmentation_parallel.py` to your clones. Then Step 1 runs GSAM (text prompt → initial
masks), a manual click-verify gate, SAM2 propagation, and mask post-processing.

---

## Known pitfalls

| Issue | Cause | Fix |
|-------|-------|-----|
| `FileNotFoundError` on `run_sam_video_parallel.py` / `generate_masked_rgb_parallel.py` | project scripts not present in `SAM2_WORK_DIR` | copy them into the sam2 clone (they're not upstream) |
| gd1.5 demo auth error | missing `DDS_API_TOKEN` | export the token, or switch to a local GroundingDINO variant |
| GroundingDINO build fails | needs CUDA + `--no-build-isolation` | install torch first, then `pip install --no-build-isolation -e grounding_dino` |
| wrong repo paths | `GSAM_*`/`SAM2_WORK_DIR` constants point at another machine | edit the constants at the top of `run_segmentation_parallel.py` |
