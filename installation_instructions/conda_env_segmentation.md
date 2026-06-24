# Segmentation Environments Setup — `gsam2` + `sam2`

The segmentation stage (**Step 1**, `run_segmentation_parallel.py`) uses **two** conda envs
and **two** external repos:

- **`gsam2`** — [Grounded-SAM-2](https://github.com/IDEA-Research/Grounded-SAM-2): runs the
  `grounded_sam2_gd1.5_demo.py` driver to turn the `class_name` text prompt into initial
  masks (GroundingDINO 1.5 + SAM2).
- **`sam2`** — the [`sam2-momasplat`](https://github.com/SateeshKumar21/sam2-momasplat) fork
  of [SAM 2](https://github.com/facebookresearch/sam2): propagates masks through each demo
  video and does post-processing. The fork bundles the pipeline's parallel scripts.

## How the pipeline invokes them

Repo, script, and env names are **config-driven** (defaults preserve prior behavior):

```python
# run_segmentation_parallel.py
DEFAULT_GSAM_REPO   = "/data/sateesh/gsam2/Grounded-SAM-2"
DEFAULT_GSAM_SCRIPT = "grounded_sam2_gd1.5_demo.py"
DEFAULT_SAM2_REPO   = "/home/ec2-user/sam2-momasplat"
GSAM_WORK_DIR = env_cfg.get('gsam_repo', DEFAULT_GSAM_REPO)
GSAM_SCRIPT   = os.path.join(GSAM_WORK_DIR, env_cfg.get('gsam_script', DEFAULT_GSAM_SCRIPT))
SAM2_WORK_DIR = env_cfg.get('sam2_repo', DEFAULT_SAM2_REPO)
```

- **GSAM step** (cwd = `GSAM_WORK_DIR`, env = `gsam_env`):
  `python3 <gsam_repo>/grounded_sam2_gd1.5_demo.py --data_dir <il_frames_padded> --class_name "<class>" --output_dir <out>`
  (multi-object: `--class_names_json` + `--mapping_json` instead of `--class_name`).
- **SAM2 step** (cwd = `SAM2_WORK_DIR`, env = `sam2_env`):
  `python3 notebooks/run_sam_video_parallel.py …`, then `generate_masked_rgb_parallel.py`.

Set these in the segmentation config:
```yaml
env:
  gsam_env:  "gsam2"
  sam2_env:  "sam2"
  # optional repo overrides (else the DEFAULT_* paths above are used):
  # gsam_repo:   /path/to/Grounded-SAM-2
  # gsam_script: grounded_sam2_gd1.5_demo.py
  # sam2_repo:   /home/ec2-user/sam2-momasplat
```

---

## `sam2` env (sam2-momasplat fork)

Default location `sam2_repo = /home/ec2-user/sam2-momasplat`. The fork is private — clone
over SSH. It already contains the pipeline's `notebooks/run_sam_video_parallel.py` and
`generate_masked_rgb_parallel.py` (these are *not* in upstream SAM2).

```bash
git clone git@github.com:SateeshKumar21/sam2-momasplat.git /home/ec2-user/sam2-momasplat
cd /home/ec2-user/sam2-momasplat
conda create -n sam2 python=3.10 -y
conda run -n sam2 pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
conda run -n sam2 pip install -e .
conda run -n sam2 pip install opencv-python pillow numpy tqdm natsort
cd checkpoints && ./download_ckpts.sh && cd ..   # SAM2 weights
```

Verify:
```bash
conda run -n sam2 python -c "import torch, sam2; print('sam2 OK', torch.cuda.is_available())"
```

> **This must be its own env from the fork — do not reuse `gsam2` for the SAM2 step.**
> The pipeline's frames are PNG (`000000.png`); only the **fork's** `sam2/utils/misc.py`
> loader accepts `.png`, while stock SAM2 (e.g. the one bundled in Grounded-SAM-2 / `gsam2`)
> is JPG-only and fails with `RuntimeError: no images found in .../rgb`.
>
> The fork's `notebooks/run_sam_video_parallel.py` hardcodes a SAM2 checkpoint path; it now
> reads `$SAM2_CHECKPOINT` (falling back to the Grounded-SAM-2 copy), so you can reuse one
> download: `export SAM2_CHECKPOINT=/home/ec2-user/Grounded-SAM-2/checkpoints/sam2.1_hiera_large.pt`.

---

## `gsam2` env (Grounded-SAM-2)

Default location `gsam_repo = /data/sateesh/gsam2/Grounded-SAM-2`. Clone upstream and add the
driver the pipeline calls.

```bash
git clone https://github.com/IDEA-Research/Grounded-SAM-2.git   # -> gsam_repo
cd Grounded-SAM-2
conda create -n gsam2 python=3.10 -y
conda run -n gsam2 pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
conda run -n gsam2 pip install -e .
conda run -n gsam2 pip install --no-build-isolation -e grounding_dino
conda run -n gsam2 pip install opencv-python supervision pycocotools "transformers==4.44.2" addict yapf timm dds-cloudapi-sdk natsort
# download SAM2 + GroundingDINO checkpoints (cd checkpoints && bash download_ckpts.sh; cd ../gdino_checkpoints && bash download_ckpts.sh)
```

> **Verified gotchas (from an actual run):**
> - **Pin `transformers<5`** (e.g. `4.44.2`). GroundingDINO breaks on `transformers` 5.x with
>   `AttributeError: 'BertModel' object has no attribute 'get_head_mask'`.
> - When building `grounding_dino`, run `pip` **inside** the env — don't override `PATH`
>   (e.g. `env PATH=/cuda/bin:$PATH`) as that drops the env's bin and falls back to base
>   python (no torch). Use `conda run -n gsam2 bash -c 'export CUDA_HOME=...; export PATH=$CUDA_HOME/bin:$PATH; pip install --no-build-isolation -e grounding_dino'`.
> - `natsort` is needed by the SAM2 video-propagation script.

There are two GSAM drivers, selected via `env.gsam_script`:

**A. Local driver (recommended) — `grounded_sam2_local_multiclass.py` (in this repo).**
A fully-local Grounded-SAM-2 driver shipped in pipeline-momasplat, CLI-compatible with
`run_segmentation_parallel.py` (`--data_dir`, `--class_name` *or* `--class_names_json`,
`--mapping_json` (accepted, ignored), `--output_dir`, `--start_frame`). For each `demo_*/rgb/`
it runs **local GroundingDINO (SwinT-OGC) + SAM2.1-hiera-large** on the first frame, picks the
best box per class, and writes `<output_dir>/start_clicks.json` + per-demo annotated previews.
**No DDS token / cloud API.** Point the config at it (an absolute `gsam_script` overrides the
`gsam_repo` join):
```yaml
env:
  gsam_script: /home/ec2-user/pipeline-momasplat/grounded_sam2_local_multiclass.py
```
It still imports `sam2` + `grounding_dino` and loads checkpoints from the Grounded-SAM-2 repo,
but the repo location is **auto-resolved** (no path to hand-edit): `--gsam_repo` → `$GSAM_REPO`
→ current dir → known locations (`~/Grounded-SAM-2`, `/home/ec2-user/Grounded-SAM-2`,
`/data/sateesh/gsam2/Grounded-SAM-2`). Since `run_segmentation_parallel.py` runs it with
cwd = the gsam repo, the pipeline case needs no config. It still needs that repo's
`sam2.1_hiera_large.pt` + `groundingdino_swint_ogc.pth` weights and the `gsam2` env's packages.

**B. Cloud driver — `grounded_sam2_gd1.5_demo.py` (default).**
The default `gsam_script`. Uses **GroundingDINO 1.5** via the DDS cloud API; the
project-customized version takes `--data_dir / --class_name / --output_dir`
(`--class_names_json / --mapping_json` for multi-object). Stock upstream doesn't take those
flags, so place the customized variant at `<gsam_repo>/grounded_sam2_gd1.5_demo.py`.

It needs a DDS API token. **Set it in the segmentation config** (not hand-edited into the
script) — `run_segmentation_parallel.py` reads it and exports `DDS_API_TOKEN` to the GSAM
subprocess:
```yaml
env:
  dds_api_token: "<your_token>"            # inline, or:
  # dds_api_token_file: ~/.dds_api_token   # read the token from a file instead
```
(The driver then reads `os.environ["DDS_API_TOKEN"]`. The local driver in A ignores this.)

Verify the env:
```bash
conda run -n gsam2 python -c "import torch, sam2, groundingdino; print('gsam2 OK', torch.cuda.is_available())"
```

---

## Known pitfalls

| Issue | Cause | Fix |
|-------|-------|-----|
| `Permission denied (publickey)` cloning `sam2-momasplat` | private repo | use the SSH URL with a key on your GitHub account |
| `grounded_sam2_gd1.5_demo.py: unrecognized arguments` | stock upstream demo, not the customized driver | install the project's `grounded_sam2_gd1.5_demo.py` into `gsam_repo` |
| gd1.5 demo auth error | DDS token not set | set `env.dds_api_token` (or `env.dds_api_token_file`) in the config, or use the local driver (A) |
| GroundingDINO build fails | needs CUDA + `--no-build-isolation` | install torch first, then `pip install --no-build-isolation -e grounding_dino` |
| wrong repo path | defaults point at another machine (`/data/sateesh/...`) | set `env.gsam_repo` / `env.sam2_repo` in the config |
