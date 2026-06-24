# `gsplat_wg_og` Conda Environment Setup

This environment merges the gsplat/WildGaussians rendering stack with OmniGibson/IsaacSim (BEHAVIOR-1K) into a single Python 3.10 conda env.

**Key versions:**
- Python 3.10
- torch 2.6.0+cu124 (CUDA 12.4)
- numpy < 2.0
- OmniGibson 3.7.2 / IsaacSim 4.5.0.0

---

## Prerequisites

- CUDA 12.4 available (`nvcc --version`)
- Miniconda installed
- GitHub (SSH) access to the forks used below — they are cloned in the steps:
  - `$OBJ_GSPLAT_DIR` — https://github.com/SateeshKumar21/object-gsplat (cloned in Step 6)
  - `$WG_DIR` — https://github.com/SateeshKumar21/wild-gaussians (cloned in Step 6)
  - `/home/ec2-user/BEHAVIOR-1K` — present (used by Step 4's `setup.sh`)

---

## Step 1 — Create the conda environment

```bash
conda create -n gsplat_wg_og python=3.10 -c conda-forge -y
```

Install GLM (required to compile gsplat CUDA extensions):

```bash
conda install -n gsplat_wg_og -c conda-forge glm -y
```

---

## Step 2 — Install PyTorch (CUDA 12.4)

Must be done before any CUDA extension builds:

```bash
conda run -n gsplat_wg_og pip install \
    torch==2.6.0+cu124 \
    torchvision==0.21.0+cu124 \
    torchaudio==2.6.0+cu124 \
    --index-url https://download.pytorch.org/whl/cu124
```

Pin triton to the version compatible with torch 2.6.0:

```bash
conda run -n gsplat_wg_og pip install triton==3.2.0
```

---

## Step 3 — Install core Python packages

Install numpy pinned below 2.0 (required by OmniGibson and IsaacSim):

```bash
conda run -n gsplat_wg_og pip install "numpy<2"
```

Install the rest of the gsplat_wg package set:

```bash
conda run -n gsplat_wg_og pip install \
    absl-py annotated-types antlr4-python3-runtime anyio attrs \
    certifi charset-normalizer click colorlog contourpy cycler \
    docstring_parser embreex filelock fonttools fsspec gitdb GitPython \
    grpcio h11 h5py httpcore httpx idna ImageIO imageio-ffmpeg \
    jaxtyping Jinja2 joblib jsonschema jsonschema-specifications \
    kiwisolver lightning-utilities lxml manifold3d mapbox_earcut \
    Markdown markdown-it-py MarkupSafe matplotlib mdurl mpmath msgspec \
    nerfbaselines nerfview networkx ninja omegaconf \
    opencv-python opencv-python-headless packaging pillow platformdirs \
    plyfile protobuf pycollada pydantic pydantic_core Pygments pyparsing \
    python-dateutil PyYAML referencing requests rich rpds-py rtree \
    scikit-learn scipy sentry-sdk shapely six smmap splines svg.path \
    sympy tensorboard tensorboard-data-server tensorly threadpoolctl \
    tqdm trimesh typeguard typing_extensions typing-inspection tyro \
    urllib3 vhacdx viser wadler_lindig wandb websockets Werkzeug \
    xxhash yourdfpy zstandard natsort
```

Install the old pure-Python pycolmap (not the newer C++ bindings on PyPI):

```bash
conda run -n gsplat_wg_og pip install \
    "git+https://github.com/rmbrualla/pycolmap@cc7ea4b7301720ac29287dbe450952511b32125e"
```

Install the **`ffmpeg` binary** (data prep's `merge_videos.py` shells out to it; without it
Step 0 fails at the merge with `FileNotFoundError: 'ffmpeg'`). `imageio-ffmpeg` above is the
Python wheel, not the CLI binary:

```bash
conda install -n gsplat_wg_og -c conda-forge ffmpeg -y
```

---

## Step 4 — Install BEHAVIOR-1K (OmniGibson + BDDL + JoyLo + Eval + Primitives)

Run the setup script from inside the BEHAVIOR-1K directory, **without** `--new-env` (to install into the already-active env) and **without** `--dataset` (to skip the large asset download):

```bash
cd /home/ec2-user/BEHAVIOR-1K
conda run -n gsplat_wg_og bash setup.sh \
    --omnigibson --bddl --joylo --eval --primitives \
    --accept-nvidia-eula --accept-conda-tos --accept-dataset-tos
```

> **Note:** The setup script will upgrade torch. Re-pin it immediately after (see Step 5).

---

## Step 5 — Re-pin torch after BEHAVIOR-1K install

The BEHAVIOR setup's `conda install av` step and/or `torchcodec` pull in a newer torch. Re-pin and fix:

```bash
# Set cusparseLt path (needed for torch 2.6.0 on this system)
export CUSPARSELT_LIB=/home/ec2-user/miniconda3/envs/gsplat_wg_og/lib/python3.10/site-packages/nvidia/cusparselt/lib
export LD_LIBRARY_PATH="$CUSPARSELT_LIB:$LD_LIBRARY_PATH"

# Remove torchcodec (it forces torch >= 2.10) and reinstall a compatible version
conda run -n gsplat_wg_og pip uninstall torchcodec -y
conda run -n gsplat_wg_og pip install "torchcodec==0.4.0"

# Re-pin torch 2.6.0
conda run -n gsplat_wg_og pip install \
    torch==2.6.0+cu124 \
    torchvision==0.21.0+cu124 \
    torchaudio==2.6.0+cu124 \
    "numpy<2" \
    triton==3.2.0 \
    --index-url https://download.pytorch.org/whl/cu124
```

Install torch-cluster for the eval suite (pyg wheel for torch 2.6.0+cu124):

```bash
conda run -n gsplat_wg_og \
    env LD_LIBRARY_PATH="$CUSPARSELT_LIB:$LD_LIBRARY_PATH" \
    pip install torch-cluster -f https://data.pyg.org/whl/torch-2.6.0+cu124.html
```

---

## Step 6 — Build and install CUDA extensions

All CUDA extensions must be compiled against torch 2.6.0. Use `--no-build-isolation` so the build subprocess can find torch.

> **Note (system CUDA mismatch):** If the system `nvcc` is a different CUDA version than torch (e.g. system has CUDA 13.0 but torch was built against 12.4), install the matching CUDA 12.4 toolkit into the env before building anything:
> ```bash
> conda install -n gsplat_wg_og -c nvidia cuda-nvcc=12.4.131 cuda-cudart=12.4.127 cuda-cudart-dev=12.4.127 cuda-cccl=12.4.127 cuda-libraries=12.4.0 -y
> ```
> Then pass `CUDA_HOME` and prepend the env's `bin/` to PATH in every build command below (as shown).

Set the shared build env vars once. `ENVROOT` is your conda env's prefix and
`OBJ_GSPLAT_DIR` / `WG_DIR` are wherever you want the forks cloned — adjust all three to your
machine (the `/home/ec2-user/...` values are just examples):

```bash
export ENVROOT=/home/ec2-user/miniconda3/envs/gsplat_wg_og   # or: $(conda info --base)/envs/gsplat_wg_og
export CUSPARSELT_LIB=$ENVROOT/lib/python3.10/site-packages/nvidia/cusparselt/lib
export OBJ_GSPLAT_DIR=$HOME/object-gsplat     # clone target for the object-gsplat fork
export WG_DIR=$HOME/wild-gaussians            # clone target for the wild-gaussians fork
```

### Clone the object-gsplat fork

```bash
git clone git@github.com:SateeshKumar21/object-gsplat.git $OBJ_GSPLAT_DIR
```

### GLM path fix for gsplat

The gsplat build looks for GLM at `gsplat/cuda/csrc/third_party/glm/glm/`:

```bash
mkdir -p $OBJ_GSPLAT_DIR/gsplat/cuda/csrc/third_party/glm
ln -sf $ENVROOT/include/glm \
    $OBJ_GSPLAT_DIR/gsplat/cuda/csrc/third_party/glm/glm
```

### Install gsplat (editable)

```bash
conda run -n gsplat_wg_og \
    env PATH="$ENVROOT/bin:$PATH" \
    CUDA_HOME="$ENVROOT" \
    LD_LIBRARY_PATH="$ENVROOT/lib:$CUSPARSELT_LIB:$LD_LIBRARY_PATH" \
    pip install -e $OBJ_GSPLAT_DIR --no-build-isolation
```

> **Tip:** If pip fails with `No such file or directory: .../bin/isympy`, the sympy entry-point is broken. Fix it:
> ```bash
> rm -f $ENVROOT/bin/isympy
> printf '#!'"$ENVROOT"'/bin/python\nimport sympy\n' > $ENVROOT/bin/isympy
> chmod +x $ENVROOT/bin/isympy
> ```
> Then retry the gsplat install.

### Install WildGaussians (editable)

Clone the fork first (with `--recurse-submodules` — the `diff-gaussian-rasterization` and
`simple-knn` CUDA exts below live in its submodules):

```bash
git clone --recurse-submodules git@github.com:SateeshKumar21/wild-gaussians.git \
    $WG_DIR
# (already cloned? make sure submodules are present:)
# git -C $WG_DIR submodule update --init --recursive
```

Then install it editable:

```bash
conda run -n gsplat_wg_og \
    env PATH="$ENVROOT/bin:$PATH" \
    CUDA_HOME="$ENVROOT" \
    LD_LIBRARY_PATH="$ENVROOT/lib:$CUSPARSELT_LIB:$LD_LIBRARY_PATH" \
    pip install -e $WG_DIR --no-build-isolation
```

### Install diff-gaussian-rasterization and simple-knn

Sources live in the wild-gaussians submodules:

```bash
conda run -n gsplat_wg_og \
    env PATH="$ENVROOT/bin:$PATH" \
    CUDA_HOME="$ENVROOT" \
    LD_LIBRARY_PATH="$ENVROOT/lib:$CUSPARSELT_LIB:$LD_LIBRARY_PATH" \
    pip install $WG_DIR/submodules/diff-gaussian-rasterization \
    --no-build-isolation

conda run -n gsplat_wg_og \
    env PATH="$ENVROOT/bin:$PATH" \
    CUDA_HOME="$ENVROOT" \
    LD_LIBRARY_PATH="$ENVROOT/lib:$CUSPARSELT_LIB:$LD_LIBRARY_PATH" \
    pip install $WG_DIR/submodules/simple-knn \
    --no-build-isolation
```

### Install fused-ssim

Clone at the exact commit used in gsplat_wg, then build with `--no-deps` to prevent torch from being upgraded:

```bash
git clone https://github.com/rahul-goel/fused-ssim.git /tmp/fused-ssim
cd /tmp/fused-ssim && git checkout a7c48d6dd7ac6dc39a7958c7c4452e0b10418f38

conda run -n gsplat_wg_og \
    env PATH="$ENVROOT/bin:$PATH" \
    CUDA_HOME="$ENVROOT" \
    LD_LIBRARY_PATH="$ENVROOT/lib:$CUSPARSELT_LIB:$LD_LIBRARY_PATH" \
    pip install /tmp/fused-ssim --no-build-isolation --no-deps
```

After installing fused-ssim, re-pin torch one final time in case it was bumped:

```bash
conda run -n gsplat_wg_og pip install \
    torch==2.6.0+cu124 "numpy<2" triton==3.2.0 \
    --index-url https://download.pytorch.org/whl/cu124 --no-deps
```

---

## Step 7 — Verify

```bash
export CUSPARSELT_LIB=/home/ec2-user/miniconda3/envs/gsplat_wg_og/lib/python3.10/site-packages/nvidia/cusparselt/lib
export LD_LIBRARY_PATH="$CUSPARSELT_LIB:$LD_LIBRARY_PATH"

conda run -n gsplat_wg_og \
    env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
    OMNI_KIT_ACCEPT_EULA=YES OMNIGIBSON_HEADLESS=1 \
    python -c "
import torch; print('torch:', torch.__version__, '| CUDA:', torch.cuda.is_available())
import numpy as np; print('numpy:', np.__version__)
import omnigibson; print('omnigibson: OK')
import gsplat; print('gsplat: OK')
import diff_gaussian_rasterization; print('diff_gaussian_rasterization: OK')
import simple_knn; print('simple_knn: OK')
import fused_ssim; print('fused_ssim: OK')
import bddl; print('bddl: OK')
print('ALL OK')
"
```

Expected output:
```
torch: 2.6.0+cu124 | CUDA: True
numpy: 1.26.4
omnigibson: OK
gsplat: OK
diff_gaussian_rasterization: OK
simple_knn: OK
fused_ssim: OK
bddl: OK
ALL OK
```

---

## Running scripts (required env vars)

Always set these when running scripts in this env:

```bash
export ENVROOT=/home/ec2-user/miniconda3/envs/gsplat_wg_og
export CUSPARSELT_LIB=$ENVROOT/lib/python3.10/site-packages/nvidia/cusparselt/lib
export LD_LIBRARY_PATH="$ENVROOT/lib:$CUSPARSELT_LIB:$LD_LIBRARY_PATH"

conda run -n gsplat_wg_og \
    env LD_LIBRARY_PATH="$LD_LIBRARY_PATH" \
    python your_script.py [args...]
```

---

## Known pitfalls

| Issue | Cause | Fix |
|-------|-------|-----|
| `torch` upgraded to 2.10+ after BEHAVIOR setup | `torchcodec` requires newer torch | Remove torchcodec, install 0.4.0, re-pin torch |
| `numpy` upgraded to 2.x | conda/pip resolves a newer version | `pip install "numpy<2"` |
| `triton` incompatible | wrong triton version pulled in | `pip install triton==3.2.0` |
| `libcusparseLt.so.0` not found | torch 2.6 requires cusparselt | Set `LD_LIBRARY_PATH` as above |
| `glm/gtc/type_ptr.hpp` missing | GLM submodule not initialized | Create symlink per Step 6 |
| `bin/isympy` missing | broken sympy entry-point after reinstall | Re-create the script per Step 6 note |
| fused_ssim undefined symbol | ABI mismatch (compiled against wrong torch) | Rebuild from clean source with `--no-build-isolation --no-deps` |
