import os
from pathlib import Path
from nerfbaselines import new_cameras, load_checkpoint
from wildgaussians.datasets.colmap import load_colmap_dataset


def _find_sparse_path(colmap_dir: str) -> str:
    """Find the subdirectory containing cameras.bin/txt within a COLMAP model dir.

    Probes sparse/1 first (nerfbaselines convention / bundle-adjusted model),
    then sparse/0 (raw colmap mapper output, e.g. epic-fields pipeline),
    then sparse/ and the root itself as fallbacks.
    """
    root = Path(colmap_dir)
    for candidate in ["sparse/1", "sparse/0", "sparse", "."]:
        p = root / candidate
        if (p / "cameras.bin").exists() or (p / "cameras.txt").exists():
            return candidate
    raise FileNotFoundError(f"No COLMAP sparse model found under {colmap_dir}")


def load_colmap_cameras(colmap_dir: str, images_dir: str = None) -> dict:
    """Load all cameras from a COLMAP model dir (containing sparse/).

    images_dir: path to the directory containing the source images. If not
    provided, load_colmap_dataset will attempt to auto-detect it.
    """
    return load_colmap_dataset(
        colmap_dir,
        colmap_path=_find_sparse_path(colmap_dir),
        images_path=Path(os.path.abspath(images_dir)) if images_dir else None,
    )


def make_camera(pose, intrinsics, image_size, camera_model_int):
    """Build a nerfbaselines Cameras object for a single camera."""
    return new_cameras(
        poses=pose,
        intrinsics=intrinsics,
        image_sizes=image_size,
        camera_models=camera_model_int,
    )


def render_frame(method, camera, outputs=("color",)):
    """Render a single camera. Returns dict keyed by output name."""
    dtypes = {"color": "uint8", "depth": "float32"}
    return method.render(camera, options={
        "output_type_dtypes": {k: dtypes[k] for k in outputs if k in dtypes},
        "outputs": list(outputs),
    })
