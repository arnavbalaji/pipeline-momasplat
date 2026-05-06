"""Wandb logging helpers for the preprocess-and-segment pipeline.

A pipeline pass spans multiple Python processes in different conda envs
(`wg`, `gsam2`, `sam2`). The parent process calls `init_run` once to create
the wandb run and write `<output_root>/.wandb_env`; subsequent processes
inherit the `WANDB_*` env vars (or read the file) and call `resume_run` to
rejoin the same run.

All functions no-op gracefully when wandb is unavailable, when
`WANDB_DISABLED=true`, or when the run has not been initialized.
"""
from __future__ import annotations

import math
import os
import socket
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np

WANDB_ENV_FILENAME = ".wandb_env"

_wandb = None
_run = None


def _ensure_wandb_api_key():
    """Populate WANDB_API_KEY from one of (priority high → low):
      1) already set in env (no-op).
      2) ~/.netrc (wandb's own fallback — leave alone).
      3) WANDB_API_KEY_FILE env var pointing at a single-line key file.
      4) /mnt/efs/.secrets/wandb_api_key (EFS shared secret).
    Without this fallback, wandb.init() drops into interactive auth in tmux
    subshells where the parent shell's WANDB_API_KEY didn't propagate.
    """
    if os.environ.get("WANDB_API_KEY"):
        return
    candidates = []
    file_override = os.environ.get("WANDB_API_KEY_FILE")
    if file_override:
        candidates.append(file_override)
    candidates.append("/mnt/efs/.secrets/wandb_api_key")
    for p in candidates:
        try:
            with open(p) as f:
                key = f.read().strip()
            if key:
                os.environ["WANDB_API_KEY"] = key
                return
        except OSError:
            continue


def _try_import_wandb():
    global _wandb
    if _wandb is not None:
        return _wandb
    if os.environ.get("WANDB_DISABLED", "").lower() in ("1", "true", "yes"):
        return None
    _ensure_wandb_api_key()
    try:
        import wandb as _w
        _wandb = _w
        return _w
    except ImportError:
        print("[wandb_logging] wandb not installed in this env; logging disabled.")
        return None


def _git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent.parent,
            stderr=subprocess.DEVNULL,
        ).decode().strip()
        return out or None
    except Exception:
        return None


def _write_env_file(output_root: str | Path, run_id: str, project: str) -> Path:
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    path = output_root / WANDB_ENV_FILENAME
    lines = [
        f"WANDB_RUN_ID={run_id}",
        f"WANDB_PROJECT={project}",
        f"WANDB_RESUME=allow",
    ]
    # Persist EFS staging paths so any process that reads .wandb_env knows
    # where to rsync its outputs back to (downstream of preprocessing).
    for k in ("ORIG_INPUT_DIR", "ORIG_OUTPUT_ROOT"):
        v = os.environ.get(k)
        if v:
            lines.append(f"{k}={v}")
    path.write_text("\n".join(lines) + "\n")
    return path


def init_run(input_dir: str | Path, output_root: str | Path,
             stage: str = "pipeline",
             project: str | None = None,
             run_name_suffix: str | None = None,
             write_env: bool = True):
    """Parent-process init. Creates the run and writes <output_root>/.wandb_env.

    Args:
        project: explicit wandb project name override. When None, derive from
            basename of ORIG_INPUT_DIR (if set) or `input_dir`.
        run_name_suffix: appended to the auto-generated `YYYY-MM-DD_HHMM` run
            name (e.g. "scene_gsplat" → "2026-05-06_0319_scene_gsplat"). Use
            this when a single dataset has multiple independent stages each
            wanting their own run page (preprocess+segmentation share one run;
            scene_gsplat is a separate run since it can be re-invoked many
            times for the same dataset).
        write_env: when True, persist WANDB_RUN_ID/WANDB_PROJECT to
            `<output_root>/.wandb_env` so subsequent stages on the same
            machine resume this run. Set False for stages that should NOT
            clobber the parent pipeline's `.wandb_env` (e.g. scene_gsplat
            running after a preprocessing run).
    """
    global _run
    wandb = _try_import_wandb()
    if wandb is None:
        return None

    if project is None:
        # Prefer ORIG_INPUT_DIR for the project name when the shell driver staged
        # data from EFS — basename of the staged path is just "input" otherwise.
        project_source = os.environ.get("ORIG_INPUT_DIR") or str(input_dir)
        project = Path(os.path.realpath(project_source)).name
    base_name = datetime.now().strftime("%Y-%m-%d_%H%M")
    run_name = f"{base_name}_{run_name_suffix}" if run_name_suffix else base_name

    config = {
        "input_dir": str(Path(input_dir).resolve()),
        "output_dir": str(Path(output_root).resolve()),
        "host": socket.gethostname(),
        "git_sha": _git_sha(),
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
        "stage": stage,
    }
    # If the shell driver staged data from /mnt/efs to local NVMe, record the
    # original (pre-staging) paths so the run page shows where data really
    # came from / lands.
    orig_in = os.environ.get("ORIG_INPUT_DIR")
    orig_out = os.environ.get("ORIG_OUTPUT_ROOT")
    if orig_in and orig_in != config["input_dir"]:
        config["original_input_dir"] = orig_in
    if orig_out and orig_out != config["output_dir"]:
        config["original_output_dir"] = orig_out
    _run = wandb.init(project=project, name=run_name, config=config,
                      resume="allow")
    if write_env:
        _write_env_file(output_root, _run.id, project)
    print(f"[wandb_logging] init: project={project} run={run_name} id={_run.id}")
    return _run


def resume_run(output_root: str | Path | None = None):
    """Child-process init. Rejoins an existing run via env vars or `.wandb_env`.

    Returns the run object if successful, else None. Idempotent.
    """
    global _run
    if _run is not None:
        return _run
    wandb = _try_import_wandb()
    if wandb is None:
        return None

    if not os.environ.get("WANDB_RUN_ID") and output_root is not None:
        env_path = Path(output_root) / WANDB_ENV_FILENAME
        if env_path.exists():
            for line in env_path.read_text().splitlines():
                if "=" in line and not line.startswith("#"):
                    k, v = line.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip())

    run_id = os.environ.get("WANDB_RUN_ID")
    project = os.environ.get("WANDB_PROJECT")
    if not run_id or not project:
        print("[wandb_logging] no WANDB_RUN_ID/PROJECT in env; logging disabled.")
        return None

    _run = wandb.init(project=project, id=run_id, resume="allow")
    return _run


def get_run():
    return _run


def finish():
    global _run
    if _run is not None:
        _run.finish()
        _run = None


# ---------------------------------------------------------------------------
# Logging primitives (safe no-op when run is None)
# ---------------------------------------------------------------------------

def sample_evenly(seq: Sequence, n: int) -> list:
    if not seq:
        return []
    if len(seq) <= n:
        return list(seq)
    idx = np.linspace(0, len(seq) - 1, n).round().astype(int)
    return [seq[i] for i in idx]


def _to_bgr_uint8(img: np.ndarray) -> np.ndarray:
    if img.dtype != np.uint8:
        img = img.astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    return img


# Default max long-side for wandb media. Raw 1920x1080 frames bloat artifacts
# and the wandb inline preview chokes past a few MB; 720 keeps clips small while
# still being legible. Override per-call when full res matters.
WANDB_PREVIEW_MAX_SIDE = 720


def _downsize_to_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    long_side = max(h, w)
    if long_side <= max_side:
        return img
    scale = max_side / long_side
    nw, nh = int(round(w * scale)), int(round(h * scale))
    return cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)


def log_frame_grid(key: str, frames: Iterable,
                   max_frames: int = 12,
                   max_side: int = WANDB_PREVIEW_MAX_SIDE) -> None:
    """Sample up to `max_frames` evenly, tile into a grid image, log to wandb.

    Renders as a single PNG (a contact sheet) in the wandb UI — no video
    encoding, no moviepy dependency, no browser playback issues. The grid is
    sized so its long side is approximately `max_side` pixels.

    `frames` may be a list of file paths (str/Path) or in-memory ndarrays
    (BGR or RGBA, uint8). Silently skips when the run is None.
    """
    if _run is None:
        return
    wandb = _try_import_wandb()
    if wandb is None:
        return

    frames = list(frames)
    sampled = sample_evenly(frames, max_frames)
    if not sampled:
        return

    decoded = []
    for f in sampled:
        if isinstance(f, (str, Path)):
            img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
            if img is None:
                continue
            decoded.append(_to_bgr_uint8(img))
        else:
            decoded.append(_to_bgr_uint8(np.asarray(f)))
    if not decoded:
        return

    n = len(decoded)
    cols = int(math.ceil(math.sqrt(n)))
    rows = int(math.ceil(n / cols))

    # Each cell sized so the full grid's long side is ~max_side.
    h0, w0 = decoded[0].shape[:2]
    cell_w = max(1, max_side // cols)
    cell_h = max(1, int(round(h0 * (cell_w / w0))))

    cells = [cv2.resize(f, (cell_w, cell_h)) for f in decoded]
    while len(cells) < rows * cols:
        cells.append(np.zeros((cell_h, cell_w, 3), dtype=np.uint8))

    grid_rows = [np.concatenate(cells[i * cols:(i + 1) * cols], axis=1)
                 for i in range(rows)]
    grid_bgr = np.concatenate(grid_rows, axis=0)
    grid_rgb = cv2.cvtColor(grid_bgr, cv2.COLOR_BGR2RGB)
    _run.log({key: wandb.Image(grid_rgb)})


# Backward-compat alias: callers wanting a "video preview" now get a frame
# grid image. fps is ignored.
def log_video_preview(key, frames, fps=4, max_frames=12,
                      max_side=WANDB_PREVIEW_MAX_SIDE):
    log_frame_grid(key, frames, max_frames=max_frames, max_side=max_side)


def log_image(key: str, image,
              max_side: int = WANDB_PREVIEW_MAX_SIDE) -> None:
    """Log an image to wandb after downsizing to `max_side` on the long edge.

    `image` may be a path or an ndarray (BGR/RGB/RGBA). Pass `max_side=None`
    to skip the downsize.
    """
    if _run is None:
        return
    wandb = _try_import_wandb()
    if wandb is None:
        return
    if isinstance(image, (str, Path)):
        arr = cv2.imread(str(image), cv2.IMREAD_UNCHANGED)
        if arr is None:
            return
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        elif arr.ndim == 3 and arr.shape[2] == 4:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGBA)
    else:
        arr = np.asarray(image)
        if arr.ndim == 3 and arr.shape[2] == 3:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    if max_side is not None:
        arr = _downsize_to_max(arr, max_side)
    _run.log({key: wandb.Image(arr)})


def log_table(key: str, rows: list[list], columns: list[str]) -> None:
    if _run is None:
        return
    wandb = _try_import_wandb()
    if wandb is None:
        return
    table = wandb.Table(columns=list(columns), data=[list(r) for r in rows])
    _run.log({key: table})


def log_metrics(d: dict, step: int | None = None) -> None:
    if _run is None:
        return
    if step is None:
        _run.log(d)
    else:
        _run.log(d, step=step)


def log_step_timing(step_name: str, seconds: float) -> None:
    log_metrics({
        f"timing/{step_name}_seconds": float(seconds),
        f"timing/{step_name}_minutes": float(seconds) / 60.0,
    })
