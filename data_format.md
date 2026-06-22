# Expected input data format

The pipeline starts from **one directory of raw teleop HDF5 demos** (`demo_*.h5`, globbed +
natural-sorted). Each demo's navigation and manipulation phases are auto-detected from the
action stream, so demos are not pre-cut. For a full run using this format see
[walkthrough_milk_bottle.md](walkthrough_milk_bottle.md).

```
my_task_raw/
  demo_0.h5
  demo_1.h5
  ...
```

## Per-demo HDF5 schema

`T` = number of timesteps (first axis of every dataset).

| Dataset | Shape | dtype | Required | Used for |
|---|---|---|---|---|
| `actions` | `(T, 10)` | float64 | yes | phase segmentation; rebased into augmented rollouts |
| `obs/tiago_head_image` | `(T, 1080, 1920, 3)` | uint8 | yes | per-frame RGB → videos → COLMAP → splat. Defines `T`. |
| `obs/left`, `obs/right` | `(T, 8)` | float64 | yes | end-effector poses (xyz + quat), rebased on base move |
| `obs/base` | `(T, 3)` | float64 | IK only | base `(x, y, yaw)` for OmniGibson IK / rebase |
| `obs/head_joints` | `(T, 2)` | float64 | IK only | head pan/tilt; head re-targeting |
| `obs/torso` | `(T,)` | float64 | IK only | torso lift |
| `obs/left_arm_joints`, `obs/right_arm_joints` | `(T, 7)` | float64 | IK only | arm joint states (IK seed) |
| `obs/left_gripper_joint`, `obs/right_gripper_joint` | `(T, 2)` | float64 | optional | gripper state |
| `obs/base_velocity` | `(T, 3)` | float64 | optional | carried through |
| `obs/tiago_head_depth` | `(T, 540, 960, 1)` | int16 | optional | depth compositing if present |
| `dones`, `rewards` | `(T,)` | bool / int64 | optional | carried through |

- **Minimum for reconstruction** (scene + object): `actions` + `obs/tiago_head_image`.
- **Generation** (IK-validated robot rollouts) additionally needs the full proprioception
  set: `obs/base`, `obs/left`, `obs/right`, `obs/head_joints`, `obs/torso`, `obs/*_arm_joints`.
- Any extra datasets are sliced/copied through untouched.

## Classification & provenance

- **nav vs man:** `metadata.json` next to the processed data —
  `{"nav": ["demo_4", ...], "man": ["demo_0", ...]}`. Scene/object configs also accept a
  `nav_demo:` key (name or list).
- **Merged / multi-viewpoint sets:** `meta.json` records each renamed demo's origin —
  `{"demo_0": {"source_folder": "/abs/path", "original_demo": "demo_0"}}`.
- **Per viewpoint:** run one object reconstruction per viewpoint (VGGT can't fit a coherent
  model across viewpoints); list the resulting models under `object_sources:` in the
  generation config.

## Self-check

```bash
python - <<'PY'
import h5py, glob
need = {"actions","obs/tiago_head_image","obs/left","obs/right",
        "obs/base","obs/head_joints","obs/torso"}
for p in sorted(glob.glob("my_task_raw/*.h5")):
    with h5py.File(p) as f:
        ks=set(); f.visititems(lambda n,o: ks.add(n) if isinstance(o,h5py.Dataset) else None)
        T = f["obs/tiago_head_image"].shape[0] if "obs/tiago_head_image" in f else "?"
        miss = need - ks
        print(p.split("/")[-1], "T=", T, "OK" if not miss else f"MISSING {sorted(miss)}")
PY
```
