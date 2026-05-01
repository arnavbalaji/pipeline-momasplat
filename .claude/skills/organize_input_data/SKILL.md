---
name: organize_input_data
description: Use when the user wants to organize raw H5 demos from one or more viewpoint folders into a single merged directory with sequential demo_N.h5 symlinks and a metadata.json classifying each demo as man or nav. Triggers include "organize input data", "merge h5 demos", "create metadata.json with viewpoints", or referencing combining viewpoint folders into one numbered dataset before preprocessing.
---

# Organize Input Data

Take one or more viewpoint folders containing raw H5 demos (and optionally individual H5 files), symlink them into a single merged directory as `demo_0.h5 ... demo_N.h5`, and write a `metadata.json` recording each demo's viewpoint and task_type (man/nav).

## When to use

Run this BEFORE the `preprocess-and-segment` pipeline when you have demos split across multiple viewpoint subfolders that need to be combined into one numbered dataset, with each demo classified as a manipulation (`man`) or navigation (`nav`) demo.

## Script

`/data/sateesh/3D-moma/pipeline_scripts/utility_scripts/organize_input_data.py`

## Information to collect from the user

Ask the user for the following before invoking the script. Confirm back what you understood before running.

1. **Output directory** — where the merged folder should be created (e.g. `/data/sateesh/drawer_data_merged`).
2. **Viewpoint folders** — one or more `NAME=DIR` pairs where `NAME` is the viewpoint label (e.g. `view1`, `viewpoint3`) and `DIR` contains `demo_*.h5` files. For each folder ask whether all demos in it are `man` or `nav` (default `man`).
3. **Individual demo files (optional)** — any single H5 files to include with their own viewpoint label and task_type (default `nav`). Useful for adding a single nav demo from a different source.

If the user has not specified task_type, default folder demos to `man` and individual demos to `nav`, and confirm.

## Invocation

```bash
python /data/sateesh/3D-moma/pipeline_scripts/utility_scripts/organize_input_data.py \
    --output <OUTPUT_DIR> \
    --viewpoint <NAME>=<DIR>[:man|nav] \
    --viewpoint <NAME>=<DIR>[:man|nav] \
    --demo <NAME>=<H5_FILE>[:man|nav]
```

- `--viewpoint` is repeatable; `task_type` defaults to `man`.
- `--demo` is repeatable; `task_type` defaults to `nav`.
- Add `--force` to overwrite an existing output directory.

## Output

- `<OUTPUT_DIR>/demo_0.h5 ... demo_N.h5` — symlinks to source files, numbered sequentially in the order viewpoints were given (then individual demos).
- `<OUTPUT_DIR>/metadata.json` with structure:
  ```json
  {
    "sources": ["/abs/path/to/view1", "/abs/path/to/view2"],
    "demos": {
      "demo_0": {"viewpoint": "view1", "source": "...", "source_demo": "demo_0", "task_type": "man"},
      ...
    }
  }
  ```

## Verification

After running, list the output directory and print `metadata.json` to confirm the man/nav counts and viewpoint mapping match what the user described.
