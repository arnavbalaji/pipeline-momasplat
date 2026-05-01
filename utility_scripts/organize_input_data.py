#!/usr/bin/env python3
"""
Organize input H5 demos into a merged folder with sequential demo_N.h5 symlinks
and a metadata.json that records each demo's viewpoint and task_type (man/nav).

Examples:

    # Three viewpoint folders, all demos are man:
    python organize_input_data.py \\
        --output /data/sateesh/drawer_data_merged \\
        --viewpoint view1=/data/sateesh/drawer_data_apr_30/drawer_data_view1 \\
        --viewpoint view2=/data/sateesh/drawer_data_apr_30/drawer_data_view2 \\
        --viewpoint view3=/data/sateesh/drawer_data_apr_30/drawer_data_view3

    # Folder defaults to man, override task_type per folder, plus a single nav demo:
    python organize_input_data.py \\
        --output /data/sateesh/drawer_data_merged \\
        --viewpoint view1=/path/to/view1:man \\
        --viewpoint view2=/path/to/view2:man \\
        --demo viewpoint3=/data/sateesh/man_mar_28_viewpoint3/demo_48.h5:nav
"""
import argparse
import json
import os
import sys
from pathlib import Path


def parse_viewpoint(spec: str):
    """NAME=DIR[:task_type]  ->  (name, dir, task_type)"""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"--viewpoint expects NAME=DIR[:task_type], got: {spec}")
    name, rest = spec.split("=", 1)
    if ":" in rest:
        path, task_type = rest.rsplit(":", 1)
    else:
        path, task_type = rest, "man"
    if task_type not in ("man", "nav"):
        raise argparse.ArgumentTypeError(f"task_type must be 'man' or 'nav', got: {task_type}")
    return name, os.path.abspath(path), task_type


def parse_demo(spec: str):
    """NAME=FILE[:task_type]  ->  (viewpoint_name, file, task_type)"""
    if "=" not in spec:
        raise argparse.ArgumentTypeError(f"--demo expects NAME=FILE[:task_type], got: {spec}")
    name, rest = spec.split("=", 1)
    if ":" in rest:
        path, task_type = rest.rsplit(":", 1)
    else:
        path, task_type = rest, "nav"
    if task_type not in ("man", "nav"):
        raise argparse.ArgumentTypeError(f"task_type must be 'man' or 'nav', got: {task_type}")
    return name, os.path.abspath(path), task_type


def collect_h5(folder: str):
    p = Path(folder)
    if not p.is_dir():
        raise FileNotFoundError(f"Viewpoint folder not found: {folder}")
    files = sorted(
        list(p.glob("*.h5")) + list(p.glob("*.hdf5")),
        key=lambda f: (len(f.stem), f.stem),
    )
    return files


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--output", required=True, help="Output merged directory")
    ap.add_argument(
        "--viewpoint",
        action="append",
        default=[],
        type=parse_viewpoint,
        help="NAME=DIR[:task_type]  (task_type default: man). Repeatable.",
    )
    ap.add_argument(
        "--demo",
        action="append",
        default=[],
        type=parse_demo,
        help="NAME=H5_FILE[:task_type]  (task_type default: nav). Repeatable.",
    )
    ap.add_argument(
        "--force", action="store_true", help="Overwrite existing files in output dir"
    )
    args = ap.parse_args()

    if not args.viewpoint and not args.demo:
        ap.error("Provide at least one --viewpoint or --demo")

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    existing = [p for p in out.iterdir() if p.name.startswith("demo_")]
    if existing and not args.force:
        ap.error(
            f"Output dir already has {len(existing)} demo entries. Use --force to overwrite."
        )
    if args.force:
        for p in existing:
            p.unlink()

    sources = []
    demos = {}
    idx = 0

    for vp_name, folder, task_type in args.viewpoint:
        sources.append(folder)
        files = collect_h5(folder)
        if not files:
            print(f"[warn] No h5 files in {folder}", file=sys.stderr)
        for f in files:
            link = out / f"demo_{idx}.h5"
            os.symlink(str(f), str(link))
            demos[f"demo_{idx}"] = {
                "viewpoint": vp_name,
                "source": folder,
                "source_demo": f.stem,
                "task_type": task_type,
            }
            idx += 1

    for vp_name, file_path, task_type in args.demo:
        f = Path(file_path)
        if not f.is_file():
            raise FileNotFoundError(f"Demo file not found: {file_path}")
        sources.append(str(f.parent))
        link = out / f"demo_{idx}.h5"
        os.symlink(str(f), str(link))
        demos[f"demo_{idx}"] = {
            "viewpoint": vp_name,
            "source": str(f.parent),
            "source_demo": f.stem,
            "task_type": task_type,
        }
        idx += 1

    metadata = {
        "sources": sorted(set(sources)),
        "demos": demos,
    }
    meta_path = out / "metadata.json"
    with open(meta_path, "w") as fh:
        json.dump(metadata, fh, indent=2)

    n_man = sum(1 for d in demos.values() if d["task_type"] == "man")
    n_nav = sum(1 for d in demos.values() if d["task_type"] == "nav")
    print(f"Wrote {idx} symlinks to {out}  (man={n_man}, nav={n_nav})")
    print(f"Wrote {meta_path}")


if __name__ == "__main__":
    main()
