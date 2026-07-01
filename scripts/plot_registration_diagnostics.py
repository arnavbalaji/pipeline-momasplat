#!/usr/bin/env python3
"""Plot registration support and reprojection-error diagnostics from a report."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create diagnostic plots for all-at-once registration reports: "
            "reprojection error, inlier/support distributions, and support-vs-error scatter."
        )
    )
    parser.add_argument(
        "--report",
        type=Path,
        required=True,
        help="Path to all_at_once_registration_report.json.",
    )
    parser.add_argument(
        "--model_path",
        type=Path,
        default=None,
        help=(
            "Optional COLMAP model to recompute reprojection errors from. "
            "Support/inlier fields still come from --report."
        ),
    )
    parser.add_argument(
        "--out_dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <report parent>/diagnostics.",
    )
    parser.add_argument(
        "--prefix",
        default="registration_diagnostics",
        help="Output filename prefix.",
    )
    parser.add_argument(
        "--highlight",
        nargs="*",
        default=[],
        help="Image names to highlight in red.",
    )
    parser.add_argument(
        "--distribution",
        choices=("pdf", "sorted"),
        default="pdf",
        help="Use histogram/PDF-style metric distributions or sorted bar distributions.",
    )
    return parser.parse_args()


def percentile(values: np.ndarray, p: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), p))


def point_reprojection_error(reconstruction, image, point) -> float | None:
    if not point.has_point3D():
        return None
    point3D = reconstruction.points3D[point.point3D_id]
    camera = reconstruction.cameras[image.camera_id]
    camera_point = image.cam_from_world * point3D.xyz
    if camera_point[2] <= 0:
        return None
    projected = camera.img_from_cam(camera_point)
    return float(np.linalg.norm(projected - point.xy))


def model_image_stats(model_path: Path) -> dict[str, dict]:
    import pycolmap

    reconstruction = pycolmap.Reconstruction(str(model_path))
    stats_by_name = {}
    for image in reconstruction.images.values():
        errors = [
            error
            for point in image.points2D
            for error in [point_reprojection_error(reconstruction, image, point)]
            if error is not None
        ]
        stats_by_name[image.name] = {
            "registered": bool(image.registered),
            "observations": len(errors),
            "mean_error": float(np.mean(errors)) if errors else np.nan,
            "median_error": float(np.median(errors)) if errors else np.nan,
        }
    return stats_by_name


def load_rows(report_path: Path, model_path: Path | None = None) -> list[dict]:
    report = json.loads(report_path.read_text())
    images = model_image_stats(model_path) if model_path is not None else report["final_stats"]["images"]
    rows = []
    for attempt in report["attempts"]:
        name = attempt["candidate"]
        stats = images.get(name, {})
        database = attempt.get("database", {})
        pair_inliers = sum((database.get("verified_pair_inliers") or {}).values())
        max_pair_inliers = max((database.get("verified_pair_inliers") or {}).values() or [0])
        registered = bool(attempt.get("registered"))
        rows.append(
            {
                "name": name,
                "registered": registered,
                "mean_error": float(stats.get("mean_error") or np.nan),
                "median_error": float(stats.get("median_error") or np.nan),
                "final_observations": int(stats.get("observations") or 0),
                "pair_inliers": int(pair_inliers),
                "max_pair_inliers": int(max_pair_inliers),
                "verified_pairs": int(database.get("verified_pairs") or 0),
                "db_observations": int(attempt.get("observations") or 0),
            }
        )
    return rows


def sorted_pairs(rows: list[dict], key: str) -> list[tuple[str, float]]:
    return sorted(
        [(row["name"], row[key]) for row in rows if np.isfinite(row[key])],
        key=lambda item: item[1],
    )


def draw_bar_distribution(
    ax,
    pairs: list[tuple[str, float]],
    title: str,
    ylabel: str,
    color: str,
    highlights: set[str],
) -> None:
    names = [name for name, _ in pairs]
    values = np.asarray([value for _, value in pairs], dtype=float)
    colors = np.asarray([color] * len(values), dtype=object)
    for index, name in enumerate(names):
        if name in highlights:
            colors[index] = "#d62728"

    ax.bar(np.arange(len(values)), values, color=colors, width=1.0)
    ax.set_title(title)
    ax.set_xlabel("Candidates sorted by metric")
    ax.set_ylabel(ylabel)
    for p, linestyle in [(25, ":"), (50, "--"), (75, "-."), (90, ":")]:
        y = percentile(values, p)
        ax.axhline(y, color="black", linestyle=linestyle, linewidth=1, alpha=0.72)
        ax.text(
            len(values) * 0.995,
            y,
            f" p{p}={y:.1f}",
            ha="right",
            va="bottom",
            fontsize=8,
        )

    for target in sorted(highlights):
        if target not in names:
            continue
        index = names.index(target)
        ax.scatter([index], [values[index]], color="#d62728", edgecolor="black", zorder=5)
        ax.annotate(
            target,
            (index, values[index]),
            xytext=(4, 8),
            textcoords="offset points",
            fontsize=8,
            rotation=25,
        )


def draw_pdf_distribution(
    ax,
    pairs: list[tuple[str, float]],
    title: str,
    xlabel: str,
    color: str,
    highlights: set[str],
) -> None:
    names = [name for name, _ in pairs]
    values = np.asarray([value for _, value in pairs], dtype=float)
    ax.hist(values, bins=40, density=True, color=color, alpha=0.78, edgecolor="white")
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("density")

    ymax = ax.get_ylim()[1]
    for p, linestyle in [(25, ":"), (50, "--"), (75, "-."), (90, ":")]:
        x = percentile(values, p)
        ax.axvline(x, color="black", linestyle=linestyle, linewidth=1, alpha=0.72)
        ax.text(
            x,
            ymax * 0.98,
            f"p{p}={x:.1f}",
            ha="right",
            va="top",
            fontsize=8,
            rotation=90,
        )

    for target in sorted(highlights):
        if target not in names:
            continue
        value = values[names.index(target)]
        ax.axvline(value, color="#d62728", linewidth=2.2, alpha=0.95)
        ax.annotate(
            target,
            (value, ymax * 0.72),
            xytext=(5, 0),
            textcoords="offset points",
            fontsize=8,
            rotation=90,
            color="#d62728",
            va="center",
        )


def write_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "name",
        "registered",
        "mean_error",
        "median_error",
        "final_observations",
        "pair_inliers",
        "max_pair_inliers",
        "verified_pairs",
        "db_observations",
    ]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot(
    rows: list[dict],
    highlights: set[str],
    output_path: Path,
    title: str,
    distribution: str,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(18, 11), constrained_layout=True)
    fig.suptitle(title, fontsize=16)

    distributions = [
        (
            axes[0, 0],
            sorted_pairs(rows, "mean_error"),
            "Mean reprojection error (lower is better)",
            "mean reprojection error (px)",
            "#4c78a8",
        ),
        (
            axes[0, 1],
            sorted_pairs(rows, "pair_inliers"),
            "Sum of verified seed-pair inliers (higher is better)",
            "inliers",
            "#59a14f",
        ),
        (
            axes[1, 0],
            sorted_pairs(rows, "final_observations"),
            "Final COLMAP observations (higher is better)",
            "observations",
            "#f28e2b",
        ),
    ]
    for ax_dist, pairs, panel_title, axis_label, color in distributions:
        if distribution == "pdf":
            draw_pdf_distribution(
                ax_dist,
                pairs,
                panel_title,
                axis_label,
                color,
                highlights,
            )
        else:
            draw_bar_distribution(
                ax_dist,
                pairs,
                panel_title,
                axis_label,
                color,
                highlights,
            )

    ax = axes[1, 1]
    x = np.asarray([row["pair_inliers"] for row in rows], dtype=float)
    y = np.asarray([row["mean_error"] for row in rows], dtype=float)
    finite = np.isfinite(y)
    p75_error = percentile(y[finite], 75)
    ax.scatter(
        x[finite],
        y[finite],
        s=22,
        alpha=0.65,
        label="candidate images",
        color="#9a9a9a",
    )
    row_by_name = {row["name"]: row for row in rows}
    for name in sorted(highlights):
        row = row_by_name.get(name)
        if row is None or not np.isfinite(row["mean_error"]):
            continue
        ax.scatter(
            [row["pair_inliers"]],
            [row["mean_error"]],
            s=110,
            color="#ffdd57",
            edgecolor="black",
            zorder=5,
        )
        ax.annotate(
            name,
            (row["pair_inliers"], row["mean_error"]),
            xytext=(8, 8),
            textcoords="offset points",
            fontsize=9,
        )
    ax.axhline(
        p75_error,
        color="black",
        linestyle="-.",
        linewidth=1.5,
        alpha=0.75,
        label=f"mean err p75={p75_error:.3f}",
    )
    ax.axvline(
        percentile(x, 25),
        color="black",
        linestyle=":",
        linewidth=1,
        alpha=0.75,
        label="inlier p25",
    )
    ax.set_title("Support vs reprojection error")
    ax.set_xlabel("Sum verified seed-pair inliers")
    ax.set_ylabel("Mean reprojection error (px)")
    ax.legend(fontsize=8)

    fig.savefig(output_path, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    out_dir = args.out_dir or args.report.parent / "diagnostics"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.report, args.model_path)
    highlights = set(args.highlight)

    png_path = out_dir / f"{args.prefix}.png"
    csv_path = out_dir / f"{args.prefix}.csv"
    plot(
        rows,
        highlights,
        png_path,
        f"Registration diagnostics: {args.report.name} ({len(rows)} candidates)",
        args.distribution,
    )
    write_csv(csv_path, rows)
    print(f"Wrote {png_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
