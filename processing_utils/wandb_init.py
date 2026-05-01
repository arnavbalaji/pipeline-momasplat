"""CLI: parent-process wandb init for the preprocess-and-segment shell driver.

Usage:
    python -m processing_utils.wandb_init <input_dir> <output_root> [stage]

Creates the wandb run and writes <output_root>/.wandb_env. The shell driver
then `set -a; source <output_root>/.wandb_env; set +a` so subsequent Python
calls in any conda env see WANDB_RUN_ID / WANDB_PROJECT / WANDB_RESUME and
rejoin the same run via wandb_logging.resume_run().
"""
from __future__ import annotations

import sys
from pathlib import Path

from processing_utils import wandb_logging


def main(argv: list[str]) -> int:
    if len(argv) < 3 or len(argv) > 4:
        print("Usage: python -m processing_utils.wandb_init <input_dir> <output_root> [stage]",
              file=sys.stderr)
        return 2
    input_dir = argv[1]
    output_root = argv[2]
    stage = argv[3] if len(argv) == 4 else "preprocess"

    run = wandb_logging.init_run(input_dir, output_root, stage=stage)
    if run is None:
        # No wandb available / disabled. Still create an empty file so the
        # shell `source` step does not fail.
        Path(output_root).mkdir(parents=True, exist_ok=True)
        (Path(output_root) / wandb_logging.WANDB_ENV_FILENAME).write_text(
            "WANDB_DISABLED=true\n"
        )
        print("[wandb_init] wandb disabled; wrote stub .wandb_env")
        return 0

    wandb_logging.finish()
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
