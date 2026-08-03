import sys
from pathlib import Path


def configure_vendored_gsplat_paths(prefer: str = "object", include_repo_root: bool = False) -> None:
    """Add repo-local gsplat helper paths without shadowing an installed gsplat package."""
    repo_root = Path(__file__).resolve().parents[1]
    checkouts = {
        "object": repo_root / "third_party" / "object-gsplat",
        "base": repo_root / "third_party" / "gsplat-v1.3.0",
    }
    order = [prefer] + [name for name in checkouts if name != prefer]

    candidate_paths = []
    for name in order:
        checkout = checkouts[name]
        examples = checkout / "examples"
        if examples.is_dir():
            candidate_paths.append(examples)
        if include_repo_root and checkout.is_dir():
            candidate_paths.append(checkout)

    if not candidate_paths:
        raise FileNotFoundError(
            "No vendored gsplat checkout found under third_party/object-gsplat or third_party/gsplat-v1.3.0"
        )

    for path in reversed(candidate_paths):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
