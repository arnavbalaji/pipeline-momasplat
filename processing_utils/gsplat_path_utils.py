import sys
from pathlib import Path
from typing import Optional


def vendored_checkout(name: str = "object-gsplat") -> Optional[Path]:
    """The vendored repo `name`, in either layout, or None.

    momasplat-release puts every repo side by side under third_party/, so it is this repo's
    SIBLING; a standalone clone symlinks it into this repo's own third_party/. Three places
    looked only in the nested spot and so could not find it in a release checkout.
    """
    repo_root = Path(__file__).resolve().parents[1]
    for cand in (repo_root.parent / name, repo_root / "third_party" / name):
        if cand.is_dir():
            return cand
    return None


def configure_vendored_gsplat_paths(prefer: str = "object", include_repo_root: bool = False) -> None:
    """Add repo-local gsplat helper paths without shadowing an installed gsplat package."""
    repo_root = Path(__file__).resolve().parents[1]
    # TWO LAYOUTS, and only the second one used to be handled.
    #   momasplat-release: every repo is a submodule SIDE BY SIDE under third_party/, so
    #                      object-gsplat is this repo's SIBLING.
    #   standalone clone:  object-gsplat is symlinked into this repo's own third_party/.
    # Looking only in the nested place meant a fresh release checkout raised FileNotFoundError
    # on the first import of the generation entry point, i.e. generation could not start at all
    # -- and it was invisible here, because the machine it was written on had the symlinks.
    roots = [repo_root.parent, repo_root / "third_party"]
    checkouts = {"object": "object-gsplat", "base": "gsplat-v1.3.0"}
    order = [prefer] + [name for name in checkouts if name != prefer]

    candidate_paths = []
    for name in order:
        for root in roots:
            checkout = root / checkouts[name]
            examples = checkout / "examples"
            if examples.is_dir():
                candidate_paths.append(examples)
            if include_repo_root and checkout.is_dir():
                candidate_paths.append(checkout)

    if not candidate_paths:
        raise FileNotFoundError(
            "No vendored gsplat checkout found. Looked for object-gsplat / gsplat-v1.3.0 "
            f"beside this repo ({repo_root.parent}) and under {repo_root / 'third_party'}.\n"
            "In a momasplat-release checkout this means the submodule is not populated:\n"
            "    git submodule update --init --recursive"
        )

    for path in reversed(candidate_paths):
        path_str = str(path)
        if path_str not in sys.path:
            sys.path.insert(0, path_str)
