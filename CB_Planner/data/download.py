"""Download ChemBart planner assets from Hugging Face.

This script downloads model checkpoints and the basic molecule dataset into the
locations expected by the planner configuration.

Usage examples:
    python CB_Planner/data/download.py
    python CB_Planner/data/download.py --only chembart rl
    python CB_Planner/data/download.py --force
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

try:
    from huggingface_hub.utils import build_hf_headers
except ImportError:
    build_hf_headers = None

# Support the documented direct-script invocation from the project root.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from config import config


ASSETS = {
    "chembart": {
        "url": "https://huggingface.co/ChemBart/Pretrained-Full/resolve/main/ChemBart_Full11.pth",
        "config_key": "chembart_path",
        "description": "Pretrained ChemBart model",
    },
    "rl": {
        "url": "https://huggingface.co/ChemBart/Policy-Value/resolve/main/CB_MCTS.pth",
        "config_key": "rl_path",
        "description": "Policy-value model",
    },
    "temp_yield": {
        "url": "https://huggingface.co/ChemBart/Temperature-Yield/resolve/main/temp_yield_bart.pth",
        "config_key": "ty_path",
        "description": "Temperature-yield model",
    },
    "basic_mol": {
        "url": "https://huggingface.co/datasets/ChemBart/Basic-Mols/resolve/main/basic_mol_canon.json",
        "config_key": "basic_mol",
        "description": "Buyable molecule dataset",
    },
}


def _download(url: str, destination: Path, force: bool, timeout: int = 60) -> bool:
    """Download one asset.

    Returns True when a file is downloaded, False when skipped.
    """
    if destination.exists() and not force:
        print(f"[skip] {destination} already exists")
        return False

    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path = destination.with_suffix(destination.suffix + ".part")

    request = Request(url)
    if urlsplit(url).netloc == "huggingface.co" and request.type == "https" and build_hf_headers:
        # Keep the Hub token off redirects to external download hosts.
        for name, value in build_hf_headers().items():
            request.add_unredirected_header(name, value)

    try:
        with urlopen(request, timeout=timeout) as response, temp_path.open("wb") as fout:
            shutil.copyfileobj(response, fout)
    except (HTTPError, URLError, TimeoutError) as exc:
        if temp_path.exists():
            temp_path.unlink()
        raise RuntimeError(f"failed to download {url}: {exc}") from exc

    temp_path.replace(destination)
    size_mb = destination.stat().st_size / (1024 * 1024)
    print(f"[ok] {destination} ({size_mb:.2f} MB)")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download ChemBart planner assets")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=sorted(ASSETS.keys()),
        help="Only download selected assets.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing files.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=60,
        help="Network timeout in seconds for each file.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    selected_keys = args.only or list(ASSETS.keys())
    destinations = {key: Path(config["paths"][ASSETS[key]["config_key"]]) for key in selected_keys}

    print("Assets to download:")
    for key in selected_keys:
        meta = ASSETS[key]
        print(f"  - {key}: {meta['description']} -> {destinations[key]}")

    errors = []
    downloaded = 0

    for key in selected_keys:
        meta = ASSETS[key]
        try:
            if _download(meta["url"], destinations[key], force=args.force, timeout=args.timeout):
                downloaded += 1
        except RuntimeError as exc:
            errors.append(str(exc))
            print(f"[error] {exc}")

    print(f"Completed. Downloaded {downloaded} file(s).")
    if errors:
        print("Some downloads failed:")
        for err in errors:
            print(f"  - {err}")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
