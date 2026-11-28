"""Optional PaySim download. The training pipeline does not call this."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path


def download_paysim(url: str = "", out: str = "data/generated") -> int:
    """Return 0 on success, 2 if there is nothing to download with, 3 if the CLI is missing."""
    destination = Path(out)
    destination.mkdir(parents=True, exist_ok=True)
    if url:
        target = destination / "paysim_download"
        urllib.request.urlretrieve(url, target)  # noqa: S310 - caller-supplied URL
        print(f"Downloaded to {target}")
        return 0

    has_kaggle = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))
    if has_kaggle:
        if shutil.which("kaggle") is None:
            print("Kaggle credentials are set but the kaggle CLI is not installed.", file=sys.stderr)
            return 3
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                "ealaxi/paysim1",
                "-p",
                str(destination),
                "--unzip",
            ],
            check=True,
        )
        print(f"Kaggle extract written under {destination}")
        return 0

    print(
        "PaySim was not downloaded. Set KAGGLE_USERNAME and KAGGLE_KEY, or pass a URL.\n"
        "The default pipeline does not need the Kaggle file. It writes a seeded "
        "PaySim-schema extract when you run python -m appfraud.pipeline.",
        file=sys.stderr,
    )
    return 2
