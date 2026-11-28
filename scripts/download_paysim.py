"""CLI wrapper. See appfraud.data.download for the resolution order."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from appfraud.data.download import download_paysim


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the public PaySim extract if credentials exist.")
    parser.add_argument("--url", default="")
    parser.add_argument("--out", default="data/generated")
    args = parser.parse_args(argv)
    return download_paysim(url=args.url, out=args.out)


if __name__ == "__main__":
    raise SystemExit(main())
