#!/usr/bin/env python3
"""Apply the released project-local files to a clean ms-swift 4.1.1 checkout."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


EXPECTED_VERSION = "__version__ = '4.1.1'"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ms_swift_checkout", type=Path)
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="Apply even when swift/version.py does not report 4.1.1.",
    )
    args = parser.parse_args()

    target = args.ms_swift_checkout.resolve()
    version_file = target / "swift" / "version.py"
    if not version_file.is_file():
        raise SystemExit(f"Not an ms-swift checkout: {target}")

    version_text = version_file.read_text(encoding="utf-8")
    if EXPECTED_VERSION not in version_text and not args.allow_version_mismatch:
        raise SystemExit(
            "Expected ms-swift 4.1.1. Use --allow-version-mismatch only after "
            "reviewing the overlay diff."
        )

    overlay = Path(__file__).resolve().parent / "swift"
    copied = 0
    for source in overlay.rglob("*"):
        if not source.is_file():
            continue
        relative = source.relative_to(overlay)
        destination = target / "swift" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        print(f"{relative} -> {destination}")
        copied += 1

    print(f"Applied {copied} overlay files to {target}")


if __name__ == "__main__":
    main()

