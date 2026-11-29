#!/usr/bin/env python3
"""Reduce MovingAI ``.scen`` files: keep ``count`` scenarios per file.

Reproduces the "10 scenarios per file" step of this project:

    python scripts/make_sample_scen.py --data-dir Data --count 10

The seed is derived from the filename (first 8 bytes of SHA-256), so the
result is reproducible without storing seeds by hand. The full dataset is
always backed up to ``<data-dir>/original_full/<filename>.bak`` before any
file is overwritten.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from pathlib import Path


def derive_seed(name: str) -> int:
    return int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)


def reduce_file(path: Path, count: int, backup_dir: Path, seed: int | None = None) -> dict:
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines:
        raise ValueError(f"{path}: empty file")
    header, rows = lines[0], [ln for ln in lines[1:] if ln.strip()]
    if not header.startswith("version"):
        raise ValueError(f"{path}: missing 'version' line")
    if count > len(rows):
        raise ValueError(f"{path}: only {len(rows)} scenarios < {count}")

    seed = derive_seed(path.name) if seed is None else seed
    idx = sorted(random.Random(seed).sample(range(len(rows)), count))
    kept = [rows[i] for i in idx]

    backup_dir.mkdir(parents=True, exist_ok=True)
    backup = backup_dir / f"{path.name}.bak"
    if not backup.exists():
        shutil.copy2(path, backup)

    path.write_text("\n".join([header] + kept) + "\n", encoding="utf-8")
    return {
        "file": path.name,
        "total": len(rows),
        "kept": count,
        "seed": seed,
        "indexes": idx,
        "backup": str(backup),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default="Data")
    ap.add_argument("--count", type=int, default=10)
    ap.add_argument("--backup-dir", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    backup_dir = Path(args.backup_dir) if args.backup_dir else data_dir / "original_full"
    files = sorted(data_dir.glob("*.scen"))
    if not files:
        print(f"No .scen files found in {data_dir}")
        return 1

    print(f"{'file':28s} {'total':>7s} {'kept':>5s} {'seed':>11s}  indexes")
    for path in files:
        rows = [ln for ln in path.read_text(encoding="utf-8").splitlines()[1:] if ln.strip()]
        if len(rows) <= args.count:
            print(f"{path.name:28s} {len(rows):7d} {args.count:5d} {'(skip)':>11s}")
            continue
        if args.dry_run:
            seed = derive_seed(path.name)
            idx = sorted(random.Random(seed).sample(range(len(rows)), args.count))
            print(f"{path.name:28s} {len(rows):7d} {args.count:5d} {seed:11d}  {idx}")
            continue
        info = reduce_file(path, args.count, backup_dir)
        print(
            f"{info['file']:28s} {info['total']:7d} {info['kept']:5d} "
            f"{info['seed']:11d}  {info['indexes']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
