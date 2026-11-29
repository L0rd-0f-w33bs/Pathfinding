"""Bootstrap cho unittest: them ``src`` vao sys.path khi chua cai package.

Chay: ``python -m unittest discover -s tests -v`` tu thu muc goc repo.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
DATA_DIR = REPO_ROOT / "Data"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
