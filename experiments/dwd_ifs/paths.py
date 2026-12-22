"""
Folders of the DWD/IFS experiments. Imports no TensorFlow, so that the Deep Analog environment can use it
(deepanalog/prepare_data.py).
"""
from __future__ import annotations

from pathlib import Path
from typing import TypedDict

PROJECT_ROOT = Path(__file__).resolve().parents[1]   # experiments/
DATA_DIR = PROJECT_ROOT / "data"                     # dataset files (git ignores data/dwd_ifs/)


class ModelPathBundle(TypedDict):
    directory: Path
    model: Path
    config: Path
    history: Path
    evaluation: Path
