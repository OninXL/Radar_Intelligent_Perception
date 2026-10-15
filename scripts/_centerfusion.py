"""Path bootstrap for root-level CenterFusion deployment utilities.

The third-party project uses imports and a few resource lookups relative to
its own directory. Keep that behavior contained here while all user-facing
inputs and generated artifacts remain rooted at this repository.
"""

import os
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
CENTERFUSION_ROOT = REPO_ROOT / "third_party" / "CenterFusionDetect3D"
CENTERFUSION_SRC = CENTERFUSION_ROOT / "src"
CENTERFUSION_NUSCENES_SDK = CENTERFUSION_SRC / "nuscenes-devkit" / "python-sdk"
OUTPUT_ROOT = REPO_ROOT / "output"


def bootstrap_centerfusion():
    """Make the unmodified third-party package importable from root scripts."""
    if not CENTERFUSION_SRC.is_dir():
        raise FileNotFoundError(f"CenterFusion source directory not found: {CENTERFUSION_SRC}")
    for path in (
        str(CENTERFUSION_SRC),
        str(CENTERFUSION_SRC / "lib"),
        str(CENTERFUSION_NUSCENES_SDK),
    ):
        if path not in sys.path:
            sys.path.insert(0, path)
    # CenterFusion's checkpoint loader uses src/lib/... relative to its cwd.
    os.chdir(CENTERFUSION_ROOT)


def input_path(value):
    """Resolve an existing input from the repository first, then CenterFusion."""
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    repo_candidate = REPO_ROOT / path
    if repo_candidate.exists():
        return repo_candidate
    centerfusion_candidate = CENTERFUSION_ROOT / path
    if centerfusion_candidate.exists():
        return centerfusion_candidate
    return repo_candidate


def output_path(value):
    """Resolve an output path against the repository root, never the cwd."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def configure_centerfusion_paths(config):
    """Convert resource paths embedded in CenterFusion's config to absolute paths."""
    config.defrost()
    config.DATASET.ROOT = str(input_path(config.DATASET.ROOT))
    if config.MODEL.LOAD_DIR:
        config.MODEL.LOAD_DIR = str(input_path(config.MODEL.LOAD_DIR))
    config.freeze()
