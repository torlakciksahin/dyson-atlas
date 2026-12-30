"""Where the data and the results are.

Default: the folders `data` and `results` of the repository. The environment variables DYSON_ATLAS_DATA and
DYSON_ATLAS_RESULTS select other folders.
"""
import os
import sys
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ROOT = ROOT if (ROOT / "data").is_dir() else Path()  # an installed copy looks in the current folder
DATA = Path(os.environ.get("DYSON_ATLAS_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("DYSON_ATLAS_RESULTS", ROOT / "results"))


def data(name):
    """Path of an input file."""
    path = DATA / name
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing. Run from the repository folder or set DYSON_ATLAS_DATA.")
    return path


def earlier(name):
    """A result of an earlier step: your own, or the published one if you have not run that step."""
    path, published = RESULTS / name, DATA / "published" / name
    if path.exists():
        return path
    if published.exists():
        print(f"{path} not found; the published result is used", file=sys.stderr)
        return published
    raise SystemExit(f"{path} is missing. Run the earlier steps first (order: docs/reproduce.md).")


def results(name):
    """Path of an output file. Its folder is made if necessary."""
    path = RESULTS / name
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def seed(name):
    """A number that depends on the name only. The random numbers of one star never depend on the other stars or on their order."""
    return zlib.crc32(str(name).encode())
