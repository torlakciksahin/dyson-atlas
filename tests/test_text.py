"""What the repository must not hold: names of stars in the calculations, paths of one computer, spectra that are not public."""
import re
from pathlib import Path

import pandas as pd
import pytest

from dysonatlas.config import DATA

ROOT = Path(__file__).parents[1]
PACKAGE = sorted(ROOT.glob("dysonatlas/*.py"))
RULES = [p for p in PACKAGE if p.name != "periodic.py"]  # this step is about one star
TEXT = [*PACKAGE, *(p for pattern in ("dysonatlas/figures/*.py", "dysonatlas/j060604/*.py", "tests/*.py", "checks/*.py", "docs/*.md", "*.md", "*.toml", "*.txt", "*.cff") for p in sorted(ROOT.glob(pattern)))]
PATH = r"\b[A-Za-z]:[\\/](?!path|[\\/])\w|/home/\w|/Users/\w"


@pytest.mark.parametrize("path", RULES, ids=lambda p: p.name)
def test_no_star_is_named_in_the_calculations(path):
    """The rules must not know the stars. Only the figures place labels by name."""
    text = path.read_text(encoding="utf8")
    names = set(re.findall(r"\b\d{17,19}\b", text)) | set(re.findall(r"\bJ\d{6}(?:\.\d+)?(?:[+-]\d+)?", text))
    if DATA.exists():
        names |= {k for k in pd.read_csv(DATA / "status/stars.csv").star.astype(str) if re.search(rf"(?<![\w.]){re.escape(k)}(?![\w.])", text)}
    assert not names


@pytest.mark.parametrize("path", TEXT, ids=lambda p: p.name)
def test_no_path_of_one_computer(path):
    assert not re.search(PATH, path.read_text(encoding="utf8"))


@pytest.mark.skipif(not DATA.exists(), reason="data folder not found")
def test_the_data_hold_no_paths_and_no_single_spectra():
    for p in DATA.rglob("*"):
        if p.suffix in (".csv", ".md"):
            assert not re.search(PATH, p.read_text(encoding="utf8")), p.name
        assert not re.search("jwst|muse|xshooter|uves|spectrum_of", p.name.lower())


@pytest.mark.skipif(not DATA.exists(), reason="data folder not found")
def test_the_names_of_earlier_versions_are_only_in_the_lookup_table():
    names = pd.read_csv(DATA / "names.csv", dtype={"source_id": "int64"})
    assert names.old_name.is_unique and names.star.is_unique and names.source_id.is_unique
    stars = pd.read_csv(DATA / "status/stars.csv", dtype={"source_id": "int64"}).query("group == 'star'").set_index("star").source_id
    known = names[names.star.isin(stars.index)]
    assert len(known) and (stars[known.star].values == known.source_id.values).all()
    for p in DATA.rglob("*.csv"):
        if p.name != "names.csv":
            assert not re.search(r"(?:^|[ ,])S\d{1,2}(?=[ ,;]|$)", p.read_text(encoding="utf8"), re.M), p.name
