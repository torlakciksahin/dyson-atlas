"""The outcome of every star, and the values quoted for the vetting sample."""
from types import SimpleNamespace

import pytest

from dysonatlas import outcome
from dysonatlas.config import DATA

results = pytest.mark.skipif(not (DATA / "published").exists(), reason="data folder not found")


def test_places():
    assert outcome.place("ambiguous", "") == "ambiguous"
    assert outcome.place("", "B").endswith("not a dwarf")
    assert outcome.place("", "") == "no place" and outcome.place("ambiguous", "C") == "two places"


def test_a_class_two_star_has_two_temperatures():
    r = SimpleNamespace(infrared_class="II", one_T=300.0, one_f=0.1, one_f_lo=0.09, one_f_hi=0.11, two_Tcool=150.0, two_Twarm=800.0, two_f=0.2, two_f_lo=0.18, two_f_hi=0.22)
    assert outcome.temperatures(r) == ([150.0, 800.0], 0.2, 0.18, 0.22)
    r.infrared_class = "I"
    assert outcome.temperatures(r) == ([300.0], 0.1, 0.09, 0.11)


@results
def test_each_star_has_the_temperatures_of_its_class():
    stars = outcome.listed("unexplained")
    assert set(stars.infrared_class) == {"I", "II"} and stars.source_id.is_unique
    for r in stars.itertuples():
        body, f, low, high = outcome.temperatures(r)
        assert len(body) == (1 if r.infrared_class == "I" else 2) and body == sorted(body)
        assert low <= f * 1.001 or r.infrared_class == "II"
        assert 0 < f < 1


@results
def test_the_two_categories_of_the_unexplained_sources():
    assert outcome.listed("unexplained").category.value_counts().to_dict() == {"Dyson sphere candidate": 18, "warm-excess source": 8}
    assert set(outcome.listed("ambiguous").category) == {"ambiguous"}


@results
def test_no_star_of_the_survey_is_lost(monkeypatch, tmp_path):
    whole = outcome.table()
    assert not whole.place.isin(["no place", "two places"]).any()
    monkeypatch.setattr(outcome, "table", lambda: whole.assign(place=["no place", *whole.place[1:]]))
    monkeypatch.setattr(outcome, "results", lambda name: tmp_path / name)
    with pytest.raises(SystemExit, match="no place"):
        outcome.main([])
