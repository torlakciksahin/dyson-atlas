"""The look-up of stars and the fit of other stars must give the values of the paper."""
import numpy as np
import pandas as pd
import pytest

from dysonatlas import examined, high_fraction, star
from dysonatlas.config import data

PHOTOMETRY = pd.read_csv(data("high_fraction_photometry.csv"), dtype={"source_id": str, "left_out": str})


def test_every_examined_star_has_one_outcome_in_its_group():
    d = examined.examined()
    assert not d.duplicated(["source_id", "group"]).any() and d[["source_id", "outcome"]].notna().all().all() and d.ra.isna().sum() <= 1
    assert d.group.value_counts().to_dict() == {"inspected, not vetted": 116, "vetting sample": 103, "set aside": 47, "high fractional luminosity": 13, "periodic infrared excess": 3}


def test_published_list():
    d, p = examined.examined(), pd.read_csv(data("published/examined_stars.csv"), dtype={"source_id": str})
    assert (d.source_id.values == p.source_id.values).all() and np.allclose(d.f, p.f, equal_nan=True) and (d.outcome.values == p.outcome.values).all()


def test_a_star_is_found_by_name_and_by_number(capsys):
    row = PHOTOMETRY.iloc[0]
    assert star.look_up(row.star[:7]) >= 3 and star.look_up(row.source_id) >= 3
    assert row.source_id in capsys.readouterr().out
    assert star.look_up("1") == 0


def test_own_stars_get_the_values_of_the_paper():
    table = pd.read_csv(data("published/high_fraction.csv")).set_index("star")
    d = star.own(PHOTOMETRY.head(3)).set_index("star")
    assert np.allclose(d.f, table.f[d.index]) and (d.chi2_no_excess > d.chi2 + 100).all()


def test_a_bare_photosphere_has_no_significant_excess():
    locus = pd.read_csv(data("photosphere_locus.csv")).iloc[15]
    flux = locus[[f"f_{b}" for b in high_fraction.BANDS]].to_numpy(float)
    s = pd.DataFrame([dict(zip(high_fraction.COLUMNS, -2.5 * np.log10(flux / high_fraction.ZERO_POINT)), star="dwarf", a_v=0.0, a_v_error=0.05)])
    d = star.own(s).iloc[0]
    assert d.chi2_no_excess - d.chi2 < 1 and np.isnan(star.own(s).distance_pc.astype(float)).all()


def test_missing_columns_are_named():
    with pytest.raises(SystemExit, match="w3mpro"):
        star.own(PHOTOMETRY.drop(columns="w3mpro"))
