"""Missing files, lost numbers, the comparison with the published results, and random numbers that belong to one star."""
import numpy as np
import pandas as pd
import pytest

from stars import measured, of_class

from dysonatlas import classes, config, galaxies, reproduce, selection
from dysonatlas.config import DATA
from dysonatlas.fitting import CENTRES

archive = pytest.mark.skipif(not DATA.exists(), reason="data folder not found")


def test_a_missing_file_is_named():
    with pytest.raises(FileNotFoundError, match="no such file"):
        config.data("no such file")


def test_publishing_never_loses_a_file(monkeypatch, tmp_path):
    for name in ("data/published/a.csv", "data/published/limits/b.csv", "results/a.csv"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    monkeypatch.setattr(reproduce, "DATA", tmp_path / "data")
    monkeypatch.setattr(reproduce, "RESULTS", tmp_path / "results")
    with pytest.raises(SystemExit, match="limits/b.csv"):
        reproduce.publish()
    assert (tmp_path / "data/published/a.csv").read_text() == "data/published/a.csv"
    (tmp_path / "results/limits").mkdir()
    (tmp_path / "results/limits/b.csv").write_text("new")
    reproduce.publish()
    assert (tmp_path / "data/published/limits/b.csv").read_text() == "new"


@archive
def test_a_star_without_a_spectrum_gets_no_class():
    with pytest.raises(ValueError, match="no SPHEREx visits"):
        classes.one("x", 1)
    with pytest.raises(SystemExit, match="S999"):
        classes.main(["--stars", "S999"])


def test_only_galaxies_that_the_images_would_miss_are_tried():
    """RP = 10 gives 255.5 mJy, and a galaxy may add 5 per cent of it, 12.8 mJy."""
    table = pd.DataFrame(dict(red_light=[0.1, 1.2, 1.3, 10.0]))
    assert list(galaxies.faint_enough(table, 10.0, 10.0)) == [True, True, False, False]


@archive
def test_the_power_also_asks_for_a_gain_above_9():
    """Few galaxies almost never fit a swarm much better. The rule still asks for a gain above 9, so the power must do so too."""
    faint = of_class("I", 10)
    star = measured("I", 10)
    g = pd.read_parquet(DATA / "galaxy_spectra.parquet").iloc[::2000]
    spectra, models = g[[f"f{i}" for i in range(len(CENTRES) + 5)]].values, {}
    for n, s in star.sets.items():
        y = np.nan_to_num(s["y"])
        r = s["fit"](y)
        models[n] = r["coef1"][0][0], r["coef1"][0][2] * star.bodies[r["t1"][0]], lambda y, fit=s["fit"]: fit(y)["chi1"], star.finer(n, y, r["t1"][0])[3]
    rows = galaxies.judge(faint, star, models, spectra, g.name.values, g.z.values, power=False, repeat=0)[0]
    rare = [r for r in rows if r["swarms_above_9"] < galaxies.MAX_P]  # here the simulations alone would give a limit below 9
    assert rare and all(r["galaxy_limit"] == 9 for r in rare) and all(r["galaxy_limit"] >= 9 for r in rows)


@archive
def test_variable_stars_get_an_upper_limit_too(monkeypatch, tmp_path):
    monkeypatch.setattr(selection, "results", lambda name: tmp_path / name)
    selection.main([])
    varying = pd.read_csv(tmp_path / "relaxed_but_variable.csv")
    wanted = varying.source_id[varying.caution.isna()]
    assert len(wanted) and wanted.isin(pd.read_csv(tmp_path / "chance_upper_limits.csv").source_id).all()


def test_the_comparison_finds_a_changed_number_and_a_changed_word(monkeypatch, tmp_path):
    (tmp_path / "data/published").mkdir(parents=True)
    (tmp_path / "results").mkdir()
    monkeypatch.setattr(reproduce, "DATA", tmp_path / "data")
    monkeypatch.setattr(reproduce, "RESULTS", tmp_path / "results")
    good = "star,value,status\nA,1.0,ambiguous\nB,,ambiguous\n"
    (tmp_path / "data/published/a.csv").write_text(good)
    for text, bad in ((good, 0), (good.replace("1.0", "1.00001"), 1), (good.replace("A,1.0,ambiguous", "A,1.0,unexplained"), 1), (good.replace("B,,", "B,0,"), 1), ("star,value,status\nA,1.0,ambiguous\n", 1)):
        (tmp_path / "results/a.csv").write_text(text)
        assert reproduce.compare(tmp_path / "results") == bad, text
    (tmp_path / "results/a.csv").unlink()
    assert reproduce.compare(tmp_path / "results") == 1




def test_a_step_takes_the_published_result_if_the_earlier_step_was_not_run(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(config, "RESULTS", tmp_path / "results")
    monkeypatch.setattr(config, "DATA", tmp_path / "data")
    with pytest.raises(SystemExit, match="Run the earlier steps"):
        config.earlier("a.csv")
    for folder in ("data/published", "results"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "a.csv").write_text("x\n1\n")
        assert config.earlier("a.csv") == tmp_path / folder / "a.csv"
        assert ("published result is used" in capsys.readouterr().err) == (folder != "results")


def test_a_wider_tolerance_holds_only_for_its_column(monkeypatch, tmp_path):
    (tmp_path / "data/published").mkdir(parents=True)
    monkeypatch.setattr(reproduce, "DATA", tmp_path / "data")
    good = "model,chi2,g_semi_amplitude_percent\na,1000,0.8\n"
    (tmp_path / "data/published/j060604.csv").write_text(good)
    for text, bad in ((good, 0), (good.replace("0.8", "0.81"), 0), (good.replace("0.8", "0.85"), 1), (good.replace("1000", "1010"), 1)):
        (tmp_path / "j060604.csv").write_text(text)
        assert reproduce.compare(tmp_path) == bad, text
