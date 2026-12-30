"""Repeat every result that starts from the data folder, and compare it with the published numbers in data/published.

    python -m dysonatlas.reproduce --quick        check of the installation, less than a minute: the steps without long simulations
    python -m dysonatlas.reproduce                all steps, then the comparison (about 10 to 15 minutes)
    python -m dysonatlas.reproduce --compare      only compare what is already in the results folder
    python -m dysonatlas.reproduce --publish      replace the published numbers by those of the results folder

Results go to the folder `results`, those of --quick to `results_quick`. What each step prints is kept in the subfolder `log`.
docs/reproduce.md explains the steps.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import DATA, RESULTS

STEPS = ("classes", "status", "pipelines", "selection", "outcome", "variability", "positions", "periodic", "j060604", "high_fraction", "limits", "catalogue", "examined", "figures")
PARALLEL = ("classes", "pipelines", "j060604", "high_fraction")
TOLERANCE = {  # relative differences allowed for fits whose parameters depend on each other; elsewhere 1e-6
    "j060604.csv": dict(chi2=1e-3, chi2_infrared=1e-3, g_semi_amplitude_percent=0.03, near_infrared_semi_amplitude_percent=0.03),
    "j060604_table8.csv": dict(chi2=1e-3, chi2_infrared=1e-3, g_semi_amplitude_percent=0.03, near_infrared_semi_amplitude_percent=0.03,
                               chi2_grey_light=0.1, infrared_minus_sinusoid=0.3, infrared_minus_sinusoid_with_scatter=0.3),
    "j060604_parameters.csv": dict(value=0.15),
}
QUICK = ("status", "selection", "outcome", "positions", "periodic", "catalogue", "examined")  # they need classes.csv, which --quick takes from data/published


def compare(folder=RESULTS, names=None, tolerance=1e-6):
    """Every number in data/published, or in the files `names` of it, against the same file in `folder`. Returns the number of files that differ."""
    bad = 0
    published = sorted(p for p in (DATA / "published").rglob("*.csv") if names is None or p.relative_to(DATA / "published") in names)
    if not published:
        print("no published numbers in", DATA / "published")
        return 1
    for path in published:
        name = path.relative_to(DATA / "published")
        if not (folder / name).exists():
            print(f"missing   {name}")
            bad += 1
            continue
        a, b = pd.read_csv(path), pd.read_csv(folder / name)
        if list(a.columns) != list(b.columns) or len(a) != len(b):
            print(f"differs   {name}: other rows or columns")
            bad += 1
            continue
        largest, where, text = 0.0, "", 0
        for c in a:
            if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
                x, y = a[c].astype(float).values, b[c].astype(float).values
                same = (x == y) | (np.isnan(x) & np.isnan(y))
                with np.errstate(divide="ignore", invalid="ignore"):
                    d = np.where(same, 0, abs(x - y) / np.maximum(abs(x), 1e-12))
                d = np.nan_to_num(d, nan=np.inf) * tolerance / TOLERANCE.get(name.as_posix(), {}).get(c, tolerance)
                if len(d) and d.max() > largest:
                    largest, where = float(d.max()), c
            else:
                text += int((a[c].fillna("").astype(str) != b[c].fillna("").astype(str)).sum())
        ok = largest <= tolerance and not text
        bad += not ok
        print(f"{'agrees ' if ok else 'differs'}   {name}" + ("" if ok else f": relative difference {largest / tolerance:.2g} times the tolerance in {where or '-'}, {text} texts"))
    known = {path.relative_to(DATA / "published") for path in published}
    for name in sorted(p.relative_to(folder) for p in folder.rglob("*.csv")):
        if name not in known and names is None:
            print(f"new       {name}: not among the published numbers")
    return bad


def publish():
    """Every number of the results folder becomes the published one. Stops if a file that is published now is missing there."""
    names = sorted(p.relative_to(RESULTS) for p in RESULTS.rglob("*.csv"))
    lost = {p.relative_to(DATA / "published") for p in (DATA / "published").rglob("*.csv")} - set(names)
    if lost or not names:
        raise SystemExit(f"nothing was changed: {RESULTS} has {len(names)} files; missing there: " + (" ".join(sorted(p.as_posix() for p in lost)) or "all"))
    shutil.rmtree(DATA / "published", ignore_errors=True)
    for name in names:
        (DATA / "published" / name).parent.mkdir(parents=True, exist_ok=True)
        (DATA / "published" / name).write_bytes((RESULTS / name).read_bytes().replace(b"\r\n", b"\n"))  # the same checksum on every system
    print(f"{len(names)} files in {DATA / 'published'}. Now write the checksums with dysonatlas.archive --write.")


def run(steps, folder, processes):
    """The steps one after the other, each as its own program, with the results in `folder`."""
    (folder / "log").mkdir(parents=True, exist_ok=True)
    for step in steps:
        start = time.time()
        print(f"{step:12s}", end="", flush=True)
        command = [sys.executable, "-m", f"dysonatlas.{step}", *(("--processes", str(processes)) if step in PARALLEL else ())]
        with open(folder / "log" / f"{step}.txt", "w", encoding="utf8") as log:
            subprocess.run(command, check=True, stdout=log, env={**os.environ, "PYTHONIOENCODING": "utf8", "DYSON_ATLAS_DATA": str(DATA.resolve()), "DYSON_ATLAS_RESULTS": str(folder.resolve())})
        print(f"{time.time() - start:6.0f} s", flush=True)


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--quick", action="store_true", help="only the steps without long simulations")
    a.add_argument("--compare", action="store_true", help="run nothing, compare the results folder")
    a.add_argument("--publish", action="store_true", help="copy the results folder to data/published")
    a.add_argument("--processes", type=int, default=8, help="for the steps with long fits (default: 8)")
    a = a.parse_args(argv)
    if a.publish:
        return publish()
    if a.quick:
        folder = RESULTS.with_name(RESULTS.name + "_quick")
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        shutil.copyfile(DATA / "published" / "classes.csv", folder / "classes.csv")
        run(QUICK, folder, 1)
        bad = compare(folder, {p.relative_to(folder) for p in folder.rglob("*.csv")} - {Path("classes.csv")})
    else:
        if not a.compare:
            run(STEPS, RESULTS, a.processes)
        bad = compare()
    print("all files agree" if not bad else f"{bad} files differ or are missing")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
