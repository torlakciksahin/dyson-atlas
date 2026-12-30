"""Draw the figures of the paper.

    python -m dysonatlas.figures                 all
    python -m dysonatlas.figures gallery five    some of them

`limits` needs the results of dysonatlas.limits, `funnel` and `gallery` those of dysonatlas.status. All others need the data folder only.
"""
import argparse
from importlib import import_module

FIGURES = ("swarms", "survey_tests", "funnel", "gallery", "group", "five", "timeline", "greylight", "j060604", "limits", "nearby")


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("names", nargs="*", metavar="figure", help="any of: " + " ".join(FIGURES))
    names = a.parse_args(argv).names or FIGURES
    if unknown := set(names) - set(FIGURES):
        a.error("unknown figure: " + " ".join(sorted(unknown)))
    for name in names:
        import_module(f".{name}", __package__).main()
        print("drawn:", name, flush=True)


if __name__ == "__main__":
    main()
