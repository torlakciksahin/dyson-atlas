"""Compare the data folder with its list of checksums (data/SHA256SUMS).

    python -m dysonatlas.archive           compare
    python -m dysonatlas.archive --write   write a new list
"""
import argparse
import hashlib
import sys

from .config import DATA


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write a new SHA256SUMS")
    args = parser.parse_args(argv)
    listing = DATA / "SHA256SUMS"
    if args.write:
        names = sorted(p.relative_to(DATA).as_posix() for p in DATA.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
        listing.write_text("".join(f"{checksum(DATA / n)}  {n}\n" for n in names), encoding="utf8", newline="\n")
        print(f"checksums of {len(names)} files in {listing}")
        return
    wanted = dict(reversed(line.split("  ", 1)) for line in listing.read_text(encoding="utf8").splitlines())
    bad = [name for name, value in wanted.items() if not (DATA / name).is_file() or checksum(DATA / name) != value]
    print(f"{len(wanted) - len(bad)} of {len(wanted)} files agree", *bad, sep="\n")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
