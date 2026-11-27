"""Regenerate the three publication datasets. Stages can also be run separately."""
import argparse
import json
from pathlib import Path

from model import ROOT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("bands", "surface", "bcs", "all"))
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    parser.add_argument("--surface", type=Path,
                        help="Directory of quadrature parts for a BCS-only calculation")
    args = parser.parse_args()
    out = args.output.resolve()
    if out == ROOT/"data" or ROOT/"data" in out.parents:
        parser.error("Choose a work directory separate from the archived figure data")
    out.mkdir(parents=True, exist_ok=True)
    if args.stage in ("bands", "all"):
        import bands
        bands.calculate(out)
    if args.stage in ("surface", "all"):
        from surface import fs_samples, save_samples
        g, weight = fs_samples()
        save_samples(out/"quadrature", g, weight)
    if args.stage in ("bcs", "all"):
        import bcs
        from surface import load_samples
        if args.stage == "all":
            samples = out/"quadrature"
        else:
            samples = args.surface or ROOT/"data"/"quadrature"
        result = bcs.calculate(*load_samples(samples))
        (out/"bcs.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
