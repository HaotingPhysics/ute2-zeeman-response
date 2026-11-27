"""Regenerate the three figure datasets or the uranium ionic matrix elements."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("bands", "surface", "bcs", "all", "ionic"),
                        help="'all' runs the three figure stages; 'ionic' computes the CEF and CFP separately")
    parser.add_argument("--output", type=Path, default=ROOT/"results")
    parser.add_argument("--surface", type=Path,
                        help="Directory of quadrature parts for a BCS-only calculation")
    args = parser.parse_args()
    out = args.output.resolve()
    if out == ROOT/"data" or ROOT/"data" in out.parents:
        parser.error("Choose a work directory separate from the archived figure data")
    out.mkdir(parents=True, exist_ok=True)
    if args.stage == "ionic":
        import numpy as np
        from ionic import crystal_field, fractional_parentage

        levels = crystal_field.calculate(ROOT / "data" / "ionic" / "ligands.json")
        parentage, tensor = fractional_parentage.calculate(levels)
        destination = out / "ionic"
        destination.mkdir(exist_ok=True)
        for name, data in (("crystal_field", levels), ("fractional_parentage", parentage)):
            (destination / f"{name}.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
        np.savez_compressed(destination / "lsj_tensor.npz", tensor=tensor)
        return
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
