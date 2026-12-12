import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
# Library: every structure in data/train.parquet, from the feature cache that data_processing.py builds.
DEFAULT_POOL = ROOT / "runs" / "scorer_cache" / "molecules.parquet"
PPM = 10.0                 # candidate window: +/- this many ppm of the neutral mass

# Monoisotopic masses, for parsing adducts like [2M+FA-H]- into a mass shift.
ELECTRON = 0.00054857990946
ELEMENTS = {"H": 1.00782503207, "C": 12.0, "N": 14.0030740048, "O": 15.99491461956, "Na": 22.9897692809,
            "K": 38.96370668, "Cl": 34.96885268, "S": 31.97207100, "P": 30.97376163, "Br": 78.9183371,
            "F": 18.99840322, "Li": 7.01600455}
ALIASES = {"FA": "CH2O2", "HAc": "C2H4O2", "Hac": "C2H4O2", "ACN": "C2H3N", "MeOH": "CH4O"}
ADDUCT = re.compile(r"\[(\d*)M((?:[+-]\d*[A-Za-z0-9]+)*)\](\d*)([+-])")
TERM = re.compile(r"([+-])(\d*)([A-Za-z][A-Za-z0-9]*)")


def formula_mass(formula: str) -> float:
    formula = ALIASES.get(formula, formula)
    parts = re.findall(r"([A-Z][a-z]?)(\d*)", formula)
    if "".join(e + n for e, n in parts) != formula:
        raise ValueError(formula)
    return sum(ELEMENTS[e] * (int(n) if n else 1) for e, n in parts)


def neutral_mass(mz, adduct):
    """[kM + groups]z± at m/z -> neutral M, or nan if the adduct can't be parsed."""
    m = ADDUCT.fullmatch(str(adduct).strip())
    if not m or not np.isfinite(mz):
        return np.nan
    try:
        k = int(m.group(1) or 1)
        delta = sum((1 if s == "+" else -1) * int(n or 1) * formula_mass(f) for s, n, f in TERM.findall(m.group(2)))
    except (KeyError, ValueError):
        return np.nan
    z = int(m.group(3) or 1)
    sign = 1 if m.group(4) == "+" else -1
    return (mz * z - delta + sign * z * ELECTRON) / k


def mass_window(sorted_mass, target, ppm=PPM):
    """(start, stop) of the entries of the ascending array `sorted_mass` with |mass - target| <= target * ppm * 1e-6."""
    tol = target * ppm * 1e-6
    return np.searchsorted(sorted_mass, target - tol, "left"), np.searchsorted(sorted_mass, target + tol, "right")


class Pool:
    """The candidate structure library (a parquet file with key, smiles, formula, mass), sorted by neutral mass."""

    def __init__(self, path=DEFAULT_POOL):
        meta = pd.read_parquet(path, columns=["key", "smiles", "formula", "mass"])
        self.meta = meta.sort_values("mass", kind="stable").reset_index(drop=True)
        self.mass = self.meta["mass"].to_numpy(np.float64)

    def window(self, target, ppm=PPM):
        """Row indices of every structure with |mass - target| <= target * ppm * 1e-6."""
        return np.arange(*mass_window(self.mass, target, ppm))

    def candidates(self, target, ppm=PPM, fallback_ppm=30.0):
        """Candidate table for one neutral mass (falls back to a wider window when the first one is empty)."""
        idx = self.window(target, ppm)
        if len(idx) == 0 and fallback_ppm:
            idx = self.window(target, fallback_ppm)
        out = self.meta.iloc[idx].copy()
        out["ppm_error"] = (out["mass"] - target) / target * 1e6
        return out


def molecule_masses(spectra, id_column="molecule_id"):
    """One neutral mass per molecule: median over its spectra with a parseable adduct (needs precursor_mz, adduct)."""
    nm = [neutral_mass(float(p), a) for p, a in zip(spectra["precursor_mz"], spectra["adduct"])]
    df = pd.DataFrame({"id": spectra[id_column].astype(str).values, "nm": nm}).dropna()
    return df.groupby("id", sort=False)["nm"].median()


def collect_candidates(spectra, pool, ppm=PPM, fallback_ppm=30.0):
    """All candidates for every molecule in `spectra` (needs molecule_id, adduct, precursor_mz)."""
    parts = []
    for mid, nm in molecule_masses(spectra).items():
        c = pool.candidates(nm, ppm, fallback_ppm)
        c.insert(0, "molecule_id", mid)
        c.insert(1, "neutral_mass", nm)
        parts.append(c)
    return pd.concat(parts, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("spectra", nargs="?", default=ROOT / "data" / "test.parquet")
    ap.add_argument("out", nargs="?", default=ROOT / "runs" / "candidates.parquet")
    ap.add_argument("--pool", default=DEFAULT_POOL, help="structure library parquet (key, smiles, formula, mass)")
    ap.add_argument("--ppm", type=float, default=PPM)
    ap.add_argument("--fallback", type=float, default=30.0, help="wider window when the first is empty; 0 = off")
    args = ap.parse_args()

    spectra = pd.read_parquet(args.spectra, columns=["molecule_id", "adduct", "precursor_mz"])
    cands = collect_candidates(spectra, Pool(args.pool), args.ppm, args.fallback)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    cands.to_parquet(args.out, index=False)

    per_mol = cands.groupby("molecule_id").size()
    n_mol = spectra["molecule_id"].nunique()
    print(f"{len(cands):,} candidates for {len(per_mol)}/{n_mol} molecules "
          f"(median {per_mol.median():.0f}, max {per_mol.max()}) -> {args.out}")


if __name__ == "__main__":
    main()
