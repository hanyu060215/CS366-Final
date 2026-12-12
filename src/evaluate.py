"""Two-step pipeline on the held-out test molecules (data/test.csv):
  1. candidates: every library structure within +/-10 ppm of the molecule's neutral mass (candidates.py),
  2. our trained scorer ranks those candidates.
Writes runs/test_eval/test_ranks.csv (one row per molecule) and metrics.json (MRR@25, top-k, recall@25).

The library is every structure of the feature cache, i.e. all molecules in data/train.parquet.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import torch

import candidates
import data_processing
import training
from model import SpectrumCandidateModel

ROOT = Path(__file__).resolve().parent.parent
CHECKPOINT = "final_model.pt"     # training.py saves the best validation epoch here; it never saw test molecules


# ---------------------------------------------------------------------------------------------------------------------
# Loading the trained scorer
# ---------------------------------------------------------------------------------------------------------------------

def load_scorer(run_dir, cache_dir, device):
    """(model, cfg) from the run's config_used.json and final_model.pt; cfg points at cache_dir for data."""
    cfg = json.loads((run_dir / "config_used.json").read_text())
    cfg["work"] = str(cache_dir)
    model = SpectrumCandidateModel(cfg).to(device)
    state = torch.load(run_dir / CHECKPOINT, map_location="cpu", weights_only=False)
    model.load_state_dict(state.get("state_dict", state))
    return model.eval(), cfg


def test_molecules(data, test_csv):
    """Cache indices of the test molecules listed in test_csv (column inchikey14)."""
    keys = pd.read_csv(test_csv, usecols=["inchikey14"]).inchikey14
    index_of = pd.Series(np.arange(len(data.mol)), index=data.mol.key)
    missing = ~keys.isin(index_of.index)
    if missing.any():
        raise ValueError(f"{missing.sum()} test molecules are not in the cache, e.g. {keys[missing].iloc[0]}")
    return index_of[keys].to_numpy()


# ---------------------------------------------------------------------------------------------------------------------
# Step 1: neutral mass of each molecule -> candidates
# ---------------------------------------------------------------------------------------------------------------------

def neutral_masses(spectra_path, data, molecules):
    """InChIKey14 -> median neutral mass over the molecule's raw spectra (measured precursor m/z + adduct).

    Raw inchikey14s that aren't cache keys (the cache keys tautomer-canonical structures) are re-derived from SMILES.
    """
    raw = pq.read_table(spectra_path, columns=["inchikey14", "normalized_smiles", "precursor_mz", "adduct"]).to_pandas()
    unknown = ~raw.inchikey14.isin(set(data.mol.key))
    redo = {s: data_processing.structure(s)[0] for s in raw.normalized_smiles[unknown].unique()}
    raw["key"] = np.where(unknown, raw.normalized_smiles.map(redo), raw.inchikey14)
    raw = raw[raw.key.isin(set(data.mol.key.values[molecules]))]
    print(f"{len(raw)} spectra of the test molecules; re-keyed {len(redo)} raw structures", flush=True)
    return candidates.molecule_masses(raw, id_column="key")


# ---------------------------------------------------------------------------------------------------------------------
# Step 2: the scorer ranks the candidates
# ---------------------------------------------------------------------------------------------------------------------

@torch.inference_mode()
def rank_candidates(model, data, molecules, masses, pool, device, cfg, ppm):
    """Per molecule: rank of the true structure among its candidates (inf if it isn't one). Ties count against it."""
    index_of = pd.Series(np.arange(len(data.mol)), index=data.mol.key)
    rows = []
    for i in molecules:
        i, key = int(i), data.mol.key.iloc[int(i)]
        mass = masses.get(key, np.nan)
        cands = pool.candidates(mass, ppm) if np.isfinite(mass) else pool.meta.iloc[:0]
        ids = index_of[cands.key].to_numpy()
        rank = np.inf
        if i in ids:
            spectra = data.competition_spectra(i)
            z, p = training.mean_encoding(model, data, spectra, device, cfg["batch_size"])
            fingerprints = torch.tensor(np.asarray(data.fp[ids]), device=device, dtype=torch.float32)
            scores = training.score(model.encode_molecules(fingerprints), fingerprints, z, p, cfg).cpu().numpy()
            rank = 1 + int(np.sum(scores[ids != i] >= scores[ids == i][0]))
        true_mass = data.mol.mass.iloc[i]
        rows.append(dict(key=key, rank=rank, candidates=len(ids), true_in_candidates=bool(i in ids),
                         neutral_mass=mass, ppm_error=(mass - true_mass) / true_mass * 1e6))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------------------------------------------------

def summary(ranks):
    """MRR@25 with a 95% bootstrap interval (10,000 resamples, seed 0), top-k, recall@25 and rank buckets."""
    r = np.asarray(ranks, float)
    values = training.per_molecule(r)
    boots = np.random.default_rng(0).integers(0, len(r), (10000, len(r)))
    lo, hi = np.percentile(values["mrr25"][boots].mean(1), [2.5, 97.5])
    return dict(molecules=len(r), mrr25=float(values["mrr25"].mean()), mrr25_bootstrap95=[float(lo), float(hi)],
                top1=float(values["top1"].mean()), top5=float((r <= 5).mean()), top10=float((r <= 10).mean()),
                recall25=float(values["recall25"].mean()), median_rank=float(np.median(r)),
                rank_buckets={"rank 1": int((r == 1).sum()), "ranks 2-3": int(((r >= 2) & (r <= 3)).sum()),
                              "ranks 4-10": int(((r >= 4) & (r <= 10)).sum()),
                              "ranks 11-25": int(((r >= 11) & (r <= 25)).sum()),
                              "beyond 25 or not a candidate": int((r > 25).sum())})


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, default=ROOT / "runs" / "scorer", help="trained scorer run directory")
    ap.add_argument("--cache", type=Path, default=ROOT / "runs" / "scorer_cache",
                    help="feature cache the scorer was trained from; its molecules are the candidate library")
    ap.add_argument("--spectra", type=Path, default=ROOT / "data" / "train.parquet",
                    help="raw spectra, for each molecule's precursor m/z and adduct")
    ap.add_argument("--test", type=Path, default=ROOT / "data" / "test.csv", help="test molecules (inchikey14)")
    ap.add_argument("--out", type=Path, default=ROOT / "runs" / "test_eval")
    ap.add_argument("--ppm", type=float, default=candidates.PPM, help="candidate window")
    ap.add_argument("--n", type=int, default=None, help="only the first n test molecules (smoke test)")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = load_scorer(args.run, args.cache, device)
    data = training.Data(cfg)
    pool = candidates.Pool(args.cache / "molecules.parquet")

    molecules = test_molecules(data, args.test)[:args.n]
    print(f"{len(molecules)} test molecules, library of {len(pool.mass)} structures, +/-{args.ppm} ppm, on {device}",
          flush=True)
    masses = neutral_masses(args.spectra, data, molecules)
    frame = rank_candidates(model, data, molecules, masses, pool, device, cfg, args.ppm)
    frame.to_csv(args.out / "test_ranks.csv", index=False)

    test = summary(frame["rank"])
    test.update(true_in_candidates=float(frame.true_in_candidates.mean()),
                candidates_median=float(frame.candidates.median()), candidates_max=int(frame.candidates.max()))
    result = dict(run=str(args.run), checkpoint=CHECKPOINT, test_csv=str(args.test), ppm=args.ppm,
                  library_structures=len(pool.mass), test=test)
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
