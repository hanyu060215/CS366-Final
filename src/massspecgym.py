"""Our scorer on the MassSpecGym molecule-retrieval benchmark (Bushuiev et al., NeurIPS 2024), MassSpecGym v1.

Same model, hyperparameters and training code as the main experiment, but trained on MassSpecGym's train fold
(early stopping on its val fold; test spectra never enter the cache) and evaluated per test spectrum against the
benchmark's own candidate lists: mass-based (the main track) and formula-based (the bonus track). As in MassSpecGym, a
candidate is correct when the first block of its InChIKey equals the query's. Ties count against us: the correct
structure must score strictly higher than every wrong candidate.

  python src/massspecgym.py prepare   DIR    feature cache of the train + val folds -> runs/msg/cache   (CPU)
  python src/massspecgym.py featurize DIR    fingerprints of every test candidate -> runs/msg/candidates (CPU)
  python src/massspecgym.py train     DIR    train the scorer -> runs/msg/scorer                        (GPU)
  python src/massspecgym.py evaluate  DIR    hit rate @1/5/20 per track -> runs/msg/eval/metrics.json    (GPU)

DIR holds MassSpecGym.tsv, MassSpecGym_retrieval_candidates_mass.json and ..._formula.json from Hugging Face
(roman-bushuiev/MassSpecGym, data/ and data/molecules/).
"""
import argparse
import json
import multiprocessing
import os
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger

import data_processing
import evaluate
import training

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "msg"
TSV = "MassSpecGym.tsv"
TRACKS = {"mass": "MassSpecGym_retrieval_candidates_mass.json",
          "formula": "MassSpecGym_retrieval_candidates_formula.json"}
AT_K = (1, 5, 20)
RDLogger.DisableLog("rdApp.*")


def label_key(smiles):
    """MassSpecGym's label: first block of the InChIKey of the SMILES as given (utils.mol_to_inchi_key, twod=True)."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToInchiKey(mol).split("-")[0] if mol is not None else None


def read_tsv(data_dir, folds):
    df = pd.read_csv(Path(data_dir) / TSV, sep="\t")
    return df[df.fold.isin(folds)].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# prepare: training cache from the train and val folds
# ---------------------------------------------------------------------------------------------------------------------

def without_test(path):
    """data_processing.batches, minus the test fold, so test spectra never enter the training cache."""
    for frame in pd.read_csv(path, sep="\t", chunksize=data_processing.READ_BATCH):
        yield frame[frame.fold != "test"]


def prepare(data_dir):
    split_dir = OUT / "split"
    split_dir.mkdir(parents=True, exist_ok=True)
    val_smiles = read_tsv(data_dir, ["val"]).smiles.unique()
    val_keys = sorted({data_processing.structure(s)[0] for s in val_smiles})
    # Molecules in no split file are train, so train.csv and test.csv stay empty.
    pd.DataFrame({"inchikey14": val_keys}).to_csv(split_dir / "val.csv", index=False)
    for name in ("train.csv", "test.csv"):
        pd.DataFrame({"inchikey14": []}).to_csv(split_dir / name, index=False)

    cfg = json.loads((ROOT / "config.json").read_text())
    cfg.update(train_path=str(Path(data_dir).resolve() / TSV), work=str(OUT / "cache"), output=str(OUT / "scorer"),
               split_dir=str(split_dir), external_paths=[])
    (OUT / "config.json").write_text(json.dumps(cfg, indent=2))

    data_processing.batches = without_test
    cfg = data_processing.load_config(OUT / "config.json")
    data_processing.prepare(cfg)
    mol = pd.read_parquet(Path(cfg["work"]) / "molecules.parquet")
    spec = pd.read_parquet(Path(cfg["work"]) / "spectra.parquet")
    print("cache ready:", mol.split.value_counts().to_dict(), "molecules;",
          spec.split.value_counts().to_dict(), "spectra", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# featurize: every candidate of every test query
# ---------------------------------------------------------------------------------------------------------------------

def featurize_one(smiles):
    """Candidate SMILES -> (label key, packed 2048-bit fingerprint as our library computes it), or None."""
    try:
        key = label_key(smiles)
        fingerprint = data_processing.structure(smiles)[4]
    except Exception:
        return None
    return (key, np.packbits(fingerprint).tobytes()) if key else None


def featurize(data_dir, workers, limit=None):
    out = OUT / "candidates"
    out.mkdir(parents=True, exist_ok=True)
    queries = read_tsv(data_dir, ["test"]).smiles.unique()[:limit]
    lists = {}
    for track, name in TRACKS.items():
        everything = json.loads((Path(data_dir) / name).read_text())
        missing = [q for q in queries if q not in everything]
        if missing:
            raise ValueError(f"{len(missing)} test queries have no {track} candidates, e.g. {missing[0]}")
        lists[track] = {q: everything[q] for q in queries}
        del everything
        (out / f"{track}.json").write_text(json.dumps(lists[track]))
    unique = sorted({c for track in lists.values() for cands in track.values() for c in cands} | set(queries))
    del lists
    print(f"{len(queries)} test queries, {len(unique):,} distinct candidate SMILES, {workers} workers", flush=True)

    with multiprocessing.get_context("fork").Pool(workers) as pool:
        results = pool.map(featurize_one, unique, chunksize=256)
    ok = [r is not None for r in results]
    table = pd.DataFrame({"smiles": [s for s, good in zip(unique, ok) if good],
                          "label": [r[0] for r in results if r is not None]})
    fps = np.frombuffer(b"".join(r[1] for r in results if r is not None), np.uint8).reshape(len(table), -1)
    table.to_parquet(out / "table.parquet", index=False)
    np.save(out / "fingerprints_packed.npy", fps)
    print(f"featurized {len(table):,}; failed {len(unique) - len(table):,}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# evaluate: rank each test spectrum's candidates
# ---------------------------------------------------------------------------------------------------------------------

def spectrum_inputs(rows, cfg, device):
    """Test rows -> the model's four spectrum inputs, featurized exactly as the training cache is."""
    x, lengths, meta, adducts = [], [], [], []
    for r in rows.itertuples():
        p, n = data_processing.peaks(r.mzs, r.intensities, r.precursor_mz, cfg["max_peaks"])
        m, a = data_processing.metadata(r.precursor_mz, r.adduct, "", r.collision_energy)
        x.append(p), lengths.append(n), meta.append(m), adducts.append(a)
    x = np.stack(x).astype("<f2").astype(np.float32)        # the cache stores peaks as float16
    return (torch.tensor(x, device=device), torch.tensor(lengths, device=device),
            torch.tensor(np.stack(meta), device=device), torch.tensor(adducts, device=device))


def random_hit(n, positives, k):
    """Expected hit rate@k of a random order: P(some positive among the first k of n)."""
    k = min(k, n)
    return 1.0 - comb(n - positives, k) / comb(n, k)


@torch.inference_mode()
def evaluate_tracks(data_dir, limit=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, cfg = evaluate.load_scorer(OUT / "scorer", OUT / "cache", device)
    test = read_tsv(data_dir, ["test"])
    queries = test.smiles.unique()[:limit]
    test = test[test.smiles.isin(set(queries))].reset_index(drop=True)

    table = pd.read_parquet(OUT / "candidates" / "table.parquet")
    row_of = pd.Series(np.arange(len(table)), index=table.smiles)
    bits = np.load(OUT / "candidates" / "fingerprints_packed.npy")
    query_label = {q: label_key(q) for q in queries}
    disagree = int((test.smiles.map(query_label) != test.inchikey).sum())
    print(f"{len(test)} test spectra of {len(queries)} molecules on {device}; "
          f"label key differs from the TSV inchikey for {disagree} spectra", flush=True)

    # Spectrum encodings, then each query molecule's spectra are scored together against its candidates.
    z, p = [], []
    for start in range(0, len(test), 512):
        zz, pp = model.encode_spectra(*spectrum_inputs(test.iloc[start:start + 512], cfg, device))
        z.append(zz.float()), p.append(pp.float())
    z, p = torch.cat(z), torch.cat(p)
    spectra_of = test.groupby("smiles", sort=False).indices

    results = {}
    for track in TRACKS:
        lists = json.loads((OUT / "candidates" / f"{track}.json").read_text())
        rows, dropped = [], 0
        for q in queries:
            cands = [c for c in lists[q] if c in row_of.index]
            dropped += len(lists[q]) - len(cands)
            idx = row_of[cands].to_numpy()
            positive = table.label.values[idx] == query_label[q]
            if not positive.any():
                raise ValueError(f"no correct candidate left for {q}")
            fp = torch.tensor(np.unpackbits(bits[idx], axis=1)[:, :cfg["fp_bits"]], device=device,
                              dtype=torch.float32)
            s = spectra_of[q]
            scores = training.score(model.encode_molecules(fp), fp, z[s].T, p[s].T, cfg).T.cpu().numpy()
            best = scores[:, positive].max(1)
            wrong = scores[:, ~positive]
            for j, spectrum in enumerate(s):
                rows.append(dict(identifier=test.identifier.iloc[spectrum], smiles=q, candidates=len(idx),
                                 positives=int(positive.sum()),
                                 rank=1 + int((wrong[j] >= best[j]).sum()),
                                 rank_ties_won=1 + int((wrong[j] > best[j]).sum())))
        frame = pd.DataFrame(rows)
        out = OUT / "eval"
        out.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out / f"{track}_ranks.csv", index=False)
        results[track] = summarize(frame, dropped)
        print(track, json.dumps(results[track], indent=1), flush=True)
    meta = dict(spectra=len(test), molecules=len(queries), checkpoint=str(OUT / "scorer" / evaluate.CHECKPOINT))
    (OUT / "eval" / "metrics.json").write_text(json.dumps(dict(meta, **results), indent=2))


def summarize(frame, dropped):
    """Hit rate@k (%) per spectrum with MassSpecGym's 99.9% bootstrap interval (20,000 resamples), plus the expected
    random order on the same candidate lists and the hit rates if ties were broken in our favour."""
    r = frame["rank"].to_numpy()
    rng = np.random.default_rng(0)
    out = {}
    for k in AT_K:
        hits = (r <= k).astype(np.float64)
        boots = np.concatenate([hits[rng.integers(0, len(r), (1000, len(r)))].mean(1) for _ in range(20)])
        lo, hi = np.percentile(boots, [0.05, 99.95])
        out[f"hit@{k}"] = 100 * hits.mean()
        out[f"hit@{k}_ci999"] = [100 * lo, 100 * hi]
        out[f"hit@{k}_ties_won"] = 100 * (frame.rank_ties_won.to_numpy() <= k).mean()
        out[f"random_hit@{k}"] = 100 * np.mean([random_hit(n, m, k) for n, m in zip(frame.candidates,
                                                                                    frame.positives)])
    out["mrr25"] = float(np.where(r <= 25, 1.0 / r, 0.0).mean())
    out.update(spectra=len(r), candidates_median=float(frame.candidates.median()),
               candidates_mean=float(frame.candidates.mean()), spectra_with_256=int((frame.candidates == 256).sum()),
               multiple_positives=int((frame.positives > 1).sum()), unparsable_candidates_dropped=int(dropped))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "featurize", "train", "evaluate"])
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 4)))
    ap.add_argument("--limit", type=int, default=None, help="only the first n test molecules (smoke test)")
    args = ap.parse_args()
    if args.step == "prepare":
        prepare(args.data_dir)
    elif args.step == "featurize":
        featurize(args.data_dir, args.workers, args.limit)
    elif args.step == "train":
        training.main(OUT / "config.json")
    else:
        evaluate_tracks(args.data_dir, args.limit)


if __name__ == "__main__":
    main()
