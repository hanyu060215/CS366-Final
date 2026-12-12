import collections
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

import data_processing
from model import SpectrumCandidateModel

MAX_POS_WEIGHT = 20        # cap on the up-weighting of rare fingerprint bits
GRAD_CLIP = 1.0
MRR_CUTOFF = 25


# ---------------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------------

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def hard_pools(mol, allowed, count):
    """For each allowed molecule, up to `count` confusable other molecules: same formula first, then nearest mass.

    Only `allowed` molecules appear in the pools, so validation molecules never leak into training negatives.
    """
    allowed = np.asarray(allowed)
    formulas = mol.formula.values
    masses_all = mol.mass.values

    same_formula = collections.defaultdict(list)
    for i in allowed:
        same_formula[formulas[i]].append(int(i))

    by_mass = allowed[np.argsort(masses_all[allowed], kind="stable")]
    sorted_masses = masses_all[by_mass]

    pools = {}
    for i in allowed:
        isomers = [j for j in same_formula[formulas[i]] if j != i]
        pos = int(np.searchsorted(sorted_masses, masses_all[i]))
        nearby = by_mass[max(0, pos - count):min(len(by_mass), pos + count + 1)].tolist()
        nearby.sort(key=lambda j: (abs(masses_all[j] - masses_all[i]), j))

        seen = {int(i)}
        pool = []
        for j in isomers + nearby:
            if j not in seen:
                seen.add(j)
                pool.append(j)
            if len(pool) >= count:
                break
        pools[int(i)] = np.asarray(pool, np.int64)
    return pools


# ---------------------------------------------------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------------------------------------------------

class Data:
    """The training cache, memory-mapped: spectra features, fingerprints and the train/validation/test split."""

    def __init__(self, cfg):
        root = Path(cfg["work"])
        self.cfg = cfg
        self.mol = pd.read_parquet(root / "molecules.parquet")
        self.spec = pd.read_parquet(root / "spectra.parquet")

        n = len(self.spec)
        self.x = np.memmap(root / "peaks.bin", mode="r", dtype="<f2", shape=(n, cfg["max_peaks"], 4))
        self.meta = np.memmap(root / "metadata.bin", mode="r", dtype="<f4", shape=(n, 4))
        self.fp = np.load(root / "fingerprints.npy", mmap_mode="r")
        self.lengths = self.spec.length.values
        self.adduct = self.spec.adduct_id.values

        # molecule index -> its spectrum rows
        self.by_mol = {int(i): g.index.to_numpy() for i, g in self.spec.groupby("mol_idx", sort=False)}
        self.train = np.where(self.mol.split.eq("train"))[0]
        self.val = np.where(self.mol.split.eq("validation"))[0]
        self.test = np.where(self.mol.split.eq("test"))[0]

    def molecules(self, split):
        """Molecule indices of a split: 'train', 'validation' or 'test'."""
        return {"train": self.train, "validation": self.val, "test": self.test}[split]

    def competition_spectra(self, i):
        """Spectrum rows of molecule i from the data (source 0); only these are scored."""
        rows = self.by_mol[i]
        return rows[self.spec.source.values[rows] == 0]

    def batch(self, rows, device):
        """Spectrum rows -> the four model inputs (peaks, lengths, metadata, adduct IDs) as tensors."""
        x = torch.tensor(np.asarray(self.x[rows]), device=device, dtype=torch.float32)
        return (
            x,
            torch.tensor(self.lengths[rows], device=device, dtype=torch.long),
            torch.tensor(np.asarray(self.meta[rows]), device=device),
            torch.tensor(self.adduct[rows], device=device, dtype=torch.long),
        )


# ---------------------------------------------------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------------------------------------------------

def candidate_sets(data, cfg, molecules=None):
    """Fixed candidate list per held-out molecule: the true one (index 0) + val_candidates-1 hard decoys.

    `molecules` defaults to the first max_validation_molecules validation molecules (used for early stopping).
    """
    if molecules is None:
        molecules = data.val[:cfg["max_validation_molecules"]]
    all_ids = np.arange(len(data.mol))
    pools = hard_pools(data.mol, all_ids, cfg["val_candidates"] - 1)
    return {int(i): np.r_[i, pools[int(i)]] for i in molecules}


def score(molecule_emb, fingerprints, spectra_z, spectra_p, cfg):
    """The scorer's formula: embedding match + fingerprint match."""
    embedding_match = (molecule_emb @ spectra_z) / cfg["temperature"]
    fingerprint_match = cfg["fp_score_weight"] * (fingerprints @ spectra_p) / cfg["fp_bits"]
    return embedding_match + fingerprint_match


@torch.inference_mode()
def mean_encoding(model, data, rows, device, batch_size):
    """Average z and p over the given spectrum rows, encoded batch_size at a time."""
    z_sum, p_sum = 0, 0
    for start in range(0, len(rows), batch_size):
        z, p = model.encode_spectra(*data.batch(rows[start:start + batch_size], device))
        z_sum, p_sum = z_sum + z.sum(0), p_sum + p.sum(0)
    return z_sum / len(rows), p_sum / len(rows)


@torch.inference_mode()
def rank_molecules(model, data, candidates, device, cfg):
    """Per held-out molecule: the rank of the true structure (index 0 of its candidate list) among its candidates.

    Ties count against the model: the true candidate must strictly beat every other one.
    """
    model.eval()
    rows = []
    for i, ids in candidates.items():
        spectra = data.competition_spectra(i)
        z, p = mean_encoding(model, data, spectra, device, cfg["batch_size"])
        fingerprints = torch.tensor(np.asarray(data.fp[ids]), device=device, dtype=torch.float32)
        scores = score(model.encode_molecules(fingerprints), fingerprints, z, p, cfg).cpu().numpy()
        rank = 1 + int(np.sum(scores[1:] >= scores[0]))
        rows.append(dict(key=data.mol.key.iloc[i], rank=rank, spectra=len(spectra), candidate_count=len(ids)))
    return pd.DataFrame(rows)


def per_molecule(ranks):
    """Per-molecule values of MRR@25, top-1 and recall@25; each metric is the mean of its values."""
    r = np.asarray(ranks, float)
    return dict(mrr25=np.where(r <= MRR_CUTOFF, 1.0 / r, 0.0), top1=(r == 1) * 1.0, recall25=(r <= MRR_CUTOFF) * 1.0)


def validate(model, data, candidates, device, cfg):
    """Rank each held-out molecule's candidates; returns (MRR@25, top-1)."""
    values = per_molecule(rank_molecules(model, data, candidates, device, cfg)["rank"])
    return float(values["mrr25"].mean()), float(values["top1"].mean())


# ---------------------------------------------------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------------------------------------------------

def fingerprint_pos_weight(data, ids, cfg, device):
    """BCE weight per fingerprint bit: rare bits count more (up to 20x). Uses training molecules only."""
    counts = np.zeros(cfg["fp_bits"], np.float64)
    for start in range(0, len(ids), 4096):
        counts += np.asarray(data.fp[ids[start:start + 4096]]).sum(0)
    weight = np.clip((len(ids) - counts) / (counts + 1), 1, MAX_POS_WEIGHT)
    return torch.tensor(weight, device=device, dtype=torch.float32)


def repeated_negatives(negatives, batch_ids):
    """True where a hard negative is already a choice: a batch molecule or an earlier negative in the same row.

    Masking these gives each molecule one vote in the softmax.
    """
    mask = np.isin(negatives, batch_ids)
    for r in range(len(negatives)):
        seen = set()
        for j, k in enumerate(negatives[r]):
            if int(k) in seen:
                mask[r, j] = True
            seen.add(int(k))
    return mask


def train(data, cfg, out, device):
    """Train on the training molecules with early stopping on validation MRR@25; best epoch -> final_model.pt.

    Also writes history.json (loss, validation MRR@25 and top-1 per epoch) and training_result.json.
    """
    seed_all(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])

    ids = data.train
    pools = hard_pools(data.mol, ids, cfg["negative_pool"])

    model = SpectrumCandidateModel(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    pos_weight = fingerprint_pos_weight(data, ids, cfg, device)
    candidates = candidate_sets(data, cfg)

    n_neg = cfg["hard_negatives"]
    best, best_epoch, epochs_without_gain, history = -1.0, 0, 0, []
    start = time.time()
    for epoch in range(1, cfg["epochs"] + 1):
        epoch_start = time.time()
        model.train()
        losses = []

        for _ in range(cfg["steps_per_epoch"]):
            # Balanced by molecule: pick molecules, then one random spectrum of each.
            batch_ids = rng.choice(ids, min(cfg["batch_size"], len(ids)), replace=False)
            spectra = np.array([rng.choice(data.by_mol[int(i)]) for i in batch_ids])
            negatives = np.stack([
                rng.choice(pools[int(i)], n_neg, replace=len(pools[int(i)]) < n_neg) for i in batch_ids
            ])

            fp = torch.tensor(np.asarray(data.fp[batch_ids]), device=device, dtype=torch.float32)
            neg_fp = torch.tensor(np.asarray(data.fp[negatives.reshape(-1)]), device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                z, predicted_bits = model.encode_spectra(*data.batch(spectra, device))
                m = model.encode_molecules(fp)
                neg_m = model.encode_molecules(neg_fp).reshape(len(batch_ids), n_neg, -1)

                # Choices for spectrum b: all batch molecules (the right one is b) + its own hard negatives.
                in_batch = z @ m.T / cfg["temperature"]
                hard = torch.einsum("bd,bkd->bk", z, neg_m) / cfg["temperature"]
                hard = hard.masked_fill(torch.tensor(repeated_negatives(negatives, batch_ids), device=device),
                                        float("-inf"))

                retrieval = F.cross_entropy(torch.cat([in_batch, hard], 1),
                                            torch.arange(len(batch_ids), device=device))
                auxiliary = F.binary_cross_entropy_with_logits(predicted_bits, fp, pos_weight=pos_weight)
                loss = retrieval + cfg["aux_weight"] * auxiliary

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            scaler.step(optimizer)
            scaler.update()
            losses.append(float(loss.detach()))

        # Validate after every epoch; keep the best one.
        score, top1 = validate(model, data, candidates, device, cfg)
        print(f"epoch {epoch}  loss {np.mean(losses):.4f}  val MRR@25 {score:.4f}  top-1 {top1:.4f}", flush=True)
        history.append(dict(epoch=epoch, loss=float(np.mean(losses)), val_mrr25=score, val_top1=top1,
                            seconds=time.time() - epoch_start))
        (out / "history.json").write_text(json.dumps(history, indent=1))
        if score > best:
            best, best_epoch, epochs_without_gain = score, epoch, 0
            checkpoint = dict(state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, epoch=epoch)
            torch.save(checkpoint, out / "final_model.pt")
        else:
            epochs_without_gain += 1
        if epochs_without_gain >= cfg["patience"]:
            break

    result = dict(best_epoch=best_epoch, best_val_mrr25=best, completed_epochs=len(history),
                  train_minutes=(time.time() - start) / 60, train_molecules=len(ids),
                  validation_molecules=len(data.val), test_molecules=len(data.test))
    (out / "training_result.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)


def main(config_path):
    cfg = data_processing.load_config(config_path)
    if not (Path(cfg["work"]) / "spectra.parquet").exists():
        data_processing.prepare(cfg)
    else:
        print("split:", data_processing.resplit(cfg), flush=True)

    out = Path(cfg["output"])
    out.mkdir(parents=True, exist_ok=True)
    (out / "config_used.json").write_text(json.dumps(cfg, indent=2))

    device = torch.device("cuda")
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    train(Data(cfg), cfg, out, device)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python src/training.py config.json")
    main(sys.argv[1])
