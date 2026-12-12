import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

# Adduct IDs are 1..10 in this order; 0 means any other adduct.
ADDUCTS = [
    "[M+H]+", "[M-H]-", "[M+Na]+", "[M+K]+", "[M+NH4]+",
    "[M+Cl]-", "[M+FA-H]-", "[M+H-H2O]+", "[M+2H]2+", "[M-2H]2-",
]

# Accepted column names for each field, first match wins.
COLUMN_ALIASES = {
    "smiles": ["smiles", "canonical_smiles", "normalized_smiles"],
    "mzs": ["ms2_mzs", "mzs"],
    "intensities": ["ms2_normalized_intensities", "intensities"],
    "precursor": ["precursor_mz"],
    "adduct": ["adduct"],
    "mode": ["ionization_mode", "ion_mode"],
    "ce": ["collision_energy_ev", "collision_energy"],
}
REQUIRED_COLUMNS = ["smiles", "mzs", "intensities", "precursor"]
READ_BATCH = 8192


# ---------------------------------------------------------------------------------------------------------------------
# Features of one spectrum / one structure
# ---------------------------------------------------------------------------------------------------------------------

def array_value(x):
    """A list, array, JSON string or space/comma-separated string -> flat float32 array."""
    if isinstance(x, str):
        try:
            x = json.loads(x)
        except (ValueError, TypeError):
            try:
                x = ast.literal_eval(x)
            except (ValueError, SyntaxError):
                x = x.replace(",", " ").split()
    return np.asarray(x, dtype=np.float32).reshape(-1)


def peaks(mzs, intensities, precursor, max_peaks=96):
    """Clean one spectrum and encode it as [max_peaks, 4]; returns (features, number of real peaks).

    Keeps the max_peaks most intense valid peaks, sorted by m/z, intensities scaled so the tallest is 1.
    Per peak: m/z / 1000, sqrt(intensity), log-scaled intensity, neutral loss (precursor - m/z) / 1000.
    """
    mz, intensity = array_value(mzs), array_value(intensities)
    if len(mz) != len(intensity):
        raise ValueError("Peak and intensity lengths differ")

    valid = np.isfinite(mz) & np.isfinite(intensity) & (mz > 0) & (intensity > 0)
    mz, intensity = mz[valid], intensity[valid]
    if not len(mz):
        raise ValueError("No valid peaks")

    strongest = np.argsort(-intensity, kind="stable")[:max_peaks]
    strongest = strongest[np.argsort(mz[strongest], kind="stable")]
    mz, intensity = mz[strongest], intensity[strongest]
    intensity = intensity / intensity.max()

    features = np.zeros((max_peaks, 4), np.float32)
    features[:len(mz)] = np.stack([
        mz / 1000,
        np.sqrt(intensity),
        np.log1p(100 * intensity) / np.log(101),
        (float(precursor) - mz) / 1000,
    ], 1)
    return features, len(mz)


def metadata(precursor, adduct, mode, ce):
    """Measurement conditions -> ([precursor/1000, energy/100, energy known, polarity], adduct ID)."""
    try:
        energies = array_value(ce)
        energies = energies[np.isfinite(energies)]
        energy = float(energies.mean()) if len(energies) else 0.0
        known = float(len(energies) > 0)
    except (ValueError, TypeError):
        energy, known = 0.0, 0.0

    mode = str(mode).lower()
    if mode in ("positive", "pos", "1", "+"):
        polarity = 1.0
    elif mode in ("negative", "neg", "-1", "-"):
        polarity = -1.0
    elif str(adduct).endswith("+"):
        polarity = 1.0
    elif str(adduct).endswith("-"):
        polarity = -1.0
    else:
        polarity = 0.0

    values = np.array([float(precursor) / 1000, np.clip(energy, 0, 500) / 100, known, polarity], np.float32)
    adduct_id = ADDUCTS.index(adduct) + 1 if adduct in ADDUCTS else 0
    return values, adduct_id


def structure(smiles, nbits=2048):
    """SMILES -> (InChIKey14, canonical SMILES, formula, exact mass, Morgan fingerprint).
    """
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None:
        raise ValueError("Invalid structure")
    Chem.RemoveStereochemistry(mol)
    mol = rdMolStandardize.TautomerEnumerator().Canonicalize(mol)

    key = Chem.MolToInchiKey(mol)[:14]
    if not key:
        raise ValueError("No InChIKey")
    fingerprint = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=nbits).GetFingerprintAsNumPy(mol)
    return (key, Chem.MolToSmiles(mol), rdMolDescriptors.CalcMolFormula(mol),
            rdMolDescriptors.CalcExactMolWt(mol), fingerprint)


# ---------------------------------------------------------------------------------------------------------------------
# Training cache
# ---------------------------------------------------------------------------------------------------------------------

def batches(path):
    """Read a .parquet, .tsv or .tsv.gz file in DataFrame chunks."""
    if str(path).endswith(".parquet"):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=READ_BATCH):
            yield batch.to_pandas()
    elif str(path).endswith((".tsv", ".tsv.gz")):
        yield from pd.read_csv(path, sep="\t", chunksize=READ_BATCH)
    else:
        raise ValueError("Supported inputs: .parquet, .tsv, .tsv.gz; convert raw MSP/MGF first: " + str(path))


def prepare(cfg):
    """Build the training cache in cfg['work'].

    Writes peaks.bin [n, max_peaks, 4] float16, metadata.bin [n, 4] float32, fingerprints.npy [molecules, fp_bits],
    molecules.parquet and spectra.parquet (both with a train/validation/test split column; spectra.parquet is written
    last, so it marks a complete cache).
    """
    root = Path(cfg["work"])
    root.mkdir(parents=True, exist_ok=True)

    structures = {}               # SMILES -> structure() result
    molecules = {}                # InChIKey14 -> (canonical SMILES, formula, mass, fingerprint)
    rows = []                     # one row per kept spectrum
    seen = set()                  # digests of kept model inputs, to drop exact duplicates

    # Peaks and metadata go straight to binary files, so the 2.4M spectra never sit in RAM at once.
    with open(root / "peaks.bin", "wb") as peak_file, open(root / "metadata.bin", "wb") as meta_file:
        for source_index, path in enumerate([cfg["train_path"]] + cfg["external_paths"]):
            for frame in batches(path):
                col = {k: next((c for c in names if c in frame.columns), None) for k, names in COLUMN_ALIASES.items()}

                for row in frame.to_dict("records"):
                    smiles = str(row[col["smiles"]])
                    if smiles not in structures:
                        structures[smiles] = structure(smiles, cfg["fp_bits"])
                    key, canonical, formula, mass, fingerprint = structures[smiles]

                    precursor = float(row[col["precursor"]])
                    if not np.isfinite(precursor) or precursor <= 0:
                        continue

                    peak_features, length = peaks(row[col["mzs"]], row[col["intensities"]], precursor,
                                                  cfg["max_peaks"])
                    if length < cfg["min_peaks"]:
                        continue

                    meta, adduct_id = metadata(precursor, row.get(col["adduct"], ""), row.get(col["mode"], ""),
                                               row.get(col["ce"], None))

                    # Duplicates are judged on what the model sees: identity + peaks + conditions.
                    digest = hashlib.sha256(
                        key.encode()
                        + peak_features.astype("<f2").tobytes()
                        + meta.astype("<f4").tobytes()
                        + bytes([adduct_id])
                    ).digest()
                    if digest in seen:
                        continue
                    seen.add(digest)

                    if key not in molecules:
                        molecules[key] = (canonical, formula, mass, fingerprint)
                    peak_features.astype("<f2").tofile(peak_file)
                    meta.astype("<f4").tofile(meta_file)
                    rows.append((key, length, adduct_id, source_index))

    # Molecule table and fingerprints, indexed in sorted InChIKey14 order.
    keys = sorted(molecules)
    index_of = {k: i for i, k in enumerate(keys)}
    mol = pd.DataFrame([(k, *molecules[k][:3]) for k in keys], columns=["key", "smiles", "formula", "mass"])
    fingerprints = np.stack([molecules[k][3] for k in keys]).astype(np.uint8)
    np.save(root / "fingerprints.npy", fingerprints)

    spec = pd.DataFrame(rows, columns=["key", "length", "adduct_id", "source"])
    spec["mol_idx"] = spec.key.map(index_of)
    assign_splits(mol, spec, cfg)

    mol.to_parquet(root / "molecules.parquet", index=False)
    spec.to_parquet(root / "spectra.parquet", index=False)


# ---------------------------------------------------------------------------------------------------------------------
# Config and train / validation / test split
# ---------------------------------------------------------------------------------------------------------------------

SPLIT_FILES = {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}


def load_config(path):
    """Read a config. Its relative paths are relative to the config file's folder (the project root)."""
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    for k in ("train_path", "work", "output", "split_dir"):
        cfg[k] = str(path.parent / cfg[k])
    cfg["external_paths"] = [str(path.parent / p) for p in cfg["external_paths"]]
    return cfg


def assign_splits(mol, spec, cfg):
    """Split by molecule, as listed in split_dir's train.csv / val.csv / test.csv (column inchikey14).

    A molecule in none of them (one only in an external library) is train. All spectra of a molecule share its split.
    """
    split = {}
    for name, file in SPLIT_FILES.items():
        for key in pd.read_csv(Path(cfg["split_dir"]) / file, usecols=["inchikey14"]).inchikey14:
            if split.setdefault(key, name) != name:
                raise ValueError(f"{key} is in more than one split file")
    mol["split"] = [split.get(k, "train") for k in mol.key]
    spec["split"] = spec.key.map(dict(zip(mol.key, mol.split)))


def resplit(cfg):
    """Re-assign the split of an existing cache in place (the binary feature files don't depend on it)."""
    root = Path(cfg["work"])
    mol = pd.read_parquet(root / "molecules.parquet")
    spec = pd.read_parquet(root / "spectra.parquet")
    assign_splits(mol, spec, cfg)
    mol.to_parquet(root / "molecules.parquet", index=False)
    spec.to_parquet(root / "spectra.parquet", index=False)
    return mol.split.value_counts().to_dict()


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        sys.exit("usage: python src/data_processing.py config.json    (builds the feature cache in cfg['work'])")
    config = load_config(sys.argv[1])
    prepare(config)
    splits = pd.read_parquet(Path(config["work"]) / "molecules.parquet").split.value_counts().to_dict()
    print("cache ready:", config["work"], splits, flush=True)
