import torch
import torch.nn.functional as F
from torch import nn

N_FREQUENCIES = 10                         # sin/cos scales for peak mass and neutral loss
PEAK_FEATURES = 4 + 2 * 2 * N_FREQUENCIES  # 4 raw features + sin and cos of 2 values at 10 scales = 44
N_ADDUCTS = 11                             # 10 known adducts + "other"
MOLECULE_HIDDEN = 512


class SpectrumCandidateModel(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        width = cfg["width"]
        self.cfg = cfg

        # Spectrum tower
        self.register_buffer("freq", 2.0 ** torch.arange(N_FREQUENCIES).float())
        self.peak = nn.Linear(PEAK_FEATURES, width)
        self.meta = nn.Sequential(nn.Linear(4, width), nn.GELU(), nn.Linear(width, width))
        self.adduct = nn.Embedding(N_ADDUCTS, width)
        self.cls = nn.Parameter(torch.zeros(1, 1, width))
        layer = nn.TransformerEncoderLayer(
            width, cfg["heads"], width * 4, cfg["dropout"], batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(layer, cfg["layers"], enable_nested_tensor=False)
        self.norm = nn.LayerNorm(width)
        self.spec_projection = nn.Linear(width, cfg["embedding"])
        self.fp_head = nn.Linear(width, cfg["fp_bits"])

        # Molecule tower
        self.molecule = nn.Sequential(
            nn.Linear(cfg["fp_bits"], MOLECULE_HIDDEN),
            nn.GELU(),
            nn.Dropout(cfg["dropout"]),
            nn.Linear(MOLECULE_HIDDEN, cfg["embedding"]),
        )

    def encode_spectra(self, peaks, lengths, meta, adduct):
        """peaks [B, P, 4], lengths [B], meta [B, 4], adduct [B] -> (unit spectrum vectors z, fingerprint logits p)."""
        # Multi-scale sin/cos of peak mass (column 0) and neutral loss (column 3), like positional encodings.
        angles = peaks[:, :, [0, 3]].unsqueeze(-1) * self.freq * torch.pi
        features = torch.cat([peaks, angles.sin().flatten(2), angles.cos().flatten(2)], -1)
        tokens = self.peak(features)

        cls = self.cls.expand(len(peaks), -1, -1) + self.meta(meta)[:, None] + self.adduct(adduct)[:, None]
        tokens = torch.cat([cls, tokens], 1)

        # Token 0 is CLS, so a spectrum with n peaks uses tokens 0..n; the rest are padding.
        padding = torch.arange(peaks.shape[1] + 1, device=peaks.device)[None] > lengths[:, None]
        summary = self.norm(self.transformer(tokens, src_key_padding_mask=padding)[:, 0])
        return F.normalize(self.spec_projection(summary), dim=-1), self.fp_head(summary)

    def encode_molecules(self, fingerprints):
        """fingerprints [N, fp_bits] -> unit molecule vectors m [N, embedding]."""
        return F.normalize(self.molecule(fingerprints), dim=-1)
