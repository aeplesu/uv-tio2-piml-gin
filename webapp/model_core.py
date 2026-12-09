"""
PIML-GIN Version 2.2 — Production Inference, Aqueous GFN2-xTB Quantum Chemistry,
Treatability Screening, Conformal Uncertainty, Applicability Domain & Explainability Core.

Developed by the Computational Research Team, Department of Chemical Engineering
and Analytical Chemistry, Universitat de Barcelona.
"""
import io
import os
import re
import shutil
import tempfile
import subprocess
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch_geometric.data import Data
    from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool
    _HAS_PYG = True
except ImportError:
    _HAS_PYG = False

    class Data:
        """Lightweight graph container matching PyTorch Geometric Data attributes."""
        def __init__(self, x, edge_index, edge_attr, raw_phys, ctx_piml, batch):
            self.x = x
            self.edge_index = edge_index
            self.edge_attr = edge_attr
            self.raw_phys = raw_phys
            self.ctx_piml = ctx_piml
            self.batch = batch

        def clone(self):
            return Data(
                x=self.x.clone(),
                edge_index=self.edge_index.clone(),
                edge_attr=self.edge_attr.clone(),
                raw_phys=self.raw_phys.clone(),
                ctx_piml=self.ctx_piml.clone(),
                batch=self.batch.clone(),
            )

    class GINEConv(nn.Module):
        """Exact pure-PyTorch implementation of PyTorch Geometric GINEConv (train_eps=True)."""
        def __init__(self, nn_module: nn.Module, eps: float = 0.0, train_eps: bool = True, edge_dim: Optional[int] = None):
            super().__init__()
            self.nn = nn_module
            self.initial_eps = float(eps)
            if train_eps:
                self.eps = nn.Parameter(torch.tensor([self.initial_eps], dtype=torch.float32))
            else:
                self.register_buffer("eps", torch.tensor([self.initial_eps], dtype=torch.float32))
            if edge_dim is not None:
                in_channels = self._infer_in_channels(nn_module)
                self.lin = nn.Linear(edge_dim, in_channels)
            else:
                self.lin = None

        @staticmethod
        def _infer_in_channels(mod: nn.Module) -> int:
            for sub in mod.modules():
                if isinstance(sub, nn.Linear):
                    return sub.in_features
            raise ValueError("Cannot infer input feature dimension for GINEConv.")

        def forward(self, x: torch.Tensor, edge_index: torch.Tensor, edge_attr: Optional[torch.Tensor] = None) -> torch.Tensor:
            out = torch.zeros_like(x)
            if edge_index.numel() > 0:
                src, dst = edge_index[0], edge_index[1]
                msg = x[src]
                if edge_attr is not None:
                    e_proj = self.lin(edge_attr) if self.lin is not None else edge_attr
                    msg = msg + e_proj
                msg = F.relu(msg)
                out.index_add_(0, dst, msg)
            out = out + (1.0 + self.eps) * x
            return self.nn(out)

    def global_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        n_graphs = int(batch.max().item()) + 1
        out = torch.zeros((n_graphs, x.size(-1)), dtype=x.dtype, device=x.device)
        cnt = torch.zeros((n_graphs, 1), dtype=x.dtype, device=x.device)
        out.index_add_(0, batch, x)
        cnt.index_add_(0, batch, torch.ones((x.size(0), 1), dtype=x.dtype, device=x.device))
        return out / cnt.clamp(min=1.0)

    def global_max_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        n_graphs = int(batch.max().item()) + 1
        if n_graphs == 1:
            return x.max(dim=0, keepdim=True).values
        outs = [x[batch == g].max(dim=0, keepdim=True).values for g in range(n_graphs)]
        return torch.cat(outs, dim=0)


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, rdFingerprintGenerator
from rdkit.Chem.Draw import SimilarityMaps, MolDraw2DCairo

# ------------------------------------------------------------------------------
# Constants & Canonical Feature Definitions (exact match with training version 2.2)
# ------------------------------------------------------------------------------
ATOM_LIST = [6, 7, 8, 9, 15, 16, 17, 35, 53]
HYB_LIST = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_LIST = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]
XTB_CORE_COLS = ["E_HOMO_eV", "HOMO_LUMO_gap_eV", "dipole_D", "max_fukui_elec"]

LAMP_PRESETS = {
    "UV-A Light-Emitting Diode (365 nm, narrowband)": ("UV_LED", 1.00),
    "Low-Pressure Fluorescent UV-A Tube": ("LP_Fluorescent", 0.92),
    "Filtered Medium- or High-Pressure Mercury Lamp": ("MP_Hg_filtered", 0.70),
    "Broadband Xenon Solar Simulator": ("Broadband_Xe", 0.45),
}

SOURCE_GEOM_MAP = {
    "Collimated Planar Beam (divergence = 0)": 0.0,
    "Cylindrical Linear Tube — 1/r decay (divergence = 1)": 1.0,
    "Compact Point or Arc Bulb — 1/r² decay (divergence = 2)": 2.0,
}

CATALYST_PRESETS = {
    "Degussa / Evonik P25 (80% Anatase, 50 m²/g, 21 nm)": (0.80, 50.0, 21.0, 6.25),
    "Pure Anatase — Hombikat UV100 (100% Anatase, 250 m²/g, 10 nm)": (1.00, 250.0, 10.0, 6.00),
    "Pure Anatase — Millennium PC500 (100% Anatase, 320 m²/g, 8 nm)": (1.00, 320.0, 8.0, 6.10),
    "Pure Rutile (0% Anatase, 5.5 m²/g, 258 nm)": (0.00, 5.5, 258.0, 5.80),
}

# Linear calibration coefficients mapping RDKit electronic features -> implicit-water GFN2-xTB scale
# (used only for unseen custom SMILES when native xtb binary is not installed in the host environment)
_PROXY_W_HOMO = np.array([-9.8763, -0.7230, -0.2340, -0.0579, -2.2806, -3.0227, -0.0329], dtype=np.float64)
_PROXY_W_GAP  = np.array([ 3.7807, -0.7318, -1.8520,  0.0138, -1.4446, -0.2309, -0.1011], dtype=np.float64)
_PROXY_W_FUK  = np.array([ 0.1106, -0.1981, -0.0967, -0.1335,  0.4030,  0.2785, -0.1189], dtype=np.float64)

_MFP_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)


def canonicalize_smiles(smiles: str) -> Tuple[Optional[str], Optional[Chem.Mol]]:
    if not smiles or not str(smiles).strip():
        return None, None
    mol = Chem.MolFromSmiles(str(smiles).strip())
    if mol is None:
        return None, None
    can = Chem.MolToSmiles(mol, canonical=True)
    return can, Chem.MolFromSmiles(can)


def estimate_d_bet_nm(bet_m2_g: float, anatase_frac: float) -> float:
    rho = 3.89 * float(anatase_frac) + 4.23 * (1.0 - float(anatase_frac))
    return float(np.clip(6000.0 / max(rho * float(bet_m2_g), 1e-6), 5.0, 500.0))


def classify_treatability(k_app_min_1: float) -> Dict[str, Any]:
    """Operational treatability tier and one-hour 90% removal screening verdict."""
    t90_min = float(np.log(10.0) / max(k_app_min_1, 1e-12))
    one_hour_ok = bool(k_app_min_1 >= (np.log(10.0) / 60.0))  # k_app >= 0.03838 min^-1
    if k_app_min_1 < 0.01:
        tier = "Slow / Recalcitrant"
        tier_range = "k_app < 0.01 min⁻¹ (t₉₀ > 230 min)"
        tier_color = "#9B2226"
        tier_bg = "#FEF2F2"
    elif k_app_min_1 < 0.10:
        tier = "Moderate"
        tier_range = "0.01 ≤ k_app < 0.10 min⁻¹ (23 < t₉₀ ≤ 230 min)"
        tier_color = "#1B365D"
        tier_bg = "#EFF6FF"
    else:
        tier = "Rapid"
        tier_range = "k_app ≥ 0.10 min⁻¹ (t₉₀ ≤ 23 min)"
        tier_color = "#0E7C7B"
        tier_bg = "#ECFDF5"
    return {
        "tier": tier,
        "tier_range": tier_range,
        "tier_color": tier_color,
        "tier_bg": tier_bg,
        "t90_min": t90_min,
        "one_hour_90pct": one_hour_ok,
        "one_hour_label": "Yes — Predicted ≥ 90% removal within 60 min" if one_hour_ok else "No — Predicted > 60 min for 90% removal",
    }


# ------------------------------------------------------------------------------
# GFN2-xTB Quantum Chemistry Runner (exact cache + live xTB + calibrated proxy)
# ------------------------------------------------------------------------------
def _rdkit_electronic_fallback(mol: Chem.Mol) -> Dict[str, Any]:
    AllChem.ComputeGasteigerCharges(mol)
    qs = []
    for a in mol.GetAtoms():
        q = float(a.GetProp("_GasteigerCharge"))
        qs.append(q if np.isfinite(q) else 0.0)

    n_at = max(mol.GetNumAtoms(), 1)
    n_arom = sum(1 for a in mol.GetAtoms() if a.GetIsAromatic())
    n_het = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (7, 8, 16))
    n_hal = sum(1 for a in mol.GetAtoms() if a.GetAtomicNum() in (9, 17, 35, 53))
    feat = np.array([
        1.0,
        float(min(qs)) if qs else 0.0,
        float(max(qs)) if qs else 0.0,
        n_arom / n_at,
        n_het / n_at,
        n_hal / n_at,
        float(Descriptors.TPSA(mol)) / 100.0,
    ], dtype=np.float64)

    e_homo = float(np.clip(feat @ _PROXY_W_HOMO, -11.5, -9.4))
    gap_ev = float(np.clip(feat @ _PROXY_W_GAP, 1.6, 4.3))
    max_fuk = float(np.clip(feat @ _PROXY_W_FUK, 0.05, 0.30))

    raw_f = [max(0.0, -q) * (1.35 if a.GetIsAromatic() else 1.0) for q, a in zip(qs, mol.GetAtoms())]
    raw_max = max(raw_f) if raw_f else 0.0
    if raw_max > 1e-8:
        f_el = [float(v * (max_fuk / raw_max)) for v in raw_f]
    else:
        f_el = [float(max_fuk / n_at) for _ in qs]

    return {
        "E_HOMO_eV": e_homo,
        "HOMO_LUMO_gap_eV": gap_ev,
        "dipole_D": 0.0,
        "live_dipole_D": float(Descriptors.TPSA(mol)) / 25.0,
        "max_fukui_elec": max_fuk,
        "atom_charges": qs,
        "atom_fukui_elec": f_el,
        "source": "Calibrated RDKit Electronic Proxy (use local Docker container for live GFN2-xTB)",
    }


def compute_xtb_descriptors(smiles: str, xtb_cache: Optional[Dict[str, Any]] = None, timeout_s: int = 30) -> Dict[str, Any]:
    can_smi, mol = canonicalize_smiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")

    # 1. Exact cache hit (instantaneous for all 56 training compounds)
    if xtb_cache and can_smi in xtb_cache:
        res = dict(xtb_cache[can_smi])
        res["source"] = "Cached GFN2-xTB (Implicit Water, exact)"
        return res

    # 2. Live GFN2-xTB execution when xtb binary is available (e.g., local Docker container)
    xtb_bin = shutil.which("xtb")
    if xtb_bin is None:
        return _rdkit_electronic_fallback(mol)

    try:
        mol_h = Chem.AddHs(mol)
        params = AllChem.ETKDGv3()
        params.randomSeed = 42
        status = AllChem.EmbedMolecule(mol_h, params)
        if status != 0:
            status = AllChem.EmbedMolecule(mol_h, randomSeed=42)
        if status != 0:
            return _rdkit_electronic_fallback(mol)
        try:
            AllChem.MMFFOptimizeMolecule(mol_h, maxIters=200)
        except Exception:
            try:
                AllChem.UFFOptimizeMolecule(mol_h, maxIters=200)
            except Exception:
                pass

        conf = mol_h.GetConformer()
        n_heavy = mol.GetNumAtoms()
        xyz_lines = [str(mol_h.GetNumAtoms()), "generated_by_piml_gin_webapp"]
        for i, atom in enumerate(mol_h.GetAtoms()):
            pos = conf.GetAtomPosition(i)
            xyz_lines.append(f"{atom.GetSymbol():2s}  {pos.x:12.6f}  {pos.y:12.6f}  {pos.z:12.6f}")

        total_charge = int(Chem.GetFormalCharge(mol))
        with tempfile.TemporaryDirectory() as tmpdir:
            xyz_path = Path(tmpdir) / "mol.xyz"
            xyz_path.write_text("\n".join(xyz_lines) + "\n", encoding="utf-8")

            cmd = [xtb_bin, "mol.xyz", "--gfn", "2", "--alpb", "water", "--vfukui", "--chrg", str(total_charge)]
            proc = subprocess.run(cmd, cwd=tmpdir, capture_output=True, text=True, timeout=timeout_s)
            out_txt = proc.stdout + "\n" + proc.stderr

            m_gap = re.search(r"HOMO-LUMO GAP\s+([\-0-9\.]+)\s+eV", out_txt)
            e_homo = None
            for line in out_txt.splitlines():
                if "(HOMO)" in line:
                    nums = re.findall(r"[\-+]?\d+\.\d+", line)
                    if nums:
                        e_homo = float(nums[-1])
            m_dip = re.search(
                r"molecular dipole:[\s\S]*?full:\s+[\-0-9\.]+\s+[\-0-9\.]+\s+[\-0-9\.]+\s+([\-0-9\.]+)",
                out_txt,
            )

            chrg_path = Path(tmpdir) / "charges"
            atom_q = []
            if chrg_path.exists():
                vals = [float(x) for x in chrg_path.read_text().split()]
                atom_q = vals[:n_heavy]

            f_elec = []
            in_fukui = False
            for line in out_txt.splitlines():
                if "f(+)" in line and "f(-)" in line:
                    in_fukui = True
                    continue
                if in_fukui:
                    s = line.strip()
                    if not s or s.startswith("---"):
                        if f_elec:
                            break
                        continue
                    parts = s.split()
                    if len(parts) >= 4:
                        try:
                            f_elec.append(float(parts[2]))
                        except ValueError:
                            if f_elec:
                                break
            f_elec = f_elec[:n_heavy]

            if e_homo is not None and m_gap and len(atom_q) == n_heavy:
                if len(f_elec) != n_heavy:
                    f_elec = [max(0.0, -q) for q in atom_q]
                live_dip = float(m_dip.group(1)) if m_dip else 0.0
                return {
                    "E_HOMO_eV": float(e_homo),
                    "HOMO_LUMO_gap_eV": float(m_gap.group(1)),
                    "dipole_D": live_dip,
                    "live_dipole_D": live_dip,
                    "max_fukui_elec": float(np.max(f_elec)) if f_elec else 0.0,
                    "atom_charges": [float(x) for x in atom_q],
                    "atom_fukui_elec": [float(x) for x in f_elec],
                    "source": "Live GFN2-xTB (Implicit Water)",
                }
    except Exception:
        pass

    fb = _rdkit_electronic_fallback(mol)
    fb["source"] = "Calibrated RDKit Electronic Proxy (live quantum calculation timed out)"
    return fb


# ------------------------------------------------------------------------------
# Molecular Graph & PIML-GIN Version 2.2 Architecture
# ------------------------------------------------------------------------------
def _one_hot_unk(val, choices):
    v = [0.0] * (len(choices) + 1)
    v[choices.index(val) if val in choices else -1] = 1.0
    return v


def build_mol_graph(mol: Chem.Mol, q_info: Dict[str, Any]):
    AllChem.ComputeGasteigerCharges(mol)
    crippen = rdMolDescriptors._CalcCrippenContribs(mol)
    tpsa_c = rdMolDescriptors._CalcTPSAContribs(mol)

    x_rows = []
    for idx, atom in enumerate(mol.GetAtoms()):
        gq = float(atom.GetProp("_GasteigerCharge"))
        gq = gq if np.isfinite(gq) else 0.0
        q_xtb = float(q_info["atom_charges"][idx]) if (q_info and idx < len(q_info["atom_charges"])) else gq
        f_el = float(q_info["atom_fukui_elec"][idx]) if (q_info and idx < len(q_info["atom_fukui_elec"])) else 0.0

        feats = (
            _one_hot_unk(atom.GetAtomicNum(), ATOM_LIST)
            + _one_hot_unk(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5])
            + _one_hot_unk(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])
            + _one_hot_unk(atom.GetHybridization(), HYB_LIST)
            + [
                float(atom.GetFormalCharge()),
                float(atom.GetIsAromatic()),
                float(atom.IsInRing()),
                float(atom.IsInRingSize(5)),
                float(atom.IsInRingSize(6)),
                float(atom.GetMass()) / 100.0,
                float(np.clip(gq, -2.0, 2.0)),
                float(np.clip(crippen[idx][0], -3.0, 3.0)),
                float(np.clip(crippen[idx][1] / 10.0, 0.0, 3.0)),
                float(np.clip(tpsa_c[idx] / 50.0, 0.0, 2.0)),
                float(np.clip(q_xtb, -2.0, 2.0)),
                float(np.clip(f_el, -1.0, 1.0)),
            ]
        )
        x_rows.append(feats)

    src, dst, e_rows = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf = (
            _one_hot_unk(bond.GetBondType(), BOND_LIST)
            + [
                float(bond.GetIsConjugated()),
                float(bond.IsInRing()),
                float(bond.GetStereo() != Chem.rdchem.BondStereo.STEREONONE),
            ]
        )
        src.extend([i, j])
        dst.extend([j, i])
        e_rows.extend([bf, bf])

    if len(src) == 0:
        ei = torch.zeros((2, 0), dtype=torch.long)
        ea = torch.zeros((0, 8), dtype=torch.float32)
    else:
        ei = torch.tensor([src, dst], dtype=torch.long)
        ea = torch.tensor(e_rows, dtype=torch.float32)

    return torch.tensor(x_rows, dtype=torch.float32), ei, ea


class GINEncoderV22(nn.Module):
    def __init__(self, node_dim=41, edge_dim=8, hidden_dim=64, num_layers=3, dropout=0.25):
        super().__init__()
        self.dropout = dropout
        self.node_in = nn.Sequential(nn.Linear(node_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.edge_in = nn.Sequential(nn.Linear(edge_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU())
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            net = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.SiLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(net, edge_dim=hidden_dim, train_eps=True))
            self.norms.append(nn.LayerNorm(hidden_dim))
        self.out_proj = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )

    def forward(self, x, edge_index, edge_attr, batch):
        h = self.node_in(x)
        e = self.edge_in(edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            h = norm(h + F.dropout(F.silu(conv(h, edge_index, e)), p=self.dropout, training=self.training))
        return self.out_proj(torch.cat([global_mean_pool(h, batch), global_max_pool(h, batch)], dim=-1))


class PhotocatalysisRadiativePhysicsLayer(nn.Module):
    def __init__(self, beta_min=0.0, init_raw_beta=-2.5, use_radiative_geometry=True):
        super().__init__()
        self.beta_min = float(beta_min)
        self.use_radiative_geometry = bool(use_radiative_geometry)
        self.b0 = nn.Parameter(torch.tensor(-1.1))
        self.raw_log10_KC0 = nn.Parameter(torch.tensor(0.0))
        self.raw_nC = nn.Parameter(torch.tensor(0.0))
        self.raw_beta_I = nn.Parameter(torch.tensor(float(init_raw_beta)))
        self.raw_log10_a = nn.Parameter(torch.tensor(0.5))
        self.raw_log10_b = nn.Parameter(torch.tensor(-1.0))
        self.raw_log10_do0 = nn.Parameter(torch.tensor(-0.3))
        self.raw_log10_KO2 = nn.Parameter(torch.tensor(0.0))
        self.raw_log10_eps = nn.Parameter(torch.tensor(-0.2))
        self.raw_eta = nn.Parameter(torch.tensor(0.0))
        self.raw_gamma_eta = nn.Parameter(torch.tensor(-0.5))
        self.raw_c_div = nn.Parameter(torch.tensor(-0.5))
        self.raw_c_conf = nn.Parameter(torch.tensor(0.0))

    def _decoded(self):
        log10_KC0 = -7.5 + 5.0 * torch.sigmoid(self.raw_log10_KC0)
        n_C = 0.25 + 0.80 * torch.sigmoid(self.raw_nC)
        beta_I = self.beta_min + (1.0 - self.beta_min) * torch.sigmoid(self.raw_beta_I)
        log10_a = -0.5 + 3.0 * torch.sigmoid(self.raw_log10_a)
        log10_b = -3.5 + 4.0 * torch.sigmoid(self.raw_log10_b)
        log10_do0 = -2.5 + 3.0 * torch.sigmoid(self.raw_log10_do0)
        log10_KO2 = -1.0 + 3.0 * torch.sigmoid(self.raw_log10_KO2)
        log10_eps = -2.0 + 1.9 * torch.sigmoid(self.raw_log10_eps)
        eta = 0.15 + 1.35 * torch.sigmoid(self.raw_eta)
        gamma_eta = 0.85 * torch.sigmoid(self.raw_gamma_eta)
        c_div = -0.35 * torch.sigmoid(self.raw_c_div)
        c_conf = -0.15 + 0.40 * torch.sigmoid(self.raw_c_conf)
        return (
            log10_KC0, n_C, beta_I, log10_a, log10_b, log10_do0,
            log10_KO2, log10_eps, eta, gamma_eta, c_div, c_conf,
        )

    def forward(self, raw_phys, delta_log10_KC0=None):
        logC0, logI, logTi, logL = raw_phys[:, 0], raw_phys[:, 1], raw_phys[:, 2], raw_phys[:, 3]
        DO = torch.clamp(raw_phys[:, 4], min=0.0)
        af = torch.clamp(raw_phys[:, 5], 0.0, 1.0)
        log_eta = raw_phys[:, 6]
        div_exp = raw_phys[:, 7]
        is_int = raw_phys[:, 8]

        (
            log10_KC0, n_C, beta_I, log10_a, log10_b, log10_do0,
            log10_KO2, log10_eps, eta, gamma_eta, c_div, c_conf,
        ) = self._decoded()
        if delta_log10_KC0 is not None:
            log10_KC0 = log10_KC0 + 0.75 * torch.tanh(delta_log10_KC0)

        ln10 = float(np.log(10.0))
        term_LH = -F.softplus(ln10 * n_C * (logC0 - log10_KC0)) / ln10
        term_rad = beta_I * (logI - float(np.log10(3.5)))
        tau = torch.pow(10.0, torch.clamp(logTi + logL, -8.0, 4.0))
        f_abs = -torch.expm1(-torch.clamp(torch.pow(10.0, log10_a) * tau, min=1e-9, max=50.0))
        term_opt = torch.log10(torch.clamp(f_abs, min=1e-9)) - torch.log10(1.0 + torch.pow(10.0, log10_b) * tau)
        do0, KO2 = torch.pow(10.0, log10_do0), torch.pow(10.0, log10_KO2)
        term_O2 = torch.log10((DO + do0) / (DO + KO2)) - torch.log10((9.0 + do0) / (9.0 + KO2))
        eps_rut = torch.pow(10.0, log10_eps)
        term_ph = torch.log10(eps_rut + (1.0 - eps_rut) * torch.pow(af + 1e-4, eta))

        y_phys = self.b0 + term_LH + term_rad + term_opt + term_O2 + term_ph
        if self.use_radiative_geometry:
            y_phys = y_phys + gamma_eta * log_eta + c_div * div_exp + c_conf * is_int
        return y_phys


class PIMLGINModelV22(nn.Module):
    def __init__(self, ctx_dim, node_dim=41, edge_dim=8, hidden_dim=64, num_layers=3,
                 dropout=0.25, beta_min=0.0, use_radiative_geometry=True, max_res=1.25):
        super().__init__()
        self.max_res = max_res
        self.gnn = GINEncoderV22(
            node_dim=node_dim, edge_dim=edge_dim, hidden_dim=hidden_dim,
            num_layers=num_layers, dropout=dropout,
        )
        self.ctx_enc = nn.Sequential(
            nn.Linear(ctx_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.SiLU(), nn.Dropout(dropout)
        )
        self.head = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim // 2),
            nn.LayerNorm(hidden_dim // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.physics = PhotocatalysisRadiativePhysicsLayer(
            beta_min=beta_min, use_radiative_geometry=use_radiative_geometry
        )
        self.mol_kc0 = nn.Sequential(nn.Linear(hidden_dim, 16), nn.SiLU(), nn.Linear(16, 1))

    def forward(self, data):
        g_emb = self.gnn(data.x, data.edge_index, data.edge_attr, data.batch)
        c_emb = self.ctx_enc(data.ctx_piml)
        out_nn = self.head(torch.cat([g_emb, c_emb], dim=-1)).squeeze(-1)
        d_kc0 = self.mol_kc0(g_emb).squeeze(-1)
        y_phys = self.physics(data.raw_phys, delta_log10_KC0=d_kc0)
        return y_phys + self.max_res * torch.tanh(out_nn)


# ------------------------------------------------------------------------------
# High-Level Predictor Wrapper
# ------------------------------------------------------------------------------
class PIMLGINPredictor:
    def __init__(self, bundle_path: str):
        self.bundle_path = Path(bundle_path)
        self.bundle = torch.load(self.bundle_path, map_location="cpu", weights_only=False)
        cfg = self.bundle["model_config"]

        use_geom = bool(cfg.get("use_radiative_geometry", True))
        intrinsic_beta_min = float(cfg.get("intrinsic_beta_min", 0.5))

        self.prep_global = self.bundle["preprocessor_global"]
        self.prep_intrinsic = self.bundle["preprocessor_intrinsic"]
        q90_raw = self.bundle["conformal_q90"]
        self.q90_global = float(q90_raw["global_study"])
        self.q90_intrinsic = float(q90_raw["intrinsic_study"])

        self.global_physics_params = self.bundle["global_physics_params"]
        self.intrinsic_physics_params = self.bundle["intrinsic_physics_params"]

        self.catalog = self.bundle["train_compounds_catalog"]
        self.xtb_cache = self.bundle["xtb_cache_56"]
        self.train_fps = self.bundle["train_morgan_fps_u8"].astype(np.float32)

        self.global_models = []
        for sd in self.bundle["global_state_dicts"]:
            m = PIMLGINModelV22(
                ctx_dim=self.prep_global["ctx_dim"],
                node_dim=cfg["node_dim"], edge_dim=cfg["edge_dim"],
                hidden_dim=cfg["hidden_dim"], num_layers=cfg["num_layers"],
                dropout=cfg["dropout"], beta_min=cfg["global_beta_min"],
                use_radiative_geometry=use_geom, max_res=cfg["max_res"],
            )
            m.load_state_dict(sd, strict=True)
            m.eval()
            self.global_models.append(m)

        self.intrinsic_models = []
        for sd in self.bundle["intrinsic_state_dicts"]:
            m = PIMLGINModelV22(
                ctx_dim=self.prep_intrinsic["ctx_dim"],
                node_dim=cfg["node_dim"], edge_dim=cfg["edge_dim"],
                hidden_dim=cfg["hidden_dim"], num_layers=cfg["num_layers"],
                dropout=cfg["dropout"], beta_min=intrinsic_beta_min,
                use_radiative_geometry=use_geom, max_res=cfg["max_res"],
            )
            m.load_state_dict(sd, strict=True)
            m.eval()
            self.intrinsic_models.append(m)

    def applicability_domain(self, mol: Chem.Mol) -> Dict[str, Any]:
        fp = _MFP_GEN.GetFingerprintAsNumPy(mol).astype(np.float32)
        dot = self.train_fps @ fp
        sim = dot / np.maximum(self.train_fps.sum(axis=1) + fp.sum() - dot, 1e-8)
        best_idx = int(np.argmax(sim))
        t_max = float(sim[best_idx])
        return {
            "max_tanimoto": t_max,
            "in_ad": bool(t_max >= 0.35),
            "nearest_name": self.catalog[best_idx]["name"],
            "nearest_smiles": self.catalog[best_idx]["smiles"],
        }

    def _build_tensors(self, mol: Chem.Mol, q_info: Dict[str, Any], params: Dict[str, Any], mode: str):
        prep = self.prep_global if mode == "global" else self.prep_intrinsic
        mw = float(Descriptors.MolWt(mol))
        c0_mol_l = max((float(params["C0_mg_L"]) / 1000.0) / mw, 1e-11)
        I_mw = max(float(params["I_mW_cm2"]), 1e-4)
        tio2 = max(float(params["TiO2_g_L"]), 1e-6)
        L_cm = max(float(params["L_cm"]), 0.05)
        DO = max(float(params["DO_mg_L"]), 0.0)
        af = float(np.clip(params["anatase_frac"], 0.0, 1.0))
        eta = float(np.clip(params["eta_geom"], 0.05, 3.0))
        ddiv = float(params["div_exp"])
        is_i = float(params["is_internal"])

        raw_phys = torch.tensor([[
            np.log10(c0_mol_l), np.log10(I_mw), np.log10(tio2), np.log10(L_cm),
            DO, af, np.log10(eta), ddiv, is_i,
        ]], dtype=torch.float32)

        ph = float(params["pH"])
        ph_pzc = float(params.get("pH_PZC", 6.25))
        pka = params.get("pKa_dominant", None)
        d_pka = 0.0 if (pka is None or not np.isfinite(pka)) else (ph - float(pka))
        T_K = float(params["T_C"]) + 273.15
        bet = max(float(params["BET_m2_g"]), 1.0)
        d_cr = float(params.get("crystallite_nm", 0.0))
        if d_cr <= 0.0:
            d_cr = estimate_d_bet_nm(bet, af)

        lamp_class = params["lamp_class"]
        f_abs388 = float(params["f_abs388"])
        ohe = [1.0 if cat == lamp_class else 0.0 for cat in prep["lamp_cats"]]

        mean = np.array(prep["scaler_mean"], dtype=np.float32)
        scale = np.array(prep["scaler_scale"], dtype=np.float32)

        dip_for_model = 0.0 if (abs(mean[13]) < 1e-12 and abs(scale[13] - 1.0) < 1e-12) else float(q_info["dipole_D"])
        q_feats = [
            float(q_info["E_HOMO_eV"]),
            float(q_info["HOMO_LUMO_gap_eV"]),
            dip_for_model,
            float(q_info["max_fukui_elec"]),
        ]

        ctx_list = [
            ph, ph - ph_pzc, d_pka, T_K - 298.15,
            np.log10(bet), np.log10(d_cr), f_abs388,
        ] + ohe + q_feats

        if prep.get("use_geom_ctx", False):
            a_over_v = max(eta / L_cm, 0.01)
            vol_l = max(float(params.get("reactor_vol_L", prep["vol_med"])), 0.005)
            pzc_agg = float(np.exp(-abs(ph - ph_pzc) / 1.5))
            ctx_list.extend([np.log10(a_over_v), np.log10(vol_l), pzc_agg])

        ctx_sc = np.clip((np.array(ctx_list, dtype=np.float32) - mean) / scale, -5.0, 5.0)

        x_t, ei_t, ea_t = build_mol_graph(mol, q_info)
        data = Data(
            x=x_t, edge_index=ei_t, edge_attr=ea_t,
            raw_phys=raw_phys,
            ctx_piml=torch.tensor(ctx_sc[None, :], dtype=torch.float32),
            batch=torch.zeros(x_t.size(0), dtype=torch.long),
        )
        return data, mw, c0_mol_l

    def predict_single(self, smiles: str, params: Dict[str, Any], mode: str = "global",
                       cal_offset_log10: float = 0.0, compute_explain: bool = True) -> Dict[str, Any]:
        can_smi, mol = canonicalize_smiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: '{smiles}'. Please verify chemical syntax.")

        q_info = compute_xtb_descriptors(can_smi, xtb_cache=self.xtb_cache)
        ad_info = self.applicability_domain(mol)
        data, mw, c0_mol_l = self._build_tensors(mol, q_info, params, mode=mode)
        models = self.global_models if mode == "global" else self.intrinsic_models
        q90 = self.q90_global if mode == "global" else self.q90_intrinsic

        preds, dC0_list, dI_list, dEta_list, dDiv_list, atom_attr_list = [], [], [], [], [], []
        for m in models:
            d_i = data.clone()
            if compute_explain:
                d_i.raw_phys.requires_grad_(True)
                d_i.x.requires_grad_(True)
                y_hat = m(d_i)
                g_rp, g_x = torch.autograd.grad(y_hat.sum(), (d_i.raw_phys, d_i.x))
                preds.append(float(y_hat.item()))
                dC0_list.append(float(g_rp[0, 0].item()))
                dI_list.append(float(g_rp[0, 1].item()))
                dEta_list.append(float(g_rp[0, 6].item()))
                dDiv_list.append(float(g_rp[0, 7].item()))
                atom_attr_list.append((g_x * d_i.x).sum(dim=-1).detach().cpu().numpy())
            else:
                with torch.no_grad():
                    preds.append(float(m(d_i).item()))

        mu_raw = float(np.mean(preds))
        std = float(np.std(preds))
        mu = mu_raw + float(cal_offset_log10)
        if mode == "intrinsic" and abs(cal_offset_log10) > 1e-9:
            hw90 = 0.51
        else:
            hw90 = float(q90 * (std + 0.05))

        k_app = 10.0 ** mu
        k_lo = 10.0 ** (mu - hw90)
        k_hi = 10.0 ** (mu + hw90)
        t_half = float(np.log(2.0) / max(k_app, 1e-12))
        treat = classify_treatability(k_app)

        I_mw = float(params["I_mW_cm2"])
        L_cm = float(params["L_cm"])
        eta = float(params["eta_geom"])
        k_F = k_app / (60.0 * I_mw)
        E_mol_365 = 327714.0
        E_Ls = (I_mw * eta / L_cm) / E_mol_365
        Phi = (k_app * c0_mol_l / 60.0) / max(E_Ls, 1e-12)

        atom_scores = np.mean(atom_attr_list, axis=0) if atom_attr_list else None
        return {
            "canonical_smiles": can_smi,
            "mol": mol,
            "MW": mw,
            "q_info": q_info,
            "ad": ad_info,
            "treatability": treat,
            "mode": mode,
            "log10_k_app": mu,
            "log10_k_app_raw": mu_raw,
            "std_ens": std,
            "hw90": hw90,
            "k_app_min_1": k_app,
            "k_app_ci90": (k_lo, k_hi),
            "t_half_min": t_half,
            "t90_min": treat["t90_min"],
            "k_F_cm2_mJ": k_F,
            "Phi_mol_E": Phi,
            "autograd_dC0": float(np.mean(dC0_list)) if dC0_list else np.nan,
            "autograd_dI": float(np.mean(dI_list)) if dI_list else np.nan,
            "autograd_dEta": float(np.mean(dEta_list)) if dEta_list else np.nan,
            "autograd_dDiv": float(np.mean(dDiv_list)) if dDiv_list else np.nan,
            "atom_scores": atom_scores,
        }

    def render_atom_heatmap(self, mol: Chem.Mol, atom_scores: np.ndarray, title: str = "") -> plt.Figure:
        norm_w = (atom_scores / (np.max(np.abs(atom_scores)) + 1e-8)).tolist()
        d2d = MolDraw2DCairo(540, 380)
        SimilarityMaps.GetSimilarityMapFromWeights(mol, norm_w, draw2d=d2d, colorMap="RdBu_r")
        d2d.FinishDrawing()
        img = plt.imread(io.BytesIO(d2d.GetDrawingText()))
        fig, ax = plt.subplots(figsize=(5.6, 4.1), dpi=200)
        ax.imshow(img)
        ax.axis("off")
        ax.set_title(
            title or "Atom-Level Sensitivity Map (Red = Higher Reactivity, Blue = Lower Reactivity)",
            fontsize=10.5, fontweight="bold", color="#1B365D", pad=8,
        )
        plt.tight_layout()
        return fig

    def render_physics_curves(self, smiles: str, params: Dict[str, Any], mode: str = "global",
                              cal_offset_log10: float = 0.0) -> plt.Figure:
        can_smi, mol = canonicalize_smiles(smiles)
        q_info = compute_xtb_descriptors(can_smi, xtb_cache=self.xtb_cache)
        models = self.global_models if mode == "global" else self.intrinsic_models
        q90 = self.q90_global if mode == "global" else self.q90_intrinsic

        def eval_grid(key_name, grid_vals):
            mus, hws = [], []
            for v in grid_vals:
                p_copy = dict(params)
                p_copy[key_name] = float(v)
                data, _, _ = self._build_tensors(mol, q_info, p_copy, mode=mode)
                ps = []
                with torch.no_grad():
                    for m in models:
                        ps.append(float(m(data).item()))
                mu = float(np.mean(ps)) + float(cal_offset_log10)
                hw = 0.51 if (mode == "intrinsic" and abs(cal_offset_log10) > 1e-9) else float(q90 * (np.std(ps) + 0.05))
                mus.append(mu)
                hws.append(hw)
            return np.array(mus), np.array(hws)

        c0_grid = np.geomspace(0.01, 250.0, 28)
        ti_grid = np.geomspace(1e-4, 5.0, 28)
        mu_c0, hw_c0 = eval_grid("C0_mg_L", c0_grid)
        mu_ti, hw_ti = eval_grid("TiO2_g_L", ti_grid)

        cur_res = self.predict_single(can_smi, params, mode=mode, cal_offset_log10=cal_offset_log10, compute_explain=False)

        fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4), dpi=200)
        ax = axes[0]
        ax.fill_between(c0_grid, 10 ** (mu_c0 - hw_c0), 10 ** (mu_c0 + hw_c0), color="#0E7C7B", alpha=0.18, label="90% Conformal Interval")
        ax.plot(c0_grid, 10 ** mu_c0, color="#0E7C7B", lw=2.3, label="Ensemble Mean")
        ax.scatter([params["C0_mg_L"]], [cur_res["k_app_min_1"]], color="#9B2226", s=85, zorder=5, marker="*", label="Current Condition")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Initial Concentration $C_0$ ($\mathrm{mg\ L^{-1}}$)", fontsize=10.5, fontweight="bold", color="#1B365D")
        ax.set_ylabel(r"Predicted $k_{\mathrm{app}}$ ($\mathrm{min}^{-1}$)", fontsize=10.5, fontweight="bold", color="#1B365D")
        ax.set_title("Langmuir–Hinshelwood Saturation (100% Monotonic)", fontsize=10.5, fontweight="bold", color="#1B365D")
        ax.tick_params(labelsize=10.0)
        ax.grid(True, which="both", ls="--", alpha=0.28)
        ax.legend(fontsize=9.5, frameon=True)

        ax = axes[1]
        ax.fill_between(ti_grid, 10 ** (mu_ti - hw_ti), 10 ** (mu_ti + hw_ti), color="#1B365D", alpha=0.18, label="90% Conformal Interval")
        ax.plot(ti_grid, 10 ** mu_ti, color="#1B365D", lw=2.3, label="Ensemble Mean")
        ax.scatter([params["TiO2_g_L"]], [cur_res["k_app_min_1"]], color="#9B2226", s=85, zorder=5, marker="*", label="Current Condition")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"Catalyst Loading $[\mathrm{TiO}_2]$ ($\mathrm{g\ L^{-1}}$)", fontsize=10.5, fontweight="bold", color="#1B365D")
        ax.set_ylabel(r"Predicted $k_{\mathrm{app}}$ ($\mathrm{min}^{-1}$)", fontsize=10.5, fontweight="bold", color="#1B365D")
        ax.set_title(f"Beer–Lambert Attenuation (Optical Path = {params['L_cm']:.2f} cm)", fontsize=10.5, fontweight="bold", color="#1B365D")
        ax.tick_params(labelsize=10.0)
        ax.grid(True, which="both", ls="--", alpha=0.28)
        ax.legend(fontsize=9.5, frameon=True)

        plt.tight_layout()
        return fig

    def predict_batch_df(self, df_in: pd.DataFrame, mode: str = "global") -> pd.DataFrame:
        out_rows = []
        for idx, row in df_in.iterrows():
            smi = str(row["SMILES"])
            try:
                lamp_key = str(row.get("lamp_class", "LP_Fluorescent"))
                f_map = {"UV_LED": 1.00, "LP_Fluorescent": 0.92, "MP_Hg_filtered": 0.70, "Broadband_Xe": 0.45}
                pka_raw = row.get("pKa_dominant", np.nan)
                pka_val = None if pd.isna(pka_raw) or str(pka_raw).strip() == "" else float(pka_raw)
                params = {
                    "C0_mg_L": float(row.get("C0_mg_L", 10.0)),
                    "TiO2_g_L": float(row.get("TiO2_g_L", 1.0)),
                    "L_cm": float(row.get("optical_path_cm", 1.5)),
                    "I_mW_cm2": float(row.get("irradiance_mW_cm2", 3.5)),
                    "pH": float(row.get("pH", 6.5)),
                    "pH_PZC": float(row.get("pH_PZC", 6.25)),
                    "pKa_dominant": pka_val,
                    "T_C": float(row.get("T_C", 25.0)),
                    "DO_mg_L": float(row.get("DO_mg_L", 9.0)),
                    "anatase_frac": float(row.get("anatase_frac", 0.80)),
                    "BET_m2_g": float(row.get("BET_m2_g", 50.0)),
                    "crystallite_nm": float(row.get("crystallite_nm", 21.0)),
                    "lamp_class": lamp_key if lamp_key in f_map else "LP_Fluorescent",
                    "f_abs388": f_map.get(lamp_key, 0.92),
                    "eta_geom": float(row.get("eta_geom", 1.0)),
                    "div_exp": float(row.get("div_exp", 1.0)),
                    "is_internal": float(row.get("is_internal", 0.0)),
                }
                res = self.predict_single(smi, params, mode=mode, compute_explain=False)
                tr = res["treatability"]
                out_rows.append({
                    "row": idx + 1,
                    "compound_name": row.get("compound_name", f"Compound_{idx+1}"),
                    "canonical_SMILES": res["canonical_smiles"],
                    "treatability_tier": tr["tier"],
                    "one_hour_90pct_removal": "Yes" if tr["one_hour_90pct"] else "No",
                    "k_app_pred_min_1": round(res["k_app_min_1"], 5),
                    "k_app_CI90_low": round(res["k_app_ci90"][0], 5),
                    "k_app_CI90_high": round(res["k_app_ci90"][1], 5),
                    "t90_min": round(res["t90_min"], 1),
                    "t_half_min": round(res["t_half_min"], 2),
                    "k_F_cm2_mJ": f"{res['k_F_cm2_mJ']:.3e}",
                    "max_Tanimoto": round(res["ad"]["max_tanimoto"], 3),
                    "applicability_domain": "Inside (>=0.35)" if res["ad"]["in_ad"] else "Outside (<0.35)",
                    "nearest_train_compound": res["ad"]["nearest_name"],
                    "quantum_source": res["q_info"]["source"],
                })
            except Exception as exc:
                out_rows.append({
                    "row": idx + 1,
                    "compound_name": row.get("compound_name", f"Compound_{idx+1}"),
                    "canonical_SMILES": smi,
                    "treatability_tier": f"ERROR: {exc}",
                })
        return pd.DataFrame(out_rows)
