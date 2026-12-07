#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
fed_robust_aggregation_pd.py

Coordinate-wise Median and Krum baselines for multilingual speech-based
Parkinson's disease classification.

The script preserves the data loading, model architecture, preprocessing,
validation split, temporal cropping, three-crop inference, metrics, and output
format used by the supplied federated program. It changes only the server-side
aggregation rule.

Available aggregation rules:
  * median: coordinate-wise median of client model updates
  * krum: Krum selection using pairwise squared Euclidean distances
  * trimmed_mean: optional coordinate-wise trimmed mean

Krum assumes that at most f participating clients may be Byzantine and requires
n >= 2f + 3.
"""

import os
import glob
import json
import math
import random
import argparse
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd

import torch
from revision_matched_loss import adaptive_gamma, matched_loss, counted_step, write_budget
from revision_personalization import personalize_and_evaluate
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

from pd_split_manifest import validate_split_manifest, resolve_client_split, write_split_provenance
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score, matthews_corrcoef

torch.backends.cudnn.enabled = False


@dataclass
class CFG:
    pd_en_train_root: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "English", "Train")
    pd_en_test_root: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "English", "Test")
    pd_en_train_precomp_mel: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "English", "precomputed_TS_mel/Train")
    pd_en_test_precomp_mel: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "English", "precomputed_TS_mel/Test")

    pd_zh_train_root: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Chinese", "Train")
    pd_zh_test_root: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Chinese", "Test")
    pd_zh_train_precomp_mel: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Chinese", "precomputed_TS_mel/Train")
    pd_zh_test_precomp_mel: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Chinese", "precomputed_TS_mel/Test")

    pd_es_train_root: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Spanish", "Train")
    pd_es_test_root: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Spanish", "Test")
    pd_es_train_precomp_mel: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Spanish", "precomputed_TS_mel/Train")
    pd_es_test_precomp_mel: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Spanish", "precomputed_TS_mel/Test")

    pd_it_train_root: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Italian", "Train")
    pd_it_test_root: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Italian", "Test")
    pd_it_train_precomp_mel: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Italian", "precomputed_TS_mel/Train")
    pd_it_test_precomp_mel: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Italian", "precomputed_TS_mel/Test")

    pd_cz_train_root: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Czech", "Train")
    pd_cz_test_root: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Czech", "Test")
    pd_cz_train_precomp_mel: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Czech", "precomputed_TS_mel/Train")
    pd_cz_test_precomp_mel: str = os.path.join(os.environ.get("PD_DATA_ROOT", ""), "Czech", "precomputed_TS_mel/Test")

    ts_max_len_mel: int = 120
    batch_size: int = 8
    rounds: int = 100

    en_epochs_local: int = 3
    zh_epochs_local: int = 3
    es_epochs_local: int = 3
    it_epochs_local: int = 3
    cz_epochs_local: int = 3

    lr_local: float = 2e-3
    lr_private_factor: float = 0.2
    weight_decay: float = 5e-4
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    smooth_w: float = 0.85
    min_w: float = 0.05
    max_w: float = 0.70
    weight_floor_add: float = 0.05

    safety_history: int = 5
    safety_loss_tau: float = 0.04
    safety_f1_tau: float = 0.025
    safety_floor: float = 0.20

    hard_rollback_loss_tol: float = 0.02
    hard_rollback_f1_tol: float = 0.015
    donor_ban_rounds: int = 2

    f1_weak_th: float = 0.55
    f1_strong_th: float = 0.85

    alpha_min: float = 0.10
    alpha_mid: float = 0.40
    alpha_max: float = 0.70

    donor_cos_thr: float = 0.05
    donor_min_scale: float = 0.05
    donor_pow: float = 2.0

    global_ema_beta: float = 0.90

    mu_prox: float = 1e-3

    f1_ref: float = 0.60
    max_gamma: float = 2.0

    personalization_epochs: int = 5
    lr_personal: float = 5e-4
    lambda_l2sp: float = 1e-4

    base_smoothing: float = 0.03
    max_grad_norm: float = 1.0


cfg = CFG()
ALL_PD = ["EN", "ZH", "ES", "IT", "CZ"]


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _ensure_nonempty(name: str, n: int, hint: str):
    if n <= 0:
        raise RuntimeError(f"{name} is empty. {hint}")


def snapshot_state_dict(sd: Dict[str, torch.Tensor], device=None, to_cpu: bool = False) -> Dict[str, torch.Tensor]:
    out = {}
    for k, v in sd.items():
        t = v.detach().clone()
        if to_cpu:
            t = t.cpu()
        elif device is not None:
            t = t.to(device)
        out[k] = t
    return out


def weighted_average_state_dicts(state_dicts: List[Dict[str, torch.Tensor]], weights: np.ndarray, device) -> Dict[str, torch.Tensor]:
    keys = list(state_dicts[0].keys())
    out = {}
    for k in keys:
        acc = None
        for sd, w in zip(state_dicts, weights.tolist()):
            v = sd[k].detach().to(device)
            acc = v * w if acc is None else acc + v * w
        out[k] = acc
    return out


def ema_state_dict(old_sd: Dict[str, torch.Tensor], new_sd: Dict[str, torch.Tensor], beta: float, device) -> Dict[str, torch.Tensor]:
    return {k: beta * old_sd[k].detach().to(device) + (1.0 - beta) * new_sd[k].detach().to(device) for k in old_sd.keys()}


def _load_ts(root: str, base: str) -> np.ndarray:
    p = os.path.join(root, base + ".npy")
    arr = np.load(p)
    if arr.ndim == 3:
        T, F, C = arr.shape
        arr = arr.reshape(T, F * C)
    return arr.astype(np.float32)


def pad_or_crop(arr: np.ndarray, max_len: int) -> Tuple[np.ndarray, int]:
    T = arr.shape[0]
    if T > max_len:
        return arr[:max_len], max_len
    if T == max_len:
        return arr, T
    pad = np.tile(arr[-1:, :], (max_len - T, 1))
    return np.concatenate([arr, pad], 0), T


def scan_pd_en_audio(root_dir: str):
    paths = sorted(glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True))
    X, y = [], []
    for p in paths:
        b = os.path.basename(p).lower()
        if "_pd_" in b or b.endswith("_pd.wav") or "_parkinson" in b:
            X.append(p); y.append(1)
        elif "_hc_" in b or b.endswith("_hc.wav") or "_control" in b:
            X.append(p); y.append(0)
    if not X:
        raise FileNotFoundError(f"No English PD/HC .wav found under {root_dir}")
    return X, np.array(y, dtype=np.int64)


def scan_pd_zh_audio(root_dir: str):
    paths = sorted(glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True))
    X, y = [], []
    for p in paths:
        b = os.path.basename(p).lower()
        if b.startswith("pd"):
            X.append(p); y.append(1)
        elif b.startswith("hc"):
            X.append(p); y.append(0)
    if not X:
        raise FileNotFoundError(f"No Chinese PD/HC wav under {root_dir}")
    return X, np.array(y, dtype=np.int64)


def scan_pd_es_audio(root_dir: str):
    paths = sorted(glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True))
    X, y = [], []
    for p in paths:
        name = os.path.basename(p).upper()
        if "AVPEPUDEAC" in name:
            X.append(p); y.append(0)
        elif "AVPEPUDEA" in name:
            X.append(p); y.append(1)
    if not X:
        raise FileNotFoundError(f"No Spanish PD/HC wav under {root_dir} (AVPEPUDEA / AVPEPUDEAC expected)")
    return X, np.array(y, dtype=np.int64)


def scan_pd_it_audio(root_dir: str):
    paths = sorted(glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True))
    X, y = [], []
    for p in paths:
        b = os.path.basename(p).lower()
        if "_pd" in b:
            X.append(p); y.append(1)
        elif "_hc" in b:
            X.append(p); y.append(0)
    if not X:
        raise FileNotFoundError(f"No Italian PD/HC wav under {root_dir}")
    return X, np.array(y, dtype=np.int64)


def scan_pd_cz_audio(root_dir: str):
    paths = sorted(glob.glob(os.path.join(root_dir, "**", "*.wav"), recursive=True))
    X, y = [], []
    for p in paths:
        b = os.path.basename(p).lower()
        if "pd" in b:
            X.append(p); y.append(1)
        elif "hc" in b:
            X.append(p); y.append(0)
    if not X:
        raise FileNotFoundError(f"No Czech PD/HC wav under {root_dir}")
    return X, np.array(y, dtype=np.int64)


PD_SCAN = {"EN": scan_pd_en_audio, "ZH": scan_pd_zh_audio, "ES": scan_pd_es_audio, "IT": scan_pd_it_audio, "CZ": scan_pd_cz_audio}
PD_PATHS = {
    "EN": ("pd_en_train_root", "pd_en_test_root", "pd_en_train_precomp_mel", "pd_en_test_precomp_mel"),
    "ZH": ("pd_zh_train_root", "pd_zh_test_root", "pd_zh_train_precomp_mel", "pd_zh_test_precomp_mel"),
    "ES": ("pd_es_train_root", "pd_es_test_root", "pd_es_train_precomp_mel", "pd_es_test_precomp_mel"),
    "IT": ("pd_it_train_root", "pd_it_test_root", "pd_it_train_precomp_mel", "pd_it_test_precomp_mel"),
    "CZ": ("pd_cz_train_root", "pd_cz_test_root", "pd_cz_train_precomp_mel", "pd_cz_test_precomp_mel"),
}
PD_EPOCHS = {"EN": "en_epochs_local", "ZH": "zh_epochs_local", "ES": "es_epochs_local", "IT": "it_epochs_local", "CZ": "cz_epochs_local"}


class PDMelDataset(Dataset):
    def __init__(self, paths: List[str], labels: np.ndarray, mel_root: str, max_len: int, train: bool = True):
        self.paths = paths
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.mel_root = mel_root
        self.max_len = max_len
        self.train = train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i: int):
        p = self.paths[i]
        base = os.path.splitext(os.path.basename(p))[0]
        arr = _load_ts(self.mel_root, base)
        if self.train:
            T = arr.shape[0]
            if T > self.max_len:
                s = np.random.randint(0, T - self.max_len + 1)
                arr = arr[s:s + self.max_len]
                L = self.max_len
            else:
                arr, L = pad_or_crop(arr, self.max_len)
        else:
            arr, L = pad_or_crop(arr, self.max_len)
        return torch.from_numpy(arr).float(), L, self.labels[i], i


def pd_collate(batch):
    xs, ls, ys, idxs = zip(*batch)
    return torch.stack(xs, 0), torch.tensor(ls, dtype=torch.long), torch.stack(ys, 0), torch.tensor(idxs, dtype=torch.long)


class SharedMelEncoder(nn.Module):
    def __init__(self, in_dim: int, hid: int = 192, layers: int = 1, dropout: float = 0.35):
        super().__init__()
        self.ln = nn.LayerNorm(in_dim)
        self.lstm = nn.LSTM(in_dim, hid, num_layers=layers, batch_first=True, bidirectional=True,
                            dropout=dropout if layers > 1 else 0.0)
        self.out_dim = hid * 4

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.ln(x)
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.lstm(packed)
        h, _ = nn.utils.rnn.pad_packed_sequence(h, batch_first=True)
        _, T, _ = h.shape
        mask = torch.arange(T, device=h.device)[None, :] < lengths[:, None]
        m = mask.unsqueeze(-1).float()
        denom = m.sum(1).clamp_min(1.0)
        mean_pool = (h * m).sum(1) / denom
        h_masked = h.masked_fill(~mask.unsqueeze(-1), -1e4)
        max_pool, _ = h_masked.max(1)
        return torch.cat([mean_pool, max_pool], 1)


class PDClientModel(nn.Module):
    def __init__(self, shared_mel: SharedMelEncoder, num_classes: int = 2):
        super().__init__()
        self.shared_mel = shared_mel
        self.adapter = nn.Sequential(nn.LayerNorm(self.shared_mel.out_dim), nn.Linear(self.shared_mel.out_dim, self.shared_mel.out_dim), nn.ReLU(True))
        self.head = nn.Sequential(nn.Dropout(0.5), nn.Linear(self.shared_mel.out_dim, 256), nn.ReLU(True), nn.Dropout(0.5), nn.Linear(256, num_classes))

    def forward(self, mel_x: torch.Tensor, mel_L: torch.Tensor):
        feat = self.shared_mel(mel_x, mel_L)
        feat = self.adapter(feat)
        return self.head(feat)


def make_class_weights(y: np.ndarray) -> torch.Tensor:
    cls, cnt = np.unique(y, return_counts=True)
    num_classes = len(cls)
    tot = float(cnt.sum())
    w = np.ones(num_classes, dtype=np.float32)
    for c, k in zip(cls, cnt):
        w[int(c)] = tot / (num_classes * float(k))
    return torch.tensor(w, dtype=torch.float32)


@torch.no_grad()
def eval_pd_dl(model: PDClientModel, dl: DataLoader, device) -> Tuple[float, float, float]:
    model.to(device).eval()
    ce = nn.CrossEntropyLoss()
    ys, ps, losses = [], [], []
    for X, L, y, _ in dl:
        X, L, y = X.to(device), L.to(device), y.to(device)
        logits = model(X, L)
        loss = ce(logits, y)
        losses.append(loss.item())
        ps += logits.argmax(1).cpu().tolist()
        ys += y.cpu().tolist()
    acc = accuracy_score(ys, ps) if ys else 0.0
    f1 = f1_score(ys, ps, average="macro", zero_division=0) if ys else 0.0
    return float(np.mean(losses)) if losses else 0.0, float(acc), float(f1)


@torch.no_grad()
def eval_pd_multicrop(model: PDClientModel, paths: List[str], labels: np.ndarray, mel_root: str, device, max_len: int, n_crops: int = 3) -> Tuple[float, float]:
    model.to(device).eval()
    ys, ps = [], []
    for p, y in zip(paths, labels):
        base = os.path.splitext(os.path.basename(p))[0]
        mel_arr = _load_ts(mel_root, base)
        mel_t = torch.from_numpy(mel_arr).float()

        def make_crops(arr_t: torch.Tensor, target_len: int):
            T = arr_t.size(0)
            if T <= target_len:
                pad = arr_t[-1:, :].repeat(target_len - T, 1)
                return [torch.cat([arr_t, pad], 0)]
            gap = (T - target_len) // (n_crops - 1) if n_crops > 1 else 0
            crops = []
            for i in range(n_crops):
                s = i * gap
                e = s + target_len
                if e > T:
                    s = T - target_len
                    e = T
                crops.append(arr_t[s:e])
            return crops

        crops = make_crops(mel_t, max_len)
        logits_agg = 0.0
        for c in crops:
            L = torch.tensor([c.size(0)], dtype=torch.long, device=device)
            X = c.unsqueeze(0).to(device)
            logits = model(X, L)
            logits_agg = logits_agg + logits
        logits_agg = logits_agg / len(crops)
        pred = logits_agg.argmax(1).item()
        ys.append(int(y))
        ps.append(pred)

    acc = accuracy_score(ys, ps) if ys else 0.0
    f1 = f1_score(ys, ps, average="macro", zero_division=0) if ys else 0.0
    return float(acc), float(f1)




def binary_classification_metrics(y_true, y_pred):
    """Return accuracy plus class-balance-aware metrics for binary PD/HC classification.

    Label convention: HC=0, PD=1.
    sensitivity = PD recall; specificity = HC recall.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0:
        return {
            "acc": 0.0, "bal_acc": 0.0, "f1": 0.0, "weighted_f1": 0.0,
            "precision_macro": 0.0, "recall_macro": 0.0,
            "sensitivity": 0.0, "specificity": 0.0, "mcc": 0.0,
        }
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "mcc": float(matthews_corrcoef(y_true, y_pred)) if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1 else 0.0,
    }


@torch.no_grad()
def eval_pd_dl_full(model: PDClientModel, dl: DataLoader, device) -> Dict[str, float]:
    model.to(device).eval()
    ce = nn.CrossEntropyLoss()
    ys, ps, losses = [], [], []
    for X, L, y, _ in dl:
        X, L, y = X.to(device), L.to(device), y.to(device)
        logits = model(X, L)
        loss = ce(logits, y)
        losses.append(float(loss.item()))
        ps += logits.argmax(1).cpu().tolist()
        ys += y.cpu().tolist()
    out = binary_classification_metrics(ys, ps)
    out["loss"] = float(np.mean(losses)) if losses else 0.0
    return out


@torch.no_grad()
def eval_pd_multicrop_full(model: PDClientModel, paths: List[str], labels: np.ndarray, mel_root: str, device, max_len: int, n_crops: int = 3) -> Dict[str, float]:
    model.to(device).eval()
    ys, ps = [], []
    for p, y in zip(paths, labels):
        base = os.path.splitext(os.path.basename(p))[0]
        mel_arr = _load_ts(mel_root, base)
        mel_t = torch.from_numpy(mel_arr).float()

        def make_crops(arr_t: torch.Tensor, target_len: int):
            T = arr_t.size(0)
            if T <= target_len:
                pad = arr_t[-1:, :].repeat(target_len - T, 1)
                return [torch.cat([arr_t, pad], 0)]
            gap = (T - target_len) // (n_crops - 1) if n_crops > 1 else 0
            crops = []
            for i in range(n_crops):
                s = i * gap
                e = s + target_len
                if e > T:
                    s = T - target_len
                    e = T
                crops.append(arr_t[s:e])
            return crops

        crops = make_crops(mel_t, max_len)
        logits_agg = 0.0
        for c in crops:
            L = torch.tensor([c.size(0)], dtype=torch.long, device=device)
            X = c.unsqueeze(0).to(device)
            logits = model(X, L)
            logits_agg = logits_agg + logits
        logits_agg = logits_agg / len(crops)
        pred = logits_agg.argmax(1).item()
        ys.append(int(y))
        ps.append(pred)
    return binary_classification_metrics(ys, ps)

def compute_gamma_for_client(cid: str, perf_hist: Dict[str, List[Dict]], f1_ref: float, max_gamma: float, ema_beta: float = 0.6, window: int = 5) -> float:
    hist = perf_hist.get(cid, [])
    if not hist:
        return 0.0
    f1_vals = [float(h["val_f1"]) for h in hist[-window:]]
    if not f1_vals:
        return 0.0
    ema_f1 = f1_vals[0]
    for v in f1_vals[1:]:
        ema_f1 = ema_beta * v + (1.0 - ema_beta) * ema_f1
    if ema_f1 <= f1_ref:
        return 0.0
    denom = max(1.0 - f1_ref, 1e-8)
    t = (ema_f1 - f1_ref) / denom
    t = max(0.0, min(1.0, t))
    return float(max_gamma * t)


def prox_term(shared: SharedMelEncoder, ref_sd: Dict[str, torch.Tensor]) -> torch.Tensor:
    reg = 0.0
    for k, v in shared.state_dict().items():
        if k in ref_sd:
            reg = reg + (v - ref_sd[k]).pow(2).sum()
    return reg


def capture_private_params(model: nn.Module, shared_prefix: str = "shared_mel") -> Dict[str, torch.Tensor]:
    out = {}
    for n, p in model.named_parameters():
        if shared_prefix in n:
            continue
        out[n] = p.detach().clone()
    return out


def l2sp_private(model: nn.Module, init_private: Dict[str, torch.Tensor], device, shared_prefix: str = "shared_mel") -> torch.Tensor:
    reg = 0.0
    for n, p in model.named_parameters():
        if shared_prefix in n:
            continue
        if n in init_private:
            reg = reg + (p - init_private[n].to(device)).pow(2).sum()
    return reg


def train_pd_local(model: PDClientModel, dl: DataLoader, device, epochs: int, lr_shared: float, lr_private: float,
                   class_w: torch.Tensor, cid: str, perf_hist: Dict[str, List[Dict]], use_focal: bool = True,
                   ref_shared_sd: Optional[Dict[str, torch.Tensor]] = None, mu_prox: float = 0.0,
                   update_shared: bool = True, update_private: bool = True, base_smoothing: float = 0.03,
                   max_grad_norm: float = 1.0, l2sp_init_private: Optional[Dict[str, torch.Tensor]] = None,
                   lambda_l2sp: float = 0.0) -> Tuple[PDClientModel, float]:
    model.to(device).train()
    class_w = class_w.to(device)
    gamma = compute_gamma_for_client(cid, perf_hist, cfg.f1_ref, cfg.max_gamma) if use_focal else 0.0
    params_shared = list(model.shared_mel.parameters()) if update_shared else []
    params_private = list(model.adapter.parameters()) + list(model.head.parameters()) if update_private else []
    param_groups = []
    if params_shared:
        param_groups.append({"params": params_shared, "lr": lr_shared})
    if params_private:
        param_groups.append({"params": params_private, "lr": lr_private})
    opt = torch.optim.AdamW(param_groups, weight_decay=cfg.weight_decay)
    all_losses = []
    for _ in range(epochs):
        for X, L, y, _ in dl:
            X, L, y = X.to(device), L.to(device), y.to(device)
            opt.zero_grad()
            logits = model(X, L)
            if gamma <= 1e-6:
                loss = nn.CrossEntropyLoss(weight=class_w, label_smoothing=base_smoothing)(logits, y)
            else:
                ce = F.cross_entropy(logits, y, weight=class_w, label_smoothing=base_smoothing, reduction="none")
                with torch.no_grad():
                    prob = F.softmax(logits, dim=1)
                    p_t = prob[torch.arange(prob.size(0)), y]
                loss = ((1.0 - p_t).pow(gamma) * ce).mean()
            if (mu_prox > 0.0) and (ref_shared_sd is not None) and update_shared:
                loss = loss + mu_prox * prox_term(model.shared_mel, ref_shared_sd)
            if (lambda_l2sp > 0.0) and (l2sp_init_private is not None) and update_private:
                loss = loss + lambda_l2sp * l2sp_private(model, l2sp_init_private, device=device)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            opt.step()
            all_losses.append(loss.item())
    return model, float(np.mean(all_losses)) if all_losses else 0.0




# ---------------------------------------------------------------------------
# Robust aggregation baselines: coordinate-wise Median, Krum, Trimmed Mean
# ---------------------------------------------------------------------------

def train_robust_local(
    model: PDClientModel,
    dl: DataLoader,
    device,
    epochs: int,
    lr_shared: float,
    lr_private: float,
    class_w: torch.Tensor,
    weight_decay: float,
    label_smoothing: float,
    max_grad_norm: float,
    gamma: float = 0.,
) -> Tuple[PDClientModel, float]:
    """Local training shared by all robust-aggregation baselines.

    The shared encoder and private adapter/head use the same learning-rate ratio
    as the supplied program. The loss is weighted cross-entropy with label
    smoothing; no safety weighting, FedProx, rollback, donor filtering, or
    post-hoc personalization is used.
    """
    model.to(device).train()
    class_w = class_w.to(device)

    optimizer = torch.optim.AdamW(
        [
            {"params": list(model.shared_mel.parameters()), "lr": lr_shared},
            {
                "params": list(model.adapter.parameters())
                + list(model.head.parameters()),
                "lr": lr_private,
            },
        ],
        weight_decay=weight_decay,
    )

    losses: List[float] = []
    for _ in range(int(epochs)):
        for X, L, y, _ in dl:
            X, L, y = X.to(device), L.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X, L)
            loss = matched_loss(logits,y,class_w,label_smoothing,gamma)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            counted_step(optimizer,y)
            losses.append(float(loss.item()))

    return model, float(np.mean(losses)) if losses else float("nan")


def model_update(
    local_sd: Dict[str, torch.Tensor],
    global_sd: Dict[str, torch.Tensor],
    device,
) -> Dict[str, torch.Tensor]:
    """Return local_model - global_model."""
    return {
        name: local_sd[name].detach().to(device)
        - global_sd[name].detach().to(device)
        for name in global_sd
    }


def apply_update(
    global_sd: Dict[str, torch.Tensor],
    update: Dict[str, torch.Tensor],
    device,
) -> Dict[str, torch.Tensor]:
    return {
        name: global_sd[name].detach().to(device) + update[name].to(device)
        for name in global_sd
    }


def flatten_update(
    update: Dict[str, torch.Tensor],
    device,
) -> torch.Tensor:
    """Flatten an update dictionary in deterministic state-dict order."""
    return torch.cat(
        [update[name].detach().to(device).reshape(-1) for name in update],
        dim=0,
    )


@torch.no_grad()
def coordinate_median_update(
    updates: List[Dict[str, torch.Tensor]],
    device,
) -> Dict[str, torch.Tensor]:
    """Coordinate-wise median across client updates."""
    if not updates:
        raise ValueError("At least one client update is required.")
    result: Dict[str, torch.Tensor] = {}
    for name in updates[0]:
        stacked = torch.stack(
            [update[name].detach().to(device) for update in updates],
            dim=0,
        )
        result[name] = torch.median(stacked, dim=0).values
    return result


@torch.no_grad()
def coordinate_trimmed_mean_update(
    updates: List[Dict[str, torch.Tensor]],
    trim_f: int,
    device,
) -> Dict[str, torch.Tensor]:
    """Coordinate-wise trimmed mean after removing trim_f extremes per side."""
    n = len(updates)
    if trim_f < 0:
        raise ValueError("trim_f must be non-negative.")
    if n <= 2 * trim_f:
        raise ValueError(
            f"Need n > 2*trim_f for trimmed mean; received n={n}, "
            f"trim_f={trim_f}."
        )

    result: Dict[str, torch.Tensor] = {}
    for name in updates[0]:
        stacked = torch.stack(
            [update[name].detach().to(device) for update in updates],
            dim=0,
        )
        sorted_values, _ = torch.sort(stacked, dim=0)
        kept = sorted_values[trim_f:n - trim_f] if trim_f > 0 else sorted_values
        result[name] = kept.mean(dim=0)
    return result


@torch.no_grad()
def krum_update(
    updates: List[Dict[str, torch.Tensor]],
    byzantine_f: int,
    device,
) -> Tuple[Dict[str, torch.Tensor], int, np.ndarray]:
    """Select one client update using the original Krum score.

    For each client i, Krum sums squared distances to its n-f-2 nearest other
    client updates and returns the update with the smallest score.
    """
    n = len(updates)
    f = int(byzantine_f)
    if f < 0:
        raise ValueError("byzantine_f must be non-negative.")
    if n < 2 * f + 3:
        raise ValueError(
            "Krum requires n >= 2f + 3; "
            f"received n={n}, f={f}."
        )

    vectors = torch.stack(
        [flatten_update(update, device).double() for update in updates],
        dim=0,
    )

    # Pairwise squared Euclidean distances.
    distances = torch.cdist(vectors, vectors, p=2).pow(2)
    neighbours_to_keep = n - f - 2
    scores = []

    for i in range(n):
        other_distances = torch.cat(
            [distances[i, :i], distances[i, i + 1:]],
            dim=0,
        )
        nearest = torch.topk(
            other_distances,
            k=neighbours_to_keep,
            largest=False,
        ).values
        scores.append(float(nearest.sum().item()))

    selected_index = int(np.argmin(np.asarray(scores, dtype=np.float64)))
    selected = {
        name: tensor.detach().clone().to(device)
        for name, tensor in updates[selected_index].items()
    }
    return selected, selected_index, np.asarray(scores, dtype=np.float64)


def robust_selection_objective(
    metrics: Dict[str, Dict[str, float]],
    clients: List[str],
) -> Tuple[float, float]:
    f1s = [float(metrics[c]["f1"]) for c in clients]
    losses = [float(metrics[c]["loss"]) for c in clients]
    return float(np.min(f1s)), float(np.mean(losses))


def _best_by_val_loss(hist: List[Dict]) -> Dict:
    if not hist:
        return {}
    idx = int(np.argmin([float(h.get("val_loss", np.inf)) for h in hist]))
    return hist[idx]


def write_robust_summary(
    outdir: str,
    clients: List[str],
    seed: int,
    rounds: int,
    aggregator: str,
    perf_hist: Dict[str, List[Dict]],
    selected_round: int,
    selected_results: Dict[str, Dict[str, float]],
) -> None:
    rows = []
    subset_str = "-".join(clients)

    for cid in clients:
        best = _best_by_val_loss(perf_hist[cid])
        selected = selected_results[cid]
        rows.append({
            "method": aggregator,
            "run_dir": os.path.basename(outdir),
            "seed": int(seed),
            "rounds": int(rounds),
            "pd_clients": subset_str,
            "client": cid,
            "selected_global_round": int(selected_round),
            "pure_best_round": int(best.get("round", -1)),
            "pure_best_val_loss": float(best.get("val_loss", np.nan)),
            "pure_best_val_acc": float(best.get("val_acc", np.nan)),
            "pure_best_val_bal_acc": float(best.get("val_bal_acc", np.nan)),
            "pure_best_val_f1": float(best.get("val_f1", np.nan)),
            "pure_best_val_weighted_f1": float(best.get("val_weighted_f1", np.nan)),
            "pure_best_val_precision_macro": float(best.get("val_precision_macro", np.nan)),
            "pure_best_val_recall_macro": float(best.get("val_recall_macro", np.nan)),
            "pure_best_val_sensitivity": float(best.get("val_sensitivity", np.nan)),
            "pure_best_val_specificity": float(best.get("val_specificity", np.nan)),
            "pure_best_val_mcc": float(best.get("val_mcc", np.nan)),
            "pure_best_test_acc": float("nan"),
            "pure_best_test_bal_acc": float("nan"),
            "pure_best_test_f1": float("nan"),
            "pure_best_test_weighted_f1": float("nan"),
            "pure_best_test_precision_macro": float("nan"),
            "pure_best_test_recall_macro": float("nan"),
            "pure_best_test_sensitivity": float("nan"),
            "pure_best_test_specificity": float("nan"),
            "pure_best_test_mcc": float("nan"),
            "selected_val_loss": float(selected["val_loss"]),
            "selected_val_acc": float(selected["val_acc"]),
            "selected_val_bal_acc": float(selected["val_bal_acc"]),
            "selected_val_f1": float(selected["val_f1"]),
            "selected_val_weighted_f1": float(selected["val_weighted_f1"]),
            "selected_val_precision_macro": float(selected["val_precision_macro"]),
            "selected_val_recall_macro": float(selected["val_recall_macro"]),
            "selected_val_sensitivity": float(selected["val_sensitivity"]),
            "selected_val_specificity": float(selected["val_specificity"]),
            "selected_val_mcc": float(selected["val_mcc"]),
            "selected_test_acc": float(selected["test_acc"]),
            "selected_test_bal_acc": float(selected["test_bal_acc"]),
            "selected_test_f1": float(selected["test_f1"]),
            "selected_test_weighted_f1": float(selected["test_weighted_f1"]),
            "selected_test_precision_macro": float(selected["test_precision_macro"]),
            "selected_test_recall_macro": float(selected["test_recall_macro"]),
            "selected_test_sensitivity": float(selected["test_sensitivity"]),
            "selected_test_specificity": float(selected["test_specificity"]),
            "selected_test_mcc": float(selected["test_mcc"]),
            **{key: float(value) for key, value in selected.items()
               if key.startswith("pers_") or key.startswith("personalization_")},
        })

    pd.DataFrame(rows).to_csv(
        os.path.join(outdir, "run_summary.csv"),
        index=False,
    )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Coordinate-wise Median, Krum, or Trimmed-Mean baseline "
            "for multilingual PD speech classification."
        )
    )
    parser.add_argument(
        "--pd_clients",
        nargs="+",
        required=True,
        choices=ALL_PD,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=cfg.rounds)
    parser.add_argument(
        "--aggregator",
        choices=["median", "krum", "trimmed_mean"],
        required=True,
    )
    parser.add_argument(
        "--byzantine_f",
        type=int,
        default=1,
        help="Assumed Byzantine-client count for Krum.",
    )
    parser.add_argument(
        "--trim_f",
        type=int,
        default=1,
        help="Number of extremes removed per side for trimmed mean.",
    )
    parser.add_argument(
        "--local_epochs",
        type=int,
        default=3,
    )
    parser.add_argument(
        "--lr_shared",
        type=float,
        default=cfg.lr_local,
    )
    parser.add_argument(
        "--lr_private",
        type=float,
        default=cfg.lr_local * cfg.lr_private_factor,
    )
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--split_manifest", required=True)
    args = parser.parse_args()

    if args.rounds <= 0:
        parser.error("--rounds must be positive.")
    if args.local_epochs <= 0:
        parser.error("--local_epochs must be positive.")
    if args.lr_shared <= 0 or args.lr_private <= 0:
        parser.error("Learning rates must be positive.")
    if args.byzantine_f < 0 or args.trim_f < 0:
        parser.error("--byzantine_f and --trim_f must be non-negative.")

    clients = [c.strip().upper() for c in args.pd_clients]
    if args.aggregator == "krum" and len(clients) < 2 * args.byzantine_f + 3:
        parser.error(
            "Krum requires n >= 2f + 3. "
            f"Received n={len(clients)}, f={args.byzantine_f}."
        )
    if args.aggregator == "trimmed_mean" and len(clients) <= 2 * args.trim_f:
        parser.error(
            "Trimmed mean requires n > 2*trim_f. "
            f"Received n={len(clients)}, trim_f={args.trim_f}."
        )

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "per_client_logs"), exist_ok=True)

    manifest_df, split_sha256 = validate_split_manifest(args.split_manifest, args.pd_clients)
    set_seed(int(args.seed))
    device = torch.device(cfg.device)

    pd_pack: Dict[str, Dict] = {}
    dataset_sizes: Dict[str, int] = {}

    for cid in clients:
        train_root_name, test_root_name, train_mel_name, test_mel_name = PD_PATHS[cid]
        train_root = getattr(cfg, train_root_name)
        test_root = getattr(cfg, test_root_name)
        train_mel = getattr(cfg, train_mel_name)
        test_mel = getattr(cfg, test_mel_name)

        X_all, y_all = PD_SCAN[cid](train_root)
        X_te, y_te = PD_SCAN[cid](test_root)
        _ensure_nonempty(
            f"PD-{cid} train wav list",
            len(X_all),
            f"Check train_root={train_root}",
        )
        _ensure_nonempty(
            f"PD-{cid} test wav list",
            len(X_te),
            f"Check test_root={test_root}",
        )

        selected = resolve_client_split(manifest_df, cid, X_all, y_all, X_te, y_te)
        X_tr, y_tr = selected["model_train"]
        X_va, y_va = selected["val"]
        X_te, y_te = selected["test"]

        ds_tr = PDMelDataset(
            X_tr,
            y_tr,
            train_mel,
            cfg.ts_max_len_mel,
            train=True,
        )
        ds_va = PDMelDataset(
            X_va,
            y_va,
            train_mel,
            cfg.ts_max_len_mel,
            train=False,
        )

        pd_pack[cid] = {
            "tr_paths": X_tr,
            "va_paths": X_va,
            "te_paths": X_te,
            "y_tr": y_tr,
            "y_va": y_va,
            "y_te": y_te,
            "dl_tr": DataLoader(
                ds_tr,
                batch_size=cfg.batch_size,
                shuffle=True,
                collate_fn=pd_collate,
                num_workers=0,
            ),
            "dl_va": DataLoader(
                ds_va,
                batch_size=cfg.batch_size,
                shuffle=False,
                collate_fn=pd_collate,
                num_workers=0,
            ),
            "mel_tr": train_mel,
            "mel_te": test_mel,
        }
        dataset_sizes[cid] = int(len(X_tr))

    first_cid = clients[0]
    first_base = os.path.splitext(
        os.path.basename(pd_pack[first_cid]["tr_paths"][0])
    )[0]
    in_dim_mel = int(
        _load_ts(pd_pack[first_cid]["mel_tr"], first_base).shape[1]
    )

    global_model = PDClientModel(SharedMelEncoder(in_dim_mel)).to(device)
    client_models = {
        cid: PDClientModel(SharedMelEncoder(in_dim_mel)).to(device)
        for cid in clients
    }
    class_weights = {
        cid: make_class_weights(pd_pack[cid]["y_tr"])
        for cid in clients
    }

    perf_hist: Dict[str, List[Dict]] = {cid: [] for cid in clients}
    best_global_sd: Optional[Dict[str, torch.Tensor]] = None
    best_round = -1
    best_worst_val_f1 = -np.inf
    best_mean_val_loss = np.inf

    config_payload = {
        **vars(args),
        "batch_size": cfg.batch_size,
        "temporal_length": cfg.ts_max_len_mel,
        "weight_decay": cfg.weight_decay,
        "label_smoothing": cfg.base_smoothing,
        "max_grad_norm": cfg.max_grad_norm,
        "optimizer": "AdamW",
        "aggregation_target": "full-model client updates",
        "dataset_sizes": dataset_sizes,
    }
    with open(
        os.path.join(args.outdir, "config.json"),
        "w",
        encoding="utf-8",
    ) as handle:
        json.dump(config_payload, handle, indent=2)

    for rd in range(1, int(args.rounds) + 1):
        global_sd = snapshot_state_dict(
            global_model.state_dict(),
            device=device,
        )
        updates: List[Dict[str, torch.Tensor]] = []
        train_losses: Dict[str, float] = {}

        for cid in clients:
            client_models[cid].load_state_dict(global_sd, strict=True)
            client_models[cid], train_loss = train_robust_local(
                client_models[cid],
                pd_pack[cid]["dl_tr"],
                device,
                epochs=int(args.local_epochs),
                lr_shared=float(args.lr_shared),
                lr_private=float(args.lr_private),
                class_w=class_weights[cid],
                weight_decay=cfg.weight_decay,
                label_smoothing=cfg.base_smoothing,
                gamma=adaptive_gamma(perf_hist[cid]),
                max_grad_norm=cfg.max_grad_norm,
            )
            local_sd = snapshot_state_dict(
                client_models[cid].state_dict(),
                device=device,
            )
            updates.append(model_update(local_sd, global_sd, device))
            train_losses[cid] = float(train_loss)

        selected_client = ""
        krum_scores = np.full(len(clients), np.nan, dtype=np.float64)

        if args.aggregator == "median":
            aggregate_update = coordinate_median_update(updates, device)
        elif args.aggregator == "trimmed_mean":
            aggregate_update = coordinate_trimmed_mean_update(
                updates,
                trim_f=int(args.trim_f),
                device=device,
            )
        else:
            aggregate_update, selected_idx, krum_scores = krum_update(
                updates,
                byzantine_f=int(args.byzantine_f),
                device=device,
            )
            selected_client = clients[selected_idx]

        new_global_sd = apply_update(global_sd, aggregate_update, device)
        global_model.load_state_dict(new_global_sd, strict=True)

        current_val: Dict[str, Dict[str, float]] = {}
        for idx, cid in enumerate(clients):
            val_m = eval_pd_dl_full(
                global_model,
                pd_pack[cid]["dl_va"],
                device,
            )
            current_val[cid] = val_m

            row = {
                "round": int(rd),
                "train_loss": float(train_losses[cid]),
                "aggregator": args.aggregator,
                "krum_selected_client": selected_client,
                "krum_score": float(krum_scores[idx]),
                **{f"val_{k}": float(v) for k, v in val_m.items()},
            }
            perf_hist[cid].append(row)
            pd.DataFrame(perf_hist[cid]).to_csv(
                os.path.join(
                    args.outdir,
                    "per_client_logs",
                    f"{cid}.csv",
                ),
                index=False,
            )

        worst_f1, mean_loss = robust_selection_objective(
            current_val,
            clients,
        )
        if (
            worst_f1 > best_worst_val_f1 + 1e-12
            or (
                abs(worst_f1 - best_worst_val_f1) <= 1e-12
                and mean_loss < best_mean_val_loss - 1e-12
            )
        ):
            best_worst_val_f1 = float(worst_f1)
            best_mean_val_loss = float(mean_loss)
            best_round = int(rd)
            best_global_sd = snapshot_state_dict(
                global_model.state_dict(),
                to_cpu=True,
            )

        selection_text = (
            f" selected={selected_client}"
            if args.aggregator == "krum"
            else ""
        )
        print(
            f"[Round {rd:03d}] aggregator={args.aggregator}"
            f"{selection_text} "
            f"worst_val_f1={worst_f1:.4f} "
            f"mean_val_loss={mean_loss:.4f} "
            f"best_round={best_round}"
        )

    if best_global_sd is None:
        best_global_sd = snapshot_state_dict(
            global_model.state_dict(),
            to_cpu=True,
        )
        best_round = int(args.rounds)

    global_model.load_state_dict(
        {name: tensor.to(device) for name, tensor in best_global_sd.items()},
        strict=True,
    )

    selected_results: Dict[str, Dict[str, float]] = {}
    print(
        "\n=== SELECTED ROBUST-AGGREGATION GLOBAL MODEL "
        f"(aggregator={args.aggregator}, round={best_round}) ==="
    )
    for cid in clients:
        val_m = eval_pd_dl_full(
            global_model,
            pd_pack[cid]["dl_va"],
            device,
        )
        test_m = eval_pd_multicrop_full(
            global_model,
            pd_pack[cid]["te_paths"],
            pd_pack[cid]["y_te"],
            pd_pack[cid]["mel_te"],
            device,
            cfg.ts_max_len_mel,
            n_crops=3,
        )
        selected_results[cid] = {
            **{f"val_{k}": float(v) for k, v in val_m.items()},
            **{f"test_{k}": float(v) for k, v in test_m.items()},
        }
        pers_fields, personalized_model = personalize_and_evaluate(
            global_model, pd_pack[cid], class_weights[cid], device,
            eval_pd_dl_full, eval_pd_multicrop_full, cfg.ts_max_len_mel)
        selected_results[cid].update(pers_fields)
        print(
            f"{cid}: val_f1={val_m['f1']:.3f} "
            f"test_acc={test_m['acc']:.3f} "
            f"test_f1={test_m['f1']:.3f} "
            f"test_mcc={test_m['mcc']:.3f}"
        )

    torch.save(
        {
            "model_state_dict": best_global_sd,
            "round": int(best_round),
            "aggregator": args.aggregator,
            "seed": int(args.seed),
            "clients": clients,
            "in_dim_mel": int(in_dim_mel),
            "byzantine_f": int(args.byzantine_f),
            "trim_f": int(args.trim_f),
        },
        os.path.join(args.outdir, "best_global_model.pt"),
    )

    write_robust_summary(
        outdir=args.outdir,
        clients=clients,
        seed=int(args.seed),
        rounds=int(args.rounds),
        aggregator=args.aggregator,
        perf_hist=perf_hist,
        selected_round=int(best_round),
        selected_results=selected_results,
    )

    write_budget(args.outdir)
    write_split_provenance(args.outdir, args.split_manifest, split_sha256, clients, args.seed)


if __name__ == "__main__":
    main()
