#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
local_pd_baseline.py

Local-training baseline for PD classification.

Each selected PD client is trained independently without federation.
This revised version writes a unified run_summary.csv schema compatible with:

  center_pd_baseline.py
  fedavg_standard_fl.py
  fedper_global_init_baseline.py
  fed_proposed.py

Outputs:
  run_summary.csv
  per_client_logs/{CID}.csv
  config.json

Added metrics:
  balanced accuracy
  sensitivity
  specificity
  macro precision
  macro recall
  weighted F1
  MCC

Notes:
  - Local baseline has no personalization stage.
  - Therefore pers_* columns are written as NaN.
"""

import os
import json
import argparse
import copy
from typing import Dict

import numpy as np
import pandas as pd
import torch
from revision_matched_loss import adaptive_gamma, matched_loss, counted_step, write_budget
from revision_personalization import personalize_and_evaluate

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    matthews_corrcoef,
    confusion_matrix,
)

from pd_split_manifest import validate_split_manifest, write_split_provenance
from pd_fl_common import (
    cfg, ALL_PD, prepare_pd_data, set_seed, PDClientModel,
    train_one_epoch, eval_pd_multicrop, write_summary_csv
)


# ============================================================
# Metric utilities
# ============================================================

def _binary_extra_metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)

    if len(y_true) == 0:
        return {
            "acc": np.nan,
            "f1": np.nan,
            "bal_acc": np.nan,
            "sensitivity": np.nan,
            "specificity": np.nan,
            "precision_macro": np.nan,
            "recall_macro": np.nan,
            "weighted_f1": np.nan,
            "mcc": np.nan,
        }

    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    try:
        mcc = matthews_corrcoef(y_true, y_pred)
    except Exception:
        mcc = np.nan

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    return {
        "acc": float(acc),
        "f1": float(f1),
        "bal_acc": float(bal_acc),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision_macro": float(precision_macro),
        "recall_macro": float(recall_macro),
        "weighted_f1": float(weighted_f1),
        "mcc": float(mcc),
    }


@torch.no_grad()
def eval_pd_dl_full(model, dl, device):
    model.to(device).eval()
    ce = torch.nn.CrossEntropyLoss()
    ys, ps, losses = [], [], []

    for X, L, y, _ in dl:
        X, L, y = X.to(device), L.to(device), y.to(device)
        logits = model(X, L)
        loss = ce(logits, y)

        losses.append(float(loss.item()))
        ps.extend(logits.argmax(1).detach().cpu().numpy().tolist())
        ys.extend(y.detach().cpu().numpy().tolist())

    metrics = _binary_extra_metrics(ys, ps)
    metrics["loss"] = float(np.mean(losses)) if losses else np.nan
    return metrics



def _load_ts_for_full_metrics(root: str, base: str) -> np.ndarray:
    p = os.path.join(root, base + ".npy")
    arr = np.load(p)
    if arr.ndim == 3:
        T, F, C = arr.shape
        arr = arr.reshape(T, F * C)
    return arr.astype(np.float32)


@torch.no_grad()
def eval_pd_multicrop_full(model, paths, labels, mel_root, device, max_len, n_crops: int = 3):
    """
    Full multicrop test evaluation.

    Unlike pd_fl_common.eval_pd_multicrop(), this function keeps y_true/y_pred,
    so it can compute balanced accuracy, sensitivity, specificity, precision,
    recall, weighted-F1, and MCC on the test set.
    """
    model.to(device).eval()
    ys, ps = [], []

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

    for p, y in zip(paths, labels):
        base = os.path.splitext(os.path.basename(p))[0]
        mel_arr = _load_ts_for_full_metrics(mel_root, base)
        mel_t = torch.from_numpy(mel_arr).float()

        crops = make_crops(mel_t, max_len)
        logits_agg = None
        for crop in crops:
            L = torch.tensor([crop.size(0)], dtype=torch.long, device=device)
            X = crop.unsqueeze(0).to(device)
            logits = model(X, L)
            logits_agg = logits if logits_agg is None else logits_agg + logits

        logits_agg = logits_agg / len(crops)
        pred = int(logits_agg.argmax(1).item())
        ys.append(int(y))
        ps.append(pred)

    return _binary_extra_metrics(ys, ps)


def _nan_personalization_fields():
    return {
        "pers_val_acc": np.nan,
        "pers_val_f1": np.nan,
        "pers_val_bal_acc": np.nan,
        "pers_val_sensitivity": np.nan,
        "pers_val_specificity": np.nan,
        "pers_val_precision_macro": np.nan,
        "pers_val_recall_macro": np.nan,
        "pers_val_weighted_f1": np.nan,
        "pers_val_mcc": np.nan,

        "pers_test_acc": np.nan,
        "pers_test_f1": np.nan,
        "pers_test_bal_acc": np.nan,
        "pers_test_sensitivity": np.nan,
        "pers_test_specificity": np.nan,
        "pers_test_precision_macro": np.nan,
        "pers_test_recall_macro": np.nan,
        "pers_test_weighted_f1": np.nan,
        "pers_test_mcc": np.nan,
    }


# ============================================================
# Main
# ============================================================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pd_clients", nargs="+", required=True, choices=ALL_PD)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=None, help="Alias for --epochs when called by a common runner.")
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--split_manifest", required=True)
    args = ap.parse_args()

    if args.rounds is not None:
        args.epochs = int(args.rounds)

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "per_client_logs"), exist_ok=True)

    with open(os.path.join(args.outdir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    _, split_sha256 = validate_split_manifest(args.split_manifest, args.pd_clients)
    set_seed(args.seed)
    device = torch.device(cfg.device)
    pd_clients = [c.strip().upper() for c in args.pd_clients]
    subset_str = "-".join(pd_clients)

    pd_pack, _, in_dim_mel, class_w, _ = prepare_pd_data(pd_clients, seed=args.seed, split_manifest=args.split_manifest)

    rows = []

    for cid in pd_clients:
        model = PDClientModel(in_dim_mel=in_dim_mel).to(device)
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=cfg.lr_local,
            weight_decay=cfg.weight_decay,
        )

        hist = []
        best = {
            "epoch": -1,
            "train_loss": np.nan,

            "val_loss": float("inf"),
            "val_acc": np.nan,
            "val_f1": np.nan,
            "val_bal_acc": np.nan,
            "val_sensitivity": np.nan,
            "val_specificity": np.nan,
            "val_precision_macro": np.nan,
            "val_recall_macro": np.nan,
            "val_weighted_f1": np.nan,
            "val_mcc": np.nan,

            "test_acc": np.nan,
            "test_f1": np.nan,
            "test_bal_acc": np.nan,
            "test_sensitivity": np.nan,
            "test_specificity": np.nan,
            "test_precision_macro": np.nan,
            "test_recall_macro": np.nan,
            "test_weighted_f1": np.nan,
            "test_mcc": np.nan,
        }
        best_sd = None

        for ep in range(1, int(args.epochs) + 1):
            train_loss = train_one_epoch(
                model,
                pd_pack[cid]["dl_tr"],
                opt,
                class_w[cid],
                device,
                cfg.base_smoothing,
                cfg.max_grad_norm,
                gamma=adaptive_gamma(hist[2::3]),
            )

            val_metrics = eval_pd_dl_full(model, pd_pack[cid]["dl_va"], device)

            row_log = {
                "round": ep,
                "epoch": ep,
                "train_loss": float(train_loss),

                "val_loss": float(val_metrics["loss"]),
                "val_acc": float(val_metrics["acc"]),
                "val_f1": float(val_metrics["f1"]),
                "val_bal_acc": float(val_metrics["bal_acc"]),
                "val_sensitivity": float(val_metrics["sensitivity"]),
                "val_specificity": float(val_metrics["specificity"]),
                "val_precision_macro": float(val_metrics["precision_macro"]),
                "val_recall_macro": float(val_metrics["recall_macro"]),
                "val_weighted_f1": float(val_metrics["weighted_f1"]),
                "val_mcc": float(val_metrics["mcc"]),

            }

            hist.append(row_log)

            # Keep original local baseline selection rule: best validation loss.
            if row_log["val_loss"] < best["val_loss"] - 1e-12:
                best = {
                    "epoch": ep,
                    "train_loss": float(train_loss),

                    "val_loss": row_log["val_loss"],
                    "val_acc": row_log["val_acc"],
                    "val_f1": row_log["val_f1"],
                    "val_bal_acc": row_log["val_bal_acc"],
                    "val_sensitivity": row_log["val_sensitivity"],
                    "val_specificity": row_log["val_specificity"],
                    "val_precision_macro": row_log["val_precision_macro"],
                    "val_recall_macro": row_log["val_recall_macro"],
                    "val_weighted_f1": row_log["val_weighted_f1"],
                    "val_mcc": row_log["val_mcc"],

                }
                best_sd = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

        if best_sd is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_sd.items()}, strict=True)
        final_test = eval_pd_multicrop_full(model, pd_pack[cid]["te_paths"], pd_pack[cid]["y_te"], pd_pack[cid]["mel_te"], device, cfg.ts_max_len_mel)
        best.update({f"test_{k}": v for k, v in final_test.items()})

        pd.DataFrame(hist).to_csv(
            os.path.join(args.outdir, "per_client_logs", f"{cid}.csv"),
            index=False,
        )

        summary_row = {
            "method": "local",
            "run_dir": os.path.basename(args.outdir),
            "seed": int(args.seed),
            "rounds": int(args.epochs),
            "pd_clients": subset_str,
            "client": cid,

            # Unified pure/global fields.
            "pure_best_round": int(best["epoch"]),
            "pure_best_epoch": int(best["epoch"]),
            "pure_best_train_loss": float(best["train_loss"]),

            "pure_best_val_loss": float(best["val_loss"]),
            "pure_best_val_acc": float(best["val_acc"]),
            "pure_best_val_f1": float(best["val_f1"]),
            "pure_best_val_bal_acc": float(best["val_bal_acc"]),
            "pure_best_val_sensitivity": float(best["val_sensitivity"]),
            "pure_best_val_specificity": float(best["val_specificity"]),
            "pure_best_val_precision_macro": float(best["val_precision_macro"]),
            "pure_best_val_recall_macro": float(best["val_recall_macro"]),
            "pure_best_val_weighted_f1": float(best["val_weighted_f1"]),
            "pure_best_val_mcc": float(best["val_mcc"]),

            "pure_best_test_acc": float(best["test_acc"]),
            "pure_best_test_f1": float(best["test_f1"]),
            "pure_best_test_bal_acc": float(best["test_bal_acc"]),
            "pure_best_test_sensitivity": float(best["test_sensitivity"]),
            "pure_best_test_specificity": float(best["test_specificity"]),
            "pure_best_test_precision_macro": float(best["test_precision_macro"]),
            "pure_best_test_recall_macro": float(best["test_recall_macro"]),
            "pure_best_test_weighted_f1": float(best["test_weighted_f1"]),
            "pure_best_test_mcc": float(best["test_mcc"]),

            # Backward-compatible columns for old scripts.
            "best_epoch": int(best["epoch"]),
            "best_val_loss": float(best["val_loss"]),
            "best_val_acc": float(best["val_acc"]),
            "best_val_f1": float(best["val_f1"]),
            "best_test_acc": float(best["test_acc"]),
            "best_test_f1": float(best["test_f1"]),
        }

        pers_fields, personalized_model = personalize_and_evaluate(
            model, pd_pack[cid], class_w[cid], device,
            eval_pd_dl_full, eval_pd_multicrop_full, cfg.ts_max_len_mel)
        summary_row.update(pers_fields)
        rows.append(summary_row)

        print(
            f"{cid}: epoch={best['epoch']} "
            f"val_loss={best['val_loss']:.4f} "
            f"val_f1={best['val_f1']:.3f} "
            f"val_bal_acc={best['val_bal_acc']:.3f} "
            f"test_f1={best['test_f1']:.3f}"
        )

    # write_summary_csv is kept for compatibility with the existing project helper.
    write_summary_csv(args.outdir, rows)

    write_budget(args.outdir)
    write_split_provenance(args.outdir, args.split_manifest, split_sha256, pd_clients, args.seed)


if __name__ == "__main__":
    main()
