#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
fedper_global_init_baseline.py

FedPer-style baseline for PD classification.

Design:
  - Shared encoder is federated.
  - Client-specific adapter/head remain local.
  - Each round:
      1. broadcast global shared encoder to clients
      2. train each client locally
      3. aggregate only shared_mel
  - No post-hoc personalization stage in this script.

Outputs:
  config.json
  per_client_logs/{CID}.csv
  run_summary.csv

Full metrics:
  acc
  macro-F1
  balanced accuracy
  sensitivity
  specificity
  macro precision
  macro recall
  weighted F1
  MCC
"""

import os
import json
import argparse
from typing import Dict, List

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
    cfg,
    ALL_PD,
    prepare_pd_data,
    set_seed,
    SharedMelEncoder,
    PDClientModel,
    train_pd_local,
    weighted_average_state_dicts,
    write_summary_csv,
)


# ============================================================
# Metrics
# ============================================================

def binary_classification_metrics(y_true, y_pred) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    if y_true.size == 0:
        return {
            "acc": np.nan,
            "bal_acc": np.nan,
            "f1": np.nan,
            "weighted_f1": np.nan,
            "precision_macro": np.nan,
            "recall_macro": np.nan,
            "sensitivity": np.nan,
            "specificity": np.nan,
            "mcc": np.nan,
        }

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    sensitivity = tp / max(tp + fn, 1)
    specificity = tn / max(tn + fp, 1)

    return {
        "acc": float(accuracy_score(y_true, y_pred)),
        "bal_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "precision_macro": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "mcc": float(matthews_corrcoef(y_true, y_pred))
        if len(np.unique(y_true)) > 1 and len(np.unique(y_pred)) > 1
        else 0.0,
    }


@torch.no_grad()
def eval_pd_dl_full(model, dl, device) -> Dict[str, float]:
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

    out = binary_classification_metrics(ys, ps)
    out["loss"] = float(np.mean(losses)) if losses else np.nan
    return out


def _load_ts_for_full_metrics(root: str, base: str) -> np.ndarray:
    p = os.path.join(root, base + ".npy")
    arr = np.load(p)

    if arr.ndim == 3:
        T, F, C = arr.shape
        arr = arr.reshape(T, F * C)

    return arr.astype(np.float32)


@torch.no_grad()
def eval_pd_multicrop_full(
    model,
    paths: List[str],
    labels: np.ndarray,
    mel_root: str,
    device,
    max_len: int,
    n_crops: int = 3,
) -> Dict[str, float]:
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

    return binary_classification_metrics(ys, ps)


def add_prefixed_metrics(row: Dict, prefix: str, metrics: Dict[str, float]):
    for k, v in metrics.items():
        if k == "loss":
            row[f"{prefix}_loss"] = float(v)
        else:
            row[f"{prefix}_{k}"] = float(v)
    return row


def nan_personalization_fields() -> Dict[str, float]:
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
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--outdir", type=str, required=True)

    ap.add_argument("--split_manifest", required=True)
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    log_dir = os.path.join(args.outdir, "per_client_logs")
    os.makedirs(log_dir, exist_ok=True)

    with open(os.path.join(args.outdir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    _, split_sha256 = validate_split_manifest(args.split_manifest, args.pd_clients)
    set_seed(args.seed)
    device = torch.device(cfg.device)

    pd_clients = [c.strip().upper() for c in args.pd_clients]
    subset_str = "-".join(pd_clients)

    pd_pack, dataset_sizes, in_dim_mel, class_w, epochs_local = prepare_pd_data(
        pd_clients,
        seed=args.seed,
        split_manifest=args.split_manifest,
    )

    # FedPer: one global shared encoder + local private heads/adapters.
    global_shared = SharedMelEncoder(in_dim_mel).to(device)

    models = {
        cid: PDClientModel(in_dim_mel=in_dim_mel).to(device)
        for cid in pd_clients
    }

    for cid in pd_clients:
        models[cid].shared_mel.load_state_dict(global_shared.state_dict(), strict=True)

    logs = {cid: [] for cid in pd_clients}
    perf_hist = {cid: [] for cid in pd_clients}

    weights = np.array([dataset_sizes[cid] for cid in pd_clients], dtype=np.float64)
    weights = weights / weights.sum()

    best_pure = {}
    best_model_states = {}

    # ===================== Federated FedPer Training =====================
    for rd in range(1, int(args.rounds) + 1):
        global_sd = global_shared.state_dict()

        # Broadcast only shared encoder.
        for cid in pd_clients:
            models[cid].shared_mel.load_state_dict(global_sd, strict=True)

        # Local training: update shared + private locally.
        # Only shared encoder will be aggregated.
        for cid in pd_clients:
            models[cid], train_loss = train_pd_local(
                models[cid],
                pd_pack[cid]["dl_tr"],
                device,
                epochs=epochs_local[cid],
                lr_shared=cfg.lr_local,
                lr_private=cfg.lr_local * cfg.lr_private_factor,
                class_w=class_w[cid], gamma=adaptive_gamma(perf_hist[cid]),
                ref_shared_sd=None,
                mu_prox=0.0,
                update_shared=True,
                update_private=True,
                base_smoothing=cfg.base_smoothing,
                max_grad_norm=cfg.max_grad_norm,
            )

            val_m = eval_pd_dl_full(models[cid], pd_pack[cid]["dl_va"], device)


            row = {
                "round": int(rd),
                "train_loss": float(train_loss),
            }
            add_prefixed_metrics(row, "val", val_m)

            logs[cid].append(row)
            perf_hist[cid].append(row)

            pd.DataFrame(logs[cid]).to_csv(
                os.path.join(log_dir, f"{cid}.csv"),
                index=False,
            )

            if (cid not in best_pure) or (row["val_loss"] < best_pure[cid]["best_val_loss"]):
                best_model_states[cid] = {k: v.detach().cpu().clone() for k, v in models[cid].state_dict().items()}
                best_pure[cid] = {
                    "best_round": int(rd),

                    "best_val_loss": float(row["val_loss"]),
                    "best_val_acc": float(row["val_acc"]),
                    "best_val_f1": float(row["val_f1"]),
                    "best_val_bal_acc": float(row["val_bal_acc"]),
                    "best_val_sensitivity": float(row["val_sensitivity"]),
                    "best_val_specificity": float(row["val_specificity"]),
                    "best_val_precision_macro": float(row["val_precision_macro"]),
                    "best_val_recall_macro": float(row["val_recall_macro"]),
                    "best_val_weighted_f1": float(row["val_weighted_f1"]),
                    "best_val_mcc": float(row["val_mcc"]),

                }

        # Aggregate only shared encoder.
        shared_sds = [models[cid].shared_mel.state_dict() for cid in pd_clients]
        new_global_sd = weighted_average_state_dicts(shared_sds, weights)
        global_shared.load_state_dict(new_global_sd, strict=True)

        print(f"[Round {rd:03d}] done")

    # ===================== Unified Summary =====================
    rows = []

    for cid in pd_clients:
        best = best_pure.get(cid, {})
        models[cid].load_state_dict(best_model_states[cid], strict=True)
        final_test = eval_pd_multicrop_full(models[cid], pd_pack[cid]["te_paths"], pd_pack[cid]["y_te"], pd_pack[cid]["mel_te"], device, cfg.ts_max_len_mel)
        best.update({f"best_test_{k}": v for k, v in final_test.items()})

        row = {
            "method": "fedper_global_init",
            "run_dir": os.path.basename(args.outdir),
            "seed": int(args.seed),
            "rounds": int(args.rounds),
            "pd_clients": subset_str,
            "client": cid,

            "pure_best_round": int(best.get("best_round", -1)),

            "pure_best_val_loss": float(best.get("best_val_loss", np.nan)),
            "pure_best_val_acc": float(best.get("best_val_acc", np.nan)),
            "pure_best_val_f1": float(best.get("best_val_f1", np.nan)),
            "pure_best_val_bal_acc": float(best.get("best_val_bal_acc", np.nan)),
            "pure_best_val_sensitivity": float(best.get("best_val_sensitivity", np.nan)),
            "pure_best_val_specificity": float(best.get("best_val_specificity", np.nan)),
            "pure_best_val_precision_macro": float(best.get("best_val_precision_macro", np.nan)),
            "pure_best_val_recall_macro": float(best.get("best_val_recall_macro", np.nan)),
            "pure_best_val_weighted_f1": float(best.get("best_val_weighted_f1", np.nan)),
            "pure_best_val_mcc": float(best.get("best_val_mcc", np.nan)),

            "pure_best_test_acc": float(best.get("best_test_acc", np.nan)),
            "pure_best_test_f1": float(best.get("best_test_f1", np.nan)),
            "pure_best_test_bal_acc": float(best.get("best_test_bal_acc", np.nan)),
            "pure_best_test_sensitivity": float(best.get("best_test_sensitivity", np.nan)),
            "pure_best_test_specificity": float(best.get("best_test_specificity", np.nan)),
            "pure_best_test_precision_macro": float(best.get("best_test_precision_macro", np.nan)),
            "pure_best_test_recall_macro": float(best.get("best_test_recall_macro", np.nan)),
            "pure_best_test_weighted_f1": float(best.get("best_test_weighted_f1", np.nan)),
            "pure_best_test_mcc": float(best.get("best_test_mcc", np.nan)),

            # Backward-compatible aliases.
            "best_round": int(best.get("best_round", -1)),
            "best_val_loss": float(best.get("best_val_loss", np.nan)),
            "best_val_acc": float(best.get("best_val_acc", np.nan)),
            "best_val_f1": float(best.get("best_val_f1", np.nan)),
            "best_test_acc": float(best.get("best_test_acc", np.nan)),
            "best_test_f1": float(best.get("best_test_f1", np.nan)),
        }

        pers_fields, personalized_model = personalize_and_evaluate(
            models[cid], pd_pack[cid], class_w[cid], device,
            eval_pd_dl_full, eval_pd_multicrop_full, cfg.ts_max_len_mel)
        row.update(pers_fields)
        rows.append(row)

    write_summary_csv(args.outdir, rows)

    write_budget(args.outdir)
    write_split_provenance(args.outdir, args.split_manifest, split_sha256, pd_clients, args.seed)


if __name__ == "__main__":
    main()