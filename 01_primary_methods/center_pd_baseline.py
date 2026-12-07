#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
center_pd_baseline.py

Correct centralized PD baseline.

All selected PD clients' training data are pooled into one centralized training
set. One model is trained centrally and then evaluated separately on each client
so that the results are directly comparable with Local, FedAvg, FedPer, and
Proposed FL methods.

This version is compatible with your pd_fl_common.py where train_pd_local()
does NOT accept cid/perf_hist/use_focal keyword arguments. It uses train_one_epoch()
instead, the same way local_pd_baseline.py does.

Usage:
python3 center_pd_baseline.py \
  --pd_clients EN ZH ES IT CZ \
  --seed 42 \
  --epochs 100 \
  --outdir runs/all_methods_k5_seed42/center
"""

import os
import json
import argparse
import copy
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from revision_matched_loss import adaptive_gamma, matched_loss, counted_step, write_budget
from revision_personalization import personalize_and_evaluate
from torch.utils.data import ConcatDataset, DataLoader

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
    PDClientModel,
    train_one_epoch,
    eval_pd_multicrop,
)


def binary_metrics(y_true, y_pred) -> Dict[str, float]:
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
def eval_pd_dl_full(model, dl, device) -> Dict[str, float]:
    model.to(device).eval()
    ce = torch.nn.CrossEntropyLoss()

    y_true, y_pred, losses = [], [], []
    for X, L, y, _ in dl:
        X = X.to(device)
        L = L.to(device)
        y = y.to(device)

        logits = model(X, L)
        loss = ce(logits, y)

        losses.append(float(loss.item()))
        y_pred.extend(logits.argmax(1).detach().cpu().numpy().tolist())
        y_true.extend(y.detach().cpu().numpy().tolist())

    out = binary_metrics(y_true, y_pred)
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
def eval_pd_multicrop_full(model, paths, labels, mel_root, device, max_len, n_crops: int = 3) -> Dict[str, float]:
    """
    Full multicrop test evaluation.

    This function keeps y_true/y_pred, so it computes the same full metric set
    for test as eval_pd_dl_full computes for validation.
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

    return binary_metrics(ys, ps)


def make_center_class_weight(pd_pack: Dict, pd_clients: List[str]) -> torch.Tensor:
    ys = []
    for cid in pd_clients:
        ys.extend(np.asarray(pd_pack[cid]["y_tr"], dtype=int).tolist())

    ys = np.asarray(ys, dtype=int)
    classes, counts = np.unique(ys, return_counts=True)

    num_classes = 2
    total = float(counts.sum())
    weights = np.ones(num_classes, dtype=np.float32)

    for c, n in zip(classes, counts):
        weights[int(c)] = total / (num_classes * float(n))

    return torch.tensor(weights, dtype=torch.float32)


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
    set_seed(int(args.seed))
    device = torch.device(cfg.device)

    pd_clients = [c.strip().upper() for c in args.pd_clients]
    subset_str = "-".join(pd_clients)

    pd_pack, dataset_sizes, in_dim_mel, class_w, epochs_local = prepare_pd_data(
        pd_clients,
        seed=int(args.seed), split_manifest=args.split_manifest,
    )

    train_datasets = [pd_pack[cid]["dl_tr"].dataset for cid in pd_clients]
    center_train_ds = ConcatDataset(train_datasets)

    collate_fn = pd_pack[pd_clients[0]]["dl_tr"].collate_fn

    center_train_dl = DataLoader(
        center_train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=0,
    )

    model = PDClientModel(in_dim_mel=in_dim_mel).to(device)
    center_class_w = make_center_class_weight(pd_pack, pd_clients)

    opt = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.lr_local,
        weight_decay=cfg.weight_decay,
    )

    logs = {cid: [] for cid in pd_clients}
    perf_hist = {cid: [] for cid in pd_clients}

    best_center_val_loss = float("inf")
    best_state = None
    best_epoch = -1

    for ep in range(1, int(args.epochs) + 1):
        train_loss = train_one_epoch(
            model,
            center_train_dl,
            opt,
            center_class_w,
            device,
            cfg.base_smoothing,
            cfg.max_grad_norm,
            gamma=adaptive_gamma([{"val_f1": sum(perf_hist[c][i]["val_f1"] for c in pd_clients)/len(pd_clients)} for i in range(2, ep-1, 3)]),
        )

        center_val_losses = []
        center_val_f1s = []
        center_val_accs = []

        for cid in pd_clients:
            val_metrics = eval_pd_dl_full(model, pd_pack[cid]["dl_va"], device)

            center_val_losses.append(val_metrics["loss"])
            center_val_f1s.append(val_metrics["f1"])
            center_val_accs.append(val_metrics["acc"])

            row = {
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

            logs[cid].append(row)
            perf_hist[cid].append(row)

            pd.DataFrame(logs[cid]).to_csv(
                os.path.join(args.outdir, "per_client_logs", f"{cid}.csv"),
                index=False,
            )

        mean_center_val_loss = float(np.nanmean(center_val_losses))
        mean_center_val_f1 = float(np.nanmean(center_val_f1s))
        mean_center_val_acc = float(np.nanmean(center_val_accs))

        if mean_center_val_loss < best_center_val_loss - 1e-12:
            best_center_val_loss = mean_center_val_loss
            best_epoch = ep
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

        print(
            f"[Epoch {ep:03d}] "
            f"train_loss={train_loss:.4f} "
            f"mean_val_loss={mean_center_val_loss:.4f} "
            f"mean_val_acc={mean_center_val_acc:.3f} "
            f"mean_val_f1={mean_center_val_f1:.3f}"
        )

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()}, strict=True)

    rows = []

    for cid in pd_clients:
        hist = perf_hist[cid]
        best = hist[best_epoch - 1].copy() if hist else {}
        final_test = eval_pd_multicrop_full(model, pd_pack[cid]["te_paths"], pd_pack[cid]["y_te"], pd_pack[cid]["mel_te"], device, cfg.ts_max_len_mel)
        best.update({f"test_{k}": v for k, v in final_test.items()})

        row = {
            "method": "center",
            "run_dir": os.path.basename(args.outdir),
            "seed": int(args.seed),
            "rounds": int(args.epochs),
            "pd_clients": subset_str,
            "client": cid,

            "pure_best_round": int(best.get("round", -1)),
            "pure_best_epoch": int(best.get("epoch", -1)),
            "pure_best_train_loss": float(best.get("train_loss", np.nan)),

            "pure_best_val_loss": float(best.get("val_loss", np.nan)),
            "pure_best_val_acc": float(best.get("val_acc", np.nan)),
            "pure_best_val_f1": float(best.get("val_f1", np.nan)),
            "pure_best_val_bal_acc": float(best.get("val_bal_acc", np.nan)),
            "pure_best_val_sensitivity": float(best.get("val_sensitivity", np.nan)),
            "pure_best_val_specificity": float(best.get("val_specificity", np.nan)),
            "pure_best_val_precision_macro": float(best.get("val_precision_macro", np.nan)),
            "pure_best_val_recall_macro": float(best.get("val_recall_macro", np.nan)),
            "pure_best_val_weighted_f1": float(best.get("val_weighted_f1", np.nan)),
            "pure_best_val_mcc": float(best.get("val_mcc", np.nan)),

            "pure_best_test_acc": float(best.get("test_acc", np.nan)),
            "pure_best_test_f1": float(best.get("test_f1", np.nan)),
            "pure_best_test_bal_acc": float(best.get("test_bal_acc", np.nan)),
            "pure_best_test_sensitivity": float(best.get("test_sensitivity", np.nan)),
            "pure_best_test_specificity": float(best.get("test_specificity", np.nan)),
            "pure_best_test_precision_macro": float(best.get("test_precision_macro", np.nan)),
            "pure_best_test_recall_macro": float(best.get("test_recall_macro", np.nan)),
            "pure_best_test_weighted_f1": float(best.get("test_weighted_f1", np.nan)),
            "pure_best_test_mcc": float(best.get("test_mcc", np.nan)),
        }

        pers_fields, personalized_model = personalize_and_evaluate(
            model, pd_pack[cid], class_w[cid], device,
            eval_pd_dl_full, eval_pd_multicrop_full, cfg.ts_max_len_mel)
        row.update(pers_fields)
        rows.append(row)

    out_csv = os.path.join(args.outdir, "run_summary.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    print(f"[WRITE] {out_csv}")

    write_budget(args.outdir)
    write_split_provenance(args.outdir, args.split_manifest, split_sha256, pd_clients, args.seed)


if __name__ == "__main__":
    main()
