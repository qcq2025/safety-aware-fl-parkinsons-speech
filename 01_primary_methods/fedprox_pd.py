#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, json, argparse
import pandas as pd
import numpy as np
import torch
from revision_matched_loss import adaptive_gamma, matched_loss, counted_step, write_budget
from revision_personalization import personalize_and_evaluate

from pd_split_manifest import validate_split_manifest, write_split_provenance
from pd_fl_common import (
    cfg, ALL_PD, prepare_pd_data, set_seed, PDClientModel,
    train_pd_local, weighted_average_state_dicts
)

from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, confusion_matrix, precision_score, recall_score, matthews_corrcoef


def binary_classification_metrics(y_true, y_pred):
    """Return accuracy plus class-balance-aware metrics for binary PD/HC classification.

    Label convention used in these scripts: HC=0, PD=1.
    sensitivity = recall for PD class; specificity = recall for HC class.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    if y_true.size == 0:
        return {
            "acc": 0.0, "bal_acc": 0.0, "f1": 0.0, "weighted_f1": 0.0,
            "precision_macro": 0.0, "recall_macro": 0.0,
            "sensitivity": 0.0, "specificity": 0.0, "mcc": 0.0,
        }
    labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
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
def eval_pd_dl_full(model, dl, device):
    model.to(device).eval()
    ce = torch.nn.CrossEntropyLoss()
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


def _load_ts_local(root: str, base: str) -> np.ndarray:
    p = os.path.join(root, base + ".npy")
    arr = np.load(p)
    if arr.ndim == 3:
        T, F, C = arr.shape
        arr = arr.reshape(T, F * C)
    return arr.astype(np.float32)


@torch.no_grad()
def eval_pd_multicrop_full(model, paths, labels, mel_root, device, max_len: int, n_crops: int = 3):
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
        mel_arr = _load_ts_local(mel_root, base)
        mel_t = torch.from_numpy(mel_arr).float()
        crops = make_crops(mel_t, max_len)
        logits_agg = None
        for c in crops:
            L = torch.tensor([c.size(0)], dtype=torch.long, device=device)
            X = c.unsqueeze(0).to(device)
            logits = model(X, L)
            logits_agg = logits if logits_agg is None else logits_agg + logits
        logits_agg = logits_agg / len(crops)
        pred = int(logits_agg.argmax(1).item())
        ys.append(int(y))
        ps.append(pred)
    return binary_classification_metrics(ys, ps)


def add_prefixed_metrics(row, prefix, metrics):
    for k, v in metrics.items():
        if k == "loss":
            row[f"{prefix}_loss"] = float(v)
        else:
            row[f"{prefix}_{k}"] = float(v)
    return row

def fedprox_local(model, dl, device, epochs, lr, class_w, global_state, mu, gamma=0.):
    """FedProx: CE + mu/2 * ||w_local-w_global||_2^2, all trainable params."""
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    ref = {k: v.detach().clone().to(device) for k,v in global_state.items() if k in dict(model.named_parameters())}
    losses=[]
    for _ in range(int(epochs)):
        for X,L,y,_ in dl:
            X,L,y=X.to(device),L.to(device),y.to(device)
            opt.zero_grad()
            logits=model(X,L)
            loss=matched_loss(logits,y,class_w.to(device),cfg.base_smoothing,gamma)
            if mu:
                prox=sum((param-ref[name]).square().sum() for name,param in model.named_parameters())
                loss=loss+0.5*mu*prox
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),cfg.max_grad_norm)
            counted_step(opt,y)
            losses.append(float(loss.detach()))
    return model,float(np.mean(losses)) if losses else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pd_clients", nargs="+", required=True, choices=ALL_PD)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--outdir", type=str, required=True)
    ap.add_argument("--mu", type=float, default=1e-3)
    ap.add_argument("--split_manifest", required=True)
    args = ap.parse_args()
    if args.mu < 0: ap.error("--mu must be nonnegative")

    os.makedirs(args.outdir, exist_ok=True)
    os.makedirs(os.path.join(args.outdir, "per_client_logs"), exist_ok=True)
    with open(os.path.join(args.outdir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2)

    _, split_sha256 = validate_split_manifest(args.split_manifest, args.pd_clients)
    set_seed(args.seed)
    device = torch.device(cfg.device)
    pd_clients = [c.strip().upper() for c in args.pd_clients]
    pd_pack, dataset_sizes, in_dim_mel, class_w, epochs_local = prepare_pd_data(pd_clients, seed=args.seed, split_manifest=args.split_manifest)

    global_model = PDClientModel(in_dim_mel=in_dim_mel).to(device)
    models = {cid: PDClientModel(in_dim_mel=in_dim_mel).to(device) for cid in pd_clients}
    perf_hist = {cid: [] for cid in pd_clients}
    logs = {cid: [] for cid in pd_clients}
    w = np.array([dataset_sizes[c] for c in pd_clients], dtype=np.float64)
    w = w / w.sum()

    best_checkpoints = {}  # Validation-selected client models.
    for rd in range(1, int(args.rounds) + 1):
        gsd = global_model.state_dict()
        for cid in pd_clients:
            models[cid].load_state_dict(gsd, strict=True)

        for cid in pd_clients:
            models[cid], tr_loss = fedprox_local(models[cid], pd_pack[cid]["dl_tr"], device, epochs_local[cid], cfg.lr_local, class_w[cid], gsd, args.mu, adaptive_gamma(perf_hist[cid]))
            val_m = eval_pd_dl_full(models[cid], pd_pack[cid]["dl_va"], device)
            row = {"round": rd, "train_loss": float(tr_loss)}
            row.update({f"val_{k}": v for k, v in val_m.items()})
            perf_hist[cid].append(row)
            if cid not in best_checkpoints or row["val_loss"] < best_checkpoints[cid][0]:
                best_checkpoints[cid] = (row["val_loss"], {k: v.detach().cpu().clone() for k, v in models[cid].state_dict().items()})
            logs[cid].append(row)
            pd.DataFrame(logs[cid]).to_csv(os.path.join(args.outdir, "per_client_logs", f"{cid}.csv"), index=False)

        sd = weighted_average_state_dicts([models[c].state_dict() for c in pd_clients], w)
        global_model.load_state_dict(sd, strict=True)
        print(f"[Round {rd:03d}] done")

    rows = []
    for cid in pd_clients:
        best = min(perf_hist[cid], key=lambda x: x["val_loss"])
        models[cid].load_state_dict(best_checkpoints[cid][1], strict=True)
        final_test = eval_pd_multicrop_full(models[cid], pd_pack[cid]["te_paths"], pd_pack[cid]["y_te"], pd_pack[cid]["mel_te"], device, cfg.ts_max_len_mel)
        best.update({f"test_{k}": v for k, v in final_test.items()})
        summary_row = {
            "method": "fedprox",
            "run_dir": os.path.basename(args.outdir),
            "seed": int(args.seed),
            "rounds": int(args.rounds),
            "pd_clients": "-".join(pd_clients),
            "client": cid,
            "pure_best_round": best["round"],
            "pure_best_val_loss": best.get("val_loss", np.nan),
            "pure_best_val_acc": best.get("val_acc", np.nan),
            "pure_best_val_bal_acc": best.get("val_bal_acc", np.nan),
            "pure_best_val_f1": best.get("val_f1", np.nan),
            "pure_best_val_weighted_f1": best.get("val_weighted_f1", np.nan),
            "pure_best_val_precision_macro": best.get("val_precision_macro", np.nan),
            "pure_best_val_recall_macro": best.get("val_recall_macro", np.nan),
            "pure_best_val_sensitivity": best.get("val_sensitivity", np.nan),
            "pure_best_val_specificity": best.get("val_specificity", np.nan),
            "pure_best_val_mcc": best.get("val_mcc", np.nan),
            "pure_best_test_acc": best.get("test_acc", np.nan),
            "pure_best_test_bal_acc": best.get("test_bal_acc", np.nan),
            "pure_best_test_f1": best.get("test_f1", np.nan),
            "pure_best_test_weighted_f1": best.get("test_weighted_f1", np.nan),
            "pure_best_test_precision_macro": best.get("test_precision_macro", np.nan),
            "pure_best_test_recall_macro": best.get("test_recall_macro", np.nan),
            "pure_best_test_sensitivity": best.get("test_sensitivity", np.nan),
            "pure_best_test_specificity": best.get("test_specificity", np.nan),
            "pure_best_test_mcc": best.get("test_mcc", np.nan),
            "pers_val_acc": np.nan, "pers_val_bal_acc": np.nan, "pers_val_f1": np.nan,
            "pers_test_acc": np.nan, "pers_test_bal_acc": np.nan, "pers_test_f1": np.nan,
        }
        pers_fields, personalized_model = personalize_and_evaluate(
            models[cid], pd_pack[cid], class_w[cid], device,
            eval_pd_dl_full, eval_pd_multicrop_full, cfg.ts_max_len_mel)
        summary_row.update(pers_fields)
        rows.append(summary_row)
    pd.DataFrame(rows).to_csv(os.path.join(args.outdir, "run_summary.csv"), index=False)
    write_budget(args.outdir)
    write_split_provenance(args.outdir, args.split_manifest, split_sha256, pd_clients, args.seed)


if __name__ == "__main__":
    main()
