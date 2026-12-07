"""Shared post-training head/adapter adaptation, matching ablation F's CE+L2-SP stage.
No test information enters optimization or checkpoint selection.
"""
import copy
import torch
from revision_matched_loss import adaptive_gamma, matched_loss, counted_step, write_budget
import torch.nn.functional as F

METRICS = ('acc','bal_acc','f1','weighted_f1','precision_macro','recall_macro','sensitivity','specificity','mcc')

def personalize_and_evaluate(model, pack, class_weights, device, val_fn, test_fn,
                             max_len=120, epochs=5, lr=5e-4, l2sp=1e-4,
                             smoothing=0.03, weight_decay=5e-4, clip=1.0):
    model = copy.deepcopy(model).to(device)
    for p in model.shared_mel.parameters():
        p.requires_grad_(False)
    params = list(model.adapter.parameters()) + list(model.head.parameters())
    for p in params:
        p.requires_grad_(True)
    initial = [p.detach().clone() for p in params]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    class_weights = class_weights.to(device)
    model.train()
    updates = 0
    samples = 0
    for _ in range(int(epochs)):
        for X, L, y, _ in pack['dl_tr']:
            X, L, y = X.to(device), L.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(X,L)
            loss = F.cross_entropy(logits, y, weight=class_weights, label_smoothing=smoothing)
            loss = loss + l2sp * sum((p - init).square().sum() for p, init in zip(params,initial))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip)
            counted_step(optimizer,y,"personalization")
            updates += 1
            samples += int(y.numel())
    val = val_fn(model, pack['dl_va'], device)
    test = test_fn(model, pack['te_paths'], pack['y_te'], pack['mel_te'], device, max_len)
    fields = {f'pers_val_{k}': float(val[k]) for k in METRICS}
    fields.update({f'pers_test_{k}': float(test[k]) for k in METRICS})
    fields['pers_val_loss'] = float(val['loss'])
    fields['personalization_optimizer_steps'] = updates
    fields['personalization_sample_exposures'] = samples
    return fields, model
