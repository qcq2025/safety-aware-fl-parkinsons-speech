"""Shared objective matching the original Proposed implementation (detached focal modulation)."""
import json
from pathlib import Path
import torch
import torch.nn.functional as F

def adaptive_gamma(history):
    values=[float(h['val_f1']) for h in history[-5:]]
    if not values: return 0.0
    ema=values[0]
    for v in values[1:]: ema=.6*v+.4*ema
    return 2.0*max(0.,min(1.,(ema-.6)/.4))

def matched_loss(logits,y,weights,smoothing=.03,gamma=0.):
    if gamma <= 1e-6:
        return F.cross_entropy(logits,y,weight=weights,label_smoothing=smoothing)
    ce=F.cross_entropy(logits,y,weight=weights,label_smoothing=smoothing,reduction='none')
    with torch.no_grad(): pt=logits.softmax(1).gather(1,y[:,None]).squeeze(1)
    return ((1-pt).pow(gamma)*ce).mean()

COUNTS={'training':{'steps':0,'samples':0},'personalization':{'steps':0,'samples':0}}
def counted_step(opt,y,stage='training'):
    opt.step()
    COUNTS[stage]['steps']+=1
    COUNTS[stage]['samples']+=int(y.numel())
def write_budget(outdir):
    Path(outdir,'actual_training_budget.json').write_text(json.dumps(COUNTS,indent=2))
