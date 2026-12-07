# Methods–code mapping and caveats

| Methods section | Source | Status |
|---|---|---|
| Participant-disjoint split | `common/pd_split_manifest.py` | Enforces active train/val/test disjointness, path equality; original manifest not included |
| BiLSTM shared encoder and private layers | `common/pd_fl_common.py`, variant trainers | Retained |
| Five-language 100×3 FL; 300 epoch local/central | `run_primary.py` and trainers | Retained |
| Adaptive focal, label smoothing, FedProx | `common/revision_matched_loss.py`, trainers | Retained |
| Soft/hard safety and weight EMA | `01_primary_methods/fed_proposed_exploratory_safety.py` | Retained |
| Roles, cosine donor weighting, 50:50 residual anchor | Proposed trainer | Retained |
| F checkpoint selection; G minimax | Proposed/ablation launcher mapping | Retained |
| Private L2-SP personalization | `common/revision_personalization.py`, trainers | Retained |
| Paired metrics/negative transfer | `06_evaluation/summarize_public_runs.py` | New portable adapter |
| Mixed effects 3000 bootstrap | `06_evaluation/paired_mixed_effects.py` | New independent reconstruction, **not verified identical to original paper P values** |
| Conditional recording-feature DP-SGD | `05_DP_SGD/dp_train.py` | Original core mechanisms retained, manifest path exposed |
| Demographics | `04_demographic_sensitivity/analyze.py` | Code retained; restricted auxiliary inputs absent |

**Within-run evaluation ordering:** Some original trainers record held-out *pre-personalization* checkpoint test scores after validation-based checkpoint selection and also record final *post-personalization* test scores. The public summarizer uses `pers_test_*` only. Within-run checkpoint selection does not consult test outcomes; however the broader development-stage choice of final configuration used test comparisons, as described in the manuscript.

**Statistical interpretation:** Five seeds sample training stochasticity on the same participants, not independent patient cohorts. Balanced random-intercept REML variance estimates may hit zero boundaries. Bootstrap p conventions can change adjusted p-values: original statistical script must be provided or this independent analysis must be numerically reconciled before exact replication claims.
