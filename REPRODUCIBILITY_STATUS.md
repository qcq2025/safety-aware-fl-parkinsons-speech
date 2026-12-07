# Public release verification status

As of 2026-12-05, the **source package** has been modified and tested without patient data.

### Verified here
- All Python files compile.
- Root launchers produce the expected historical algorithm flags for Proposed/F and minimax G.
- Self-contained implementations no longer contain the previous machine-specific `/media/qcq/` dataset root.
- New public reporting tools accept the launchers' directory and metric schemas and pass synthetic fixture tests.
- Five-seed paired differences, BH adjustment, and balanced random-intercept parametric bootstrap are implemented in an independent reconstruction tool.

### Not verified / missing for exact paper-level replication
- The original WAV recordings, log-Mel feature tensors, original manifest bytes and any access permissions.
- End-to-end nine-method/five-seed GPU training and post-training personalization with these assets.
- Original manuscript's mixed-effects/bootstrap implementation and RNG stream. New reconstruction must be compared against original signed results prior to claiming identical P values.
- Exact original library versions and hardware determinism; compatible package ranges are not an environment lockfile.
- Demographic input archives, verified metadata and participant-level prediction files; not distributable here.
- Full cross-release privacy composition, participant-level differential privacy, and formal certification of finite-precision Box–Muller sampling.
- Exact full-protocol recalculation of manuscript Tables 1–7 and figures from raw predictions.

Therefore this artifact is a more portable, auditable **release candidate**, not a certified complete numeric reproduction. Cite this disclosure with any public code release until the missing checks are complete.
