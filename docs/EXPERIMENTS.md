# Experiment records

One markdown file per evaluation or training campaign, under `docs/experiments/`.
The record is the durable, reviewable artifact; checkpoints, videos and raw logs
stay on the shared filesystems and are referenced by path.

## Conventions

- **Filename**: `YYYY-MM-DD-<run_id>-<step>.md`, e.g. `2026-10-23-libero-ecsd-steps50000.md`.
- **One record per checkpoint actually evaluated**, not per benchmark run: append
  new suites to the existing record instead of opening a new file.
- **Numbers come from logs, never from memory**: quote the line that produced
  them (suite name, trial count, rate), so the record can be re-audited.
- **Record the protocol, not just the score**: suite list, trials per task,
  seed, image size, action horizon, server precision, GPU. Scores without the
  protocol are not comparable across runs.
- **State what is known to be wrong** (degraded perturbations, benign tracebacks,
  partial suites). A record that hides caveats is worse than no record.
- **Machine paths are fine here**; `.env` stays gitignored. Paths that only exist
  on one host are marked as such.

## Template

```markdown
# <run_id> @ <step>

| field | value |
|---|---|
| date | |
| code | `<git commit>` |
| checkpoint | `<path>` |
| config | `configs/<file>.yaml` |
| train steps / GPUs / batch | |

## Protocol
## Results           (table per benchmark)
## Per-task detail
## Observations      (what surprised us, what is suspect)
## Reproduce         (exact commands)
## Artifacts         (local paths for logs / videos / weights)
```

## Index

| date | run | step | benchmark | headline | record |
|---|---|---|---|---|---|
| 2026-10-23 | `LIBERO_ecsd` | 50000 | LIBERO | 96.75% average (4 suites) | [2026-10-23-libero-ecsd-steps50000.md](experiments/2026-10-23-libero-ecsd-steps50000.md) |
| 2026-10-24 | `LIBERO_ecsd` | 50000 | LIBERO-plus | 74.31% pooled over 4 suites (10030 tasks) | same record |
| 2026-10-30 | `LIBERO_pi05_ecsd` | 30000 | LIBERO | 98.20% average (4 suites) | [2026-10-30-libero-pi05-ecsd-steps30000.md](experiments/2026-10-30-libero-pi05-ecsd-steps30000.md) |
| 2026-10-30 | `LIBERO_pi05_ecsd` | 30000 | LIBERO-plus | 86.84% pooled over 4 suites (10030 tasks) | [2026-10-30-libero-plus-pi05-ecsd-steps30000.md](experiments/2026-10-30-libero-plus-pi05-ecsd-steps30000.md) |
| 2026-11-03 | `LIBERO_pi05_ecsd_v2_visual` | 30000 | LIBERO-plus | 86.39% pooled (10030 tasks), -0.45 vs the hidden-state arm, McNemar p=0.072 | [2026-11-03-libero-plus-pi05-ecsd-v2-visual-steps30000.md](experiments/2026-11-03-libero-plus-pi05-ecsd-v2-visual-steps30000.md) |
| 2026-11-10 | `csd_ft_label` | 30000 | LIBERO-plus | **87.34%** pooled (10030 tasks), +2.68 vs `pfsd_w0`; certified-SD `label` arm | [2026-11-10-libero-plus-certified-sd.md](experiments/2026-11-10-libero-plus-certified-sd.md) |
| 2026-11-10 | `csd_ft_teacher` | 30000 | LIBERO-plus | 84.56% pooled, **-2.78 vs the `label` arm** (McNemar p<0.001): `v_T` cancels the certified-data gain | same record |
