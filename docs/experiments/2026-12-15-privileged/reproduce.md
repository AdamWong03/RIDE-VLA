# Reproducing the frozen diagnostics

The original server-side working directory is `runs/privileged_20261215/` under the repository, outside version control. Logs, full per-query states, controller and RGB hashes, normalized predictions, commands, simulator times, measured robot states, contact flags, noise keys and terminal records stay there. A new run should use a fresh output directory. The result JSON appears only after the raw NumPy archive has been written. Restart a given command with the same settings to finish missing units. Do not mix checkouts, input contracts or instrumentation in one output directory.

## Recompute the main comparisons without GPUs

Run `python -m aefd.eval.privileged.verify_tables` for the published tables, including the completed primary language comparisons and object interventions. This snapshot has no complete second evaluation seed or extended language rollouts. The stopped rows are archived separately. The language text audit covers the inventory, while policy evaluation uses 320 IDs.

From the repository root run `python -m aefd.eval.privileged.verify_tables --core`. This reselects both sets of branches from E1 outcomes and durations, checks the corresponding E2 control durations and recomputes the primary paired, factorial and signal tables. For primary and reserve it also reconstructs the six E3 outcomes and durations from the command records, checks them against E2 and recomputes the paired estimates, task counts, clipping and movement distances. The script uses a temporary directory and compares the resulting bytes with the published CSVs. Use the pinned NumPy version and one BLAS thread for exact comparisons. This checks the aggregation and selection. Verifying the simulator histories and the policy itself requires the server assets.

It also checks that the camera decomposition on both splits and the primary timing controls reuse the E1 outcomes and step counts. It rebuilds the camera tables and E1 subgroups, including task-matched angle comparisons. Both E1 and E2 paired and factorial estimates are checked separately on the primary, reserve and pooled data. E2 also includes overlaps and matched contrasts. Pooled comparisons require all involved arms in every included block.

For E1 the `*_view_gap_change.csv` tables use all eight paired outcomes on the same ID. At each checkpoint calculate (SD clean − SD perturbed) − (FM clean − FM perturbed). Subtract the 20k contrast from the 30k contrast before resampling whole tasks. This exploratory comparison was added after seeing both time points. It describes two historical runs with different weights at the end of warmup.

The contact checks compare the original and switched outcomes and switch steps to E1. The CPU analysis reconstructs the decision ratio from the two saved squared distances and checks the resulting paired and rank tables for each split. Reconstructing the distances themselves and the adjacent forecast directions requires the probe arrays on the server.

## Environment

The original evaluation implementation is based on `a76410a`. The sample, pins and first version of the runner are in `951f1a2`. OpenPI is at `215abfb217dbac7d5f1273282331b9b1866c0479`. We used Python 3.11.15, PyTorch 2.7.1, NumPy 1.26.4, MuJoCo 2.3.7, robosuite 1.4.0, Transformers 4.53.2, scikit-image 0.26.0, Numba 0.61.2, OpenCV 4.11.0.86, Wand 0.7.2 and Pillow 11.2.1. Each local RTX A6000 served one replica per run, except for the two-replica movement transfer check. Simulations used CPU workers and EGL. The two GPUs and all workers shared a 60 GiB host-memory limit.

The local LIBERO-Plus working tree at `4976dc30028e805ff8094b55501d532c48fec182` includes two pre-existing compatibility edits. The registry passes `weights_only=False` when loading the trusted benchmark state files. The environment converts its BDDL path to a string before parsing the descriptor. Neither checkout was edited in this study.

| Local file under LIBERO-Plus | SHA-256 |
|---|---|
| `libero/libero/benchmark/task_classification.json` | `faa87cce3e3ba434da01df7c77523a391b5f2912e4774330b0aa1be5f6a999e6` |
| `libero/libero/benchmark/__init__.py` | `9b9d6632a559b8b46be301f3fb7a9b0e545e4cef2aeb7c8ff90842c0217f6493` |
| `libero/libero/envs/env_wrapper.py` | `adc9bf653ca38e06ad3e896884c2d52e115eddab501ae6ad8c54cb5c90ec9bed` |

[Weights and contracts](weights.json) pin the seven model files and the common action normalization. `VLA_RUNS` should contain the original directories `continuous_ema_k4_fm_s42` and `continuous_ema_continuous_ema`. The checkpoint and registry data are local assets. No model updates are needed. The commands below run from the repository root with the repository's root `.venv` and local tokenizer assets.

```bash
set -e
set -a
source .env
set +a
source .venv/bin/activate
export PLUS="$(realpath ../LIBERO-plus)"
export R="$PWD/runs/privileged_reproduction"
export J="$PWD/docs/experiments/2026-12-15-privileged"
export VLA_RUNS="$PWD/runs"
export VLA_RELEASED=/nfs/ofs-llm-ssd/models/openpi/pi05_libero_jax2pt
export PYTHONPATH="$PWD:$PLUS:$PWD/third_party/openpi/src" PYTHONHASHSEED=0
export PYTHONUNBUFFERED=1 JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMBA_NUM_THREADS=1 MAGICK_THREAD_LIMIT=1 NUMEXPR_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH="$R/config/libero_plus"
mkdir -p "$R/logs"
python - <<'PY'
import os
from types import SimpleNamespace
from aefd.eval.cluster import phase_env
phase_env(SimpleNamespace(out=os.environ["R"], libero_plus=os.environ["PLUS"]), "libero_plus")
PY
python -m aefd.eval.privileged.manifest "$PLUS" "$R/manifest.csv"
cmp "$R/manifest.csv" "$J/manifest.csv"
python -m aefd.eval.privileged.weights "$R/weights.json"
python - <<'PY'
import os, json
from pathlib import Path
def hashes(d):
    return {k: (v['sha256'], v['stats_sha256']) for k, v in
            json.loads((Path(os.environ[d])/'weights.json').read_text()).items()}
assert hashes('R') == hashes('J')
PY
cp "$J/weights.json" "$R/weights.json"
python -m aefd.eval.privileged.setup registry --root "$R" --manifest "$J/manifest.csv"
python -m aefd.eval.privileged.setup camera --root "$R" --manifest "$J/manifest.csv"
python -m aefd.eval.privileged.sensors
python -m aefd.eval.privileged.check --root "$R" --manifest "$J/manifest.csv"
```

The calibration and check commands also support `--rank i --parts n` across processes. The nominal simulator supplies only the fixed camera parameters and a validation image. During evaluation both images are taken in the *same* simulator's observation callback. At the end of the control step the camera's RGB is already 2 ms old. A fresh render then does not reproduce the original input. The callback restores the derived camera pose before the wrist sensor runs, checks live RGB after the swap, and checks physics, control and random streams. The sensor path applies the original perturbation to the raw image under an isolated key. The glass implementation preserves the benchmark's aliasing behavior.

## Episodes

```bash
function evaluate_frozen() {
    local gpu="$1" model="$2"
    shift 2
    python -m aefd.eval.privileged.run --gpu "$gpu" --model "$model" --root "$R" --docs "$J" "$@"
}
evaluate_frozen 0 fm30 --phase pilot_a
evaluate_frozen 1 fm30 --phase pilot_b
evaluate_frozen 1 fm30 --phase pilot_graph --graph
python -m aefd.eval.privileged.audit --root "$R" --docs "$J"
python -m aefd.eval.privileged.audit --root "$R" --docs "$J" --graph
evaluate_frozen 0 fm30 --views p c
evaluate_frozen 1 fm20 --views p c
python -m aefd.eval.privileged.check --root "$R" --manifest "$J/manifest.csv" --timing
for name in sd20 sd30 fm10 sd10 released
do
    evaluate_frozen 0 "$name" --views p c --workers 8 --graph
done
evaluate_frozen 1 fm30 --views text both --workers 8 --graph
evaluate_frozen 1 fm20 --views text both --workers 8 --graph
evaluate_frozen 1 fm30 --views early late --workers 8 --graph --query-rgb
```

The optional `--query-rgb` switch keeps the last RGB for the four observations between replans that the policy never receives. Sensor clocks, physical steps and the full pair of camera renders at each replan are unchanged. Before enabling it on later runs we replayed one full episode per subtype in both modes. Each reproduced all 296 replans in aggregate, including RGB, physical and controller states, and all terminal records. The timings of these nine replay pairs are 259.9 s with every render and 233.2 s with the switch. These times include contention with other jobs. The per-run cost file records which commands used this option.

These commands are shown serially. Separate models may run concurrently on different GPUs. The experiment uses a four-row policy batch with repeated padding. Every load checks reversal and padding. `--graph` optionally replays a fixed-shape CUDA graph, with the ten original time embeddings and masks computed by pi0.5. The initial noise, projected actions, vision and token embeddings are dynamic. Graph output must match the reference sampler exactly. The 10-step Euler grid, 10-action prediction and 5-action execution stay the same. No graph is needed to reproduce the method.

The E1 `p` and `c` conditions preserve benchmark text. Only the optional `text` (original image) and `both` (nominal image) remove the exact generated suffix. The optional `--split reserve` and `--seed 20261216` select separate evaluation blocks. The command `--views redraw redraw_c` compares original and cleaned inputs with just the action stream moved to the next evaluation seed. It preserves the initial state and sensor keys.

```bash
python -m aefd.eval.privileged.branches --root "$R" --docs "$J" --out "$R/branches.csv"
for name in fm30 released sd30 fm20 sd20
do
    views=(p c)
    if [[ "$name" == fm30 ]]
    then
        views+=(one delayed redraw redraw_c redraw_one redraw_delayed motion grip redraw_motion redraw_grip redraw_text redraw_both)
    elif [[ "$name" == fm20 ]]
    then
        views+=(redraw redraw_c)
    fi
    evaluate_frozen 0 "$name" --phase e2 --branches "$R/branches.csv" --views "${views[@]}" --workers 8 --graph
done
evaluate_frozen 0 fm30 --phase e2 --branches "$R/branches.csv" --views redraw_delta redraw_absolute \
    --workers 8 --graph --query-rgb
evaluate_frozen 1 fm30 --phase e2 --branches "$R/branches.csv" \
    --views redraw_flow_front redraw_flow_back redraw_flow_physical --workers 4 --graph --query-rgb
python -m aefd.eval.privileged.stages --root "$R" --docs "$J" --branches "$R/branches.csv"
python -m aefd.eval.privileged.stages --root "$R" --docs "$J" --branches "$R/branches.csv" --out "$R/stages.csv"
```

Replay starts from reset with the original commands. Every prior query must reproduce the physical and controller fingerprints, state, RNG, hashes of both views, wrist, robot measurements and absolute clock. Each FM30 perturbed control additionally checks all subsequent actions, contacts, terminal state and completion. Branching never resets the horizon or the replan counter. In the `one` condition only the initial query of the continuation sees the nominal view, for all ten Euler updates. In `delayed` the intervention starts at the following replan. The two fresh-action versions use the same switches. Collection validates the initial actions and the subsequent physical and controller state at the changeover.

## Tables and recomputation

Use `collect` on the server to verify every recorded trace and export a complete block. Name the columns for every intended arm explicitly. The first example uses the original eight-arm matrix. For the extended export include the additional arms below.

```bash
python -m aefd.eval.privileged.collect --root "$R" --docs "$J" --out "$R/primary.csv" \
    --cameras "$R/cameras.csv" --arms fm10_p sd10_p fm20_p sd20_p fm30_p sd30_p fm20_c fm30_c
python -m aefd.eval.privileged.collect --root "$R" --docs "$J" --out "$R/e2.csv" \
    --branches "$R/branches.csv" --arms fm30_p fm30_c fm30_one fm30_redraw fm30_redraw_c released_p released_c \
    sd30_p sd30_c fm30_delayed fm30_redraw_one fm30_redraw_delayed fm20_p fm20_c sd20_p sd20_c \
    fm30_motion fm30_grip fm30_redraw_motion fm30_redraw_grip fm30_redraw_text fm30_redraw_both \
    fm20_redraw fm20_redraw_c fm30_redraw_delta fm30_redraw_absolute \
    fm30_redraw_flow_front fm30_redraw_flow_back fm30_redraw_flow_physical
for name in fm30 released sd30 fm20 sd20
do
    CUDA_VISIBLE_DEVICES=0 python -m aefd.eval.privileged.fields --root "$R" --docs "$J" \
        --model "$name" --branches "$R/branches.csv" --draws 32
done
python -m aefd.eval.privileged.signals --root "$R" --results "$R/e2.csv" --models fm30 released sd30 fm20 sd20
python -m aefd.eval.privileged.utility --docs "$R"
python -m aefd.eval.privileged.factors --docs "$R" --study e2 --label e2 "$R/e2.csv"
```

Process FM30 first. For each other model the field probe also reads FM30's archived perturbed Euler coordinates. At those common coordinates it evaluates both candidate fields. `shared_path` keeps the same-view and view-change contributions separate, while `field_steps` measures the candidate's own perturbed path. The 32 paired independent draws per state share Gaussian initializations across models, but do not reuse the conditioned branch key.

For [the first decision](e2_first.csv), `utility` joins the original FM30 branches, the clean continuation events and the ten Euler probe rows by episode and branch index. It checks the time averages against the independently exported `field_mse`. The four motion and gripper columns give the median within each original/clean outcome cell in normalized squared velocity units. Only the display in [the report](response.md) multiplies them by 1,000. The event columns use commands issued before a replan or termination, with index zero meaning a difference on the very first step. The original and fresh clean-only cells in `e2_overlap.csv` are constructed separately.

The `stats` command works with exported outcomes and NumPy alone. It accepts multiple E1 blocks, checks for missing IDs or duplicate evaluations, and uses the intersection of arms. E1 weights every row by the number of population IDs divided by the number of observations in its suite × task × track cell. Each of 20,000 bootstrap resamples redraws tasks within suite and keeps their variants and repeats together. E2 uses unweighted, pooled task clusters on the selected outcomes separately. A missing conditioning denominator is left blank. Conditional intervals omit resamples with zero denominator. Few discordant tasks can make these intervals unstable or degenerate.

```bash
python -m aefd.eval.privileged.stats --docs "$J" --label e1 "$J/e1.csv"
python -m aefd.eval.privileged.stats --docs "$J" --label e2 --branches "$J/e2.csv"
```

For the extended comparison, use only the two disjoint sets of IDs under seed 20261215. All pooled estimates below use that seed.

```bash
core=(fm20_p fm20_c fm30_p fm30_c sd20_p sd20_c sd30_p sd30_c)
for name in fm20 fm30 sd20 sd30
do
    evaluate_frozen 0 "$name" --views p c --workers 8 --graph --query-rgb --split reserve
done
evaluate_frozen 0 fm30 --views late --workers 8 --graph --query-rgb --split reserve
evaluate_frozen 0 fm30 --views text both --workers 8 --graph --query-rgb --split reserve
evaluate_frozen 1 fm20 --views text both --workers 8 --graph --query-rgb --split reserve
python -m aefd.eval.privileged.collect --root "$R" --docs "$J" --out "$R/e1.csv" --cameras "$R/cameras.csv" \
    --arms fm10_p sd10_p fm20_p sd20_p fm30_p sd30_p fm10_c sd10_c fm20_c sd20_c fm30_c sd30_c \
    released_p released_c fm30_text fm30_both fm30_late fm20_text fm20_both
python -m aefd.eval.privileged.collect --root "$R" --docs "$J" --out "$R/e1_reserve.csv" \
    --arms "${core[@]}" fm30_late fm30_text fm30_both fm20_text fm20_both --split reserve --cameras "$R/cameras_reserve.csv"
python -m aefd.eval.privileged.stats --docs "$R" --label e1 "$R/e1.csv"
python -m aefd.eval.privileged.stats --docs "$R" --label e1_reserve "$R/e1_reserve.csv"
python -m aefd.eval.privileged.stats --docs "$R" --label expanded "$R/e1.csv" "$R/e1_reserve.csv"
python -m aefd.eval.privileged.factors --docs "$R" --label e1 "$R/e1.csv"
python -m aefd.eval.privileged.factors --docs "$R" --label expanded "$R/e1.csv" "$R/e1_reserve.csv"
python -m aefd.eval.privileged.factors --docs "$R" --label e1_reserve "$R/e1_reserve.csv"
```

For the original server's E1 reserve run add `--start-replay "$R/technical/SD30start" "$R/technical/FM30textstart" "$R/technical/SD20start"` to its collection command. Three starts on one ID had a different wrist hash from the FM30 native control. The original files were kept untouched. Repeat the affected conditions in separate output roots with the same seed. The collector keeps the first exact start per view and records all versions. The check allows changes in wrist pixels and the associated policy images only. It rejects a new front camera frame, altered physics, controller, clock or random stream. The original outcome has no role in selection. Omit the flag for a new run with all starts already identical.

```bash
replay_reserve_start() {
    local W="$R/technical/$1" gpu="$2" model="$3" uid="$4"
    shift 4
    mkdir -p "$W/docs"
    for item in calibration catalog.json load.lock
    do
        ln -s "$(realpath "$R/$item")" "$W/$item"
    done
    cp "$J/weights.json" "$W/docs/"
    awk -F, -v uid="$uid" 'NR == 1 || $5 ~ ("^(" uid ")$")' "$J/manifest.csv" > "$W/docs/manifest.csv"
    python -m aefd.eval.privileged.run --root "$W" --docs "$W/docs" --gpu "$gpu" --model "$model" \
        --split reserve --seed 20261215 --views "$@" --workers 1 --graph
}
replay_reserve_start SD30start 1 sd30 libero_goal-0817 p c
replay_reserve_start FM30textstart 0 fm30 libero_goal-0817 text
replay_reserve_start SD20start 1 sd20 libero_goal-0817 p c
replay_reserve_start Late1 0 fm30 libero_goal-1006 late
replay_reserve_start Late2 0 fm30 libero_spatial-0870 late
replay_reserve_start Late3 0 fm30 'libero_goal-0974|libero_spatial-0719' late
replay_reserve_start Late4 0 fm30 libero_spatial-0719 late
```

The last four commands repeat late-switch prefixes. On this host add `--late-replay "$R"/technical/Late{1,2,3,4}` to the E1 reserve collection, alongside the two start roots. The original perturbed history remains fixed. The collector verifies both the first wrist discrepancy and the selected control through the switch. See [the paired attempts](e1_reserve_late_replay.csv). Use the same chronological late roots for the contact probe below, leaving both options out when a fresh run matches the original prefix.

The goal intervention has its own manifest. The nominal simulator is created from each scene's BDDL, using that task's unmodified recorded state. The original task predicate is evaluated as usual and checked against the all-item monitor on every step.

```bash
python -m aefd.eval.privileged.objects --docs "$R" --root "$R" --plain ../LIBERO --plus "$PLUS"
cmp "$R/objects.csv" "$J/objects.csv"
for name in fm30 sd30 released
do
    evaluate_frozen 0 "$name" --phase object_matrix --seed 20261215 --workers 8 --graph
done
evaluate_frozen 0 fm30 --phase vacancy --seed 20261215 --workers 8 --graph
```

The additional physical comparisons use the original demonstrations under `$DATASET/hdf5/libero_object_no_noops` and the paired-cache manifest. The local plain LIBERO checkout was `8f1084e3132a39270c3a13ebe37270a43ece2a01`. For each HDF5 trajectory read the first recorded state. The paired subset is the complement of the explicitly unmatched demos in the manifest. Verify the count against the number of recorded pairs. The per-task target regions are read directly from BDDL. No images or new training pairs are built.

```bash
export DATASET=/nfs/ofs-llm-ssd/user/shengrenren_i/data/libero/libero
python -m aefd.eval.privileged.support --root "$R" --docs "$R" --data "$DATASET"
python -m aefd.eval.privileged.language --root "$R" --docs "$R"
cmp "$R/layout.csv" "$J/layout.csv"
cmp "$R/language.csv" "$J/language.csv"
cmp "$R/object_regions.csv" "$J/object_regions.csv"
python -m aefd.eval.privileged.movement --root "$R" --docs "$J" --models fm30 sd30 released \
    --seeds 20261215 --out "$R"
python -m aefd.eval.privileged.movement --root "$R" --docs "$J" --models fm30 \
    --seeds 20261215 --out "$R" --vacancy
python -m aefd.eval.privileged.goal_stats --docs "$R"
```

For the position exchanges, archived arm joints go into a separate MuJoCo kinematic model. A forward position call there recovers the end-effector site at replan boundaries. This offline model has no role in policy observations or replay. Project the difference in the two requested reaches on the original object axis as specified in [the protocol](protocol.md).

Use `--phase language` for the additional language results. The scene stays unchanged. In `p` use the official prompt. In `c` use the canonical prompt, an intervention on task text. The ID table, camera calibration, original state and benchmark success rule still determine the environment.

The closed-vocabulary comparison uses the 40 canonical strings and 155 rewrites in `data/paraphrases_libero_v1.json` (SHA-256 `38c428e5d6ad575c861ee2557973f99d8dbc6eee8e6d9bcba2ea8755297bd917`). Retrieval takes deduplicated, sorted strings and records the SHA-256 of the prompt. Only after fixing the predictions does `score` join the labels. The FM30 text-only probe uses OpenPI tokenization, a bidirectional language prefix with no cameras, and the mean final hidden representation. The external GTE probe uses a single query instruction (in `retrieval.py`), unprefixed documents, bidirectional attention and last-token pooling. Load local weights in bfloat16 with the built-in Transformers Qwen2 model and an explicit padding mask. The language model head is unused. No checkpoint code or online API is needed. The retrieved condition executes the canonical rollout once if the prompt matches exactly and separately simulates all other predictions. The outcome table marks such reuse.

```bash
export GTE=/nfs/ofs-llm-ssd/models/embedding/Alibaba-NLP/gte-Qwen1.5-7B-instruct
export JUDGE=/nfs/ofs-llm-ssd/models/Qwen/Qwen2.5-7B-Instruct
for probe in jaccard fm30 gte choice score
do
    CUDA_VISIBLE_DEVICES=1 python -m aefd.eval.privileged.retrieval --root "$R" --docs "$R" \
        --method "$probe" --gte "$GTE" --judge "$JUDGE"
done
cmp "$J/gte.json" "$R/gte.json"
cmp "$J/judge.json" "$R/judge.json"
cmp "$J/retrieval.csv" "$R/retrieval.csv"
python -m aefd.eval.privileged.history --plus "$PLUS" --docs "$R" --out "$R/history.csv"
cmp "$J/history.csv" "$R/history.csv"
evaluate_frozen 0 fm30 --phase language --split primary --views p c retrieved choice --workers 8 --graph --query-rgb
evaluate_frozen 1 sd30 --phase language --split primary --views p c choice --workers 8 --graph --query-rgb
python -m aefd.eval.privileged.collect --study language --split primary --docs "$J" --root "$R" \
    --out "$R/language_outcomes.csv" --arms fm30_p fm30_c fm30_retrieved fm30_choice sd30_p sd30_c sd30_choice
python -m aefd.eval.privileged.stats --study language --docs "$R" --label language "$R/language_outcomes.csv"
python -m aefd.eval.privileged.factors --study language --docs "$R" --label language_outcomes "$R/language_outcomes.csv"
```

The two-way choice reads only the prompt and the top two distinct tasks from GTE. It compares A and B with Qwen2.5-7B-Instruct under both permutations, averages the signed logit margins after undoing the permutation and breaks exact ties in favor of the initial leader. Prompt templates, token checks and extraction are in `retrieval.py`. Each externally selected prompt is scored on the original task, even when the retrieved name differs. The last 586 language IDs were appended in a separate block, preserving the first 951 IDs, their order and all precomputed text predictions.

GTE uses a terminal EOS token, as specified in its local tokenizer configuration. The generic Qwen tokenizer alone did not add this token in our environment. An initial text probe missing EOS was discarded before any language policy rollout. The corrected loader terminates the sequence explicitly and checks the four numerical scores in the checkpoint's README. The measured scores were `[[69.944, 8.316], [14.702, 77.694]]` against `[[70.007, 8.185], [14.624, 77.714]]`. The reference arguments are parsed from string literals, with no execution of checkpoint code.

## Camera support and relative orientation

The camera audit reads scalar specifications and lengths from every file in the paired manifests. It includes camera changes within compound perturbations. Only the percentiles are weighted by the number of frames in each variant. These are offline metadata, which exclude the separate online appearance transforms. Run the camera check after the primary FM30 `p` episodes. It verifies both images and the physical history at reset and after an executed chunk, then checks the distance-only null intervention.

```bash
python -m aefd.eval.privileged.geometry --data "$DATASET" --out "$R/camera_support.csv"
cmp "$J/camera_support.csv" "$R/camera_support.csv"
python -m aefd.eval.privileged.check --root "$R" --manifest "$J/manifest.csv" --geometry
for split in primary reserve
do
    evaluate_frozen 0 fm30 --split "$split" --views swing twist --workers 8 --graph --query-rgb
done
```

On the original host, two primary identities differed from the existing C runs and one reserve identity differed from P at the wrist sensor. Keep those runs and reproduce only the affected conditions in separate directories. Omit this step and leave the replay array empty if identities already match.

```bash
replay_camera_identity() {
    local W="$R/technical/$1" split="$2" view="$3" ids="$4"
    mkdir -p "$W/docs"
    for item in calibration catalog.json load.lock
    do
        ln -s "$(realpath "$R/$item")" "$W/$item"
    done
    cp "$J/weights.json" "$W/docs/"
    awk -F, -v ids="$ids" 'NR == 1 || $5 ~ ("^(" ids ")$")' "$J/manifest.csv" > "$W/docs/manifest.csv"
    python -m aefd.eval.privileged.run --root "$W" --docs "$W/docs" --gpu 0 --model fm30 \
        --split "$split" --seed 20261215 --views "$view" --workers 1 --graph
}
replay_camera_identity G0null primary twist 'libero_10-0738|libero_goal-0988'
replay_camera_identity G1null reserve swing 'libero_goal-1066'
```

Collect after the ordinary P and C controls are available. The collector checks the unchanged prefix through the first wrist discrepancy and requires a full identity match. Pass repeat roots in acquisition order. In a fresh run supply only roots for the actual mismatches in that run.

```bash
for split in primary reserve
do
    name=geometry
    replay=()
    if [[ "$split" == primary ]]
    then
        replay=(--null-replay "$R/technical/G0null")
    else
        name=geometry_reserve
        replay=(--null-replay "$R/technical/G1null")
    fi
    python -m aefd.eval.privileged.collect --camera-only --docs "$J" --root "$R" \
        --split "$split" --out "$R/$name.csv" --arms fm30_p fm30_c fm30_swing fm30_twist "${replay[@]}"
    python -m aefd.eval.privileged.stats --camera-only --docs "$R" --label "geometry_$split" "$R/$name.csv"
    python -m aefd.eval.privileged.factors --study geometry --docs "$R" --label "geometry_$split" "$R/$name.csv"
done
python -m aefd.eval.privileged.stats --camera-only --docs "$R" --label geometry \
    "$R/geometry.csv" "$R/geometry_reserve.csv"
python -m aefd.eval.privileged.factors --study geometry --docs "$R" --label geometry \
    "$R/geometry.csv" "$R/geometry_reserve.csv"
```

## Clocks and support in demonstrations

The archive contains different clocks. The first numeric comparison uses the seven arm joints and both gripper joints without interpolation. Every usable paired demo contributes all transitions except the unavailable last next state. For the pixel audit take the first file listed per task and require a unique HDF5 match by all seven action coordinates. Compare the JPEG-decoded nominal pair branch with the HDF5 recording and, separately, with the action-matched LeRobot video. Use area resizing to 128², remove the training video's 180° rotation, and report mean absolute pixel error at each offset. The offset convention is `cache[t+k] − recording[t]`. Both full-interior and high-motion subsets exclude two frames at each end.

```bash
python -m aefd.eval.privileged.clocks --data "$DATASET" --out "$R"
python -m aefd.eval.privileged.transitions --data "$DATASET" --clock "$R/joint_clock.csv" \
    --out "$R/transition_clock.csv"
python -m aefd.eval.privileged.occupancy --data "$DATASET" --root "$R" --docs "$J" \
    --branches "$J/branches.csv" --out "$R"
python -m aefd.eval.privileged.occupancy --data "$DATASET" --root "$R" --docs "$J" \
    --arm fm30_p --split primary --out "$R"
python -m aefd.eval.privileged.profiles --root "$R" --docs "$R" --split primary
```

For each of the 40 action sequences choose the interior time with the largest minimum Euclidean difference in the six arm controls to its two neighbors. Exclude gripper switches. Initialize three separate controllers identically at the designated state and compare one step with the previous, current or following command to the stored next arm configuration and velocity. The histories of the original demonstration controllers were not recorded. Treat these residuals as an offset check only. Full E2 replay uses the complete action history.

For the distance comparison, verify joint names, order and vector sizes against each HDF5 model. Use the flattened states of the paired demonstrations. Independently recompute the grasp site in the same kinematic model for both demonstrations and policy trajectories. Compare the finger aperture and site position (`hand`), add positions of all object arguments of the in/on placement goals (`absolute`), or compare the aperture and the positions of these objects relative to the hand (`relative`). The last two are only defined for goals involving movable free bodies. For each metric minimize over all eligible demonstration frames the maximum of the scalar aperture error and the Euclidean errors of the selected 3D vectors. Each candidate frame supplies all coordinates simultaneously.

Compute reference percentiles at every fifth demonstration frame, excluding the entire query demonstration from its own search. The actual policy states have one more reference episode available. The distance ignores orientation, velocities, obstacles, and non-placement conditions such as a microwave door. The nearest demonstration action is never treated as a label. Repeat the final two commands with `--split reserve` for the disjoint check. The published landmark tables retain the percentiles and the success outcomes. The server retains every measured distance. `matched_times.csv` uses the successful trajectory's two selected decision times for both histories and also gives the event-aligned contact check.

In the four-condition tables the columns follow `00 10 01 11`. For example, with clean input now (A) and later (B), the order is `p one delayed c`. The interaction is `Y11 − Y01 − Y10 + Y00`. For checkpoint and input the order is `FM_p SD_p FM_c SD_c`. Whole-task resampling always preserves the four-way pairings. In the field tables, `mass` reports the fraction of the specified squared error accounted for by wins and losses, its dependence on a single state or task, and the signed difference when each task is omitted in turn. All these fractions are dimensionless and are conditional on E2 selection.

The independent gripper check reads every paired HDF5 episode. Select openings and closings with four previous commands of the old sign and at least five commands of the new sign, with an observed next state for each. Measure changes of separation in the new commanded direction on each physical interval. For example interval 0 runs from `states[t]` to `states[t+1]` and the sign first changes at `actions[t]`. These are event counts, with repeated contributions from tasks and demonstrations.

```bash
python -m aefd.eval.privileged.clocks --data "$DATASET" --events --out "$R"
```

## Reusing the earlier frozen outputs

The previous study's [summary](../2026-12-15-distillation-diagnosis.md) describes the stored arrays. These commands only perform arithmetic on them. The first command requires the original local files, including the run's normalization statistics. For each pair it checks the earlier observation and draw identifiers. The second uses the new E2 fields. Beforehand, `signals` verifies every available predicted chunk and its unnormalized command against the corresponding closed-loop recording, including fields measured before the continuations.

```bash
python -m aefd.eval.privileged.transfer --previous "$VLA_RUNS/diagnosis_sd_20261215" --docs "$R"
python -m aefd.eval.privileged.transfer --root "$R" --docs "$R"
```

For outputs on matched observations and matched noise, call the first policy's perturbed and clean predictions P and C, and the second policy's Q and D. Define the two displacements A = Q − P and B = D − C. Their common and differential parts are M = (A+B)/2 and V = (A−B)/2. The `common` fraction is the ratio of mean squared M to mean squared M plus mean squared V. The reduction in view disagreement decomposes exactly into the inner products of (C−P)+(D−Q) with A and with −B. These amounts are signed and can exceed 100% of a net change.

On an original demonstration only, with matching target Y, the additional squared error on perturbed input is the inner product of Q+P−2Y with M plus that with V. This assigns the cross term symmetrically. The `risk` denominator is P's error and `delta_clean` uses that same denominator. On E2 states there is no such label. For `fm_path`, every model sees the FM30 perturbed Euler coordinates. `normalized` and `command` use the 32 paired samples from each model on its own paths. For `demo_action`, the 4,096 earlier rows use the single draw available in both views. `demo_action_prefix` restricts to the 2,048 velocity-study rows. `demo_command` undoes the action scaling, including scale differences between channels. The common offset cancels. The original two-draw study has a second draw only on the perturbed input. Resample the observed base tasks as whole clusters. Neither these algebraic allocations nor velocities measure the optimizer update.

## Full inventory of viewing directions

Compute extrinsics from each registered camera string using the task's own BDDL domain constructor and the benchmark's camera function. Compare with live positions and rotations to absolute tolerance 1e-9. The original sample of 714 rows remains byte-identical, with the separate [edge sample](edge_manifest.csv) appended in the working copy only. The SHA-256 of that combined manifest is `6a52ddb20504b2d1f8262baae47731a4bb99161fc45fb2b2b06675eecb2dbc53`. In [the census](census.csv) the split name `rest` denotes every camera outside the original sample, whether it was used for this follow-up or not.

```bash
mkdir -p "$R/outer"
python -m aefd.eval.privileged.census --manifest "$J/manifest.csv" --cameras "$R/cameras.csv" \
    --out "$R/outer/census.csv" --extended-manifest "$R/outer/manifest.csv"
python -m aefd.eval.privileged.census --manifest "$J/manifest.csv" --out "$R/census.csv" \
    --cameras "$R/cameras.csv" "$R/cameras_reserve.csv"
cmp "$R/outer/census.csv" "$R/census.csv"
```

### Replay exception

In the first post-chunk check, one of 272 pairs disagreed on a wrist image at the **next** decision (libero_goal-0725 at branch 20, fresh clean versus fresh first-only). The decision at branch 20, first predicted chunks, physical and controller states, time, RNG, measured states, contacts and the raw clean front image at the next query agreed. Both attempts timed out. At replan 14 of another standalone prefix replay the wrist hash also varied once. That attempt failed validation and was dropped. The renderer failure was intermittent. There is no established cause.

We retained both initial runs under `$R/technical/wrist_original` and re-evaluated **both** members with all-step rendering and one worker in separate invocations. Both timed out again. The first-only continuation was identical throughout. The clean continuation diverged after the previously mismatching image. Use the matched pair for aggregation, keeping the [check records](wrist_check.csv) and both costs. All 272 post-chunk checks now pass. No baseline or label was changed to force agreement. In a separate [eight-repeat check](pixel_replay.csv), all 176 queried images agreed for both modes through the first new decision.

```bash
python -m aefd.eval.privileged.pixels --root "$R" --docs "$J" --uid libero_goal-0725 \
    --branch 20 --repeats 8 --out "$R/pixel_replay.csv"
```

### Timing controls and wrist pixels

The four-arm timing comparison uses a separate table. The primary E1 table retains the original all-clean results and does not use the early arm. First try the timing collection below without the optional `--timing-replay` argument. If all switches pass, no extra rollouts are needed. On this server five early switches failed. Use their **original** controls for the physical replay check. The run order for each ID is full, query only, query only, full. The difference columns in [early_pixels.csv](early_pixels.csv) compare RGB against that ID's first run at the same query. The two match flags refer to the original all-clean and early images.

```bash
ids=(libero_spatial-0884 libero_goal-1788 libero_spatial-1698 libero_spatial-1627 libero_goal-1018)
python -m aefd.eval.privileged.pixels --root "$R" --docs "$J" --uid "${ids[@]}" \
    --early --repeats 4 --out "$R/early_pixels.csv"
export W="$R/technical/early_all"
mkdir -p "$W/docs"
ln -s "$R/catalog.json" "$R/calibration" "$R/load.lock" "$W/"
ln -s "$J/weights.json" "$W/docs/"
awk -F, 'NR==1 || $5 ~ /^(libero_spatial-0884|libero_goal-1788|libero_spatial-1698|libero_spatial-1627|libero_goal-1018)$/' \
    "$J/manifest.csv" >"$W/docs/manifest.csv"
python -m aefd.eval.privileged.run --root "$W" --docs "$W/docs" --gpu 0 --model fm30 \
    --views early c --workers 1 --graph
# The remaining mismatch on this server required a second pair.
W2="$R/technical/early_allB"
mkdir -p "$W2/docs"
ln -s "$R/catalog.json" "$R/calibration" "$R/load.lock" "$W2/"
ln -s "$J/weights.json" "$W2/docs/"
awk -F, 'NR==1 || $5=="libero_goal-1788"' "$J/manifest.csv" >"$W2/docs/manifest.csv"
python -m aefd.eval.privileged.run --root "$W2" --docs "$W2/docs" --gpu 0 --model fm30 \
    --views early c --workers 1 --graph
python -m aefd.eval.privileged.collect --root "$R" --docs "$J" --out "$R/timing.csv" \
    --arms fm30_p fm30_c fm30_early fm30_late --timing-replay "$W" "$W2"
python -m aefd.eval.privileged.stats --docs "$R" --label timing "$R/timing.csv"
python -m aefd.eval.privileged.factors --docs "$R" --label timing "$R/timing.csv"
```

The affected IDs can vary on another machine. Repeat both arms only for the IDs with a verified wrist difference and no prior state or action discrepancy. See [the selection order](protocol.md#contact-timing-replay-audit) and [the records for all attempts](switch_replay.csv). The collector has no fallback for an unmatched switch. Its replay flag is restricted to the four-arm timing comparison. The E2 source episodes and branch selection always use the original FM30 perturbed runs.

### Descriptive subgroups

Use raw, equal-weight counts within each subgroup. The separate primary/expanded success tables keep the original population weights. In the angle contrasts, for every base task represented on both sides of 45° compare the mean clean gain above and below the cutoff. Average these differences with equal task weights. Also restrict to orbits, excluding the distance-only and in-place rotations. Small groups can have degenerate empirical bootstrap distributions. These comparisons are exploratory. The task resampling interval for a complete inventory describes sensitivity to the task mix. It cannot describe randomness in unobserved policy draws.

```bash
python -m aefd.eval.privileged.groups --docs "$J" --study e1 --out "$R/e1_groups.csv" \
    "$R/e1.csv" "$R/e1_reserve.csv"
python -m aefd.eval.privileged.groups --docs "$J" --study geometry --out "$R/geometry_groups.csv" \
    "$R/geometry.csv" "$R/geometry_reserve.csv"
```


For `e1_groups_angles.csv`, `view=c-p` measures the effect of the nominal front camera within each policy. For `model=sd30-fm30`, subtract the two policy means at fixed input (`p` or `c`) or subtract their respective camera gains (`c-p`). Apply all subtractions to the same tasks within each range before taking high minus low and resampling. The analogous 20k rows use the same convention.

### Additional continuation sample

```bash
python -m aefd.eval.privileged.branches --root "$R" --docs "$J" --split reserve --out "$R/branches_reserve.csv"
evaluate_frozen 1 fm30 --phase e2 --branches "$R/branches_reserve.csv" --split reserve --workers 8 --graph --query-rgb \
    --views p c one delayed redraw redraw_c redraw_one redraw_delayed redraw_text redraw_both redraw_motion redraw_grip
for name in fm20 released
do
    evaluate_frozen 0 "$name" --phase e2 --branches "$R/branches_reserve.csv" --split reserve \
        --workers 8 --graph --query-rgb --views redraw redraw_c
done
evaluate_frozen 0 fm30 --phase e2 --branches "$R/branches_reserve.csv" --split reserve \
    --workers 8 --graph --query-rgb --views redraw_delta redraw_absolute
python -m aefd.eval.privileged.collect --root "$R" --docs "$J" --out "$R/e2_reserve.csv" \
    --branches "$R/branches_reserve.csv" --split reserve --arms fm30_p fm30_c fm30_one fm30_delayed \
    fm30_redraw fm30_redraw_c fm30_redraw_one fm30_redraw_delayed \
    fm30_redraw_text fm30_redraw_both fm30_redraw_motion fm30_redraw_grip fm30_redraw_delta fm30_redraw_absolute \
    fm20_redraw fm20_redraw_c released_redraw released_redraw_c
python -m aefd.eval.privileged.stats --docs "$R" --label e2_reserve --branches "$R/e2_reserve.csv"
python -m aefd.eval.privileged.factors --docs "$R" --label e2_reserve --study e2 "$R/e2_reserve.csv"
python -m aefd.eval.privileged.stats --docs "$R" --label e2_expanded --branches "$R/e2.csv" "$R/e2_reserve.csv"
python -m aefd.eval.privileged.factors --docs "$R" --label e2_expanded --study e2 "$R/e2.csv" "$R/e2_reserve.csv"
```

### Comparing sampled commands at matched physical times

```bash
CUDA_VISIBLE_DEVICES=1 MUJOCO_EGL_DEVICE_ID=1 EGL_DEVICE_ID=1 \
    python -m aefd.eval.privileged.progression --root "$R" --docs "$J" --out "$R/progression.csv"
```

The images live only in memory during the probe. The server retains predictions in normalized and controller coordinates. Each pair uses the same eight noise keys across both policies, both histories, both images and every landmark. The actual draw that produced the original trajectory is used only for checking the query. The column `at` is space separated. A record can represent more than one landmark. The labels `matched1` and `matched2` always refer to the timestamps of the successful member of the pair. The `own` labels use the episode's own duration. The fields ending in `mse` excluding `command_mse` and both additive variance components use the normalized continuous commands in the first five actions. `flip` uses the sign of the actual gripper command.

The first direct in-process check of the landmark actions failed at the very first decision. The simulator returns CHW arrays with channel-last storage after a NumPy transpose. Our socket evaluator serializes them in C order. The two representations contain identical pixel values and have different strides. On the first state, using the original strides changed the largest command coordinate by 0.00469. A contiguous copy and the normal socket serialization both reproduced the original command exactly. The failed probe was discarded. The corrected probe explicitly matches socket storage and rejects any disagreement with the recorded FM30 command. It also runs a separate negative control with the original strides and the recorded noise on those same images. The negative-control commands never drive the simulator. The two primary experiments use the socket evaluator throughout. The field analysis separately checks the stored commands.

### Late-switch value

The `late` rollout stores its two images at the first eligible replan. Check the original and late trajectories up to the decision, verify the image hashes and reproduce both action chunks before scoring separate draws. Carry out the following on the server after both `p` and `late` have completed. To recompute only the statistics from the published rows, omit `--root "$R"`.

```bash
for split in primary reserve
do
    late=()
    if [[ "$split" == reserve ]]
    then
        late=(--late-replay "$R"/technical/Late{1,2,3,4})
    fi
    CUDA_VISIBLE_DEVICES=0 python -m aefd.eval.privileged.touch --root "$R" --docs "$J" --split "$split" "${late[@]}"
done
```

The interrupted SD20 continuation job stopped on a wrist-image mismatch on the same task and at the same replan 14 noted above. All 108 saved continuations were retained. Reissuing the identical command requested only 28 uncompleted units. Neither an incomplete replay nor a failed prefix contributes an outcome. Future continuations repeat from reset up to twice **only** for a pure image mismatch, recording each such retry. All state, hash and protocol assertions still apply. The job table counts successfully saved units from both invocations. An interrupted job has no recorded total wall time. Its query count is a lower bound for the saved units, including both candidates in each channel intervention. The simulator may already have processed part of an uncompleted unit.

## Cost of wrong choices in the language intervention

```bash
python -m aefd.eval.privileged.prefix --plus "$PLUS" --docs "$J"
python -m aefd.eval.privileged.routing --docs "$J" "$J/language_outcomes.csv"
```

`language_decisions.csv` reports raw counts by exact label match and strict agreement of the two candidate orders. The wins and losses compare unconditional choice against using the original wording. `language_routing.csv` evaluates the prompt rule including all IDs, first on separate samples and then on the census. The `guarded` option uses the two-way choice only when the two orderings prefer the same task, otherwise the original prompt. No task label goes into this rule. If a check is wanted before completing all three blocks, supply only the finished file(s).

The [known-command check](prefix_coverage.json) computes the prefix decision on all 10,030 raw task instructions before joining categories. Exact raw prompt hashes match the earlier retrieval inputs for all 1,537 language cases. On 28 of these the command already begins with one of the 40 known commands after word normalization. The prefix rule keeps these unchanged, as it does all 8,493 other cases. The 1,509 activations are a count of IDs. The same number of distinct query texts in the complete language block is coincidental. In `language_routing.csv`, `prefix` applies the two-way choice on the activated IDs and `prefix_guarded` additionally requires order agreement. The paired delta on the full inventory can be accounted for by the changed inputs alone once the complete language block is present. This gives a difference under matched inference, without estimating the absolute success count on unchanged inputs or requiring a language-category indicator at runtime.

Compare which item moved and what was achieved on each side of the intervention. Every `*_stages.csv` is assembled during collection from the step-level traces in Object and Spatial. The definition of a new alternative placement requires a false-to-true transition for that individual item. A correct ending has priority over all intermediate events.

```bash
python -m aefd.eval.privileged.items --docs "$J" --study language "$J/language_outcomes.csv"
```

## Matched continuation checks

The overlap rows count how often another intervention succeeded in the exact same clean-only or perturbed-only cells. A history can contribute twice. The paired tables additionally count distinct histories with any gain, loss, or both, and the range of net pp after dropping one entire base task at a time. Read these alongside the paired unconditional contrasts. A large fraction in an outcome-selected cell cannot establish an overall benefit.

The continuation checks enforce matching of both policy input hashes, raw wrist and clean RGB, physical and controller fingerprints, state, clocks and RNG. The two records requiring a matched single-worker rerender in the channel study are documented in [the audit](audit.md) and [the branch log](channel_replay.csv). Each used a one-row branch list in an independent root pointing at the same E1 archive, with `--workers 1 --graph` and no `--query-rgb`. The initial and matched versions remain in `technical/wrist_original` and `technical/wrist_all`. In each case use the run matching the existing motion source up to the first executed gripper sign difference. The control and amount of agreement determine retention. The goal result is not a criterion.

## What moves in the same direction?

```bash
# E2 requires the field probes. The remaining calls need the corresponding touch probes.
for study in e2 primary reserve
do
    python -m aefd.eval.privileged.directions --root "$R" --docs "$J" --study "$study"
done
```

Use two matrices X and Y of paired six-channel movements, one row per probe draw, over five actions. For the E2 `view_` and `to_` rows X is FM30's clean minus perturbed command. The former compare with another model's clean minus perturbed movement, the latter with another model's perturbed movement minus FM30's perturbed movement. The `earlier_` rows use a single checkpoint, comparing the later view response X and the earlier response Y within one trajectory. The touch probes also verify the preceding perturbed action at its actual draw. Both observations come from the same stored perturbed history. X is the new response and Y is the prediction at the horizon indicated in [the protocol](protocol.md). Only the `perturbed_forecast` row compares raw perturbed actions instead of view responses.

Estimate the squared distance of the mean vectors without counting covariance induced by using the same draw. For example, xy averages the inner product of Xᵢ and Yⱼ over all ordered pairs i ≠ j, divided by the number of coordinates. Define xx and yy analogously. The ratio of summed (2xy − yy) to summed xx measures the reduction in squared error from copying Y instead of zero. Negative values are possible. This is a geometric comparison to the measured response, never an accuracy or a task benefit. The projection is the ratio of summed xy to summed xx. Use raw medians of per-state cosines and task resampling of pooled ratios. Exclude zero norms from cosines and non-positive pooled denominators from intervals, without clipping moment estimates. For the split cosine, compare X averaged over the first half of draws and Y over the second, then reverse and average the two scores. This limits sampling correlation even on a shared key.

For the adjacent forecasts, the `previous_clean` and `previous_perturbed` rows subtract the present perturbed movement from the corresponding absolute forecast. The `same` and `previous_same` checks estimate the current and prior movement change separately using disjoint draws. The [derivation](response.md#错在强度还是方向) separates a projection on all stacked states from the projections built separately by state or by individual command time. The former uses all cross-draw moments. The latter use the unit vector along the mean of four forecasts, or the zero vector if the mean vanishes. For every remaining pair of distinct target draws, multiply their projections. Sum over any time groups and divide by 30, the number of original coordinates per block. Average over ordered pairs and splits, then divide the pooled projected energy by the corresponding pooled xx. The reported fraction outside the span is one minus that ratio. A result is a comparison to the measured response. No coefficients are applied to the policy.

The movement transfer arm uses a separate process loading the pinned FM30 and FM20 policies on one GPU. Each decision evaluates U, A and B in that order, as defined in the protocol. The job log counts three model queries and both loads. Collector checks include the initial predictions in normalized and controller coordinates, every recomposed command, and counts of executed time steps with any absolute movement coordinate over one. `outside_original` uses U at the same reached states. The physical commands are composed in the controller's units with no extra clipping.

The transfer pilot saved three of four outcomes before the process exited with status 143. The cause is unknown. The interrupted log and separate `.exit` status are retained. All three saved command sequences matched their controls. The full run resumes missing units, including the unfinished absolute substitution at `libero_goal-0756` decision 20. As with the interrupted SD20 job, these three completed units contribute a lower bound on queries and no wall time.

The [direction summary](e2_directions.csv) uses the actual [branch inner products](e2_inner_products.csv). In a checkout with Matplotlib 3.10.3 and Droid Sans Fallback installed, `python -m aefd.eval.privileged.figures --docs "$J"` draws the figures directly from the CSVs. Vertical jitter in the direction panel only separates overlapping points.

### E3 motion, paired outcomes and clipping

Use the validated E2 tables above, including both native FM20 fresh draws and both transfer arms. The same six physical traces are read once more for the controller audit. To rebuild the summaries alone, omit `--root` and point `--docs` to the published directory. The archived `channel_replay.csv` adds a sensitivity calculation for the first wrist mismatch on the original machine. Omit this archive for an unrelated replication.

```bash
python -m aefd.eval.privileged.e3 --root "$R" --docs "$R" --outcomes "$R/e2.csv"
python -m aefd.eval.privileged.e3 --root "$R" --docs "$R" --split reserve --outcomes "$R/e2_reserve.csv"
```

In the reserve the first check of Absolute against FM20 C found two wrist mismatches during the common physical trajectory of `libero_10-1876`. See [all attempts](e3_reserve_replay.csv). Both interventions were repeated in separate output folders keyed by the same two rows of `branches_reserve.csv`. The only execution changes were a single simulator client and rendering at every step. Preserve the reference E1 history, the calibration and the catalog in the new root. Use the same `--phase e2 --split reserve` invocation with the two-row branch CSV, `--workers 1 --graph`, omitting `--query-rgb`, once with `--model fm30 --views redraw_absolute` and once with `--model fm20 --views redraw_c`. The mismatch IDs can change across machines.

Keep all source files unchanged. For each branch compare the original pair, then the new Absolute with the original FM20 C, then the original Absolute with the new FM20 C and finally both new. Use the first pair satisfying `collect.verify_transfer("redraw_absolute", absolute, [fm30_redraw, fm20_redraw, fm20_redraw_c], j)`. Each trace also has to pass `audit.validate`. The original and substituted wrist hashes, physics, controller, steps, terminal outcomes and selection are published. The server directory `technical/e3_selected` links the selected raw archives and result JSONs together with all untouched controls for collection and E3 extraction. All attempts count toward execution cost, only one per intervention and branch enters the estimates. The first table used the four FM30 control arms and four transfer and FM20 arms. Check that all of these columns and their durations remain unchanged on adding the remaining E2 arms.

The `commands` tables record one row per branch and arm. `steps` excludes the replayed action prefix. The final block ends at the last step actually taken. `osc_recorded` marks direct observation of the controller's six inputs and scaled outputs. Every observed value must equal the reconstructed value exactly. The `clipping` tables distinguish coordinates, physical steps, decisions, branches and source histories. The denominator of the mean excess is the number of coordinates strictly outside the bounds.

In `distances` and `rms`, `shared,first` compares issued commands from the same initial decision through the shorter executed block. Other rows evaluate the two assignments at the named arm's *own* reached states, using the candidates recorded at its replans. `all` includes that arm's first decision and `later` excludes it. Distances use the square root of summed squared vector differences divided by the number of executed steps. The unscaled six-coordinate distances are given before and after clipping. The two scaled distances are in mm and mrad. No pairing across independently diverged future states is assumed.

The `paired` tables use intervention minus baseline. The `lo` and `hi` columns resample whole tasks. `history_lo` and `history_hi` independently resample source histories. Both retain both decision times. The fixed matched failures use the original `match_to` in the success controls. All available success controls are matched. Counts of histories won and lost can overlap if the two branch effects have opposite signs.

The [E3 report](e3.md) also checks where clipping occurred. Join `commands` on `uid,branch` within each split. For each original outcome, count keys with Delta success zero and Absolute success one. Among these count those with positive Delta `outside_steps`. No outcomes are excluded by clipping. For query accounting multiply `decisions` by three for Delta and Absolute, two for Own Clean and one otherwise.

The first FM20 reserve process stopped on the paired-render check after 26 completed continuations. A second process completed another 13 before a front RGB mismatch at decision 41 persisted through two fresh retries. Resume with the same command and keys, skipping completed units. See [the replay audit](audit.md) for the two errors and exact pixel checks. A repeated front render is a check of the current live frame after restoring the native camera. The first live frame always goes to the environment. This is separate from reproducing a known historical wrist frame during prefix replay.

The wrist check below holds the sensor and scene fixed while it requests 256 additional native frames. The immediate render is returned unchanged. Pixel counts can differ across invocations.

```bash
for spec in "1876 45" "1856 72"
do
    set -- $spec
    CUDA_VISIBLE_DEVICES=0 MUJOCO_EGL_DEVICE_ID=0 EGL_DEVICE_ID=0 \
        python -m aefd.eval.privileged.pixels --root "$R" --docs "$J" --uid "libero_10-$1" \
        --sensor-at "$2" --repeats 256 --out "$R/wrist_$1.csv"
done
{ cat "$R/wrist_1876.csv"; tail -n +2 "$R/wrist_1856.csv"; } >"$R/wrist_support.csv"
```

### Testing the generated numeric suffix

The additional `*_suffix_change.csv` tables compare the checkpoints' text × image interactions. In the four-cell order used above, compute the interaction at 30k minus that at 20k before resampling whole tasks. All eight outcomes are paired by ID. Also repeat the measurement on the reserve, retaining its own table.

```bash
CUDA_VISIBLE_DEVICES=0 python -m aefd.eval.privileged.descriptor --root "$R" --docs "$J"
```

For the action check, take the [descriptor substitutions](descriptor_pairs.csv) drawn by ID. Reuse the first eight independent noises of the E2 probe at each branch and require exact agreement of both original inputs' 10 × 7 normalized outputs for every noise. The [energy table](descriptor_energy.csv) uses the front five normalized six-channel motions. Average the squared coordinates of changes X and Y and their difference over draws and states. The ratio is mean square Y / mean square X. The [direction table](descriptor_directions.csv) compares mean changes using the cross-draw formulas above. In that table positive reduction measures agreement with X and does not use a task label.

| Probe | Reference X | Candidate Y |
|---|---|---|
| numbers_p, numbers_c | Remove the descriptor at fixed RGB | Change only its numbers at equal token length |
| image_only | Replace both image and descriptor with nominal image and bare task | Replace image only |
| text_only | Same joint change | Remove descriptor only |
| image_bare | Change image with benchmark wording | Change image with bare task |
| image_other | Change image with benchmark wording | Change image with equal-length alternative numbers |

The original, bare and alternative prompts are identical between the two checkpoint probes. Camera and sensor tracks share the diagnostic, but the numerical fields have different meanings. There is no outcome-based selection of which numerical replacement to use.

### Coupling through the Euler state

These probes require the stored FM30 and SD30 paths and original branch controls. No simulator, gradient, optimizer or label is used to integrate a hybrid field. Only run one probe process per free GPU. The two pure masks are checked against all 32 original endpoint coordinates and all seven recorded physical coordinates for the eight independent samples.

```bash
for model in fm30 sd30
do
    CUDA_VISIBLE_DEVICES=0 python -m aefd.eval.privileged.coupling --root "$R" --docs "$J" --model "$model"
done
python -m aefd.eval.privileged.coupling --root "$R" --docs "$R" --collect
python -m aefd.eval.privileged.coupling --docs "$J"
```

The last command rebuilds the aggregate from the compact [per-state records](coupling.csv). Each mask name identifies the coordinates taking their velocities from the clean field. The word `physical` indicates both five-action groups and excludes padding. The [summary](coupling_summary.csv) gives raw sums of per-state mean squared distances from each control on the executed horizon. `motion` uses normalized coordinates, `command` and `grip` use controller units. For `sign` use counts of differing gripper signs across the first five commands and all draws instead. Ratios use the summed distance between the two unmodified endpoints as the denominator. The interval applies to distance from the clean endpoint, as a percentage of this denominator. Values over 100 are possible. `closer_than_p` counts states where the mask has smaller mean distance to clean than the unmodified perturbed prediction. This is a diagnostic on selected states without a population estimate or task labels for the mixed predictions.

Each state and model requires nine draws of eight chunks. Two pure chunks per draw evaluate one field at ten steps and six mixed chunks evaluate both fields at ten steps. That gives 1,260 single-view denoiser evaluations per state and model, with image and text prefix caches reused. None of these offline predictions is executed. Probe time includes model load and output checks.

The separate FM30 E2 follow-up uses fresh continuation keys. At each step of the ten-step sampler, paired rows produce two velocities on the same latent state, and both rows then take the same masked update. The three `redraw_flow_` arms apply masks 1, 2 and 3 at all replans. The unmodified redraw supplies mask 0. Mask 7 is the existing fully clean redraw and checks the effect of also changing padding. Before the first move the paired sampler must reproduce all eight masks computed by separate field calls in the first batch. At each branch two additional pairs of rows must reproduce the native perturbed and clean predictions. Check both normalized values and controller commands. This costs two logical queries per new decision plus four additional queries per branch per arm. The cost of the initial sampler check is included in wall time.

### Accounting for runs

The job records require the full instrumented logs, including the final `served` and `complete` lines. The following command is for the original run directory, whose job and check logs carry these names. A reproduction can log the same stages separately and supply its own completed labels.

```bash
python -m aefd.eval.privileged.cost --root "$R" --docs "$J" --probes --verified e1 timing e2 e1_reserve e2_reserve geometry geometry_reserve language_outcomes
```

`cost.csv` counts simulated episode invocations and logical policy queries, including pilot jobs and the retained rerenders. A continuation's replay steps count toward simulator work without new queries. Two-way channel interventions cost two queries per new decision, and transfer costs three. Counts in `checks.json` refer to the validated blocks, which can share rollouts and include identically worded inputs reused after label-blind retrieval. Do not add those counts to the job counts.

`probe_cost.csv` separately counts sampled chunks in completed VLA probes. For the field sweeps the time includes the logged load and the simulation-free pass on stored observations. The 66 sampled chunks per state include two actual-key trajectories and 32 new pairs. The additional Euler field comparisons at fixed coordinates are included in elapsed time and do not each produce another sampled chunk. The progression replay is timed separately from its two probes. Contact counts include both consecutive states when available. Progression includes four extra array-layout checks per FM30 landmark. Batching padding, setup checks, text-only retrieval, preprocessing, uncompleted diagnostics and analysis outside timed sections are excluded from these chunk counts. Times across concurrent jobs describe accumulated work. They cannot be used as total elapsed time or GPU-active time.

### Stopped second evaluation seed

Two jobs were terminated with exit code 143 before their first views were complete. Their original logs remain in the run directory. Exact copies with the `_incomplete_stop.log` suffix and corresponding `.exit` files allow the accounting command to include only saved episodes. The incomplete logs do not supply a total wall time. The 148 FM10 and 201 FM30 rows have 64,808 simulator steps and 13,089 saved queries. They are excluded from all comparisons. The following read-only trace check reconstructs the [archive](stopped_second_seed.csv) in the server run directory.

```bash
export R J
python - <<'PY'
from pathlib import Path
import json, os
import numpy as np
from aefd.eval.privileged.audit import validate
from aefd.eval.privileged.manifest import read, write_csv
from aefd.eval.privileged.rollout import raw_file, result_file
from aefd.eval.privileged.run import directory

root, docs = (Path(os.environ[k]) for k in ("R", "J"))
rows = []
for model in ("fm10", "fm30"):
    folder = directory(root, "e1", "primary", 20261216, model, "p")
    for item in read(docs / "manifest.csv"):
        if item["split"] != "primary":
            continue
        path = result_file(folder, item, None)
        if not path.is_file():
            continue
        result = json.loads(path.read_text())
        assert (result["model"], result["view"], result["uid"], result["seed"], result["branch"]) == (
            model, "p", item["uid"], 20261216, None)
        with np.load(raw_file(folder, item, None)) as z:
            validate(item, result, dict(z))
        keys = ("seed", "uid", "track", "suite", "task", "model", "view", "steps", "replans", "success")
        rows.append({"split": "primary", **{k: result[k] for k in keys}})
assert len({(r["model"], r["uid"]) for r in rows}) == len(rows)
write_csv(root / "stopped_second_seed.csv", rows)
PY
cmp "$R/stopped_second_seed.csv" "$J/stopped_second_seed.csv"
```

### Extra controls triggered by the first results

The `*_matched.csv` files compare fresh action draws on complete E2 history pairs only. Gains and losses count branches. Each history first averages its own branch effects relative to `fm30_redraw`. The difference is the failure-history effect minus the matched success-history effect in percentage points. Task resampling keeps both histories together. The regular continuation tables still use all failures. The reserve selection in [branches_reserve.csv](branches_reserve.csv) has SHA-256 `757e8adf48470038ab5995eee80bfe0f40ccc4e79d1d8234bfc744ae1406ff5d`.

The primary language comparison uses FM30 GTE retrieval and both models’ two-way choices. Identical commands reuse one simulation per model and ID. The unchosen candidate and SD30 direct retrieval were not run. In [the candidate comparison](language_candidates.csv), `name_fixed` counts an unmatched command becoming an exact match. Its wins and losses use outcome transitions only in these cases. The opposite direction has separate columns. The `prefix_gte` option in [the prompt comparison](language_routing.csv) needs only the prefix check and direct GTE ranking. It never queries the second model.

### Text-only replay without the language registry

The optional offline normalizer has a closed 40-command vocabulary. Its input is a JSON array of raw strings. It emits one record per input, in order. `prefix_gte` is the direct retrieval command. With `--judge`, the record also contains `prefix` and `prefix_guarded`. On a known prefix they all return the input verbatim. An out-of-vocabulary task can be forced to the wrong command, so these options are for analyzing this fixed inventory. The default VLA policy and official evaluator are untouched.

```bash
python -m aefd.eval.privileged.prefix --docs "$J" --plus "$PLUS" --prompts "$R/unlabeled.json"
CUDA_VISIBLE_DEVICES=1 python -m aefd.eval.privileged.normalize \
    --input "$R/unlabeled.json" --output "$R/normalized.json" --gte "$GTE" --judge "$JUDGE"
python -m aefd.eval.privileged.prefix --docs "$J" --plus "$PLUS" --replay "$R/normalized.json"
```

Only the first and last commands read benchmark metadata. The middle command deduplicates the active strings, scores in batches using the pinned local text models, and restores order and duplicates. This changes the mix of inputs per batch from the original language-only scoring run. Exact changes in final strings are checked against the original commands for every ID, without smoothing ties or changing predictions to match.

### Recovery and post-contact ranks

Run the two profile commands for each split after the corresponding branches have been selected. The commands below use the verified CSVs. The second command also regenerates the primary tables.

```bash
python -m aefd.eval.privileged.recovery --docs "$J"
python -m aefd.eval.privileged.recovery --docs "$J" --reserve
```

The `*_ranks.csv` comparison reuses the very same controls with measurements for hand and absolute geometry at both contact landmarks, averaged within failure. Ties receive half credit. The two metrics share aperture and hand position. The absolute metric adds the physical coordinates of the requested placement objects and requires the match to be simultaneous. Differences in ranks are paired before resampling whole tasks. They describe separation of preselected outcomes.

The `*_support.csv` files for E2 carry the pre-intervention distances from the original perturbed histories. The `*_recovery.csv` summaries use only fresh action draws with no conditioning on the outcomes of those draws. `above` is strictly above the recorded reference's absolute 95th percentile, `within` includes equality, and a missing percentile would be a separate group. Early and late branch rows are subsets of `both`. Keep the original outcome stratum and the actual task counts in view. A row with only one contributing task has no interval.

The `*_bands.csv` files use original failures with a measured percentile. Subtract the fresh FM30 perturbed outcome from the intervention on each branch, then compare the within and above means. For `all`, every branch has equal weight within its band. For `task`, retain only tasks that occur in both bands and weight them equally. For `task_track_time`, require both bands in the exact same task, track, replan index and original timeout length. Average within each cell, then equally over the shared cells of each task and finally equally over tasks. A combined cell may contain both sampling blocks. Use the same task multiplicities on both sides in each of 20,000 draws. Omit draws missing an entire band and give the number retained in `valid_draws`. The two matched comparisons were added after observing the band counts.

The independent prompt run with both text models took 632.29 s including loading and file checks on a shared GPU. [The replay record](prefix_replay.json) lists any output changes and their string hashes. For each change, the [replay table](language_replay.csv) uses only measured commands with the same output hash at that ID. Both affected strings matched the corresponding unguarded two-way choices. The follow-up rows pool the two disjoint blocks beyond the initial 320. The original routing table remains available for comparison.

One pair of workers interleaved their console writes in the original `EFreserve.log`. The 231-step `libero_goal-1653` (p) and 220-step `libero_spatial-1668` (c) records still contain their full model, view, ID, branch and step spans. Both saved results confirm the step counts. The original log is preserved. Where this occurs the accounting check requires every span to be complete and unique, with the exact number of queries served. Here all 948 independently collected rollouts agree with the 31,643 replans and 156,474 physical steps. Subsequent workers write an entire status record in one operation.

## Checking the proposed controls without a model

This CPU-only check reconstructs the relevant arguments directly against the legacy trainer at commit `05e7b19`; its symbols and flags were removed in `ba571a7`. The directory names are placeholders. It checks parser behavior and the objective switch, calls the scalar weight formula and compares two draws on the same synthetic image pair. No launcher is run.

```bash
CUDA_VISIBLE_DEVICES="" python - <<'PY'
import contextlib, io
import torch
from aefd.model import online_augmentation
from aefd.train import distillation_enabled, parse_args, weight_for_grad_share

base = ("--init pi05_base_jax2pt --data dummy --norm-stats dummy --out dummy "
        "--steps 30000 --teacher ema --teacher-ema-every 1 --no-freeze-expert "
        "--clean-fm-prob 0 --aefd-weight 0 --no-discrete-state").split()
for share in ("0", "0.2"):
    args = base + ["--sd-target-share", share]
    official = ["--official-data", "dummy"]
    active = distillation_enabled(parse_args(args + official + ["--task-warmup", "10000"]))
    error = io.StringIO()
    with contextlib.redirect_stderr(error):
        try:
            parse_args(args + official + ["--task-warmup", "0"])
        except SystemExit as e:
            assert e.code == 2 and "--official-data is only used" in error.getvalue()
        else:
            raise AssertionError("accepted unused official data")
    zero = distillation_enabled(parse_args(args + ["--task-warmup", "0"]))
    assert active == (share == "0.2") and not zero
    print(share, "historical", active, "no warmup, no official data", zero)
try:
    weight_for_grad_share(0., .2)
except ValueError as e:
    assert "positive" in str(e)
else:
    raise AssertionError("accepted zero ratio")
torch.manual_seed(42)
x = torch.linspace(-1, 1, 2*3*16*16).view(1, 2, 3, 16, 16)
for replay in (False, True):
    aug = online_augmentation(torch.tensor([False]), ["move the mug"], 1., "cpu", replay=replay)
    a, b = aug(x), aug(x)
    print("replay", replay, "unequal values", int((a != b).sum()), "/", x.numel())
    assert torch.equal(a, b) == replay
PY
```
