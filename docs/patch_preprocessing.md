# Stage 5: non-adaptive patch preprocessing screening

Branch `feature/patch-preprocessing-defense` starts exactly at PR #9 commit
`26df6757e6908dd0cee8c2da6ff63274844a727b`. PRs #8/#9 remain independent draft
work. This branch neither trains nor generates attacks. Only the 12 diagonal
source=target scenarios (four baseline-v1 architectures, areas .05/.10/.15) are
evaluated, with 15 configurations each: 180 cells, including 12 Identity controls.

## Reference implementation and scientific definitions

`defenses/preprocessing.py` was originally copied byte for byte from PR #8 commit
`8b133b8c14411773ea2ccef26428d542636f5714` (original SHA-256
`b2af96fa65af9fa4fc0a771e4e56cebcda8959f50bc383f3fbb66368c055e0e5`).
Evaluation v2 changes only the median implementation to stable sorting for strict
CUDA determinism; its pinned file SHA-256 is
`5d36fa9058dcfbe5abda1d4817ad55d7fc9656399ebb84d3c030e59c42d37582`.
Only this independent module is ported; Stage 6 evaluators, generated-example
infrastructure and algorithms are not copied. The exact ordered GRID is:

| Index | Transform | Parameters |
|---|---|---|
| 0 | Identity | clone |
| 1–4 | Gaussian | (k=3,sigma=.5), (3,.8), (5,1), (5,1.5) |
| 5–6 | Median | k=3,5 |
| 7–10 | Bit depth | bits=7,6,5,4 |
| 11–14 | JPEG | quality=95,85,75,50 |

Gaussian/median use reflection padding. Quantization rounds to 2**bits-1 levels.
JPEG uses Pillow RGB, subsampling=0, optimize=False, progressive=False; Pillow and
codec versions are recorded. Execution/resume binds the full GRID record,
implementation file hashes and exact input identities. Portable verification
checks recorded codec metadata without requiring the reader's codec version;
it never re-encodes JPEG.

Median uses the same reflection-padded k×k windows and selects sorted element
`k*k//2`, for k=3 and5, through `torch.sort(..., dim=-1, stable=True).values`.
It replaces `median(dim)`, whose indices-returning CUDA kernel rejects
`torch.use_deterministic_algorithms(True)`. The middle order statistic, including
repeated values, is unchanged for finite FP32 RGB [0,1]. Strict deterministic mode
remains enabled; no warning-only mode, CPU fallback, approximation or alternate
padding is used. Sorting also allocates indices and may cost more time/memory;
profile this on T4 rather than inferring costs from the old median kernel.

## Median v2 migration and targeted CUDA preflight

The fix starts from `da46ec5f4937eeed8b48a5e5d1c853aba633adfb` on the same
`feature/patch-preprocessing-defense` branch. `evaluation_version` is now2.
Changing implementation hashes produces a NEW protocol and NEW session. Preserve
session `04865886ab924eeca6cffca812b4301d` and all its evaluations, progress and
backups. Do not edit its protocol hash, config, manifests or status, and do not
pass its directory as `--session` to the corrected code: resume is rejected.
Old completed artifacts remain readable with their recorded protocol; they are
not automatically reused or re-labelled as v2 results. The global 12-Identity
gate must be passed again for a new v2 experiment.

Full-suite checking also reproduced a pre-existing staged-resume backup failure
on the untouched base commit: the mirror treated its own unsealed
`identity_complete` status as an immutable completed file. Finalization now permits
ONLY that bookkeeping transition, after matching the source config SHA, session
UUID and all twelve Identity manifest references. A sealed mirror or conflicting
checkpoint remains an error; no completed evaluation/config/manifest is rewritten.
This does not migrate or repair the historical Kaggle session automatically.

Before running a new experiment on Kaggle T4 / PyTorch2.11.0+cu130, execute:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q tests/test_median_preprocessing.py
python -m defenses.median_smoke --device cuda --kernel-size 5 --output /kaggle/working/median-v2-cuda-check
```

GPU tests check exact CPU parity, repeated CUDA runs, tied windows, both kernel
sizes, shape/dtype, unchanged inputs and strict deterministic mode. They also run
one synthetic `patch_evaluation.evaluate()` cell per kernel/device, including
preprocessing→PixelModel input equality, metrics, verification and sealing. These
are isolated synthetic cells, with no pretrained downloads or screening schedule.
`median_smoke` checks both kernel sizes, then executes exactly ONE synthetic median
evaluation (k=5 by default, configurable with `--kernel-size 3`). Its JSON records
torch/CUDA/device, strict mode and the sealed artifact manifest SHA. It exits with
an error when `--device cuda` lacks CUDA; CPU success cannot confirm CUDA behavior.
CUDA pytest cases skip on CPU-only machines. Confirm that Kaggle's GPU cases do
not skip, and retain the smoke JSON as runtime-specific evidence. No successful
T4/PyTorch2.11 CUDA verification is claimed by a CPU-only Codex run.

Use separate output/backup roots, keeping the SAME attached inputs/config/registry:

```bash
PATCH_MATRIX_ZIP=/kaggle/input/datasets/apricot88/visdrone-stage5-patch-transfer-matrix-v1/results.zip
PATCH_V2_OUTPUT=/kaggle/working/stage5-patch-defense-median-v2
PATCH_V2_BACKUP=/kaggle/working/stage5-patch-defense-median-v2-backup

python -m defenses.patch_cli preflight --archive "$PATCH_MATRIX_ZIP" --output "$PATCH_V2_OUTPUT" --backup-root "$PATCH_V2_BACKUP"
# Record the printed evaluation_version=2 and protocol_sha256 BEFORE inference.
python -m defenses.patch_cli screen --identity-only --archive "$PATCH_MATRIX_ZIP" --output "$PATCH_V2_OUTPUT" --backup-root "$PATCH_V2_BACKUP"
# Review the NEW 12 Identity controls; then the full screening command:
python -m defenses.patch_cli screen --archive "$PATCH_MATRIX_ZIP" --output "$PATCH_V2_OUTPUT" --backup-root "$PATCH_V2_BACKUP"
```

The full protocol hash binds runtime versions, checkpoints, inputs, paths and
implementation hashes. There is no single portable hash for every Kaggle mount
or version. `preflight` now prints the actual new `protocol_sha256` for the supplied
verified inputs; the file SHA above is NOT that experiment hash. Without the real
Kaggle metadata/runtime, a production protocol hash cannot be computed honestly.
Neither targeted CUDA smoke nor Codex verification launches the real180-cell
experiment. The required complete pytest suite retains existing tiny synthetic
screening fixtures; those are not full VisDrone experiments.
If using the notebook, set its output/backup constants to the v2 paths above and
keep its Identity-first review step. Do not set its session to the old v1 UUID.

Order: existing `dataset` and `rgb_transform` → FP32 RGB [0,1] crop → existing
`load_patch` and `apply_patch` at historical CSV top/left → preprocessing → existing
PixelModel normalization → classifier. No placement coordinates are generated.
No defense is applied to the patch tensor before placement. Images are 224x224,
batch=4, placement seed=42, FP32 with autocast disabled. Source-specific resolved
RGB geometry and normalization are preserved.

All 12 Identity cells must match historical clean AND patched argmax predictions
for EVERY selected object before ANY active cell is evaluated. This intentionally
requires two sequential GPU passes: four targets for Identity (three areas each),
then four targets for active defenses. One target occupies GPU memory at a time.
Preflight also loads targets sequentially on CPU. The model's parameters, buffers,
requires_grad flags and existing gradients are fingerprinted before/after each
cell; training flags are restored. Inference uses inference_mode, no backward or
optimizer. Identity mismatch writes a committed diagnostic prediction prefix,
`identity_mismatch.json`, failed status and traceback; no completed publication.

Metric definitions specific to THIS task:

- Baseline ASR: errors on patched inputs among **baseline-clean-correct** objects.
- Shared defended ASR: defended patched errors among the SAME baseline-clean-correct
  objects; shared delta = defended shared ASR MINUS baseline ASR (negative improves).
- Conditional defended ASR: defended patched errors among **defended-clean-correct**
  objects. It has a different denominator and is never substituted for shared ASR.
- Recovery: baseline successful attacks restored to correct / baseline successes.
- Empty ASR/recovery denominators are JSON null / empty CSV cells.
- Accuracy uses every object; macro-F1 uses all ten labels with zero F1 for absent
  denominators, matching `training.validation.ClassificationMetrics`.
- Clean/fixed Right→Wrong and Wrong→Right counts and all ten per-class metrics
  are exported. Per-class F1 is the corresponding entry of the ten-class matrix.

**Difference from Stage 6:** its `defenses/metrics.py` uses an intersection of
baseline-clean-correct and defended-clean-correct objects for shared ASR. That
denominator conflicts with this task's fixed baseline denominator, so its metric
code is not imported. Stage 6 definitions/files are untouched. The checked
reference has no reusable cluster-bootstrap implementation; this experiment adds
an independently tested implementation of the explicitly requested procedure.

## Statistical analysis and selection

2000 source-image cluster bootstrap repetitions, seed42, 95% percentile intervals.
Clusters are sorted full relative source-image paths, not crop IDs or basenames.
Each draw samples the SAME number of source images with replacement; every crop
from an image receives its multiplicity. One multinomial weight matrix is shared
across ALL scenarios and defenses; its SHA, cluster order and NumPy version are
recorded. Crop-independent resampling is not used.

`bootstrap.json` contains intervals for clean/fixed accuracy and macro-F1,
quality changes, baseline/shared/conditional ASR, shared delta and recovery, for
180 cells, four equal-area architecture means and one equal-weight 12-scenario
mean. `paired_contrasts.csv` contains all 105 defense pairs in each of 17 groups
(1785 rows): shared ASR of A minus B, using the same draws. These are exploratory
unadjusted intervals, without a multiple-comparison significance claim.

Undefined replicates remain undefined; percentile intervals use finite replicates
and explicitly record valid counts. A grouped mean requires EVERY constituent
scenario to be defined; scenarios are not silently dropped or pooled by crop.
All-undefined intervals are null. Per-class metrics are point estimates.

Ranking shows mean shared delta, worst scenario, clean quality changes, intervals
and measured costs. Display order sorts mean delta then clean quality; it is not
an automatic winner selection. Pareto dominance uses THREE objectives: minimize
shared delta and maximize clean accuracy and macro-F1 changes. The plot displays
two axes and marks candidates from that three-objective frontier. Identity remains
in the ranking. No transfer-defense matrix or adaptive attack is scheduled.

Timing uses CUDA synchronization around preprocessing and inference separately,
for both clean and fixed images. Per-object preprocessing/inference totals include
both conditions. Total wall time also includes crop loading, patch composition,
prediction conversion and atomic diagnostic CSV writes. It is an operational
throughput measure, not isolated warmed-up deployment latency. Device/software
and all raw totals are preserved; hardware comparisons require a common runtime.

## Kaggle prerequisites and exact commands

Enable Internet for checkout/dependency install, attach the SAME four baseline-v1
and twelve patch datasets listed in `configs/stage5_matrix.json`, the frozen
validation indices and VisDrone image dataset. Attach the completed Stage 5 matrix
ZIP separately. No preparation, new subset or training command is required.

The original `results.zip` must have SHA-256:
`a70dce3a54d8367c4173b6a18ebad0a92d53be999daede30652a2d4604d12570`.
Research runs cannot override this hash. Set `--archive` to its actual attached
file path; the example assumes the dataset root below. There is no recursive
search for another results archive or silent fallback to a different matrix.

```bash
git clone --branch feature/patch-preprocessing-defense https://github.com/quovadi/visdrone-4nn.git /kaggle/working/visdrone-4nn-patch-defense
cd /kaggle/working/visdrone-4nn-patch-defense
python -m pip install -r requirements.txt

python -m defenses.patch_cli preflight --archive /kaggle/input/datasets/apricot88/visdrone-stage5-patch-transfer-matrix-v1/results.zip

# Stage 1: run all 12 Identity controls and stop before active defenses.
python -m defenses.patch_cli screen --identity-only --archive /kaggle/input/datasets/apricot88/visdrone-stage5-patch-transfer-matrix-v1/results.zip

# Inspect the 12 completed evaluation bundles and the identity_complete session status.
# Then continue the SAME session (replace SESSION_UUID with the printed session suffix):
python -m defenses.patch_cli screen --session /kaggle/working/stage5-patch-defense/sessions/SESSION_UUID --archive /kaggle/input/datasets/apricot88/visdrone-stage5-patch-transfer-matrix-v1/results.zip
```

The ready notebook `notebooks/06_patch_preprocessing.ipynb` has ONE executable cell
and uses `subprocess`/`sys.executable`, with no shell `cd` in Python. It defaults
to the staged Identity-only pass. Review all 12 Identity results before setting
`RUN_ACTIVE_DEFENSES = True` and rerunning the cell; it then resumes the same session
for the 168 active-defense cells. Set the archive constant to the actual mount.
After full completion it runs verify, backup and backup verification; publication
is never automatic. The ordinary `screen` command without `--identity-only` still
runs the complete 180-cell experiment in one invocation.

Preflight pins the archive, safely extracts into the new output's SHA-named cache,
validates all 48 original completed cells and metrics, twelve patches, four strict
checkpoint/commit identities and source preprocessing, frozen index and ORIGINAL
1024-object subset. This uses the Stage 5 matrix validators, including the required
Nano control. It does NOT regenerate the subset or require the original working
paths to exist: original bundles are read from the pinned ZIP's cache.
Historical off-diagonal cells are verified but not re-evaluated. No holdout access.
Patch source training metadata must satisfy the original full protocol, including
500 actual updates and a shared 4096-object training subset (only stored provenance
is inspected; train images/index are not loaded). Image headers and crop bounds
are checked. Available disk space is checked conservatively (about 1.3 GB for
1024 objects), covering outputs, backup and ZIP; it is an estimate, not a quota.

Default input paths remain those in `configs/stage5_matrix.json`. For different
image/index mounts pass `--config /path/to/copy.json` to BOTH commands; change paths
only, retaining frozen hashes/protocol. For ambiguous dataset nesting supply the
same `--registry /path/to/registry.json` to both commands, using the existing Stage 5
format: `models` maps four aliases to `model_run`/`checkpoint`, and `patches` lists
12 exact published bundle directories. Compact weights use weights_only=True
through the unchanged strict model loader; no pretrained downloads.

Screen prints completed cell counts. Rerunning the SAME screen command resumes
the unique matching session. Multiple matching sessions require `--session`.
Completed compatible cells are checksum/semantically verified and skipped;
duplicates, changed identities and conflicts stop. Partial failed cells remain
diagnostic and are recomputed under NEW IDs. Mid-cell resume is not implemented.
A missing entire committed local cell can be restored from its verified backup;
an existing corrupt cell is never automatically replaced. Paths bind inference
resume; relocating a completed publication is supported for verification only.

After screen, obtain the unique UUID printed in the result paths or inspect
`/kaggle/working/stage5-patch-defense/sessions/` and use it explicitly:

```bash
python -m defenses.patch_cli verify --session /kaggle/working/stage5-patch-defense/sessions/SESSION_UUID
python -m defenses.patch_cli backup --session /kaggle/working/stage5-patch-defense/sessions/SESSION_UUID --backup-root /kaggle/working/stage5-patch-defense-backup
python -m defenses.patch_cli verify --session /kaggle/working/stage5-patch-defense-backup/sessions/SESSION_UUID --artifact-root /kaggle/working/stage5-patch-defense-backup
```

## Artifacts, integrity and portability

```text
stage5-patch-defense/
  inputs/<original ZIP SHA>/          # verified immutable copies, original inputs untouched
  evaluations/<UUID>/                 # 180 complete cells, plus retained failed prefixes
    config.json, subset.json, baseline.json, predictions.csv
    metrics.json, per_class.json, timing.json, status.json, run_manifest.json
  screenings/<UUID>/                 # relative ordered inventory + protocol/config + seal
  reports/<UUID>/                     # summary180, predictions184320, per_class1800 CSV rows
    bootstrap.json, paired_contrasts.csv, ranking.csv, README.md
    effectiveness.{png,pdf}, pareto.{png,pdf}, run_manifest.json
  sessions/<UUID>/                   # owned progress, final result/seal, results.zip
stage5-patch-defense-backup/          # verified cells, screening, report and session/ZIP mirror
```

Input/cache verification, current source checks, per-cell CSV recomputation,
backup checks, report consolidation and final ZIP validation make multiple full
read/checksum passes. Repeated original-archive hashing and twelve-diagonal
validation before/after cells intentionally adds disk I/O. Image crops are decoded
again for each defense. No integrity checks are removed or shared-prediction
cache introduced for performance; real Kaggle profiling is still required.
Selected source-image file hashes are recorded at preflight and checked before
each target pass and before final publication. They bind this screening run's
pixels; the original Stage 5 predictions do not contain historical image hashes,
so Identity agreement is an argmax reproduction check, not proof of byte-identical
historical source pixels.

Cells validate ordered complete sample coverage, labels, original image/box/line/
index_row, saved placements, baseline predictions, metrics and timing/state
diagnostics BEFORE sealing completed. Identity requires exact per-example equality.
Screening checks all 180 records and cross-defense paired baseline consistency
both before sealing and on read. Files are atomically written; run directories
are unique. An output lock prevents concurrent inference writers. Backups commit
manifests last and only repair MISSING files in owned partial copies. Changed
existing bytes cause failure. Old outputs and input runs are never overwritten or
automatically deleted. Completed publications remain immutable even if a later
backup step fails; backup can be retried explicitly.

ZIP is allowlisted: 180 evaluation bundles, screening, report, root README and
SHA-256 manifest. It contains config/provenance, full paired predictions and
statistics, but no VisDrone pixel files, model/patch weights or optimizer states.
Every member SHA and CRC is checked; the ZIP SHA is recorded in sealed result.json.
Keep the SHA externally alongside the downloaded ZIP for trusted verification.

After extracting the FINAL ZIP into `/kaggle/working/restored-defense`, verify
without the original images/checkpoints or old absolute paths:

```bash
python -m defenses.patch_cli verify --screening /kaggle/working/restored-defense/screenings/SCREENING_UUID --report /kaggle/working/restored-defense/reports/REPORT_UUID --artifact-root /kaggle/working/restored-defense --result-archive /path/to/final-results.zip --archive-sha256 FINAL_ZIP_SHA256
```

Only explicit relative kind/UUID inventory paths below the supplied root are
resolved; traversal, escape and wrong expected manifest hashes fail. No arbitrary
search or silent artifact substitution. Archive-only verification recomputes
metrics, bootstrap and report tables from its saved paired predictions. It does
not rerun GPU inference. CPU statistics may have last-bit variation on other
NumPy/BLAS runtimes; use the recorded versions for exact recomputation.

Both default output and backup are **temporary Kaggle working storage**. Save
notebook outputs/download the verified ZIP before ending the session, or publish
privately in a separate manual action. This code never invokes Kaggle publication.

## CPU verification and remaining checks

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m defenses.patch_smoke --output /tmp/patch-defense-smoke-new
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m attacks.patch_smoke --output /tmp/stage5-legacy-smoke-new
python -m compileall -q defenses attacks training data tests
git diff --check
```

Synthetic smoke creates tiny constant-logit models, unoptimized patches with
EXPLICITLY synthetic fixture metadata and 48 tiny historical evaluations. It
reconstructs actual RGB, runs all 15 real transforms in 180 cells, generates the
report, verified ZIP and backup with 16 bootstrap draws, then invokes CLI verify.
These are NOT trained-model/VisDrone outcomes. Production CLI refuses synthetic
input configs. Tests separately check nontrivial ASR/recovery, clustering, state,
order, interruptions, checksum/semantic failures and portable verification.

Not tested in Codex: actual attached archive contents/mount nesting, original GPU
argmax reproducibility, T4 memory/time, JPEG/median GPU throughput or scientific
effectiveness. Read-only preflight and all-12 Identity gate on Kaggle are required
before active screening. Small numerical runtime changes can change argmax near
ties: failures are diagnostic, never waived or repaired by changing old results.
No real GPU experiments, training, additional attacks or PR merges are performed.
