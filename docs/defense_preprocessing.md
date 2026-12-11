# Stage 6.1: deterministic preprocessing infrastructure

Scope: global preprocessing candidates, paired clean or fixed-example evaluation.
No training, new attacks, combined defenses or adaptive robustness evaluation.
Baseline-v1 architectures and Stages 3–5 are unchanged. Candidates are not optimal
parameters or evidence of robustness. Nondifferentiability can mask gradients:
future adaptive attacks require explicit BPDA/EOT or score-based evaluation as
appropriate. Current fixed examples are not adaptive robustness measurements.

## Exact transforms

All inputs/outputs: finite FP32 NCHW RGB [0,1], nonempty, same device/shape/order.
Inputs are never changed in place. Existing rgb_transform applies timm evaluation
geometry, then Defense T, then PixelModel applies the ONLY mean/std normalization.
DefendedModel exposes PixelModel(T(x)); evaluation times T separately and uses
this same composition. Classifiers run in eval/inference mode without AMP;
state_dict hashes include parameters and buffers. Mutation fails the run and
restores state. Identity clones input and reproduces baseline outputs.

- Gaussian: per-channel depthwise convolution with separable kernel
  exp(-i²/(2 sigma²)), i=-floor(k/2)..floor(k/2), normalized to sum one;
  outer-product 2D weights (kernel computed in FP64, cast to FP32 for convolution). Reflection padding, excluding the boundary pixel.
  Spatial dimensions must exceed radius. Roundoff output clamped to [0,1].
- Median: reflection padding, per-channel odd k×k window, central order statistic.
- Bit depth b: round(x*(2^b-1))/(2^b-1), uniform endpoints, ties-to-even
  torch.round. No straight-through surrogate.
- JPEG: detached CPU RGB converted to uint8 by NumPy rint(255*x) (ties-to-even),
  Pillow JPEG encode, quality Q, subsampling=0 (4:4:4), optimize=False,
  progressive=False, RGB decode, /255 FP32; returns to original device.
  Actual Pillow version and JPEG codec version from features.version_codec('jpg')
  are recorded. No EXIF transforms or ICC color management. Codec builds may
  change bytes/results. JPEG includes CPU/device transfers and is not differentiable.

Identity/Gaussian/median/quantization run on the input device; CPU is tested,
CUDA remains a manual preflight check. Same software/device repeated calls are
expected deterministic; cross-device/version bitwise equality is not promised.
No algorithm fallback is performed.

Research grid (`defenses.preprocessing.GRID`, 15 entries including identity):
Gaussian (k,sigma)=(3,.5),(3,.8),(5,1),(5,1.5); median k=3,5;
bits=7,6,5,4; JPEG Q=95,85,75,50. Constructors also accept documented valid
positive sigma with finite nonzero squared variance, bits 1..8, JPEG quality 1..100; k is restricted to 3/5.

## Development cohort

Only frozen train.json and validation.json are read; sealed holdout is not opened.
Parent SHA-256, full object IDs with original row/box/line/label, source images,
seed, class counts and ordered cohort hash are saved. Source-image identity uses
file stem across official train/validation partitions. Overlap fails.

Sort eligible train image paths, shuffle via random.Random(seed), select complete
images until >=target (default 2048, seed42). Actual size may exceed target and
is recorded; never cut an image to get an exact count. Remaining eligible images
form the documented defense-train complement; at least one must remain. This is
not a rewrite of baseline indices. It is not independent of historical baseline
training, which already saw these images. No validation screening is supported.

Optional exclusion JSON: {"sample_ids": [...], "images": [...]} or an existing
patch train_subset.json with verified internal index/object hash. Any excluded
object excludes its ENTIRE source image from both defense-dev and defense-train.
Unknown IDs fail; insufficient data fails without relaxing exclusions. Exclusions
are supplied explicitly; this does not automatically discover all historical uses.
Preserve the exclusion file: its hash and exact selection are rechecked on reads.
A patch JSON's internal digest is not a signature/authentication guarantee.

## CLI and Kaggle preflight

Run from repository root with requirements.txt installed. Replace ALL paths:

```bash
python -m defenses select-dev \
  --train-index /kaggle/input/data-v1/train.json \
  --validation-index /kaggle/input/data-v1/validation.json \
  --exclusion /kaggle/input/prior-patches/train_subset.json \
  --target 2048 --seed 42 --output /kaggle/working/defenses
```

Keep the emitted complete `stage6/cohorts/UUID` directory. Create defense JSON:

```json
{"name":"gaussian", "kernel_size":3, "sigma":0.8}
```

```bash
python -m defenses evaluate \
  --train-index /kaggle/input/data-v1/train.json \
  --validation-index /kaggle/input/data-v1/validation.json \
  --exclusion /kaggle/input/prior-patches/train_subset.json \
  --cohort /kaggle/working/defenses/stage6/cohorts/UUID \
  --model-run /kaggle/input/baselines/MODEL_RUN \
  --checkpoint /kaggle/input/baselines/MODEL_RUN/best_weights.pt \
  --root /kaggle/input/visdrone/VisDrone --defense /kaggle/working/defense.json \
  --device cuda --batch-size 8 --mode clean --output /kaggle/working/defenses
```

For preflight first run synthetic CPU smoke; then manually create a SMALL
train-derived cohort (e.g. --target 64), identity first, verify exact prediction
agreement, then test each candidate for range/codec/performance. Keep each run
separate. One classifier at a time; no automatic grid experiments are launched.
Freeze screening parameters using defense-dev only, not validation/holdout.
Compact weights use the existing strict commit.json-bound loader; full checkpoints
require --checkpoint-format full --trusted-full-checkpoint (trusted files only).

Fixed-example import requires a safe torch container with keys `clean`, `fixed`
(both FP32 N×3×224×224), and `sample_ids` in exact cohort order. These are supplied
by an external producer; importing does not certify the attack algorithm itself.
Clean tensors must exactly match the current crops/geometry at evaluation time.
Stage 3/4 CSV files generally do not contain these tensors and are insufficient.
Missing tensors fail rather than reconstructing images or switching modes.

```bash
python -m defenses import-examples --tensor-file /path/rgb.pt \
  --cohort /path/stage6/cohorts/UUID --attack-json /path/attack.json --output /path/new-output
# Add to the evaluation command:
# --mode fixed-example --examples /path/new-output/stage6/examples/UUID
python -m defenses verify /path/output/stage6/evaluations/UUID
```

Optional attack.json must contain targeted (boolean) and checkpoint_sha256,
matching the evaluated baseline. Include attack name, budgets, producer provenance
and other parameters; the full supplied metadata is retained. Untargeted metadata
alone does not permit V2 ASR; verified Linf constraints are required (see migration below).
No adaptive attacks are generated. Imported payloads load with weights_only=True.

## Metrics and timing

ClassificationMetrics convention: all 10 labels, unsupported class P/R/F1=0;
macro-F1 averages all10. Confusion rows=true, columns=prediction. Store baseline
and defended clean and, if present, fixed-example accuracy/macro-F1/per-class
precision/recall/F1/confusion. Clean deltas=defended-baseline.

Standard baseline ASR: baseline-clean-correct that become wrong under fixed input,
divided by baseline-clean-correct. Defended ASR uses defended-clean-correct instead.
Shared ASRs use the SAME intersection of both clean-correct populations. These
conditional V2 attack metrics require independently verified Linf constraints and untargeted metadata. Empty
conditional denominators return JSON null. Fixed-example comparisons are not
adaptive robustness. Clean and fixed transitions count wrong-to-right/right-to-wrong;
recovery=wrong-to-right / baseline wrong, preservation=both correct / baseline
correct in the respective clean/fixed population. These denominators include all
cohort objects eligible for that transition, not just successful original attacks.
Original integer xyxy width/height/area are exported for later size analysis.

Wall perf_counter total includes loading and both classifier forwards; synchronized
CUDA boundaries around every transform measure preprocessing including JPEG CPU
transfers. No warmup; these are evaluation overhead diagnostics, not latency
benchmarks. State hashes and frozen input-file hashes are rechecked at completion.

## Artifacts and integrity

`stage6/{cohorts,examples,evaluations}/UUID`, schema visdrone-defense-v1.
Every bundle includes config/status/manifest; evaluations add defense.json,
subset.json, predictions.csv, metrics.json, per_class_metrics.csv, performance.json.
Configs record code commit/dirty status, source SHA, versions/device/precision,
checkpoint/parent index/cohort hashes, parameters, timestamps and unique identity.
Readers require completed status and required-file digests, exact object/box/label
and row coverage, valid defense/mode, then recompute global and per-class metrics.
The manifest verifies published file integrity, not a signature against someone
rewriting files AND manifest. UUID exclusive creation avoids reuse/overwrite.
Incomplete CSV prefixes may remain for diagnosis; no resume/reuse is implemented.
Atomic per-file replacement is not a multi-file transaction or fsync guarantee.

Optional --backup-root mirrors completed verified bundles locally, manifest last,
with exclusive destination and checksums; no Kaggle Dataset publishing/deletions.
If copying fails, source survives and partial destination is unverified. Keep all
cohort/example inputs too for later reproduction. Synthetic bundles are labelled
and rejected by research CLI/readers; tests use explicit research=False.

```bash
python -m pytest -q
python -m defenses.smoke --output /tmp/stage6-smoke
python -m compileall -q defenses tests
python -m defenses --help
```

No real VisDrone results, GPU validation, hyperparameter optimality, statistical
significance or robustness guarantees are asserted by these software checks.

## Independent-review hardening and migration

Both frozen train AND validation SHA-256 values must match the baseline's training
metadata. Missing metadata fails closed, even if a different cohort is internally
consistent. Evaluation snapshots are cloned to CPU (including integer buffers)
and restored from CPU on unexpected mutation; no full GPU duplicate is retained.

New evaluations retain atomic `predictions/batch-NNNNNNN.csv` chunks and assemble
`predictions.csv` once, after successful inference/input checks. Failed runs keep
committed chunks without a completed manifest. No resume is implemented. Readers
require consecutive chunk numbers, exact configured batch sizes/order/coverage,
unique cohort sample IDs, and row-for-row agreement with final CSV. Manifests and
verified backups now cover nested paths, with path traversal rejected.

The `visdrone-defense-v1` envelope is preserved. New evaluations explicitly record
`prediction_layout: chunks-v1` and `metrics_version: 2`. The reader still supports
original completed artifacts without those markers and recomputes their original
formulas. For old fixed-example results it returns the explicit config annotation
`legacy_metric_interpretation`; historical ASR is NOT retroactively norm-validated.
No old files are rewritten. New v2 metrics expose ASR only for independently verified
Linf constraints; arbitrary transformations remain evaluable with ASR unavailable.

An existing-protocol Linf claim must include:

```json
{
  "name": "pgd",
  "norm": "linf",
  "epsilon": 0.00392156862745098,
  "targeted": false,
  "checkpoint_sha256": "BASELINE_SHA256",
  "producer_provenance": {"commit": "PRODUCER_COMMIT", "description": "external producer"}
}
```

Supported epsilon values: 0, 1/255, 2/255, 4/255, 8/255 (finite pixel RGB scale).
Import and read independently apply existing `attacks.core.check_bounds` to
clean/fixed tensors, including its 1e-6 tolerance. Verified per-sample Linf distances
and `algorithm_authenticated: false` are retained in attack metadata, evaluation
config/metrics and `perturbation_verification.json`. Recomputed verification must
match any stored diagnostic; producer verification flags are never trusted.
Constraint verification does NOT prove that PGD/FGSM/Square generated the tensors.
Claims with missing parameters/provenance, invalid norms/budgets, or excessive
perturbations fail. Arbitrary transformations may omit attack metadata or provide
non-protocol metadata without norm/epsilon; their status is explicitly unverified.

V2 also exports `attack_recovery` with numerator, denominator and rate. Denominator:
baseline clean correct AND baseline fixed wrong. Numerator: those same objects
where defended fixed is correct. Empty denominator => null rate. This differs
from general fixed recovery, whose denominator includes ALL baseline-fixed wrong
objects, including those already wrong on clean input. These prediction-defined
counts do not establish adaptive attack robustness.

### Remote workflow diagnosis on reviewed commit 00a03a7

GitHub API reports all three cited runs as failed push events with zero jobs and
zero check runs. Public run-page annotations identify pre-run validation errors:

- Stage 6 run 46861466236: line 20, column 21, unrecognized `runner` context in
  job-level env `${{ runner.temp }}`. Fixed here: remove that job env entry and add
  a step writing `MPLCONFIGDIR=$RUNNER_TEMP/mpl` into `$GITHUB_ENV`.
- Stage 5 CI run 46861461090: the SAME expression-context error at line 32.
  Proposed separate repair: move MPLCONFIGDIR from job env to a setup step using
  `$RUNNER_TEMP`/`$GITHUB_ENV`, necessary to let workflow jobs be created.
- Stage 5 CPU run 46861463316: YAML syntax error at line 35; inherited
  `MKL_NUM_THREADS: "1` lacks its closing quote. Proposed separate repair: close
  the quote and move its job-level runner.temp cache expression to a setup step
  as above, necessary for YAML and GitHub expression validation respectively.

All three workflow IDs are registered/active. YAML parsing alone did not catch
GitHub context restrictions. No remote tests ran on that commit. Stage 5 workflows
remain unchanged in this scoped follow-up; their failures are separate from the
new Stage 6 expression error. Repository-owner Actions/billing intervention is
not evidenced by these diagnostics; only workflow validation errors are confirmed.
The new remote execution status is reported in PR #8 after pushing, not inferred
from successful local tests.

## Stage 6.1f: generated fixed examples

See [fixed-example production and screening](fixed_example_production.md) for the
new streaming producer/reader, sequential15-defense screening, strict explicit
reuse, disk preflight, reference identities and exact Kaggle commands. Existing
monolithic import and evaluation remain supported.

## Stage 6.4: Square validation reproduction

See [Square preprocessing evaluation](square_preprocessing.md) for the explicit
historical validation cohort, non-adaptive Square tensor reproduction/comparison,
selected five-defense grid and complete Kaggle commands. The existing15-defense
screening and train-derived defense-dev path remain defaults for earlier stages.
