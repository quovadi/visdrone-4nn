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
permits ASR; absent/targeted metadata yields ASR unavailable, never invented.
No adaptive attacks are generated. Imported payloads load with weights_only=True.

## Metrics and timing

ClassificationMetrics convention: all 10 labels, unsupported class P/R/F1=0;
macro-F1 averages all10. Confusion rows=true, columns=prediction. Store baseline
and defended clean and, if present, fixed-example accuracy/macro-F1/per-class
precision/recall/F1/confusion. Clean deltas=defended-baseline.

Standard baseline ASR: baseline-clean-correct that become wrong under fixed input,
divided by baseline-clean-correct. Defended ASR uses defended-clean-correct instead.
Shared ASRs use the SAME intersection of both clean-correct populations. These
conditional attack metrics require supplied untargeted attack metadata. Empty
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
