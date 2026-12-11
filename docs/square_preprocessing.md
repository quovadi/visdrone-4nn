# Stage 6.4: non-adaptive Square preprocessing reproduction

This stage regenerates fixed examples on the original undefended baseline-v1
classifiers, then evaluates the same completed bundle with five existing defenses.
No adaptive attacks, BPDA/EOT, training, new defense, patch defense or diagnostic
replay is implemented. No real experiment was executed in Codex.

## Historical audit and identities

Historical Square runs at e3a3eaadf772acdf754e65b1bf1f3be3c2c0f155 have
save_examples=0. Predictions/query chunks/diagnostics do NOT contain full RGB
adversarial tensors. Nothing is reconstructed from them. New artifacts are
explicitly marked reproduction runs; even perfect prediction agreement cannot
establish equality to unavailable original historical tensors.

Use the existing frozen validation index and historical subset.json. Import checks
the COMPLETE historical selection metadata and exact ordered IDs/labels/images/
boxes/rows/attack_seed against existing selected_validation(seed42,size256).
This computes the expected selection only to VERIFY the supplied historical file;
it never substitutes another subset. Selection is the original uniform row sample,
not class balanced. Expected reference identities are explicit CLI inputs:

- index: bc5072937c1ae9c06a83b94e49785a8958ab1ec0db6fbcd9d9b87d149bdc9aa3
- canonical subset: 50d1ab09642c72b562bdda1d7f458f4fc00a569491f1673db7a8ff5d2c333091

The imported Stage6 kind validation-cohorts has cohort_type
validation-reproduction-v1. It is NOT train-derived defense-dev; no train index,
2079-object dev cohort or sealed holdout is read by this path. Existing defense-dev
selection/exclusion guarantees remain unchanged. Never pool these populations.

## Protocol and tensors

The Square CLI enforces epsilon4/255, max_queries1500, p_init=.05, seed42,
batch_size8, baseline-v1,256 objects, FP32 without AMP or TF32. Low-level synthetic
APIs permit small budgets/cohorts ONLY with synthetic=True. Synthetic artifacts
remain rejected by research readers. The four baseline architectures are unchanged.

The producer branches to EXISTING attacks.square.generate_square/SquareConfig.
Its oracle accepts RGB and returns finite FP32 ten-class logits. No autograd,
input gradients, optimizers or defense transforms are involved. Original RGB
geometry and PixelModel normalization are reused; a precision context disables
CUDA matmul/cudnn TF32 and restores prior settings after generation/evaluation.

Per-sample seeds are the stored historical attack_seed, independently checked
against int(canonical_hash([42,sample_id])[:15],16). Each sample's NumPy PCG64
stream and reference square-size schedule remain unchanged. Clean is query1;
stripe initialization and ALL queried proposals (including rejected candidates)
count subsequently. Initially incorrect objects stop at1; attack success stops
immediately; unsuccessful objects retain final tensors at budget/no-effective-
proposal stop. First successful query is null for clean-incorrect/failures.
Queries describe the ORIGINAL UNDEFENDED attack, not access to a defended oracle.
Defense evaluation does not run Square again.

The existing rgb-paired-shards-v1 layout stores ALL clean/final adversarial FP32
NCHW224 tensors, including clean-incorrect and unsuccessful objects. Every shard
also stores square_queries: ID, label, seed, clean/final prediction, success,
queries, first_success_query, final_margin, accepted_updates, stop_reason and
actual Linf. Accepted updates count square proposals, not stripe initialization,
matching the historical implementation. Validators check coverage/order/seeds,
query budgets/stop conditions/first-success consistency, margins, exact tensor
norms, RGB/dtype/shape and unchanged tensors for unattacked objects. No lossy/FP16
serialization or resumable attack state is used.

Source config records Square parameters, checkpoint, cohort/index, original
model geometry, reproduction flag, precision, code/library provenance and files.
Checkpoint/input hashes and classifier parameters/buffers/pre-existing gradients
are checked before/after. Staged final semantic validation occurs BEFORE completed
status/manifest publication; failure keeps diagnostics and failed status. Readers
verify recursive SHA manifests. Integrity/norm validation does not authenticate
algorithm execution or a maliciously rewritten artifact+manifest pair.

## Historical comparison

compare loads the historical completed run with existing read_square_predictions
(including metric/query consistency and exact first-success fields), and validates
the new sharded bundle. Identity/configuration mismatch FAILS CLOSED: architecture,
variant/model tag, checkpoint, original geometry, exact ordered cohort, index,
attack configuration, seeds and generation batch must agree.

Prediction, success, query count, first-success, accepted updates, stop reason,
Linf and margin differences are exported per sample/field in comparison.csv;
agreement.json records agreement and mismatch counts. Floating differences include
absolute deltas and numerical category; other differences are trajectory category.
These are reported as separate reproduction outcomes, not hidden or treated as
integrity errors. No tolerance silently hides a small floating difference. Hardware,
backend and library changes may cause legitimate trajectories to diverge.
Historical logs are NOT replayed and no historical tensor equality is claimed.
The comparison hashes all consumed historical files and leaves them untouched.

## Five-defense screening and metrics

Square CLI uses exactly: Identity; Gaussian k5 sigma1.5; median k5; JPEG Q50; JPEG
Q75. Existing implementations, quantization/codec settings and normalization are
unchanged. Generic screen-fixed additionally accepts --defenses-json (a list of
existing Defense constructor configs); Identity first is mandatory, configurations
must be unique and belong to the existing15-entry grid. The default remains all15.

New selected inventories record selected_grid in config AND inventory and enforce
it at readback. Historical inventories without it retain their15-entry behavior.
Portability via --relocated-root/--path-map remains supported. All configurations
must have identical ordered sample IDs/labels/baseline clean/fixed predictions;
Identity requires per-object equality to its defended outputs. No prediction cache.

Existing accuracy, macro-F1 over all10 labels, per-class/confusion, ASR, shared
clean-correct ASR, recovery counts/rate, transitions and timings are reused without
changing definitions. Square summary additionally exports shared_asr_difference =
baseline_shared_asr - defended_shared_asr (null if either denominator is undefined).
Query metadata belongs to source attack generation, not preprocessing overhead or
adaptive defense robustness. RGB verification/model forwards add evaluation I/O
and inference outside the original attack-query budget.

## Exact Kaggle workflow (run explicitly; no automatic matrix launcher)

From the reviewed feature/defense-preprocessing checkout, install requirements and
first run the standalone toy CPU smoke:

```bash
python -m defenses.square_smoke --output /kaggle/working/square-defense-smoke
```

Set actual mounted paths. HIST_SUBSET must be the historical256 subset; HIST_RUN
must be the completed Square1500 run for the SAME model/configuration (not a
separate Q100/Q500 schedule). The example paths are placeholders to replace:

```bash
VAL=/kaggle/input/visdrone-data-v1/data-v1/validation.json
ROOT=/kaggle/input/visdrone/VisDrone
HIST_SUBSET=/kaggle/input/stage4-square/HISTORICAL_UUID/subset.json
OUT=/kaggle/working/stage64
python -m defenses.square_cli import-cohort \
  --validation-index "$VAL" --historical-subset "$HIST_SUBSET" --output "$OUT" \
  --expected-index-sha256 bc5072937c1ae9c06a83b94e49785a8958ab1ec0db6fbcd9d9b87d149bdc9aa3 \
  --expected-subset-sha256 50d1ab09642c72b562bdda1d7f458f4fc00a569491f1673db7a8ff5d2c333091
COHORT="$OUT/stage6/validation-cohorts/COHORT_UUID" # Use emitted path.
python -m defenses.square_cli verify-cohort "$COHORT" --validation-index "$VAL"
```

Run the following block for ONE model; verify before proceeding. Choose each
model explicitly, set its existing trained run directory and corresponding
historical run, then repeat the SAME block:

| Model | MODEL directory example | HIST_RUN example |
|---|---|---|
| convnext_nano | /kaggle/input/baselines/convnext_nano/MODEL_RUN | /kaggle/input/stage4-square/convnext_nano/SQUARE1500_UUID |
| tinyvit | /kaggle/input/baselines/tinyvit/MODEL_RUN | /kaggle/input/stage4-square/tinyvit/SQUARE1500_UUID |
| convnext_base | /kaggle/input/baselines/convnext_base/MODEL_RUN | /kaggle/input/stage4-square/convnext_base/SQUARE1500_UUID |
| vit_base | /kaggle/input/baselines/vit_base/MODEL_RUN | /kaggle/input/stage4-square/vit_base/SQUARE1500_UUID |

```bash
MODEL=/kaggle/input/baselines/convnext_nano/MODEL_RUN
HIST_RUN=/kaggle/input/stage4-square/convnext_nano/SQUARE1500_UUID
WEIGHTS="$MODEL/best_weights.pt"
SHA=$(sha256sum "$WEIGHTS" | cut -d ' ' -f1)
python -m defenses.square_cli generate \
  --validation-index "$VAL" --cohort "$COHORT" --model-run "$MODEL" \
  --checkpoint "$WEIGHTS" --root "$ROOT" --output "$OUT" --device cuda \
  --epsilon-numerator 4 --max-queries 1500 --p-init 0.05 --seed 42 --batch-size 8 \
  --disk-headroom-mib 1024
BUNDLE="$OUT/stage6/generated-examples/GENERATED_UUID" # Use emitted path.
python -m defenses.square_cli verify-examples "$BUNDLE" --cohort "$COHORT" --checkpoint-sha256 "$SHA"
python -m defenses.square_cli compare --examples "$BUNDLE" --historical-run "$HIST_RUN" --output "$OUT"
# Inspect agreement.json and comparison.csv; differing trajectories are explicitly reproduced results.
python -m defenses.square_cli screen \
  --validation-index "$VAL" --cohort "$COHORT" --model-run "$MODEL" \
  --checkpoint "$WEIGHTS" --root "$ROOT" --examples "$BUNDLE" \
  --output "$OUT" --batch-size 8 --device cuda
SCREEN="$OUT/stage6/screenings/SCREENING_UUID" # Use emitted path.
python -m defenses.square_cli verify-screening "$SCREEN"
# Optional, user-controlled verified backup to a SEPARATE tree:
python -m defenses.square_cli backup "$BUNDLE" --output /kaggle/working/stage64-backup
python -m defenses.square_cli backup "$SCREEN" --output /kaggle/working/stage64-backup
# A screening backup is metadata only; also back up ALL five linked evaluations:
python - "$SCREEN" /kaggle/working/stage64-backup <<'PYBACKUP'
import sys
from pathlib import Path
from defenses.screening import read_screening
from defenses.artifacts import backup
inventory,_=read_screening(sys.argv[1])
for entry in inventory['evaluations']:
    print(backup(Path(entry['run']),Path(sys.argv[2])))
PYBACKUP
```

No CLI invocation automatically processes all four models. The loader binds
weights to model-run commit.json, uses pretrained=False, and rejects substitutes
or v2 variants. Full checkpoints require --checkpoint-format full and
--trusted-full-checkpoint (trusted files only). Verify historical checkpoint and
configuration agreement BEFORE interpreting any reproduction outcomes.

After copying all referenced bundles/results with original manifests:

```bash
python -m defenses.square_cli verify-screening \
  /kaggle/input/stage64-copy/stage6/screenings/SCREENING_UUID \
  --relocated-root /kaggle/input/stage64-copy
```

## Storage, I/O and remaining checks

For256 objects, paired FP32 payload is about294MiB (147MiB per half); batch8 is
about9.2MiB per atomic paired shard. Existing disk preflight reserves payload,
one extra shard,10% reserve and configurable headroom (default1GiB). No additional
full-size temporary bundle. Memory remains O(shard + evaluation batch), plus model
and CPU state snapshot. Query diagnostics may be large at1500 queries and add disk
usage; headroom must account for available capacity and other runs. No automatic
backup/deletion, Kaggle publication or resumed state. Retain all artifacts yourself.

Repeated checksum/semantic passes are intentionally retained. For five aligned
defenses, screening alone is roughly4+5*(4+2)=34 logical full shard read passes,
plus generation/comparison/inventory verification. OS caching can change actual
physical I/O; no GPU timing claim is made. performance.runtime_seconds excludes
final semantic publication and post-read checks, as previously documented.

CPU tests use generated images, small query budgets and toy oracles; they test
bookkeeping, failure gates, exact same-CPU comparison and selected-grid portability,
not real robustness. Real256-cohort import, all trained models, GPU numerical
reproduction, memory/throughput and old-run diagnostics still require controlled
Kaggle preflight. Existing unrelated Stage5 workflow issues remain unchanged.
