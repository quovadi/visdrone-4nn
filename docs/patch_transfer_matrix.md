# Stage 5: full Adversarial Patch transfer matrix

The new `matrix` command is orchestration ONLY, based on checked0f1462c6.
It never optimizes patches or changes crop geometry, preprocessing, placements,
metrics or classifiers. All12 trained patches and four baseline-v1 weights must
already be attached. The separate feature/patch-transfer-matrix branch does not
merge or modify the Stage6 defense branch/PR8.

## One command on Kaggle

From `/kaggle/working/visdrone-4nn-stage5` on feature/patch-transfer-matrix:

```bash
python -m attacks.adversarial_patch matrix
```

This command performs read-only input preflight, validates/reuses the REQUIRED
Nano->Nano5% run, evaluates only missing cells (47 if only that run exists), backs
up each verified cell, and produces the full report/export/ZIP/upload directory.
It does NOT publish a Kaggle Dataset. A complete one-cell notebook is provided in
`notebooks/05_patch_transfer_matrix.ipynb`; it installs project requirements and
invokes this command, without preparing data or training.

To check inputs first without any GPU inference:

```bash
python -m attacks.adversarial_patch matrix --preflight-only
```

Preflight loads one model at a time on CPU using the existing strict trained
classifier loader (pretrained=False). Execution then loads one target on CUDA and
runs its missing source/area cells sequentially, releasing it before the next.
The existing evaluate_patch() runs FP32 inference with frozen eval-mode weights,
batch4, placement42, complete predictions/metrics and atomic Stage5 publications.
The existing seed_everything(42) setup is reused before execution, including
its deterministic CUDA/TF32 settings; no new numerical preset is introduced.

## Exact reference configuration

`configs/stage5_matrix.json` fixes the requested attached dataset directories,
image root, index/file/canonical hashes, source-training4096 subset hash,1024
validation subset, placement42, batch4 and required Nano result. It contains NO
model weights or data. No subset creation/preparation is invoked.

The required existing run is
`/kaggle/working/stage5-transfer/evaluations/f909227932ed42d4a3b7d78667ed6ab1`.
The command checks verify()/read_evaluation(), identity, metadata, source/target
checkpoint, patch SHA dcb828fe..., frozen objects, subset file/canonical SHA and
seed. It additionally requires687 clean-correct and194 successful attacks;
clean accuracy687/1024, adversarial accuracy543/1024 and ASR194/687 are compared
as exact fractions (the brief's percentages are rounded). Missing/corrupt/wrong
required result stops preflight. It is never silently replaced or recomputed.

Patch preflight verifies ALL12 manifests/tensors/metadata/config/train subsets,
common ordered training objects, hashes, sample size4096/seed42, expected full
PatchConfig and EXACTLY500 successful optimizer updates. A run with500 configured
iterations but fewer actual updates fails; metadata is not repaired. Geometry,
realized area/side, source architecture/variant/checkpoint and FP32 range are
checked. Every source checkpoint must equal that architecture's attached baseline.

All4 baseline loaders verify best_weights.pt against MODEL_RUN commit.json,
registered architecture/weight tag and recorded preprocessing. Train and validation
index hashes must match the reference metadata. Source images/bounds for all
selected validation records are checked. Holdout is never opened. Full input
manifests/checkpoint/index/subset hashes are rechecked during execution.

Discovery scans ONLY each explicitly named dataset root in the configuration,
never all Kaggle inputs. Each dataset must contain exactly one complete baseline
publication or one patch bundle. Multiple versions/copies or foreign bundles
raise an error instead of choosing the first/latest. For separate metadata/weights
or deliberately selected directories, provide an explicit registry:

```json
{
  "models": {
    "convnext_nano": {"model_run":"/path/MODEL_RUN", "checkpoint":"/path/best_weights.pt"},
    "tinyvit": {"model_run":"/path/MODEL_RUN", "checkpoint":"/path/best_weights.pt"},
    "convnext_base": {"model_run":"/path/MODEL_RUN", "checkpoint":"/path/best_weights.pt"},
    "vit_base": {"model_run":"/path/MODEL_RUN", "checkpoint":"/path/best_weights.pt"}
  },
  "patches": ["/path/PATCH_UUID", "... ALL12 exact patch bundle directories ..."]
}
```

```bash
python -m attacks.adversarial_patch matrix --registry /kaggle/working/registry.json
```

`--config` permits an explicitly reviewed different experiment configuration;
changing it changes the protocol identity and cannot silently resume the old
ledger. Synthetic CPU fixtures are explicitly tagged and are not real baselines.
Reference settings default to synthetic=false and require CUDA execution.

## Reuse, failure and resume

Key=(source_model,target_model,area_fraction), rows=source, columns=target. The plan
contains48 unique keys, grouped by target. Only output/evaluations direct children
and the explicitly required Nano path are considered, not arbitrary directory
search. Every completed candidate is checked against exact full source metadata,
checkpoint/patch/subset/file hashes, resolved target preprocessing, original
objects/labels/boxes/rows, placement42 and batch4. Per-target clean prediction
signatures must match between patches. Different directories claiming the same
cell fail as duplicates, even if metrics agree. A conflicting completed result
fails closed; it is not automatically adopted or replaced by another run.

Failed/running/unpublished partial evaluations are retained and listed as skipped
partial diagnostics; they are not treated as completed. A missing manifest on a
completed claim is corruption and stops execution. After interruption, rerun the
SAME command: verified completed cells are skipped, and the next missing cell
starts in a new UUID directory. No per-batch inference resume is implemented.

`matrix-runs/UUID/config.json` owns a protocol-fingerprinted ledger. Unique matching
ledgers are auto-resumed; ambiguity requires `--matrix-run /path/UUID`. Paths,
source identities and output/backup roots are bound to its protocol. A flock
prevents concurrent writers. Each completion is read/recomputed, backed up, then
committed atomically in progress.json. Failure writes failed status/traceback and
preserves completed results. An entirely missing previously committed local run
can be restored from its verified backup; a corrupt existing run is never blindly
overwritten. The required Nano result must be present/valid at preflight.

Backup is idempotent: existing files are SHA-checked, not overwritten. New matrix
copies have an external owner claim; after interruption, only missing files in
an owned copy are repaired atomically and the original manifest is committed last.
Foreign/unowned partial copies or corrupt existing files stop with a diagnostic.
Keep them for investigation; do not delete results blindly to bypass checks.
Verified legacy backups are accepted without writes.

Default backup is `/kaggle/working/stage5-transfer-backup`, separate from the main
`/kaggle/working/stage5-transfer`. BOTH are Kaggle temporary working storage; backup
is not durable against loss of the whole notebook session. Download/save the
verified ZIP or publish privately yourself. No automatic deletion or cleanup is
performed. A report plotting failure preserves all48 evaluations; a restart can
retry report generation without repeating inference.

## Final publications and analysis

After exactly48 cells the orchestrator calls existing patch_report.report with
allow_partial=False, validates12 source-area patches,1024 objects/cell, full
coverage, shared inputs and unchanged target clean predictions, then checks all
required PNG/PDF exports and plotting status. No partial report is substituted.

```text
stage5-transfer/
  subsets/1ce38.../                    # original, unchanged
  evaluations/<48 UUID directories>/   # includes original f909...
  reports/<UUID>/                     # existing report schema
  matrix-runs/<UUID>/
    config.json, progress.json, status.json, traceback.txt (on failure)
    completed_progress.json, final.json, result.json, matrix_manifest.json
    exports/<UUID>/
      comparison.csv                  # all48 global metric rows
      per_class.csv                   #480 source/target/area/class rows
      predictions.csv                 #49152 original paired prediction rows
      matrix.json, export_manifest.json
    results.zip
    upload/results.zip                # hard link, no extra local ZIP payload
    upload/dataset-metadata.json
stage5-transfer-backup/
  subsets/<original subset UUID>/
  evaluations/<same48 UUIDs>/
  reports/<report UUID>/
  matrix-runs/<same UUID>/             # mirrored ledger, export and ZIP
```

The existing report renders three4x4 ASR heatmaps, diagonal comparisons and all12
patch patterns, PNG300dpi/PDF. Consolidated tables retain clean/adversarial
accuracy, ASR, clean/adversarial macro-F1/drop, success/clean-correct counts and all
per-class ASR/adversarial accuracy/clean+adversarial F1. Null conditional ASR remains
null (CSV blank). ASR is a fraction in JSON/CSV; plots label percentages. No
bootstrap/significance claims are added.

ZIP contents are allowlisted verified evaluation/report bundles, the original frozen subset bundle, consolidated
exports and immutable final progress/configuration snapshots. NO VisDrone images,
source patch training state or baseline weights are included. CRC and SHA of each
member and complete coverage are checked; a completed matrix manifest binds final
files. Final verification rechecks every source/backup evaluation, report, export
and archive. Completed matrix publications are read-only on subsequent invocation.
Full verification is I/O/CPU work and may take time even when GPU inference is
skipped. It is not a GPU benchmark.

## Verification and private Kaggle upload

Keep the final emitted result.json paths and inspect coverage/metrics. Repeating
`matrix` verifies a completed publication and returns it without GPU inference.
Inspect the prepared upload directory before sending. License metadata defaults
to `other`; review it for your private dataset policy before publishing (editing
completed metadata in place invalidates its seal; make a separate upload copy if
needed). The private dataset id is apricot88/visdrone-stage5-patch-transfer-matrix-v1.

```bash
# Explicit USER action after the experiment and archive verification:
kaggle datasets create -p /kaggle/working/stage5-transfer/matrix-runs/MATRIX_UUID/upload
# No --public flag: private creation. Never run create blindly if the dataset exists.
```

Kaggle API is not invoked by matrix. If file upload reports success but a later
verification returns403, retain the CLI stdout/stderr and file checksum, record
"file transfer reported complete; remote verification forbidden", and inspect
the dataset in the owner account. Do NOT infer that creation failed and retry
create automatically: it could create duplicates. If dataset existence/status is
unknown, stop and resolve access. No remote creation/403/success is claimed by
this implementation. Use a consciously reviewed dataset version operation only
once the existing dataset is confirmed.

## CPU development validation

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
python -m compileall -q attacks tests
python -m attacks.adversarial_patch matrix --help
git diff --check
```

Tests build synthetic patch/cohort/baseline metadata and known prediction rows,
exercise resume/reuse/failure/backup, and assemble a full synthetic48-cell report
with49152 rows. The synthetic full-matrix test bypasses GPU inference with a
fixture evaluator; it does NOT measure trained model accuracy or run real48
experiments. Actual Kaggle dataset nesting, strict training update counts,
required Nano run and T4 memory/throughput still require the real preflight.
