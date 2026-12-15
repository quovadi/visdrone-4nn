# Protected universal Adversarial Patch transfer matrix

Branch `feature/patch-transfer-defense` starts exactly at
`d7620e177a8877b761fe33fd11c294257bcaf311` (PR #10). It is a new protocol and
publication; PRs #8/#9/#10, old sessions, weights, patches and indices are unchanged.
Scope: non-adaptive classification of fixed VisDrone object crops, not detection.

## Conditions and reuse

The ordered grid is source × target × area × historical defense index. The engine
loads one target at a time; rows of transfer matrices denote patch SOURCE and
columns denote TARGET classifier. Four models: convnext_nano, tinyvit,
convnext_base, vit_base; three areas .05/.10/.15. Historical indices are verified
against the serialized v2 GRID, with no remapping:

| Historical index | Transform |
|---|---|
| 0 | Identity |
| 3 | Gaussian, k=5, sigma=1.0 |
| 4 | Gaussian, k=5, sigma=1.5 |
| 6 | Deterministic Median, k=5 |
| 14 | JPEG, quality=50 |

240 complete conditions, with1024 distinct ordered sample IDs per cell:

| Provenance kind | Cells | Prediction rows |
|---|---:|---:|
| historical_identity | 48 | 49152 |
| historical_diagonal_defense | 48 | 49152 |
| new_off_diagonal_defense | 144 | 147456 |
| Total | 240 | 245760 |

The per-class table has2400 rows. Ninety-six imported cells must be compatible;
missing/incompatible history STOPS preflight. There is no fallback that silently
re-evaluates an old condition. Imported cell bundles embed verbatim historical
publications and immutable manifest references. Identity predictions retain their
original values in the common schema. No old protocol hash is rewritten.

## Input datasets and pins

These are the actual read-only defaults (all are required for live preflight):

```text
/kaggle/input/datasets/apricot88/visdrone-stage-5-patch-transfer-matrix-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-patch-preprocessing-defense-v2
/kaggle/input/datasets/apricot88/visdrone-data-v1-indices/train.json
/kaggle/input/datasets/apricot88/visdrone-data-v1-indices/validation.json
/kaggle/input/datasets/banuprasadb/visdrone-dataset/VisDrone_Dataset
/kaggle/input/datasets/apricot88/visdrone-convnext-nano-baseline-v1
/kaggle/input/datasets/apricot88/visdrone-tinyvit-baseline-v1
/kaggle/input/datasets/apricot88/visdrone-convnext-base-baseline-v1
/kaggle/input/datasets/apricot88/visdrone-vit-base-baseline-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-nano-patch-5pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-nano-patch-10pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-nano-patch-15pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-tinyvit-patch-5pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-tinyvit-patch-10pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-tinyvit-patch-15pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-base-patch-5pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-base-patch-10pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-base-patch-15pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-vit-patch-5pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-vit-patch-10pct-v1
/kaggle/input/datasets/apricot88/visdrone-stage5-full-vit-patch-15pct-v1
```

`configs/patch_transfer_defense.json` pins the supplied416-file original inventory,
canonical tree SHA73565d9b4428e5346cb77fc2719af4d5975d0642f8a56034087347b0b0a6d5ad,
original archive SHAa70dce3a54d8367c4173b6a18ebad0a92d53be999daede30652a2d4604d12570,
v2 protocol ad438e582237a02c8f6d7d854b75378de35651d8a59ba54d2017a209f29d64fb,
screening74846c3f080c4be59f94a337101a004c / manifest
7c397718ab19e944706566b7a9829d08d6e98a552fb19e4ddc722f1a3eeb28dc,
and report1a4f8f2c106d47749c5a96710ef11994 / manifest
1b41f4757089cf88e71c5f005f69cd83591acfd77306794f425fc74aa2c84b65.
There are1024 objects from349 images, placement seed42.

All original files are hashed, without hidden-file or extension exclusions.
The canonical mapping is relative POSIX path → file SHA, serialized by
`json.dumps(mapping, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('utf-8')`.
Extra/missing/changed files, symlinks and path escapes fail. For an original ZIP,
pass `--matrix-archive /exact/results.zip`; ZIP SHA is verified and safely extracted
to the new output cache, then the SAME416-file/tree digest is checked. For unpacked
input pass `--matrix-root /exact/root`. These options are mutually exclusive;
no recursive archive/root searching or silent path-prefix rewriting occurs.

Current mount paths override only location resolution. Old absolute paths and
the old Kaggle slug in metadata remain provenance; they are not opened or edited.
Models/patches are discovered ONLY in the named dataset roots in the existing
`configs/stage5_matrix.json`. Ambiguity fails: supply `--registry` with the existing
explicit model_run/checkpoint mapping and12 patch paths. For new mounts use copies
of configs with PATH edits only, passed consistently via `--config`/`--data-config`.
Research pins, defense indices and resampling settings cannot be overridden.

## Compatibility, clean cache and execution

Preflight reuses the Stage5 model/patch/subset validators and v2 readers. It
checks both frozen train/validation file SHAs, original subset/object identities,
checkpoint commit/weights identities, native patch dimensions/train provenance,
source/target labels, areas, saved placements/seed, input geometry and model
normalization. Every diagonal original clean AND patched prediction must equal
v2 baseline and Identity predictions. All180 v2 cells and point-report tables
are checked; selected diagonal cells are bound to their original baselines.

Compatibility compares relevant evaluation COMPONENTS, not whole experiment
hashes: v2 preprocessing/evaluator/metric source hashes, serialized transform/
codec settings, FP32 batch4, strict determinism, TF32 disabled, checkpoint/data
configs, source pixels and torch/torchvision/timm/numpy/Pillow versions. CUDA
runtime must agree; cache reuse requires the recorded target GPU hardware.
Different environments fail closed and need investigation, not a bypass flag.
Matplotlib/report paths and old slug strings are not classifier-compatibility keys.

Sixteen immutable clean caches (4 targets ×4 active defenses) are derived from
three verified diagonal areas each. ALL three must have identical ordered clean
predictions. Keys include target checkpoint/model, subset, source-image hashes,
RGB geometry/normalization, serialized defense/codec, implementation, FP32 and
numerical runtime/hardware. Each cache retains its three source-manifest references.
Every off-diagonal row checks cache sample/label/baseline consistency. Source,
patch area and batch position are intentionally absent from a clean-only key.

New processing is: existing dataset/rgb_transform → original CSV top/left patch
replacement → selected preprocessing → PixelModel normalization → target.
No new coordinates are drawn. Clean predictions are reused from the verified
cache, so NEW matrix inference queries only patched images. Strict algorithms
remain enabled, warn_only=False, TF32 off, no AMP/autograd/optimizer. State/buffers/
gradients/requires_grad flags are fingerprinted and training flags restored.
The deterministic median from v2 (stable sort, central element) is imported unchanged.
One target is loaded on GPU at a time and freed before the next.

Preflight also estimates disk requirements for cells, backup and ZIP (roughly
2.5GB conservative at1024 objects), before inference. Image decoding, complete
tree/hash checks and publication verification cause repeated I/O passes; these
checks are intentional. Raw RGB caching or image-loader redesign is outside scope.

## Metrics and inference limits

Primary ASR cohort is baseline-clean-correct. Shared delta is defended ASR minus
baseline ASR, negative means attack reduction. Conditional defended ASR uses the
defended-clean-correct cohort. Common-correct uses the INTERSECTION of the two
clean-correct sets; both baseline and defended rates use that intersection within
each defense. Its cohort varies across defenses and it is secondary, not a
replacement for the primary fixed-cohort comparisons.

Recovery numerator=baseline-clean-correct AND baseline-patched-wrong AND
defended-patched-correct; denominator=baseline successes. Newly induced failures
count baseline-clean-correct AND baseline-patched-correct made wrong; the
additional new-failure rate uses the corresponding previously patched-correct
eligible denominator. All counts/denominators are explicit, with null rates for
empty denominators. All ten classes contribute to macro-F1. Clean/patched
transitions are also reported over all objects; per-class tables include support,
F1, accuracy, ASR and denominators. Raw point metrics remain proportions.

Bootstrap uses2000 paired SOURCE-IMAGE cluster draws, seed42, nominal95% percentile
intervals; one shared image-weight matrix across ALL240 conditions. Every nonlinear
F1/ASR is recomputed in each draw. Undefined draws are recorded with valid counts;
an aggregate requires all constituent scenarios, never nanmean or crop pooling.
Each group assigns equal weights to its source-target-area scenarios. Groups:
48 individual scenarios,3 areas,4 sources,4 targets,16 pairs, diagonal/off-diagonal,
and overall (78 groups). All selected defense pairs, including Identity, receive
paired contrasts for shared ASR, common ASR and defended accuracy.

Architecture-effect tables use image-paired source/target marginals, centered
effects, pair contrasts, additive interaction residuals and source×target
difference-in-differences, by area and equally averaged across areas. These are
CONDITIONAL associations for the fixed trained models, twelve patch instances,
selected cohort and placement42. They are not causal architecture effects or
generalization to independently trained patches. Numerous unadjusted intervals
are exploratory; no confirmatory significance or multiplicity-controlled claim.
Ranking and Pareto compare ASR reduction, clean accuracy and clean macro-F1;
no automatic winner is chosen. Per-class metrics are point estimates.

New timing synchronizes CUDA around patched preprocessing/inference, plus total
wall time including data/patch/diagnostic CSV I/O. Cached-clean cost is NULL, not
zero. Reused diagonal timings are preserved verbatim from v2, measured for clean
PLUS patched processing. Identity retains only its originally recorded runtime,
if present, with no fabricated operation breakdown. Cost plots keep these scopes
separate; historical and new times must not be ranked as interchangeable latency.

## Commands, resume and artifacts

The ready notebook is `notebooks/07_protected_patch_transfer.ipynb`. It uses
`subprocess.run(..., cwd=REPO, check=True)` and sys.executable for Python commands.
Setup, all dataset pins, preflight, a small live smoke, full matrix, verification,
backup, optional report rebuild and manual private publication are separate cells.
Full matrix and publication require explicit notebook flags; neither runs in Codex.

```bash
python -m defenses.transfer_cli preflight
python -m defenses.transfer_cli smoke --max-samples 4
python -m defenses.transfer_cli matrix
python -m defenses.transfer_cli resume --session /kaggle/working/stage5-protected-transfer/sessions/SESSION_UUID
python -m defenses.transfer_cli verify --session /kaggle/working/stage5-protected-transfer/sessions/SESSION_UUID
python -m defenses.transfer_cli backup --session /kaggle/working/stage5-protected-transfer/sessions/SESSION_UUID --backup-root /kaggle/working/stage5-protected-transfer-backup
python -m defenses.transfer_cli verify --session /kaggle/working/stage5-protected-transfer-backup/sessions/SESSION_UUID --root /kaggle/working/stage5-protected-transfer-backup
```

Smoke queries at most16 objects, default4, for one off-diagonal median condition;
it also rechecks live defended-clean predictions against the cached prefix. Smoke
bundles are explicitly diagnostic and cannot be inserted into the240-cell grid.
Preflight/verify/report use no GPU inference. A matching matrix invocation resumes
its unique session automatically; multiple candidates require `--session`. Paths,
input identities and source hashes bind inference resume. Completed conditions
are verified and skipped; unsealed partials remain diagnostic and use a NEW UUID
on retry. No mid-cell resume. Missing whole committed local bundles can be restored
from verified backups; existing corrupted files fail rather than being overwritten.

```text
stage5-protected-transfer/
  smokes/<UUID>/                    # diagnostic only, never a research cell
  clean-caches/<UUID>/              # 16 records, immutable contract and predictions
  cells/<UUID>/                    # 240 complete cells + retained failures
    config/subset/baseline/metrics/per_class/timing.json, predictions.csv
    history/                       # verbatim old publication for imported cells only
    status.json, run_manifest.json
  matrices/<UUID>/                  # ordered inventory, cache inventory, protocol
    history_screening/              # original pinned screening publication
    history_report_manifest.json    # original pinned report manifest
  reports/<UUID>/                   # full tables, bootstrap, contrasts, effects, ranking
    matrices.json, reuse.csv, costs.csv, PNG/PDF, README, manifest
  sessions/<UUID>/                  # progress, result, final seal, results.zip
stage5-protected-transfer-backup/    # verified bundle/session/ZIP mirror
```

Every cell is semantically checked BEFORE sealing complete. New manifests include
the nested original manifests themselves. Matrix verification requires complete
ordered240 coverage,96/144 accounting, full sample coverage, cache agreement,
historical references, predictions, metrics and timing provenance. Output locks
prevent competing writers. Atomic writes and owned manifest-last backups permit
missing-file repair but reject mismatched existing files. Final seals are never
rewritten; a later backup/report failure retains all completed cells and diagnostics.
Both default roots are TEMPORARY Kaggle working storage: preserve the verified ZIP.

Reports are independently regenerable, with new IDs and no model/input access:

```bash
python -m defenses.transfer_cli report --matrix /kaggle/working/stage5-protected-transfer/matrices/MATRIX_UUID --output /kaggle/working/protected-report-rebuild
```

The final ZIP allowlists240 cells,16 caches, matrix, report and root SHA manifest.
No classifier/patch weights or VisDrone pixel files. Reports include245760 rows,
240 global rows,2400 class rows,78-group bootstrap/aggregates, paired contrasts,
conditional architecture effects, ranking, provenance and timing tables. For every
defense/area, figures show source-row/target-column ASR, delta and recovery;
additional plots compare source/target marginals, clean quality, costs and Pareto.
PNG is300dpi and PDF preserves text. No unlabelled percent/percentage-point conversion.

## Private publication and remote unpacked verification

The pipeline NEVER calls Kaggle publication APIs. After local/session and backup
verification, copy/link only results.zip into a fresh upload folder and create
dataset-metadata.json with your new private dataset id/title/license. Review the
metadata, then explicitly run `kaggle datasets create -p UPLOAD_DIRECTORY` (no
--public). Do not blindly create again after a403/uncertain result: retain logs,
SHA and investigate access. The notebook leaves publication disabled by default.

Keep `result.json`'s archive SHA and `unpacked_manifest_sha256` EXTERNALLY. Once the
new Dataset is attached (or the ZIP is extracted), verify actual remote content:

```bash
python -m defenses.transfer_cli verify --unpacked-root /kaggle/input/datasets/apricot88/YOUR_PRIVATE_DATASET --manifest-sha256 TRUSTED_UNPACKED_MANIFEST_SHA256
```

The explicit root must contain manifest.json and the published kind/UUID folders;
extra/missing/changed files or ambiguous matrix/report publications fail. Remote
verification recomputes point metrics, caches, coverage, bootstrap and report
tables. It needs no original models, pixels, historical mount paths or GPU.
Use the recorded numerical versions for exact bootstrap recomputation. A remote
file listing alone is NOT cryptographic verification. Neither API publication nor
remote success is claimed by local CPU tests.

## CPU and CUDA checks

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m pytest -q
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m defenses.transfer_cli smoke --synthetic --output /tmp/protected-smoke-new
python -m compileall -q defenses tests
git diff --check
```

Synthetic smoke creates tiny original/v2 histories using the existing fixture
helpers (no optimization/pretrained downloads), then queries a diagnostic prefix.
Integration tests assemble240 tiny conditions with96 imports and144 real toy-model
evaluations, exercise interruption/restore/verification/ZIP/report rebuild and
confirm no clean inference queries. These are not VisDrone research results.
CUDA tests skip honestly without actual CUDA. On Kaggle run the live smoke and
`python -m pytest -q tests/test_median_preprocessing.py` before full evaluation;
retain device/runtime evidence and verify GPU cases actually ran.
Real mounts/pins, T4 identity/cache parity, resource use and defense effectiveness
still require Kaggle validation. No training, adaptive attacks or full real matrix
is executed during implementation.
