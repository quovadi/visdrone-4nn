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

The v2 **mounted dataset root** is the second directory above. Its publication
contains `final_manifest.json`, `SHA256SUMS.json`, `config.json` and `results/`.
The **artifact root** consumed by preflight is explicitly:

```text
/kaggle/input/datasets/apricot88/visdrone-stage5-patch-preprocessing-defense-v2/results
    manifest.json
    evaluations/
    screenings/
    reports/
```

This inner root is the default `screening_root` in the protected config. Override
it with `--screening-root /exact/artifact/root` on every inference command when
mount locations differ. The outer publication files remain immutable; this flag
does not change trusted screening/report manifest SHAs. There is no recursive
artifact discovery, fallback from an outer root, or relaxed verification.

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

Before matrix execution, run the separate **`cache-parity` diagnostic**. It loads
all four targets sequentially and recomputes defended-clean predictions for each
of the four active defenses on the ENTIRE ordered frozen 1024-object cohort:
16 conditions, exactly **16384 predictions**. This includes initially incorrect
objects. It uses historical batch size4 (including matching batch boundaries),
FP32, existing RGB/preprocessing/PixelModel normalization, strict determinism,
warn_only=False and TF32/cudnn benchmark disabled. Every prediction must match
its verified historical cache; equal aggregate accuracy is insufficient.

The sealed `cache-parities/<UUID>` records each reference/live prediction, sample
identity and cache-contract SHA, checkpoint hashes, protocol SHA, actual GPU model,
compute capability/memory, Python/library/CUDA/cuDNN versions, numerical settings,
and pre/post model fingerprints/training flags. `mismatches.json` names every
mismatch sample and both predictions. A fully executed mismatch/state-failure
check is sealed with `summary.passed=false`: a completed DIAGNOSTIC is not a
successful parity proof. Incomplete errors retain an unsealed failed diagnostic
and its committed prediction prefix. Nothing regenerates or replaces old caches.

`matrix` and `resume` require `--identity-parity` and `--cache-parity /exact/cache-parities/UUID`, verified
against the current protocol, all16 contracts/checkpoints and actual current
hardware/runtime. Missing/failed/synthetic-for-real/incompatible results are
rejected before session creation. The selected manifest SHA binds the session
and its result; the proof is copied verbatim inside the final matrix publication,
so CPU-only relocated verification requires no original GPU. Reuse the SAME
parity proof for resume; a new incompatible environment or protocol needs review
and a new session. When restoring interrupted work, restore that original UUID
bundle byte-for-byte to the working output from its verified backup before resume
(e.g. `backup_bundle(BACKUP/'cache-parities'/UUID, OUTPUT)` from
`defenses.transfer_artifacts`). Do not rerun parity and substitute a new UUID/seal
in an existing session. Source and destination backup roots must remain separate. No historical session is migrated or rehashed.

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
paired contrasts for shared ASR, common defended ASR, defended accuracy and
`common_asr_delta` (defended minus baseline ASR on that defense's common cohort).
The common cohorts CAN DIFFER between defenses. Direct common-defended-ASR
differences are not fixed-population superiority; paired common-delta comparisons
also remain conditional secondary analyses. Primary comparisons retain the same
baseline-clean-correct cohort. The paired image weights are shared for all these
contrasts; no metric or historical prediction is redefined.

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
Setup, all dataset pins, preflight, a small live smoke, full cache parity, matrix, verification,
backup, optional report rebuild and manual private publication are separate cells.
Full matrix and publication require explicit notebook flags; neither runs in Codex.
The notebook refuses to enable the matrix until the small off-diagonal Median CUDA smoke, original Identity parity,
and full 16384-prediction clean-cache CUDA parity diagnostic have succeeded
under the preflight protocol. These diagnostics are separate operations.

```bash
python -m defenses.transfer_cli preflight
python -m defenses.transfer_cli smoke --max-samples 4
python -m defenses.transfer_cli cache-parity
# Use the exact successful cache_parity path printed above (never a failed diagnostic).
python -m defenses.transfer_cli matrix --identity-parity /kaggle/working/stage5-protected-transfer/identity-parities/IDENTITY_UUID --cache-parity /kaggle/working/stage5-protected-transfer/cache-parities/PARITY_UUID
python -m defenses.transfer_cli resume --session /kaggle/working/stage5-protected-transfer/sessions/SESSION_UUID --identity-parity /kaggle/working/stage5-protected-transfer/identity-parities/IDENTITY_UUID --cache-parity /kaggle/working/stage5-protected-transfer/cache-parities/PARITY_UUID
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
  cache-parities/<UUID>/            # separate full clean-cache diagnostic, passed flag
    config/subset/summary/mismatches/models.json, predictions.csv
    predictions.partial.csv, diagnostic_prefix.json, status.json, run_manifest.json
  smokes/<UUID>/                    # diagnostic only, never a research cell
  clean-caches/<UUID>/              # 16 records, immutable contract and predictions
  cells/<UUID>/                    # 240 complete cells + retained failures
    config/subset/baseline/metrics/per_class/timing.json, predictions.csv
    predictions.partial.csv        # new cells: append-only diagnostic journal
    diagnostic_prefix.json          # atomically committed byte length, count, SHA
    history/                       # verbatim old publication for imported cells only
    status.json, run_manifest.json
  matrices/<UUID>/                  # ordered inventory, cache inventory, protocol
    cache_parity/                   # verbatim successful full diagnostic + manifest
    history_screening/              # original pinned screening publication
    history_report_manifest.json    # original pinned report manifest
  reports/<UUID>/                   # full tables, bootstrap, contrasts, effects, ranking
    matrices.json, reuse.csv, costs.csv, PNG/PDF, README, manifest
  sessions/<UUID>/                  # progress, result, final seal, results.zip
stage5-protected-transfer-backup/    # verified bundle/session/ZIP mirror
```

New-cell diagnostic I/O is linear: append ONLY each new CSV batch, flush/fsync,
then atomically publish `diagnostic_prefix.json` containing the committed byte
length, row count and incremental SHA-256. A failure during append or pointer
publication leaves the previous verified prefix usable; a trailing uncommitted
fragment is ignored only for failed-run diagnostics. Inspect it using
`defenses.transfer_predictions.read_prefix(run, defenses.transfer_evaluation.FIELDS)`.
The final ordered `predictions.csv` is written atomically ONCE. Sealed readers
require exact journal/final CSV equality and no uncommitted tail. Both CSV copies
remain covered by the manifest (linear extra storage). No batch-level inference
resume is implemented: a failed cell is retried under a new UUID; completed cells
are resumed between cells. Timing still includes diagnostic I/O, whose cost has
changed; earlier measurements remain unchanged and are not latency equivalents.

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
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 python -m defenses.transfer_cli cache-parity --synthetic --output /tmp/protected-parity-new
python -m compileall -q defenses tests
git diff --check
```

Synthetic smoke creates tiny original/v2 histories using the existing fixture
helpers (no optimization/pretrained downloads), then queries a diagnostic prefix.
Integration tests assemble240 tiny conditions with96 imports and144 real toy-model
evaluations, exercise interruption/restore/verification/ZIP/report rebuild and
confirm no clean inference queries. These are not VisDrone research results.
CPU parity fixtures are explicitly synthetic and normally contain2 objects
(32 predictions). The separate synthetic1024 fixture checks16384-row accounting
with stubbed image/filter work; it is NOT evidence of real historical parity.
These proofs cannot authorize a real matrix. CUDA tests skip without actual CUDA.
On Kaggle run the live smoke, full `cache-parity`, and
`python -m pytest -q tests/test_median_preprocessing.py` before full evaluation;
retain device/runtime evidence and verify GPU cases actually ran.
Real mounts/pins, T4 identity/cache parity, resource use and defense effectiveness
still require Kaggle validation. No training, adaptive attacks or full real matrix
is executed during implementation.


## Historical timm runtime bridge (PR11 follow-up)

Original 48 Identity evaluations recorded torch2.11.0+cu130,
torchvision0.26.0+cu130, timm1.0.30, CUDA13.0; original NumPy/Pillow were NOT
recorded and are not invented. Defense v2 and the new experiment retain timm1.0.22
(and their exact recorded torch/torchvision/NumPy/Pillow/CUDA/codec versions).
The notebook explicitly installs `timm==1.0.22` with `--no-deps` after setup,
so this does not change CUDA/PyTorch dependencies. Only this explicit 1.0.30→1.0.22 transition is conditionally bridgeable; any other
runtime difference fails. Exact matching histories still require Identity parity.
All existing source, checkpoint, patch, geometry, normalization, deterministic,
TF32, T4/hardware, subset, placements and artifact integrity checks remain intact.

Preflight now reports `structural_passed`, `runtime_bridge=pending_identity_parity`,
`research_authorized=false`. It establishes structural/component validity and
12 exact diagonal Identity agreements through pinned v2/original artifacts;
it does NOT establish numerical compatibility for 36 off-diagonal conditions.

Run the separate diagnostic before research:

```bash
python -m defenses.transfer_cli preflight
python -m pytest -q tests/test_median_preprocessing.py
python -m defenses.transfer_cli smoke --max-samples 4
python -m defenses.transfer_cli identity-parity
python -m defenses.transfer_cli cache-parity
python -m defenses.transfer_cli matrix --identity-parity /kaggle/working/stage5-protected-transfer/identity-parities/IDENTITY_UUID --cache-parity /kaggle/working/stage5-protected-transfer/cache-parities/CACHE_UUID
python -m defenses.transfer_cli resume --session /kaggle/working/stage5-protected-transfer/sessions/SESSION_UUID --identity-parity /kaggle/working/stage5-protected-transfer/identity-parities/IDENTITY_UUID --cache-parity /kaggle/working/stage5-protected-transfer/cache-parities/CACHE_UUID
```

Identity parity verifies all original clean references agree for each target,
then reproduces 4×1024 clean predictions and 36×1024 off-diagonal patched
predictions: **4096 + 36864 = 40960 new diagnostic predictions**. Identity is
applied before PixelModel normalization; original source patches, coordinates,
batch4, full cohort, FP32, strict determinism and disabled TF32 are preserved.
No patch optimization, new placement or historical cache replacement occurs.
All ordered predictions must match, even a single mismatch fails closed.
These predictions do not add research cells: accounting stays 96 reused/144 new.

`identity-parities/UUID` contains original `references.json`, `diagonals.json`,
per-example `predictions.csv`, the existing committed-prefix journal,
`summary.json`, `mismatches.json`, `models.json`, full protocol/configuration and
manifest. Original runtime bridge records and all original/v2 references, source
and implementation digests, model/patch/cohort/placement hashes and current
hardware/runtime are bound by the protocol. Pre/post model states and numerical
policy are checked. Complete mismatching diagnostics are sealed with passed=false;
incomplete errors retain failed unsealed prefixes. Both are rejected as proofs.

Matrix/resume require BOTH compatible successful proofs, checked against current
hardware/runtime and protocol before session creation. Both manifest hashes bind
session/config/result and both bundles are embedded verbatim inside the final
matrix and portable publication. CPU-only verification of the publication needs
no models/source pixels/current GPU. Retain the SAME two proofs on resume; restore
their original UUID bundles from verified backups. Changed implementation hashes
require NEW diagnostics/session; old artifacts are never migrated or rewritten.
There is no dependency from either diagnostic to a research session or to the
other diagnostic, avoiding circular authorization.

The notebook enforces structural preflight, separate Median smoke, successful real
Identity parity (4096/36864) and clean-cache parity (16384) before explicit opt-in.
CPU fixtures are synthetic two-object cohorts (8/72 Identity predictions) and
are not evidence for the real T4 runtime bridge. Real Kaggle validation remains
mandatory. Only targeted regression/integration tests are run for this follow-up.

A successful bridge establishes ordered classification agreement for these fixed
checkpoints, patches,1024 objects and historical placements. It does not establish
logit equality or numerical equivalence on unseen inputs. Historical NumPy/Pillow
versions remain unknown; exact agreement of the prescribed predictions is the
empirical evidence, not an invented version history.
