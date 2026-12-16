# Stage5: sensitivity of preprocessing to fixed patch placement

Base: PR11 / d2e1f6e888d4172f799b4cc173920b88f0af7c5e.
All implementation files use placement_*.py. No transfer_*.py, attack, training,
metric/bootstrap or Median implementations are edited; the historical protected
protocol source hash is unchanged.

## Design and source

4 sources ×4 targets ×3 areas (.05,.10,.15) ×3 defenses (historical indices0/4/6)
×3 placement seeds (42/43/44) =432 conditions. Frozen1024 objects/349 images:
442368 prediction rows,4320 per-class rows. Import144 seed42 cells verbatim;
evaluate288 new cells, exactly294912 NEW patched predictions. Diagnostics/smoke
are separate and never contribute research cells.

Supply --history-root explicitly: the exact unpacked published Dataset root
containing manifest.json, cells/, clean-caches/, matrices/ and reports/. No slug
is assumed or searched. The source session65ba651c25494399852e7f131b6792b7,
matrixcf78a142a3e54dccba80574f9962c45e, and all four SHA pins are in
placement_inputs.PINS. Existing verify_unpacked() and validate_matrix() verify
the entire source; the matrix/report manifest hashes are checked separately.
The original archive SHA is retained as provenance; unpacked verification checks
the pinned unpacked inventory, not a nonexistent ZIP. Source files are never
rewritten. The new session embeds a verbatim historical publication to permit
independent portable verification (at the cost of extra disk/read I/O).

placements(sample_ids,area,seed) supplies every coordinate, independently of
source/target/defense/batch order. Seed42 coordinates must match history. Seed43/44
Identity is evaluated FIRST per source/target/area/seed; the two active defenses
use that same-seed Identity baseline. No rotation, scaling, optimization or patch
retraining. All clean predictions are reused from the verified source; only
patched images are queried for new research cells. FP32/batch4, deterministic
algorithms, warn_only=False, TF32/cudnn benchmark off; one target in GPU memory.

## Inputs and proof compatibility

Attach the frozen indices, original source pixels, four baseline model datasets
and twelve trained patch datasets listed in docs/protected_patch_transfer.md,
plus the COMPLETED protected-transfer output Dataset. Pass a path-only copy of
configs/stage5_matrix.json with current root, validation_index, and an additional
train_index path (the file itself, not just its hash). The old subset path is
unused: the cohort is verified directly from the protected source and the frozen
validation index; no selection is regenerated. Model/patch discovery uses the
explicit dataset roots in that config. --registry accepts the existing four-model,
twelve-patch registry if discovery is ambiguous.

Preflight verifies checkpoints/model IDs/variant/training metadata, native patches,
patch manifest hashes, input geometry/normalization, index hashes, all source-image
hashes, cohort identities and selected GRID parameters. Existing sealed Identity
and clean-cache proofs are checked against the HISTORICAL protocol and actual
runtime/hardware. The default proofs are embedded in the historical matrix.
Optional --identity-proof and --cache-proof must be supplied together.

If a proof cannot be reused, explicitly run the corresponding new diagnostic:

```bash
python -m defenses.placement_cli identity-parity --history-root "$HISTORY" --data-config "$DATA" --output "$OUT" --backup-root "$BACKUP"
python -m defenses.placement_cli cache-parity --history-root "$HISTORY" --data-config "$DATA" --output "$OUT" --backup-root "$BACKUP"
```

These reproduce predictions and use the original proof schemas, validators,
normalization and numerical requirements without modifying historical files.
They record placement producer hashes. An incompatible historical runtime/GPU
cannot be authorized merely by rerunning: old validators still reject it, retain
failed diagnostics and require alignment of the environment. Pass the successful
new proof paths together to preflight/smoke/matrix/resume. Research cannot start
with diagnostic-only/unapproved context. Neither diagnostics nor main inference
runs automatically. Replaced proofs change the new protocol; a partial session
must resume with its ORIGINAL proofs/configuration.

## Execution

notebooks/08_patch_placement_sensitivity.ipynb supplies executable Python cells
using sys.executable/subprocess.run(cwd=REPO,check=True). Replace the explicit
historical mount placeholder and inspect all input paths. Install timm1.0.22
without replacing torch/CUDA dependencies. Sequence:

```bash
OUT=/kaggle/working/stage5-placement-sensitivity
BACKUP=/kaggle/working/stage5-placement-sensitivity-backup
HISTORY=/exact/mounted/protected/publication
DATA=/kaggle/working/placement-data.json
python -m defenses.placement_cli preflight --history-root "$HISTORY" --data-config "$DATA" --output "$OUT" --backup-root "$BACKUP"
python -m defenses.placement_cli smoke --history-root "$HISTORY" --data-config "$DATA" --output "$OUT" --backup-root "$BACKUP"
# Explicit opt-in only after successful preflight and the separate seed43 smoke:
python -m defenses.placement_cli matrix --history-root "$HISTORY" --data-config "$DATA" --output "$OUT" --backup-root "$BACKUP"
python -m defenses.placement_cli resume --session "$OUT/sessions/UUID" --history-root "$HISTORY" --data-config "$DATA" --output "$OUT" --backup-root "$BACKUP"
python -m defenses.placement_cli verify --session "$OUT/sessions/UUID"
python -m defenses.placement_cli backup --session "$OUT/sessions/UUID" --output "$BACKUP"
python -m defenses.placement_cli report --session "$OUT/sessions/UUID" --output /kaggle/working/placement-report-rebuild
python -m defenses.placement_cli verify-unpacked --root /exact/published/root --manifest-sha256 EXTERNALLY_RETAINED_SHA
```

Each unique session contains history/, both proof bundles, cells/<UUID>, inventory,
report and manifest. Each cell has final predictions.csv/metrics/per_class/timing,
and new cells have the existing append-only journal/prefix pointer. Source seed42
timing is retained, no invented timing for imports or cached clean predictions.
Completed cells are semantically verified and skipped; failed partials retain
UUIDs/journals and are retried under NEW UUIDs. No batch-level resume. Progress,
config, history, proofs and completed cell bundles are backed up for interrupted
sessions. Restore the original sessions/UUID directory from backup to the original
output root; missing committed cells are restored from backup/cells/UUID. Existing
corrupt bytes fail, never silently replaced. Both working roots are temporary.

Semantic verification precedes final sealing. Final ZIP is stored OUT/archives/UUID
OUTSIDE the sealed session (so archive creation cannot invalidate its manifest).
publication.json records archive SHA and the unpacked manifest trust anchor; both
session and archive are backed up. Packaging is independent of the old240-cell
packer. A full historical publication is retained inside history/ for portable
verification; no trained weights or source image pixels are copied.

Private publication is MANUAL and disabled by default in the notebook: stage only
the verified ZIP, retain publication hashes externally and review a new private
Dataset id/license before kaggle datasets create (no --public). After attachment,
verify-unpacked requires the externally retained SHA and no models/images/GPU.

## Analysis and limitations

Existing metrics, ten-class F1, null denominators and ASR decomposition are reused.
Report contains full predictions, cell/per-class tables, explicit reuse origin,
per-seed aggregates by diagonal/off-diagonal/overall/area, seed mean/min/max/range,
scenario-level seed ranges, sign-stability counts, paired43−42/44−42 ASR/delta
contrasts and Recovery/new failure rates and counts. All raw metrics are proportions.
Bootstrap2000/source-image/seed42 uses ONE weight matrix shared across every seed,
source, target and defense. Nonlinear metrics are recomputed per replicate; groups
use equal scenario weights and propagate undefined constituents. Valid replicate
counts are recorded. PNG300dpi/PDF: per-seed transfer-type delta, area ASR,
Recovery versus induced failures, and mean/range source-target heatmaps.

Placement seeds are FIXED repetitions, not independent samples. No inference to
arbitrary placements, causal architecture effects or independently trained patches.
Common-correct cohorts may vary across defenses/seeds and remain secondary to the
fixed baseline-clean-correct cohort. Multiple contrasts are exploratory/unadjusted.
Repeated hashing, historical verification, pixel decoding and CPU bootstrap/report
regeneration have real costs. Profile actual Kaggle execution before scaling.

CPU tests use synthetic two-object cohorts. The432-cell integration explicitly
stubs external historical publication/proof readers, while exercising actual new
RGB/patch/filters/FP32 evaluation, journal, seed baseline validation, metrics,
bootstrap, resume, backup, archive and portable checks. A separate cache diagnostic
reproduction test uses the real existing cache proof validator. These do not prove
that the supplied real Dataset pins/checkpoints or T4 parity pass. Those checks
remain mandatory on Kaggle. No real experiments, GPU tests, training, dataset
publication or merging occur during implementation.

## Input I/O and report recovery follow-up
Only paths resolving inside /kaggle/input on a filesystem reporting ST_RDONLY
are treated as immutable. Permission bits alone never qualify. Preflight fully
verifies inputs; all input digests are rechecked when loading each target and
immediately before final sealing. Writable/unknown mounts retain per-new-cell
checks. Patch loading still validates its own manifest/content for every cell.

Report attempts are built in report-attempts/<UUID> and verified before atomic
publication to report/. Failed attempts remain for diagnosis. An old partial
report/ is moved to a retained legacy attempt; valid completed reports are reused.
Explicit resume from the reviewed initial e6ae343 implementation may change only
the implementation digest map: all scientific settings, inputs and proof hashes
must match. The original session/cell protocol stays intact; execution_update.json
records current implementation provenance. Unknown old implementations fail closed.
