# Stage7: independent clean and adversarial fine-tuning

Base PR12 commit d2262356eed4bfe996f303ebefb8c802ef32e651. Independent
adversarial_training/ package; no old attack, preprocessing, baseline training,
cohort, weights, results or PR8 changes. No automatic PR merges.

## Design

Four baseline-v1 architectures (convnext_nano,tinyvit,convnext_base,vit_base),
plus clean-ft-v1 and adversarial-ft-v1 for each:4 historical/8 NEW models.
Each group starts from the SAME strict baseline checkpoint/commit SHA; timm
pretrained downloads are disabled. All parameters train, ten output classes,
no added layers. PixelModel normalization is inside the graph, exactly once.
New compact weights include PixelModel state and use a separate loader/schema;
old baseline loaders cannot be used to relabel these weights as baseline-v1.

Default final candidate:8192 train crops,3 epochs,batch4,AdamW lr1e-5 CONSTANT,
weight decay.05,seed42. Only train size/epochs may be revised BEFORE research_plan
is frozen. All8 runs share the frozen configuration/cohort/catalog/runtime/code.
One target/group per command, global output training lock. Duplicate research
run creation is refused; use explicit resume. No batch/architecture reduction on OOM.

Train subset: sorted uniform random.Random(42).sample of original train rows,
without replacement. Keep every selected size/class, original coordinates and
annotation line. Development: deterministic shuffled SOURCE IMAGES, taking ALL
objects until at least512, excluding the union of Stage5 and Square images.
Actual size may exceed512 and is recorded. Insufficient eligible images fails.
Train/development/evaluation source images are disjoint. Evaluation remains the
Stage5 frozen1024 crops/349 images; optional Square uses its original256 objects.
All known train/validation/evaluation/Square SHA pins are constants in cohorts.py.
Only train.json/validation.json are accepted, never holdout. Existing read_subset,
read_train, selected_validation and canonical_hash are reused; JSON tuples/lists
are compared canonically. Cohort manifests record IDs,boxes,classes,index rows,
lines,class/size distributions and source-image counts, and revalidate selection.

Both groups: same RGB geometry and private per-sample horizontal flip p=.5,
same shuffled order, same planned updates. Order/flip SHA recorded each epoch.
PGD seeds depend on training seed+epoch+sample ID, not batch position/group.
PGD-4 epsilon4/255 alpha1/255, one random start, calls attacks.core.generate
UNCHANGED. FP32 eval-mode inner generation, detached outputs; checks range/Linf,
finite values, buffers, parameter versions/gradients and train/eval restoration.
Global RNG is not used by augmentations/random starts. Clean-ft loss=CE;
adversarial-ft uses ONE concatenated batch forward with
.5 CE(clean)+.5 CE(adversarial), then ONE optimizer step. BatchNorm is in train
mode on this concatenated batch; it is not silently frozen or split.

Epoch0 metrics are recorded. After each epoch: SAME development PGD-10 epsilon4/255,
alpha1/255, seed42 per-sample convention, FP32. Robust accuracy denominator is ALL
objects and requires clean AND attacked correctness. Best is among NEW epochs:
maximum robust accuracy, then clean macro-F1, then earlier epoch. Evaluation1024
is NEVER queried for checkpoint selection. Last/best compact states are separate.

## Environment and inputs

Attach frozen train/validation indices, original VisDrone pixels, the ORIGINAL
Stage5 unpacked Dataset apricot88/visdrone-stage-5-patch-transfer-matrix-v1
(including subsets/1ce38cc55dee4b8695d10779988f8b35/subset.json), original Square
subset256 JSON, and the four baseline model datasets listed in the previous
notebooks. Explicit paths are required; no dataset download or index regeneration.
Original subset file SHA7298352a70fe9f624c780abe00536a71702fb230ad0ea8f9034c9a2d5cf2db01,
canonical98d39ca77d9d17fe168f6fcda8b07090566077e2b9e3de212ae67c4d7c34103e.
Square canonical50d1ab09642c72b562bdda1d7f458f4fc00a569491f1673db7a8ff5d2c333091.
Registry JSON is model alias→{model_run,checkpoint}; no fine-tuned starts allowed.
Keep the existing torch/CUDA; install timm==1.0.22 with --no-deps. Preflight loads
one CPU baseline at a time, verifies identities/preprocessing/frozen hashes and
current source pixels, then records actual Python/library/CUDA/cuDNN/hardware and
source hashes. Input SHA checks are not performed per batch. At epoch boundaries,
writable inputs are rechecked; actual read-only Kaggle mount contents are reused.

## Explicit operations

Use notebooks/09_adversarial_training.ipynb for editable exact mounts and commands.
All Python subprocess calls use sys.executable,cwd=REPO,check=True. Full training,
final evaluation and private publication are OFF by default.

```bash
OUT=/kaggle/working/stage7-adversarial-training
# Substitute actual explicitly mounted paths and registry.json.
python -m adversarial_training.cli prepare-subsets --train-index /exact/train.json --validation-index /exact/validation.json --evaluation-subset /exact/subsets/1ce38cc55dee4b8695d10779988f8b35/subset.json --square-subset /exact/square-subset.json --output "$OUT"
python -m adversarial_training.cli preflight --cohorts "$OUT/cohorts/UUID" --root /exact/VisDrone --registry /exact/registry.json --model convnext_nano --group clean-ft-v1 --device cuda --output "$OUT"
python -m adversarial_training.cli smoke --synthetic --output /tmp/stage7-cpu-UNIQUE
python -m adversarial_training.cli smoke --cohorts "$OUT/cohorts/UUID" --root /exact/VisDrone --registry /exact/registry.json --model convnext_nano --group adversarial-ft-v1 --device cuda --amp --output "$OUT"
python -m adversarial_training.cli pilot --cohorts "$OUT/cohorts/UUID" --root /exact/VisDrone --registry /exact/registry.json --model convnext_nano --group adversarial-ft-v1 --device cuda --output "$OUT"
# Explicit research opt-in only after smoke AND pilot review:
python -m adversarial_training.cli train --cohorts "$OUT/cohorts/UUID" --root /exact/VisDrone --registry /exact/registry.json --model convnext_nano --group adversarial-ft-v1 --device cuda --output "$OUT" --backup-root /kaggle/working/stage7-backup --prune-resume
python -m adversarial_training.cli resume --run "$OUT/runs/UUID" --trusted-resume --cohorts /exact/verified/cohort/UUID --root /exact/VisDrone --registry /exact/registry.json --model convnext_nano --group adversarial-ft-v1 --device cuda --output "$OUT" --prune-resume
```

CUDA smoke is a separately labelled128-object/one-epoch run with4 development crops.
Run it for BOTH groups of EACH architecture. Pilot is Nano512/one epoch for each
group, using the existing training cohort deterministically subsampled for timing,
not as a final model. Neither pilot nor smoke weights can become research starts
or final research evaluations. Inner PGD is always FP32. Outer AMP defaults OFF;
to enable it for pilot or research requires a compatible SUCCESSFUL same-model/
group/batch/runtime/source CUDA smoke proof (--amp-proof PATH). Full matrix must
use one finalized AMP choice. Skipped optimizer steps are counted via scaler
scale decrease, never AdamW's None return. CUDA smoke requires a successful update.

## Epoch transactions, storage and resource costs

Each runs/UUID/config.json has unique group/model/mode and complete contract.
Atomic generations/<UUID> commit last.pt (full model/optimizer/scaler/RNG/history/
best selection/config/cohort/baseline/runtime/source identities), last_weights.pt
and best_weights.pt FP32, history and manifest. Only after verifying every new
file is current.json atomically advanced. Interruption inside an epoch replays
ONLY that epoch using the previous RNG/optimizer/scaler snapshot. No batch resume.
Configuration/group/baseline/data/runtime/source mismatch rejects resume.
A separate safe weights_only=True loader verifies generation identity and NEW-epoch
selection and refuses partial research, pilot, smoke and synthetic artifacts.
Full last.pt uses weights_only=False ONLY for trusted owned/externally SHA-verified
artifacts; --trusted-resume is explicit. Never trust a manifest obtained solely
from an untrusted publication; retain its expected SHA externally.

--prune-resume is EXPLICIT. After verifying the new current generation (including
its independent best compact copy), it removes the previous full generation of
THAT owned run. Verified current is never deleted. Uncommitted failed generations
are retained for diagnosis. Epoch backup copies only the current generation;
with pruning enabled, older matching-contract backup generations are retired only
AFTER verifying new backup/current. No historical baseline/cohort/other run files
are deleted. Without pruning, all epochs remain and may exceed Kaggle disk limits.

Large models ~86–89M parameters: FP32 weights ~344–356MB; AdamW resume roughly
12 bytes/parameter (~1.0GB), each generation plus two compact weights roughly
20 bytes/parameter (~1.7GB). Atomic overlap needs two generations temporarily.
Current generations for all8 runs plus backup can approach16GB; without pruning
three epochs/backup may exceed20GB. Actual size is measured; resources.json checks
free disk/RAM/VRAM conservatively. GPU ACTIVATION requirements are not estimated
reliably: real CUDA smoke measures peak and must succeed. No automatic fallback.

Default6144 planned optimizer updates/run,49152 across8 runs. Adversarial runs
add4 input-gradient steps plus a double-size outer forward. Development adds
PGD-10 after epoch0 and each epoch. Batch/PGD/outer/epoch/development timings,
peak allocated GPU bytes, successful/skipped updates and rough scaled duration
are recorded. Pilot estimates are NOT measured full-run timings and are specific
to the tested architecture/group/device; checkpoint I/O and warmup add costs.
Training cost summaries include epoch development, exclude epoch0/checkpoint I/O.

```bash
python -m adversarial_training.cli verify --run /exact/runs/UUID
python -m adversarial_training.cli backup --run /exact/runs/UUID --cohorts /exact/cohorts/UUID --output /kaggle/working/stage7-backup --prune-resume --publication
python -m adversarial_training.cli verify-unpacked --root /exact/restored-backup --manifest-sha256 EXTERNALLY_RETAINED_PUBLICATION_SHA
python -m adversarial_training.cli restore --run /exact/verified-backup/runs/UUID --output "$OUT"
```

Backups and /kaggle/working are temporary. After epoch completion, manually stage
verified backup runs/ plus cohorts/ and publication.json in a NEW private Kaggle
Dataset; retain SHA externally. Publication is never called by the training CLI.
AMP research runs retain their exact smoke proof in amp-proof/; backups/restore
preserve it, and resume uses that copy unless an explicit proof is provided.
Restored cohorts keep their original index paths; reattach the same frozen inputs.
Resume under output/runs/UUID and the exact code/runtime/config. This allows8 runs
across independent Kaggle sessions. Rebuild publication.json after any backup update;
do not publish a directory being mutated by a concurrent trainer.

## Final evaluation and reports

Run independently for each original baseline JSON entry and each finished research
run:12 evaluations, all1024 objects, freshly generated attacks on THAT checkpoint.

```bash
python -m adversarial_training.cli evaluate --baseline /exact/one-baseline.json --cohorts /exact/cohorts/UUID --root /exact/VisDrone --device cuda --output "$OUT"
python -m adversarial_training.cli evaluate --run /exact/runs/UUID --cohorts /exact/cohorts/UUID --root /exact/VisDrone --device cuda --output "$OUT"
python -m adversarial_training.cli report --evaluations /exact/evaluations/ID1 /exact/evaluations/ID2 ... --output "$OUT"
python -m adversarial_training.cli report --run /exact/runs/UUID --output "$OUT"
# Separate, optional, NEVER automatic:
python -m adversarial_training.cli evaluate-square --run /exact/runs/UUID --cohorts /exact/cohorts/UUID --root /exact/VisDrone --device cuda --output "$OUT"
```

Main8 conditions: clean; FGSM4/255;PGD20 at1/2/4/8 over255;two additional PGD20
starts at4/255 (three total). Alpha=epsilon/4; seed42/43/44 with historical
canonical_hash([seed,sample_id]) convention. Save each start's predictions/norms.
Joint empirical robustness requires clean AND ALL THREE start predictions correct.
It is not certified robustness. Square stays separate: original256 subset,
epsilon4/255,1500 total attack queries including clean, existing Square algorithm.
Square losses are null because no extra score queries are spent after attack;
its predictions/query counts/first success are preserved. No new patches/TRADES/
FGSM-training/AutoAttack/adaptive preprocessing are implemented.

Report requires exactly4×3 identities on one verified frozen evaluation cohort,
matched originating baseline SHAs and ordered sample labels. Own ASR uses each
model's clean-correct denominator. Fixed baseline-clean-correct adversarial ERROR
includes preexisting clean errors and is NOT ASR. Pair common-ASR contrasts use
one common-clean intersection for both models. Numerators/denominators retained;
undefined rates remain null; F1 always includes10 labels, absent-class F1=0.
Per-class precision/recall with zero denominators are null. Confusions and losses
are stored. Reports compare adv−baseline,clean−baseline,adv−clean using2000 paired
source-image bootstrap draws/seed42, shared weights, nonlinear recomputation,
nominal95% percentile intervals and valid counts. PNG300dpi/PDF: clean/robust,
epsilon ASR/adv accuracy, tradeoff,class F1 changes, training/evaluation cost;
per-run learning/time curves separately. No causal architecture, independent
training-seed or unexamined threat-model robustness claims. Multiple contrasts
remain exploratory/unadjusted. No pixel tensors of all attacks are stored.

## Development validation

Only targeted tests, compile, notebook JSON/AST/YAML and diff checks. CPU fixtures
use tiny synthetic models/images/cohorts, not real trained models or VisDrone
results. Actual CUDA/AMP/VRAM test is explicitly skipped without CUDA. On Kaggle,
verify real mounted SHA pins, strict four-baseline loading, whole-image dev size,
8 CUDA smokes and Nano pilots BEFORE freezing/starting research. No full training,
real attack experiment, pretrained download, publication or merge runs in Codex.

CUDA smoke with explicit --prune-resume preserves its verified compact smoke model,
history/resources and proof, then retires the completed diagnostic optimizer run.
This prevents eight large smoke resumes from consuming the research disk budget;
research/pilot generations follow the separate verified retention rule above.
The frozen research_plan.json is copied into every research run and backup root,
and restored with runs: do not start a later model from a new plan after restarting.

Final report also requires all8 fine-tuned identities to carry the SAME frozen
research-plan SHA. On a new session, restore that plan (or explicitly copy its
SHA-verified research_plan.json from your verified backup to OUT) BEFORE starting
a different model/group, even when not resuming weights. Different plans cannot
be combined into a controlled comparison.

## Planned epoch-boundary pauses and manual private publication

`train` and `resume` accept `--until-epoch N`: an absolute epoch, not an
additional epoch count. N must be between 1 and the original planned epochs
and cannot precede the committed epoch. It never changes configuration,
research plan, optimizer/scaler/RNG or best selection. `--backup-root` is
required. At an intermediate boundary, the generation and backup are verified
before atomic `status.json` publication (`status: paused`); CLI exits normally
(code 0). No `completed.json` is written. N equal to planned epochs completes
normally. A backup failure raises an error and does not report a successful
pause; resume from the verified local generation and retry backup.

```bash
python -m adversarial_training.cli train "${COMMON[@]}" --until-epoch 1 --backup-root /kaggle/working/stage7-private --prune-resume
python -m adversarial_training.cli backup --run "$RUN" --output /kaggle/working/stage7-private --cohorts "$COHORTS" --publication --prune-resume
# Retain the printed publication SHA outside Kaggle. Publish THIS directory
# directly; no second staging tree or checkpoint copy is needed.
kaggle datasets create -p /kaggle/working/stage7-private
# For later epochs of that same private Dataset (do not pass --public):
kaggle datasets version -p /kaggle/working/stage7-private -m 'verified epoch 2'
python -m adversarial_training.cli resume "${COMMON[@]}" --run "$RUN" --trusted-resume --until-epoch 2 --backup-root /kaggle/working/stage7-private --prune-resume
```

Create `dataset-metadata.json` with your private Dataset id/title/licenses in
that directory **before** `backup --publication`, so it is included in the
inventory. Publish only manually, after verification; repeat backup/publication
before each upload. Use a distinct private Dataset id per independent run or
explicitly managed backup collection, and a new version after each epoch.
Existing matching backup files are checksum-verified and not recopied; only
new generations are copied once. Upload itself still reads/uploads the files.
On a new session, use `verify-unpacked` with the externally retained SHA,
then `restore`, and resume with the original configuration and registry.
Restored status is derived from the verified committed epoch; backup need not
copy the local status marker. Paused research models remain ineligible for
final evaluation until all planned epochs have committed.

CUDA smoke uses 128 training crops (32 batches at batch size4). Planned, successful
and AMP-skipped update counts are printed before success validation, including
failed diagnostics. Zero successful updates still fails and produces no proof;
the committed run/history remains available. GradScaler settings are unchanged.
