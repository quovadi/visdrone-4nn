# Stage8 computational efficiency (independent, inference only)

Base: `15859cc016f8d8092429191b881e982e8e5e4b12` (PR13).
No training, attack generation, robustness reruns or historical-file edits.

## Inputs and exact commands

Use one Tesla T4, without concurrent workload on another GPU. Mount frozen
VisDrone pixels and indices, Stage7 cohorts, four original baseline publications,
and `apricot88/visdrone-stage7-training-completed-v1`. Supply eight FULL verified
research runs if a compact bundle is insufficient for the existing best loader.
No automatic mount discovery or pretrained downloads. Stage7 evaluation artifacts
for all twelve model identities are required for historical clean parity.
Optional native Stage5 Patch Defense v2 evaluation roots can provide clean parity
and read-only patch metrics. Stage6 code/artifacts are not present in the base;
unsupported metrics remain absent rather than accepted through a guessed schema.

`registry.json` maps EXACTLY the four aliases `convnext_nano`, `tinyvit`,
`convnext_base`, `vit_base` to this structure (repeat for every architecture):

```json
{
  "convnext_nano": {
    "baseline": {"model_run": "/exact/baseline/run", "checkpoint": "/exact/best_weights.pt"},
    "clean-ft-v1": "/exact/full/research/run",
    "adversarial-ft-v1": "/exact/full/research/run",
    "stage7_evaluations": {
      "baseline-v1": "/exact/stage7/evaluation",
      "clean-ft-v1": "/exact/stage7/evaluation",
      "adversarial-ft-v1": "/exact/stage7/evaluation"
    },
    "defense_evaluations": {"6": "/exact/native/patch-defense/evaluation"}
  }
}
```

Optional `index-paths.json` maps `train` and `validation` to current absolute
`train.json` / `validation.json` locations. Original cohort inventory is verified
first, then an ephemeral path-only view is passed to the original semantic
verifier. Original indices' expected hashes are checked; original metadata never
changes. `--path-map` for execution/resume is an explicit old-absolute-prefix →
new-absolute-prefix JSON mapping. Overlapping matches, traversal and mismatched
hashes fail. Supply current registry paths separately; loaded checkpoint SHA and
preprocessing must equal the original protocol. No arbitrary directory search.

```bash
python -m computational_efficiency.cli preflight --registry registry.json --cohorts "$COHORTS" --root "$VISDRONE" --index-paths index-paths.json
python -m computational_efficiency.cli smoke --synthetic --output /tmp/stage8-cpu-UNIQUE
# Set PROTOCOL to the printed preflight protocol.json path.
COMMON=(--protocol "$PROTOCOL" --registry registry.json --root "$VISDRONE" --output /kaggle/working/stage8-computational-efficiency)
python -m computational_efficiency.cli smoke "${COMMON[@]}"
python -m computational_efficiency.cli pilot "${COMMON[@]}"
# Only after inspecting smoke/parity and the measured pilot budget:
python -m computational_efficiency.cli benchmark "${COMMON[@]}" --pilot "$PILOT" --approve-pilot
python -m computational_efficiency.cli resume "${COMMON[@]}" --run "$RUN" --pilot "$PILOT" --approve-pilot
python -m computational_efficiency.cli verify --run "$RUN"
python -m computational_efficiency.cli report --run "$RUN"
python -m computational_efficiency.cli backup --run "$RUN" --output /exact/new/backup --archive /exact/new/backup.tar.gz
python -m computational_efficiency.cli verify-unpacked --root /exact/unpacked/backup --manifest-sha256 "$EXTERNALLY_RETAINED_SHA"
```

Backups are portable, immutable snapshots, not model copies. To resume an unpacked
backup in a new writable run, use `resume --run /exact/unpacked/backup
--restore-manifest-sha256 SHA` with COMMON, explicit path mapping if needed, and
pilot approval. Keep the protocol and its referenced pilot accessible and verified.
Never resume directly inside a publication. Native completed reports need no GPU.
Publication is manual and PRIVATE: prepare Kaggle metadata, include it before a
fresh snapshot/inventory, and use `kaggle datasets create -p DIRECTORY` (no public
flag) or a new private Dataset version. Do not edit a sealed backup; publish the
archive plus its external SHA/manifest if Dataset metadata needs a separate folder.
No upload command is executed by this package.

## Grid and scheduling

Four architectures × (baseline, clean-ft best, adversarial-ft best, 14 active GRID
filters) = 68 primary configurations, × batch1/batch4 × fp32/fp16 = 272.
Historical Identity (GRID0, original clone implementation) is separate: 16
additional diagnostic combinations. Three repetitions give 816 main research
blocks +48 Identity blocks. Baseline controls bracket architecture/repetition
blocks (96 more), so schedule has 960 blocks. Each physical session adds four
new baseline controls per visited architecture; controls never substitute methods.
Seed42 shuffles complete configuration lists within architecture/repetition,
without changing object order. Only one classifier is resident on GPU. At most three verified classifiers for
one architecture are kept in host memory; switching groups moves their original
FP32 states outside timing, avoiding repeated multi-GB checkpoint validation.
Model loading and transfers still add measured preparation wall time.

Smoke covers all 288 combinations, first eight objects, two warmup batches,
explicit diagnostic mode. Pilot: all four architectures and groups, all unfiltered classifiers plus baseline GRID 0/4/6/10/14,
both batch sizes and precisions: 128 blocks with the 256-object timing cohort and 50 warmup batches.
Each research combination uses 50 warmup batches and three measured repetitions over the same 256 objects (256 batches at batch size 1, 64 at batch size 4).
Never auto-reduce samples/repetitions/batch/precision/filter on quota/OOM.

## Measurement boundaries

Original FP32 `rgb_transform` geometry and PixelModel normalization; no second
normalization. Inputs FP32; original filter validation/CPU JPEG roundtrip unchanged.
Autocast FP16 wraps ONLY PixelModel; parameters remain FP32. Strict deterministic
algorithms, disabled TF32/benchmark, no compile/TensorRT. Log actual library/runtime,
GPU properties, classifier/codec/source hashes. Tensor shape/finite/range and full
model fingerprint/input equality checks occur outside wall timers, except checks
already part of the original filters (which are deliberately retained).

Four independent passes in fixed order: combined, defense-only, classifier-only,
continuous throughput. `perf_counter` plus CUDA synchronize on both sides of each
latency call; includes CPU encode/decode and all JPEG device transfers. Raw RGB
batch H2D is outside timers. Classifier-only consumes freshly transformed data,
not cached filter outputs. Combined contains no artificial synchronization between
filter and PixelModel. Do not sum separate means as combined latency.
Continuous throughput has GPU-resident raw cohort and synchronizes only at block
boundaries, apart from synchronization intrinsic to unchanged filters. Outputs
are not cached. Checkpoint loading, input verification, CPU RGB cache creation,
warmup, correctness reference pass and artifact writes are excluded from latency.
They still consume session wall time and are reported separately.

Memory: primary allocated/reserved peak reset AFTER warmup, measured during combined
pass; absolute peak and increase over loaded-model allocator state are separate.
Allocator reserved memory includes warmup reservation. GPU-resident cohort for
continuous pass additionally consumes about 147 MiB; that allocation is outside
primary combined peak. CPU cache+comparison copy is about 294 MiB, plus PIL/model
loading/buffers and up to three host classifiers for the current architecture. Large baseline weights are roughly350 MiB. Need several GiB free
host RAM and enough VRAM for Median5 temporary sort buffers. No measured T4 memory
or speed is claimed from CPU tests. JSON raw batch measurements may occupy tens
of MiB; snapshots do not copy source checkpoints or images.

Pilot prints actual elapsed blocks, measured memory, conservative full estimate:
Counts from the research schedule weight each architecture, group, batch size, precision and filter family. The representative kernels are Gaussian5 and Median5, with bit depth 4 and JPEG50. Each pilot timer includes the FP32 reference, fingerprint and sealed block publication. For one session, the projection includes 960 scheduled blocks and 16 session controls. Estimated group transfers use the observed maximum switch cost per architecture and actual switch count. Loading, RGB cache creation and input verification are added separately before applying the 1.5 reserve. A new measured pilot is required for admission. Target6h, maximum10h.
An estimate exceeding10h fails research admission; do not silently shrink grid.
This is a coarse upper projection, not a guarantee of Kaggle quota sufficiency.
New-session controls and GPU temperature/clock/UUID/utilization telemetry are
saved; inspect intersession drift before pooling. Incompatible T4/runtime/source
identity is rejected. External concurrent load cannot be reliably prevented in
software; the operator must ensure isolation. Telemetry absence is explicit.

## Correctness, artifacts and reporting

Preflight binds full frozen cohort SHA
`98d39ca77d9d17fe168f6fcda8b07090566077e2b9e3de212ae67c4d7c34103e`,1024/349,
original SHA-bound baseline loader and all8 research best selections, common
baseline/cohort/preprocessing and research plan. Original stage7 loader rejects
pilot/smoke/incomplete weights. No optimizer files are unpickled here.
FP32 batch4 predictions are compared to corresponding historical clean predictions;
compatible optional native filter evaluations also require exact parity.
Mismatches save sample IDs/expected/actual in sealed failure diagnostics, and fail.
Absent optional historical filter metrics are marked unavailable. FP16 clean
agreement uses an independent FP32 pass with the same filter and batch; logits
need not match across precision/batch sizes. FP32 robustness is not FP16 evidence.

Each completed block: `blocks/KEY/{block.json,manifest.json}`; includes raw phase
ms per batch, mean/P50/P95/P99/sample SD, continuous throughput, memory,
predictions, measured accuracy/agreement, telemetry, checkpoint identity, session,
preparation/elapsed. Sealed temporary directory is atomically renamed. Partial
blocks/failure sessions remain diagnostics; resume restarts only unfinished blocks
(no batch resume). A completed marker requires the exact full grid. Root run is
mutable only for new blocks; completed blocks are never overwritten. Backup root
manifest verifies unpacked inventory and portable tar.gz SHA is reported.

CSV/JSON/PNG/PDF report retains all three repetitions; plots show mean±SD across
repetitions, not confidence intervals from adjacent batches. Includes latency,
throughput, overhead, batch/precision, phase breakdown, VRAM and group comparison.
`FPS_relative = 60*baseline_latency/method_latency` is a normalized model-only
quantity, NOT real UAV stream FPS or full-object-detection performance.
Historical Stage7 threat conditions are separate in FP32 Pareto analyses;
objectives maximize clean/adversarial accuracy and minimize combined latency.
Native patch results remain fixed-patch conditions with patch/area/source identity.
Unknown Stage6 schemas are unsupported in this base and remain missing; no
inferred metrics or attacks are run. The report never claims causal architecture
effects, robustness to untested threats, or timing equivalence from nonsignificance.

## Timing protocol v2

The original T4 feasibility pilot measured 8440.1157 s wall time and projected
85659.1065 s (23.79 h) with reserve. Peak allocated and reserved memory were
631873536 and 1373634560 bytes. Retain its v1 protocol, run and manifests as
feasibility evidence. Start a fresh preflight and pilot with the reviewed v2
implementation. Admission and resume compare complete protocol identities.

Preflight retains the verified 1024-object evaluation in its frozen order.
It selects 256 distinct parent positions with Python random.Random(42).sample
and sorts the positions before use. In protocol.json, descriptor.timing_cohort
records those positions, ordered sample IDs, the canonical SHA-256 of the full
selected object records, class counts (including absent classes), the number of
source images and the parent cohort digest. Verification recomputes the selection.
Smoke uses the first eight selected objects. Every pilot and research block uses
all 256. FP32 batch4 parity looks up each expected prediction by sample ID.

Summary timing_clean_accuracy describes only the timing observations. For Pareto,
clean accuracy and robustness come from verified historical 1024-object metrics
and latency comes from v2 measurements. The measured v2 pilot determines admission
using the existing weighted schedule, 1.5 reserve and 6/10-hour budgets.

### Portable v2 benchmark sessions

Use the original admitted pilot's protocol.json for both benchmark and resume.
The notebook 10b_stage8_chunked_benchmark runs each chunk with
`--max-new-blocks 80 --max-session-minutes 45`. Either limit takes effect at
the next committed scheduled block. Previously completed keys and additional
per-session drift controls are excluded from the count. Admission, verification
and controls consume wall time. A long block can cross the soft deadline.
A paused session exits successfully, records remaining work and seals its
session result. Completing the last scheduled block takes precedence.

A new benchmark retains the verified pilot under run/pilot. For a surviving
older research run, supply the original --pilot on the first resume (or to
backup). Benchmark/resume still require --approve-pilot. On resume the bundled
pilot passes the original protocol, runtime, manifests and budget checks.
The source compatibility table names exact before/after digests for the three
operational modules updated since the v2 pilot. All other recorded sources
must match exactly.

Use a dedicated **existing private** Kaggle Dataset, a single publisher and the
owner's authenticated credentials. Notebook 10b publishes versioned snapshots
including the pilot. Each upload carries an opaque .bin file containing the
tar.gz archive so that the service retains its exact bytes. Confirmation downloads
that specific file from the new version, verifies its archive and inventory SHA,
then checks the unpacked run. Save the printed confirmed receipt externally.
The next chunk starts after this check. On restart set RECOVERY to that receipt.
For a surviving local run set RUN explicitly. Blocks lost with an ephemeral
Kaggle disk before the first confirmed snapshot can only be recovered if another
copy exists. Existing snapshots without a bundled pilot require the original
pilot for admission. Extra sessions add verification, drift-control and upload
time to the original single-session estimate.
