# Fit NanoKV-Fast readers

Start with a fitted `codec.pt` from the model's
[codec guide](README.md). Keep the codec frozen while fitting readers.
Use the corresponding model environment and run from the repository root.

Set `WORK` to the training directory and `ARTIFACTS=$WORK/artifacts`.
The commands below use the `$WORK/nanokv-local.json` profile created at the end
of codec training. If starting from released weights, first create that profile
with `python -m nanokv.prepare_profile`.

For a new Fast fit, split the 24 images in the `train` list of the
[standard NanoKV sample manifest](nanokv_samples.json) into reader-fitting and
configuration-development subsets. Keep all trajectories from each image in
one subset. Evaluate the selected configuration on the same 100 test images
and action trajectories as standard NanoKV. Capture creates attention samples and can consume
substantial disk space. Keep each trajectory in its own directory where noted.

By default the commands fit readers for the published head dimensions. To
derive an initial allocation from your own calibration data, set
`export ALLOCATE=1` before running the fitting commands below. Use the same calibration inputs across widths.
See [Select initial head widths](#select-initial-head-widths) before assembly.

## HY-WorldPlay

### Capture attention samples

With `BASE` and `ACTION` defined as in [HY training](hy.md), run once per
training trajectory:

```bash
python train/run.py hy collect_fast --profile "$WORK/nanokv-local.json" \
  --env HY_CODEC_NATIVE_MIXED_DUMP_ENABLE=1 \
  --env HY_CODEC_NATIVE_MIXED_DUMP_DIR="$WORK/reader_samples" \
  --env HY_CODEC_NATIVE_MIXED_DUMP_LAYERS=all \
  --env HY_CODEC_NATIVE_MIXED_DUMP_AR_CHUNKS=2,4,6 \
  --env HY_CODEC_NATIVE_MIXED_DUMP_FULL_C64=1 \
  --env HY_KV_AE3D_CASE_ID=train_000 --env HY_KV_AE3D_SPLIT=train -- \
  --model_path "$BASE" --action_ckpt "$ACTION" \
  --image_path /absolute/path/to/train.png --prompt "A mountain landscape" \
  --pose left-31,right-32 --output_path "$WORK/reader_video_train_000"
```

Use unique `train_XXX` IDs. For held-out development images, use `dev_XXX`
IDs and `HY_KV_AE3D_SPLIT=dev`, with the same sample directory. The files are
`CASE_chunkXX_layerYY_mixed.pt`.

### Fit the required layer/width combinations

The allocation determines which experts are needed. Generate its job list:

```bash
python - <<'PY' > "$WORK/reader_jobs.txt"
import json
import os
if os.environ.get("ALLOCATE") == "1":
    allocation = {layer: [32, 64, 96] for layer in range(54)}
else:
    with open("configs/hy/head_dimensions.json") as stream:
        allocation = json.load(stream)
for layer, widths in sorted(allocation.items(), key=lambda item: int(item[0])):
    if set(widths) != {128}:
        for width in sorted(set(widths)):
            print(int(layer), width)
PY

score_args=()
if [[ ${ALLOCATE:-0} == 1 ]]; then score_args=(--score-heads); fi
while read -r layer width; do
  tag=$(printf '%02d' "$layer")
  python train/run.py hy fit_fast -- \
    --data-root "$WORK/reader_samples" --operator "$ARTIFACTS/codec.pt" \
    --world-model "$ACTION" --output-dir "$WORK/fit_d$width" \
    --layer "$layer" --key-dim "$width" --value-dim "$width" \
    --main-k-mode learned_rope --k-anchor-mode low --v-anchor-mode low \
    --heldout-prefix dev "${score_args[@]}"
  mkdir -p "$WORK/experts/layer_$tag"
  cp "$WORK/fit_d$width/layer_${tag}_k${width}_v${width}.pt" \
    "$WORK/experts/layer_$tag/d$width.pt"
done < "$WORK/reader_jobs.txt"
```

Chunks 2 and 4 provide fitting samples. Chunk 6 provides within-trajectory
validation. Separate `dev_*` captures provide held-out development samples.
Full-dimensional fallback layers do not require reader files.

## LingBot-World 2.0

### Initialize readers and capture with the full-width reader

```bash
for width in 32 64 96 128; do
  python train/run.py lingbot init_fast -- \
    --operator "$ARTIFACTS/codec.pt" --width "$width" \
    --output "$WORK/initial/analytic_d$width"
done

python train/run.py lingbot collect_fast --profile "$WORK/nanokv-local.json" \
  --env LINGBOT_CODEC_NATIVE_ENABLE=1 \
  --env LINGBOT_CODEC_NATIVE_MANIFEST="$WORK/initial/analytic_d128/manifest.json" \
  --env LINGBOT_CODEC_NATIVE_D128_JOINT=1 \
  --env LINGBOT_CODEC_NATIVE_ALLOW_UNCALIBRATED=1 \
  --env LINGBOT_CODEC_NATIVE_DUMP_ROOT="$WORK/reader_samples/train_000_forward" \
  --env LINGBOT_CODEC_NATIVE_DUMP_CHUNKS=4,6,8 -- \
  --ckpt_dir "$BASE" --image /absolute/path/to/train.png \
  --prompt "A mountain landscape" --action_path /absolute/path/to/actions \
  --save_file "$WORK/reader_video_train_000.mp4"
```

Repeat with unique `train_NNN_ACTION` directories. This naming convention is
checked by the fitter's `--require-train-split` guard. Capture requires the
initialized **width-128** reader; a mixed-width reader is not a valid teacher.
The uncalibrated flag here permits the analytic initialization for collection.

### Fit and gather experts

```bash
score_args=()
if [[ ${ALLOCATE:-0} == 1 ]]; then score_args=(--projection-dir "$BASE/transformers"); fi
for width in 32 64 96 128; do
  python train/run.py lingbot fit_fast -- \
    --initial-root "$WORK/initial" --operator "$ARTIFACTS/codec.pt" \
    --samples "$WORK/reader_samples" --output "$WORK/fit_d$width" \
    --width "$width" --center-output --analytic-only --require-train-split \
    --gain-cap 2 "${score_args[@]}"
  for layer in $(seq 0 39); do
    tag=$(printf '%02d' "$layer")
    mkdir -p "$WORK/experts/layer_$tag"
    cp "$WORK/fit_d$width/readers/rank_00/layer_$tag.pt" \
      "$WORK/experts/layer_$tag/d$width.pt"
  done
done
```

The fitter uses chunks before 8 for fitting and chunk 8 for validation.
The resulting Value maps account for the attention output; the codec remains
frozen. The final exporter selects only the widths used by each head.

## Matrix-Game 3.5

### Capture native/history attention samples

With `CHECKPOINT`, `WAN`, `DA3`, and `NANOKV_RUN_CACHE` set as in
[MG training](mg.md), run each fitting trajectory:

```bash
python train/run.py mg collect_fast --profile "$WORK/nanokv-local.json" \
  --env MG35_READER_CAPTURE_DIR="$WORK/reader_samples/train_000" \
  --env MG35_READER_CAPTURE_SPLIT=train --env MG35_READER_CAPTURE_FULL=1 -- \
  --config configs/infer_nanokv.yaml \
  --checkpoint "$CHECKPOINT" --wan-dir "$WAN" \
  --tokenizer-dir "$WAN/google/umt5-xxl" --da3-dir "$DA3" \
  --image /absolute/path/to/train.png --camera /absolute/path/to/train_camera.npz \
  --prompt "A mountain landscape" --output "$WORK/reader_video_train_000.mp4"
```

Use a separate directory for each trajectory. The collector writes
`full_layerXX_callYYY.pt` at selected calls. The fitter requires at least three
captured files per layer and holds out the final captured call of each case.

### Fit width-64 readers and retain full-width readers

```bash
python train/run.py mg init_fast -- \
  --operator "$ARTIFACTS/codec.pt" --output "$WORK/experts"
NANOKV_CODEC="$ARTIFACTS/codec.pt" python train/run.py mg fit_fast -- \
  --samples "$WORK/reader_samples" --out "$WORK/fit_d64" --dim 64 --steps 800 --history-only \
  --layers "$(seq -s, 0 29)"
for layer in $(seq 0 29); do
  tag=$(printf '%02d' "$layer")
  cp "$WORK/fit_d64/layer$tag.pt" "$WORK/experts/layer_$tag/d64.pt"
done
```

Initialization creates `d128.pt` in each expert directory. The fixed MG
allocation uses only widths 64 and 128.

## Select initial head widths

Set `MODEL` to `hy`, `lingbot`, or `mg`. The allocator starts each head at the
smallest fitted width and adds channels where they reduce attention-output
error the most per channel. LingBot scores each head after Value mean compensation,
weighting its error by that head’s frozen attention output projection. For example, to allow an average of 80 channels:

```bash
python train/allocate_heads.py --model "$MODEL" --fit-root "$WORK" \
  --mean-width 80 --output "$WORK/head_dimensions.json"
```

Use the resulting file for assembly below. You can refine it after checking
generated videos on your own development inputs.

## Export a runnable Fast profile

After completing the appropriate model section, set `MODEL` to `hy`,
`lingbot`, or `mg`:

```bash
MODEL=hy
allocation_args=()
if [[ ${ALLOCATE:-0} == 1 ]]; then
  allocation_args=(--allocation "$WORK/head_dimensions.json")
fi
python train/assemble_readers.py --model "$MODEL" \
  --experts "$WORK/experts" --operator "$ARTIFACTS/codec.pt" \
  --output "$WORK/assembled_readers" "${allocation_args[@]}"
python -m nanokv.prepare_profile --model "$MODEL" --variant fast \
  --artifacts "$ARTIFACTS" --manifest "$WORK/assembled_readers/manifest.json" \
  --output "$WORK/fast-local.json"
```

The assembler writes readers and a manifest with the selected allocation, routing
policy, and checksums. It refuses missing experts or an existing output directory.
The profile binder checks that the manifest belongs to the specified codec.

Run `infer/run.py MODEL generate_fast --profile "$WORK/fast-local.json" -- ...`
using the full model/input arguments in the [inference guide](../infer/README.md).
Compare against the same codec's NanoKV output with identical generation inputs.
