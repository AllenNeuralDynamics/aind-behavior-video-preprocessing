# aind behavior video preprocessing

Applies optional frame preprocessing to behavior videos before Lightning Pose inference. The capsule is driven entirely by one config file, `preprocessing.yaml`. Two modes are supported:

- **none** — bypass. No video is written; downstream uses the original video.
- **clahe** — CLAHE contrast enhancement, written as a new H.264 `.mp4`.

A model must be run on videos preprocessed the same way as its training data, so pick the mode that matches the model.

## Config file

```yaml
# /data/preprocessing.yaml
video_glob: "*/behavior-videos/<camera>/video.mp4"   # optional, relative to /data; default **/*.mp4
workers: 8                                           # optional; default min(8, CPUs)
steps:                                               # required
  - method: clahe
    clip_limit: 5.0                                  # optional; default 5.0
    tile_grid: 8                                     # optional; default 8
```

| Key | Required | Meaning |
|---|---|---|
| `steps` | yes | Ordered list of preprocessing steps. `[]` means bypass. The only available method is `clahe`. |
| `video_glob` | no | Which videos under `/data` to process. Hidden files and folders are skipped. |
| `workers` | no | Number of parallel chunks per video. |

For bypass, write an empty list:

```yaml
steps: []
```

`none` is not a valid step name; an empty `steps` list is how bypass is requested.

Validation is strict. A missing config file, an unknown key, an unknown method, or an unknown method parameter stops the run with a message naming the allowed options. A glob that matches no video is also an error.

## CLAHE

Each frame is converted to grayscale, equalized with OpenCV CLAHE, and replicated to three identical channels. The defaults (`clip_limit: 5.0`, `tile_grid: 8`, meaning an 8x8 tile grid) match the `lp_clahe5` eye-model training recipe. Keep the defaults for those models.

## Outputs

```
/results/
├── preprocessing.json                    # always written, last (success marker)
├── behavior-videos/<camera>/video.mp4    # clahe only; mirrors the input layout below the asset folder
└── videoN/                               # pipeline mode only; copy of the manager's config folder
    ├── config.yaml
    └── preprocessing.yaml
```

`preprocessing.json` records the steps and the parameter values actually applied, the encoder, the worker count, and one entry per video (input path, a SHA-256 of the first 64 MB of the input, output path, frame count, fps, dimensions, chunk sizes, elapsed time). In bypass mode each video entry has `"bypassed": true` and no output.

### Encoding

Output videos are encoded with `libx264 -crf 12 -preset veryfast`, `yuv420p`, High profile. This is near-lossless and can be decoded on GPU (NVDEC) by Lightning Pose.

### How a video is processed

1. The video's fps, size and frame count are read from the container. Invalid values stop the run.
2. The frame range is split into `workers` chunks. Each chunk is decoded, transformed and encoded in its own process, writing parts to `/scratch`.
3. Parts are joined with an ffmpeg stream copy (no second encode).
4. The output frame count is checked against the number of frames processed. A mismatch, a short read, or an inaccurate seek stops the run.

## Usage

```bash
./run                                  # uses /data/preprocessing.yaml
./run /data/*/preprocessing.yaml       # a path or glob; must resolve to exactly one file
```

The single optional argument (App Panel field "Config path") is the config location.

Environment variables:

| Variable | Meaning |
|---|---|
| `PREPROC_MAX_FRAMES` | Process only the first N frames, sequentially. For smoke tests. |
| `PREPROC_SCRATCH` | Folder for temporary chunk files. Default `/scratch`. |

## Role in the pipeline

The inference manager writes one `videoN/` folder per requested video, containing `config.yaml` and `preprocessing.yaml`. The pipeline runs this capsule once per folder, in parallel, with:

- `/data/videoN/` — that video's config folder
- `/data/behavior_mount/` — the behavior data asset

The pipeline passes `/data/*/preprocessing.yaml` as the config path. After preprocessing, `run` copies the `videoN/` folder into `/results` so the Lightning Pose capsule receives the per-video config alongside the preprocessed video (if any).

## Code layout

| File | Purpose |
|---|---|
| `run` | Entrypoint. Resolves the config path, runs `run_capsule.py`, carries the `videoN/` folder to `/results`. |
| `run_capsule.py` | Config loading and validation, chunked processing, manifest writing. |
| `preprocess/registry.py` | The list of available methods. Adding a method means one factory plus one entry here. |
| `preprocess/clahe.py` | The CLAHE transform and its defaults. |

## Requirements

Python with `opencv-python`, `numpy` and `pyyaml`, plus an `ffmpeg` build that includes `libx264`. In the pipeline the capsule runs with 16 CPUs and 120 GB RAM.

## Known limitations

- **No re-encode-only mode.** Videos that Lightning Pose cannot decode on GPU as they are (for example MJPEG `.avi` from some rigs) are not converted in bypass mode.
- **Output keeps the input file name.** A `.avi` input processed with CLAHE is written as H.264 inside a `.avi` file, not `.mp4`.
- **Constant frame rate is assumed.** The output is written at the container's reported fps; audio is not carried over.
- **Seek errors mention a flag that does not exist.** If a video is not frame-accurately seekable, the message says to rerun with `--workers 1`; set `workers: 1` in the config instead.
