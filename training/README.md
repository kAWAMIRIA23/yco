# Training: YOLOv10 face detector

`train_yolov10_face.ipynb` (project root) fine-tunes a COCO-pretrained YOLOv10
checkpoint into a single-class face detector on the [WIDER
FACE](http://shuoyang1213.me/WIDERFACE/) dataset. It's a standalone artifact --
nothing under `training/` is imported by the app at runtime, and the notebook
never touches `detector.py`, `camera_worker.py`, `app.py`, or any other
runtime file.

## Layout

```
training/
  scripts/
    widerface_download.py   # checks/extracts the manually-downloaded WIDER FACE archives
    widerface_convert.py    # WIDER FACE annotation format -> YOLO label format
  datasets/                 # created at runtime; raw archives, extracted data, converted YOLO dataset
  runs/                     # created at runtime; Ultralytics training run artifacts
  output/                   # created at runtime; final exported checkpoint
```

`datasets/`, `runs/` and `output/` are gitignored -- they're large, regenerable,
and machine-specific.

## Running it

Open `train_yolov10_face.ipynb` at the project root and run the cells in order.
The **Config** cell near the top holds everything you're likely to change
between runs (dataset paths, `MIN_FACE_SIZE_PX`, `BASE_MODEL`, `EPOCHS`,
`BATCH_SIZE`, `IMG_SIZE`, `DEVICE`). The dataset-acquisition cell requires you
to manually download WIDER FACE from the official project page first (see the
notebook for the exact files and where to place them) -- there's no reliable
automated mirror to fetch it from.

## Where the output goes

The notebook exports the trained checkpoint to:

```
training/output/yolov10n-face.pt
```

`config.YOLO_MODEL_PATH` in the main app defaults to
`weights/yolov10n-face.pt` (relative to the project root). To use the
fine-tuned checkpoint, either:

1. Copy `training/output/yolov10n-face.pt` to `<project root>/weights/yolov10n-face.pt`, or
2. Set the `YOLO_MODEL_PATH` environment variable to the exported file's full path.
