"""
WIDER FACE -> YOLO annotation converter.

WIDER FACE ships its own text format (wider_face_split/wider_face_train_bbx_gt.txt
and wider_face_val_bbx_gt.txt), not YOLO's. Each record looks like:

    0--Parade/0_Parade_marchingband_1_849.jpg
    1
    449 330 122 149 0 0 0 0 0 0

...i.e. image path (relative to WIDER_train/images or WIDER_val/images), a face
count, then one line per face: `x1 y1 w h blur expression illumination invalid
occlusion pose` in absolute pixel coordinates. Images with zero faces still emit
exactly one (dummy) box line that must be consumed and discarded -- this is a
known quirk of the official annotation files, not a bug in this parser.

This module converts that format into one YOLO-format label .txt per image
(single class, normalized `x_center y_center width height`), flattening WIDER
FACE's nested per-event directories into YOLO's flat images/<split>,
labels/<split> layout.
"""
import argparse
import shutil
from collections import Counter
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from PIL import Image

# WIDER FACE's own paper/readme flags faces smaller than ~8-10px as unreliable
# to detect or evaluate on. Boxes below this height or width (in pixels, in the
# source image) are dropped rather than handed to the trainer as noisy labels.
# Override per-call if you want a different cutoff.
MIN_FACE_SIZE_PX = 8


def parse_widerface_annotations(annotation_path: Path) -> Iterator[Tuple[str, List[Tuple[int, int, int, int]]]]:
    """
    Yield (image_relative_path, [(x, y, w, h), ...]) for every image listed in
    a wider_face_*_bbx_gt.txt file, in absolute pixel coordinates.

    Handles the zero-face dummy-line quirk: when the declared face count is 0,
    WIDER FACE still writes one placeholder box line that must be consumed and
    is discarded here rather than yielded.
    """
    lines = [line.strip() for line in annotation_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    i = 0
    while i < len(lines):
        image_name = lines[i]
        i += 1
        num_faces = int(lines[i])
        i += 1
        lines_to_consume = max(num_faces, 1)  # the dummy line when num_faces == 0
        boxes = []
        for _ in range(lines_to_consume):
            parts = lines[i].split()
            i += 1
            if num_faces > 0:
                x, y, w, h = (int(v) for v in parts[:4])
                boxes.append((x, y, w, h))
        yield image_name, boxes


def _convert_box(
    x: int, y: int, w: int, h: int, img_w: int, img_h: int, min_face_size: int
) -> Tuple[Optional[Tuple[float, float, float, float]], Optional[str]]:
    """
    Convert one absolute-pixel WIDER FACE box to normalized YOLO xywh, or
    return (None, reason) if the box should be skipped.
    """
    if w <= 0 or h <= 0:
        return None, "zero_size"

    # Clip to image bounds -- a handful of WIDER FACE boxes extend slightly
    # past the edge of the image.
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(img_w, x + w)
    y1 = min(img_h, y + h)
    cw = x1 - x0
    ch = y1 - y0
    if cw <= 0 or ch <= 0:
        return None, "out_of_bounds"
    if cw < min_face_size or ch < min_face_size:
        return None, "below_min_size"

    xc = (x0 + cw / 2) / img_w
    yc = (y0 + ch / 2) / img_h
    nw = cw / img_w
    nh = ch / img_h
    return (xc, yc, nw, nh), None


def convert_split(
    images_root: Path,
    annotation_path: Path,
    out_root: Path,
    split_name: str,
    min_face_size: int = MIN_FACE_SIZE_PX,
) -> Counter:
    """
    Convert one WIDER FACE split (train or val) into YOLO's
    images/<split>/*.jpg + labels/<split>/*.txt layout under `out_root`.

    Source images are copied (not symlinked, for Windows-friendliness) into a
    flat directory, with WIDER FACE's "<event>/<file>.jpg" path flattened to
    "<event>_<file>.jpg" so files from different event folders never collide.

    Returns a Counter with conversion stats (images, boxes_kept,
    boxes_skipped_<reason>, images_missing).
    """
    out_images_dir = out_root / "images" / split_name
    out_labels_dir = out_root / "labels" / split_name
    out_images_dir.mkdir(parents=True, exist_ok=True)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    stats: Counter = Counter()
    for image_rel_path, boxes in parse_widerface_annotations(annotation_path):
        src_image = images_root / image_rel_path
        if not src_image.is_file():
            stats["images_missing"] += 1
            continue

        with Image.open(src_image) as im:
            img_w, img_h = im.size

        flat_name = image_rel_path.replace("/", "_").replace("\\", "_")
        dst_image = out_images_dir / flat_name
        if not dst_image.exists():
            shutil.copy2(src_image, dst_image)

        label_lines = []
        for (x, y, w, h) in boxes:
            converted, reason = _convert_box(x, y, w, h, img_w, img_h, min_face_size)
            if converted is None:
                stats[f"boxes_skipped_{reason}"] += 1
                continue
            xc, yc, nw, nh = converted
            label_lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
            stats["boxes_kept"] += 1

        label_path = out_labels_dir / (Path(flat_name).stem + ".txt")
        label_path.write_text("\n".join(label_lines), encoding="utf-8")
        stats["images"] += 1

    return stats


def _main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wider-root", type=Path, required=True, help="Directory containing WIDER_train/, WIDER_val/, wider_face_split/")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for the YOLO-format dataset")
    parser.add_argument("--min-face-size", type=int, default=MIN_FACE_SIZE_PX, help="Minimum face box side, in pixels, to keep")
    args = parser.parse_args()

    splits = [
        ("train", args.wider_root / "WIDER_train" / "images", args.wider_root / "wider_face_split" / "wider_face_train_bbx_gt.txt"),
        ("val", args.wider_root / "WIDER_val" / "images", args.wider_root / "wider_face_split" / "wider_face_val_bbx_gt.txt"),
    ]
    for split_name, images_root, annotation_path in splits:
        stats = convert_split(images_root, annotation_path, args.out, split_name, args.min_face_size)
        print(f"[{split_name}] {dict(stats)}")


if __name__ == "__main__":
    _main()
