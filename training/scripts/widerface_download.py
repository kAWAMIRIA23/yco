"""
WIDER FACE dataset acquisition helper.

WIDER FACE is distributed by its authors from a project page (Google Drive /
OneDrive links that rotate and require the interactive "can't scan for
viruses" click-through), not from a stable direct-download URL, and it is not
one of the datasets Ultralytics ships an automatic fetcher for. So this helper
does NOT hardcode a mirror URL -- that would either go stale or (worse) risk
pointing users at an unofficial re-upload. Instead it:

  1. Tells the user exactly which files to fetch and from where (the official
     project page).
  2. Checks whether those files have already been placed in `raw_dir`.
  3. Extracts whatever is present.
  4. Raises a clear, actionable error -- naming the missing file and the
     expected path -- instead of silently proceeding with a partial dataset.

Official source: http://shuoyang1213.me/WIDERFACE/
(Multimedia Laboratory, The Chinese University of Hong Kong.)
Required files (place the downloads in `raw_dir` before running):
  - WIDER_train.zip
  - WIDER_val.zip
  - wider_face_split.zip
"""
import zipfile
from pathlib import Path

OFFICIAL_PAGE_URL = "http://shuoyang1213.me/WIDERFACE/"
REQUIRED_ARCHIVES = ["WIDER_train.zip", "WIDER_val.zip", "wider_face_split.zip"]


def _instructions(raw_dir: Path, missing: list) -> str:
    lines = [
        "WIDER FACE archives are missing and cannot be downloaded automatically",
        f"(no reliable direct-download URL / no Ultralytics fetcher for this dataset).",
        "",
        f"1. Open the official project page: {OFFICIAL_PAGE_URL}",
        "2. Download these files from the linked Google Drive / OneDrive mirror:",
    ]
    for name in missing:
        lines.append(f"   - {name}")
    lines.append(f"3. Place them, unmodified, in: {raw_dir}")
    lines.append("4. Re-run this cell.")
    return "\n".join(lines)


def ensure_widerface_downloaded(raw_dir: Path) -> None:
    """
    Verify that all required WIDER FACE archives are present in `raw_dir`.

    Raises FileNotFoundError with copy-pasteable instructions if any archive
    is missing, rather than silently continuing with a partial dataset.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in REQUIRED_ARCHIVES if not (raw_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(_instructions(raw_dir, missing))


def extract_widerface(raw_dir: Path, dest_dir: Path) -> None:
    """
    Extract WIDER_train.zip, WIDER_val.zip and wider_face_split.zip from
    `raw_dir` into `dest_dir`, skipping archives that are already extracted
    (detected via each archive's known top-level directory).
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    markers = {
        "WIDER_train.zip": dest_dir / "WIDER_train",
        "WIDER_val.zip": dest_dir / "WIDER_val",
        "wider_face_split.zip": dest_dir / "wider_face_split",
    }
    for archive_name, marker_dir in markers.items():
        archive_path = raw_dir / archive_name
        if marker_dir.is_dir():
            print(f"Skipping {archive_name}: {marker_dir} already exists.")
            continue
        print(f"Extracting {archive_name} -> {dest_dir} ...")
        with zipfile.ZipFile(archive_path) as zf:
            zf.extractall(dest_dir)
