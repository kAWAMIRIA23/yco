"""
Application entry point.

Run with `python main.py`. When frozen with PyInstaller, this is the script
to point `pyinstaller` at (see the packaging notes in utils.get_resource_path
and requirements.txt).

IMPORT ORDER IS LOAD-BEARING
----------------------------
`import torch` MUST be the very first import in this process, before PyQt5
(or anything that pulls PyQt5 in, i.e. app.py) is touched. On Windows, PyQt5
ships its own copies of several MSVC/Qt runtime DLLs; when PyQt5 wins the
race to the loader, torch's `c10.dll` can subsequently fail with
`OSError: [WinError 1114] A dynamic link library (DLL) initialization
routine failed`. Loading torch's DLLs into the process first avoids that
conflict entirely. Do not "tidy" this import to the bottom of the block or
defer it into detector.py/recognizer.py.
"""
from typing import Optional

_TORCH_IMPORT_ERROR: Optional[BaseException] = None

try:
    import torch  # noqa: F401  -- imported for DLL load order, not for direct use here
except BaseException as exc:  # noqa: BLE001 - WinError 1114 surfaces as OSError, not ImportError
    _TORCH_IMPORT_ERROR = exc

# PyQt5 is only imported *after* the torch attempt above.
from PyQt5.QtWidgets import QApplication, QMessageBox

TORCH_FAILURE_HELP = (
    "PyTorch could not be loaded, so detection and recognition cannot start.\n\n"
    "Underlying error:\n{error}\n\n"
    "Most common fixes:\n"
    "  1. Reinstall torch cleanly with a single matching build -- CPU-only OR\n"
    "     CUDA, never a mix of the two. Uninstall first:\n"
    "       pip uninstall -y torch torchvision\n"
    "     then reinstall from one index only, e.g. CPU-only:\n"
    "       pip install torch torchvision --index-url "
    "https://download.pytorch.org/whl/cpu\n"
    "  2. Install the Microsoft Visual C++ Redistributable 2015-2022 (x64)\n"
    "     from https://aka.ms/vs/17/release/vc_redist.x64.exe and reboot.\n"
    "  3. Use a clean virtual environment so no stale torch DLLs from an\n"
    "     earlier install remain on the path:\n"
    "       python -m venv .venv && .venv\\Scripts\\activate\n"
    "       pip install -r requirements.txt"
)


def show_torch_import_error(error: BaseException) -> None:
    """
    Present the torch import failure as a PyQt dialog instead of letting the
    process die with a raw traceback.

    Args:
        error: The exception raised while importing torch.

    Returns:
        None. Blocks until the user dismisses the dialog.
    """
    app = QApplication.instance() or QApplication([])
    box = QMessageBox()
    box.setIcon(QMessageBox.Critical)
    box.setWindowTitle("PyTorch failed to load")
    box.setText("PyTorch failed to load -- the application cannot start.")
    box.setInformativeText(TORCH_FAILURE_HELP.format(error=error))
    box.setStandardButtons(QMessageBox.Ok)
    box.exec_()
    # Reference `app` after exec_ so it is not garbage collected mid-dialog.
    del app


def main() -> int:
    """
    Verify the torch runtime loaded, then hand off to the Qt application.

    Returns:
        Process exit code: 1 if torch is unusable, otherwise whatever
        app.run() terminates with (it calls sys.exit itself).
    """
    if _TORCH_IMPORT_ERROR is not None:
        show_torch_import_error(_TORCH_IMPORT_ERROR)
        return 1

    from app import run

    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
