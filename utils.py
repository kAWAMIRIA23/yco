"""
Shared, dependency-light helpers used across the application.
"""
import logging
import os
import sys


def get_resource_path(relative_path: str) -> str:
    """
    Resolve a path that works both when running from source and when frozen
    into a single-file PyInstaller executable.

    PyInstaller unpacks bundled data files into a temporary directory and
    exposes it as sys._MEIPASS at runtime; outside of a frozen build that
    attribute does not exist, so we fall back to a path relative to the
    current working directory.
    """
    if hasattr(sys, "_MEIPASS"):
        return os.path.join(sys._MEIPASS, relative_path)
    return os.path.join(os.path.abspath("."), relative_path)


def ensure_parent_dir(path: str) -> None:
    """Create the parent directory of `path` if it doesn't already exist."""
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)


def release_gpu_memory() -> None:
    """
    Drop torch's cached CUDA allocations, if a CUDA runtime is present.

    Called when the capture thread stops and again on application close, so a
    stop/start cycle doesn't accumulate VRAM held by the allocator's cache.
    Safe to call on CPU-only installs and before torch has ever been imported:
    every failure path is swallowed, since teardown must not raise.
    """
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001 - cleanup must never break shutdown
        pass


def setup_logger(name: str = "face_app", level: int = logging.INFO) -> logging.Logger:
    """Return a module-level logger with a single console handler."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
        logger.propagate = False
    return logger
