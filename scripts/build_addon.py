#!/usr/bin/env python3
"""Zip the autorig package into an installable Blender add-on."""
from __future__ import annotations

import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

SKIP = {"__pycache__", ".DS_Store", ".git", ".venv", "dist"}


def version():
    """Read the version without importing the package (no numpy needed)."""
    import re
    init = os.path.join(ROOT, "autorig", "__init__.py")
    with open(init) as fh:
        m = re.search(r'__version__\s*=\s*"([^"]+)"', fh.read())
    return m.group(1) if m else "0.0.0"


def build(outdir=None):
    outdir = outdir or os.path.join(ROOT, "dist")
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, f"autorig-{version()}.zip")
    src = os.path.join(ROOT, "autorig")
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        for base, dirs, files in os.walk(src):
            dirs[:] = [d for d in dirs if d not in SKIP]
            for f in sorted(files):
                if f in SKIP or f.endswith(".pyc"):
                    continue
                full = os.path.join(base, f)
                rel = os.path.relpath(full, ROOT)
                zf.write(full, rel)
    size = os.path.getsize(path)
    print(f"built {path} ({size / 1024:.1f} kB)")
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
    print(f"  {len(names)} files, entry point: "
          f"{'autorig/__init__.py' in names}")
    return path


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else None)
