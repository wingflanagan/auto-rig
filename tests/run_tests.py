#!/usr/bin/env python3
"""Dependency-free test runner: works under plain python3+numpy or in Blender.

    python3 tests/run_tests.py
    /Applications/Blender.app/Contents/MacOS/Blender --background \\
        --factory-startup --python tests/run_tests.py -- [--filter substr]

Exits non-zero if anything fails, so it can gate a build.
"""

from __future__ import annotations

import importlib
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)


def _argv():
    argv = sys.argv
    return argv[argv.index("--") + 1:] if "--" in argv else []


def main():
    args = _argv()
    filt = None
    if "--filter" in args:
        filt = args[args.index("--filter") + 1]

    modules = sorted(
        f[:-3] for f in os.listdir(HERE)
        if f.startswith("test_") and f.endswith(".py")
    )
    passed = failed = skipped = 0
    failures = []
    t_start = time.time()
    for mod_name in modules:
        if filt and filt not in mod_name:
            continue
        try:
            mod = importlib.import_module(mod_name)
        except ImportError as exc:
            if "bpy" in str(exc):
                print(f"\n=== {mod_name}: skipped (needs Blender: {exc}) ===")
                skipped += 1
                continue
            raise
        tests = [(n, getattr(mod, n)) for n in sorted(dir(mod))
                 if n.startswith("test_") and callable(getattr(mod, n))]
        print(f"\n=== {mod_name} ({len(tests)} tests) ===")
        for name, fn in tests:
            label = f"{mod_name}.{name}"
            t0 = time.time()
            try:
                res = fn()
            except Exception:
                failed += 1
                failures.append((label, traceback.format_exc()))
                print(f"  FAIL {name}  ({time.time() - t0:.1f}s)")
                continue
            dt = time.time() - t0
            if res == "skip":
                skipped += 1
                print(f"  skip {name}")
            else:
                passed += 1
                note = f"  {res}" if isinstance(res, str) else ""
                print(f"  ok   {name}  ({dt:.1f}s){note}")

    total = passed + failed + skipped
    print(f"\n{'-' * 66}")
    print(f"{passed} passed, {failed} failed, {skipped} skipped "
          f"of {total} in {time.time() - t_start:.1f}s")
    for label, tb in failures:
        print(f"\n### FAILED: {label}\n{tb}")
    return 1 if failed else 0


if __name__ == "__main__":
    code = main()
    if "bpy" in sys.modules:
        sys.exit(code)
    raise SystemExit(code)
