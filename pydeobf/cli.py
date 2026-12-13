"""pydeobf - static, general-purpose Python deobfuscator.

Nothing from the sample is ever executed: layers are peeled by a sandboxed
bytecode emulator, and recovered bytecode is optionally decompiled with PyLingual.
"""

from __future__ import annotations

import argparse
import os
import resource
import sys
from pathlib import Path

from .engine import Engine, Options


def _version(s):
    parts = s.split(".")
    return (int(parts[0]), int(parts[1]))


def _pyarmor7_key(s):
    from .pyarmor7 import parse_user_key
    try:
        return parse_user_key(s)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e))


OUT_PREFIX = "deobfuscated_"


def _inputs(paths):
    for p in paths:
        p = Path(p)
        if p.is_dir():
            for q in sorted(p.rglob("*")):
                if q.suffix in (".py", ".pyc", ".pyw") and q.is_file() \
                        and not any(x.startswith(OUT_PREFIX) for x in q.relative_to(p).parts[:-1]):
                    yield q
        else:
            yield p


def main(argv=None):
    ap = argparse.ArgumentParser(prog="pydeobf", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help=".py / .pyc files or directories")
    ap.add_argument("-o", "--out", help="output directory (default: deobfuscated_<input> next to the input; per-file subdirs for many inputs)")
    ap.add_argument("--py-version", type=_version, help="Python version hint for header-less marshal blobs, e.g. 3.9")
    ap.add_argument("--no-pylingual", action="store_true", help="never call PyLingual")
    ap.add_argument("--decompile-all", action="store_true", help="also decompile intermediate (non-final) layers")
    ap.add_argument("--pylingual-timeout", type=int, default=600)
    ap.add_argument("--pylingual-redis", metavar="HOST[:PORT]", default=os.environ.get("PYDEOBF_PYLINGUAL_REDIS"),
                    help="Redis server PyLingual uses to cache statement translations across runs "
                    "(default port 6379; env PYDEOBF_PYLINGUAL_REDIS)")
    ap.add_argument("--max-steps", type=int, default=300_000_000, help="emulator instruction budget per layer")
    ap.add_argument("--max-seconds", type=float, default=120.0, help="emulator time budget per layer")
    ap.add_argument("--max-layers", type=int, default=400)
    ap.add_argument("--platform", choices=["windows", "linux"], default="windows",
                    help="platform the emulated sys/os modules pretend to be")
    ap.add_argument("--pyarmor-runtime", help="path to pyarmor_runtime.{so,pyd,dylib} for PyArmor samples "
                    "(auto-detected near the input; the built-in trial key is used otherwise)")
    ap.add_argument("--pyarmor-runtime-dir", help="directory of pyarmor_runtime.{so,pyd,dylib} files; the one whose key "
                    "decrypts the sample is used (files are only read, never loaded)")
    ap.add_argument("--pyarmor7-key", metavar="FIX[:INNER[:OC2]]", action="append", default=[],
                    type=_pyarmor7_key,
                    help="PyArmor <= 7 capsule key (hex) to try when the built-in trial key fails; repeatable. "
                    "FIX is the 16-byte module key; INNER (24 bytes) and OC2 (16 bytes) are the optional "
                    "obf_code=1/2 function-body constants (trial ones are tried if omitted)")
    ap.add_argument("--no-pyarmor", action="store_true", help="do not attempt static PyArmor decryption")
    ap.add_argument("--no-fold", action="store_true", help="don't fold encoded constant expressions")
    ap.add_argument("--no-rename", action="store_true", help="don't rename non-Latin identifiers")
    ap.add_argument("--no-blob-search", action="store_true")
    ap.add_argument("--mem-limit-gb", type=float, default=8.0,
                    help="soft address-space cap for this process (0 = none)")
    ap.add_argument("-q", "--quiet", action="store_true")
    a = ap.parse_args(argv)

    if a.mem_limit_gb:
        lim = int(a.mem_limit_gb * (1 << 30))
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        if hard == resource.RLIM_INFINITY or lim < hard:
            resource.setrlimit(resource.RLIMIT_AS, (lim, hard))
    sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

    opts = Options(version_hint=a.py_version, use_pylingual=not a.no_pylingual, decompile_all=a.decompile_all,
                   pylingual_timeout=a.pylingual_timeout, pylingual_redis=a.pylingual_redis, max_steps=a.max_steps,
                   max_seconds=a.max_seconds, max_layers=a.max_layers, platform=a.platform, fold=not a.no_fold,
                   rename=not a.no_rename, blob_search=not a.no_blob_search, quiet=a.quiet,
                   pyarmor_runtime=a.pyarmor_runtime, pyarmor_runtime_dir=a.pyarmor_runtime_dir, pyarmor=not a.no_pyarmor, pyarmor7_keys=a.pyarmor7_key)
    files = list(_inputs(a.inputs))
    rc = 0
    used = set()
    for f in files:
        if a.out:
            name = f.name
            if name in used:
                name = f"{f.parent.name}_{f.name}"
            used.add(name)
            outdir = Path(a.out) if len(files) == 1 else Path(a.out) / (OUT_PREFIX + name)
        else:
            outdir = f.with_name(OUT_PREFIX + f.name)
        eng = Engine(opts)
        eng.workdir = outdir
        try:
            eng.run(f)
            report = eng.write(outdir)
        except Exception as e:  # keep going on batches
            print(f"[pydeobf] {f}: failed: {type(e).__name__}: {e}", file=sys.stderr)
            rc = 1
            continue
        print(eng.render(report))
        print(f"[pydeobf] results in {outdir}/ (final.py, report.txt, layers/)")
        fails = report.get("decompile_failures") or []
        for fl in fails:
            print(f"[pydeobf] {f}: DECOMPILATION FAILED for layer {fl['layer']}: {fl['reason']}\n"
                  f"          see {outdir}/layers/ for the .pyc and disassembly (.das.txt)", file=sys.stderr)
        if not (outdir / "final.py").exists():
            print(f"[pydeobf] {f}: no final.py was produced (no source could be recovered)", file=sys.stderr)
            fails = fails or [None]
        if fails:
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
