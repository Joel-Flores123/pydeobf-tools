"""Layer-peeling engine.

Input (.pyc or possibly-broken .py)
  -> Layer 0
  -> emulate (sandboxed, see vm.py) and collect exec/eval/marshal payloads
  -> each payload becomes a child layer, recursively
  -> fallbacks: broken-source salvage, blob brute-force, PyLingual decompile
     of code the emulator cannot handle
  -> only the final (leaf) layers are decompiled with
     PyLingual when they are bytecode, then cleaned up.
"""

from __future__ import annotations

import ast
import re
import hashlib
import json
import ntpath
import time
from dataclasses import dataclass, field
from pathlib import Path

from . import blobs
from . import bytecode as bc
from . import cleanup
from . import detect
from . import pylingual_bridge
from . import repair
from . import vm as V


_EMPTY_PYARMOR = re.compile(r"from (\w+) import __pyarmor__\s*\n\s*__pyarmor__\(__name__, __file__, b(''|\"\")\)")


@dataclass
class Options:
    version_hint: tuple | None = None
    use_pylingual: bool = True
    decompile_all: bool = False
    pylingual_timeout: int = 600
    pylingual_redis: str | None = None  # HOST[:PORT] of a Redis translation cache
    max_steps: int = 300_000_000  # pure-Python RC4/XOR over MBs of payload; max_seconds is the real cap
    max_seconds: float = 120.0
    max_layers: int = 400
    platform: str = "windows"
    pyarmor_runtime: str | None = None
    pyarmor_runtime_dir: str | None = None
    pyarmor: bool = True
    pyarmor7_keys: list = field(default_factory=list)  # pyarmor7.UserKey, tried after the trial key
    fold: bool = True
    rename: bool = True
    blob_search: bool = True
    quiet: bool = False


@dataclass
class Layer:
    index: int
    parent: int | None
    kind: str
    origin: str
    source: str | None = None
    blob: bc.CodeBlob | None = None
    globals: dict | None = None
    detections: list = field(default_factory=list)
    events: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    children: list = field(default_factory=list)
    emu: dict = field(default_factory=dict)
    wrapper: bool = False
    decompiled: str | None = None
    decompile_info: dict | None = None
    final: str | None = None
    salvaged: str | None = None
    prerun: object = None  # vm.Payload from inline emulation inside the parent
    _bcc: list = field(default_factory=list)  # PyArmor BCC native segments
    opaque: bool = False  # bytecode still encrypted (PyArmor 7): don't emulate or decompile
    files: dict = field(default_factory=dict)
    run_globals: dict | None = None  # module namespace after this layer's emulation (string decryptors)

    @property
    def version(self):
        return self.blob.version if self.blob else None

    def summary(self):
        d = {
            "index": self.index, "parent": self.parent, "kind": self.kind, "origin": self.origin,
            "python_version": bc.vstr(self.version) if self.version else None,
            "size": len(self.source) if self.source is not None else (len(self.blob.raw) if self.blob and self.blob.raw else None),
            "detections": self.detections, "children": self.children, "wrapper": self.wrapper,
            "emulation": self.emu, "notes": self.notes, "events": self.events[:300],
            "decompile": self.decompile_info, "files": self.files,
        }
        return d


def _last_line(text):
    lines = [ln.strip() for ln in str(text).splitlines() if ln.strip()]
    return lines[-1] if lines else str(text)


def _comment_header(text):
    out = []
    for line in text.splitlines(True):
        if not line.startswith("#"):
            break
        out.append(line)
    return "".join(out)


class Engine:
    KNOWN_WRAPPERS = {"Specter", "Berserker", "Kramer", "PyObfuscate", "pyminifier", "Hyperion"}

    def __init__(self, options: Options | None = None):
        self.o = options or Options()
        self.layers: list[Layer] = []
        self.seen = set()
        self.version_hint = self.o.version_hint
        self.emu: V.Emulator | None = None
        self.pyarmor: dict | None = None
        self.pyarmor7_key = None  # UserKey that decrypted the module, if any

    # ------------------------------------------------------------ utils

    def log(self, msg):
        if not self.o.quiet:
            print(f"[pydeobf] {msg}", flush=True)

    def _key(self, kind, value):
        if kind == "source":
            data = value.encode("utf-8", "surrogatepass")
        else:
            data = value.raw if value.raw is not None else repr(value.code.co_code).encode()
        return hashlib.sha256(kind.encode() + data).hexdigest()

    def add_layer(self, parent, kind, value, origin, globals_=None):
        key = self._key(kind, value)
        if key in self.seen:
            return None
        if len(self.layers) >= self.o.max_layers:
            if parent is not None:
                self.layers[parent].notes.append("layer limit reached; payload not processed")
            return None
        self.seen.add(key)
        lay = Layer(index=len(self.layers), parent=parent, kind=kind, origin=origin, globals=globals_)
        if kind == "source":
            lay.source = value
        else:
            lay.blob = value
        self.layers.append(lay)
        if parent is not None:
            self.layers[parent].children.append(lay.index)
        return lay

    # ------------------------------------------------------------- input

    def load(self, path: Path):
        data = path.read_bytes()
        self.input_path = path
        self.input_data = data
        self.emu = V.Emulator(version_hint=self.version_hint, max_steps=self.o.max_steps,
                              max_seconds=self.o.max_seconds, self_file=str(path), self_file_data=data,
                              platform=self.o.platform)
        if bc.looks_like_pyc(data):
            blob = bc.read_pyc(data)
            self.version_hint = self.version_hint or blob.version
            name = ntpath.basename(str(getattr(blob.code, "co_filename", "")))
            if name.endswith(".py") and name.isprintable():
                self.emu.script_name = name
            origin = "input (.pyc)"
            if blob.meta.get("header_version"):
                origin = f"input (.pyc, header says Python {blob.meta['header_version']})"
            self.add_layer(None, "code", blob, origin)
        else:
            self.add_layer(None, "source", repair.decode_source(data), "input (.py)")

    # ----------------------------------------------------------- process

    def run(self, path: Path):
        self.load(Path(path))
        i = 0
        while i < len(self.layers):
            lay = self.layers[i]
            self.log(f"layer {lay.index}: {lay.kind} via {lay.origin}"
                     + (f" (Python {bc.vstr(lay.version)})" if lay.version else ""))
            try:
                self.process(lay)
            except (V.VMSignal, RecursionError) as e:
                lay.notes.append(f"emulation aborted: {type(e).__name__}: {e}")
            i += 1
        self.finish()
        return self

    def _detect(self, lay):
        if lay.kind == "source":
            lay.detections = detect.detect_text(lay.source)
            raw = lay.source.encode("utf-8", "surrogatepass")
            if "PyArmor" in lay.detections:
                raw += b"\n" + b"\n".join(c if isinstance(c, bytes) else c.encode("utf-8", "surrogatepass")
                                          for c in self._constants(lay))
        else:
            strs = bc.string_constants(lay.blob.code, 4)
            names = [n for c in bc.iter_code_objects(lay.blob.code) for n in c.co_names]
            lay.detections = detect.detect_code_strings(strs, names)
            raw = b"\n".join(s if isinstance(s, bytes) else s.encode("utf-8", "surrogatepass") for s in strs) \
                + b"\n" + " ".join(names).encode()
        if "PyArmor" in lay.detections:
            info = detect.pyarmor_info(raw)
            self.pyarmor = {**(self.pyarmor or {}), **info, "layer": lay.index}

    def _resolve_runtime(self):
        if self.o.pyarmor_runtime:
            return self.o.pyarmor_runtime
        exts = (".so", ".pyd", ".dylib")
        base = Path(self.input_path).resolve().parent
        cands = []
        for d in [base] + sorted(base.glob("pyarmor_runtime_*")) + sorted(base.glob("*/pyarmor_runtime_*")):
            if d.is_dir():
                for e in exts:
                    cands += sorted(d.glob(f"pyarmor_runtime*{e}"))
        return str(cands[0]) if cands else None

    def _try_pyarmor(self, lay):
        """Statically decrypt a PyArmor-obfuscated layer (.py source or .pyc code) into a standard
        .pyc child layer. Never loads the runtime or runs the sample."""
        if lay.children:
            return
        from . import pyarmor as pa
        src = lay.source if lay.kind == "source" else lay.blob.code
        if (pa.find_pyarmor_blob(src) if lay.kind == "source" else pa.find_pyarmor_blob_code(src)) is None:
            return
        runtime = self._resolve_runtime()
        try:
            up = pa.unpack(src, runtime_path=runtime, runtime_dir=self.o.pyarmor_runtime_dir)
        except Exception as e:
            lay.notes.append(f"PyArmor unpack failed: {type(e).__name__}: {e}")
            return
        if up is None:
            return
        self.version_hint = up.version
        self.pyarmor = {**(self.pyarmor or {}), "unpacked": True, "key_source": up.key.source,
                        "target_python": bc.vstr(up.version), "layer": lay.index}
        lay.notes.append(f"PyArmor decrypted statically ({up.key.source}); recovered standard "
                         f"Python {bc.vstr(up.version)} bytecode")
        if up.bcc_segments:
            self.pyarmor["bcc_segments"] = [a for a, _ in up.bcc_segments]
            lay.notes.append(f"BCC mode: {len(up.bcc_segments)} native segment(s) extracted "
                             "(function bodies compiled to machine code are not in the bytecode)")
            lay._bcc = up.bcc_segments
        blob = bc.read_pyc(up.pyc)
        child = self.add_layer(lay.index, "code", blob, "pyarmor-unpack")
        if child is None:
            lay.notes.append("PyArmor payload already seen")

    def _try_pyarmor7(self, lay) -> bool:
        """PyArmor <= 7: report the blob header, recover a plain (obf-mod 0)
        module, and strip wrap-mode headers from bytecode that is already plain.
        Returns True if the layer was PyArmor <= 7. Never loads pytransform."""
        from . import pyarmor7 as pa7
        if lay.kind == "code":
            if any(pa7.find_wrapper(c, lay.blob.version) for c in bc.iter_code_objects(lay.blob.code)):
                self._pyarmor7_module(lay, lay.blob, in_place=True)
                return True
            blob = pa7.find_blob_code(lay.blob.code) if "PyArmor" in lay.detections else None
            mode = None
        else:
            found = pa7.find_blob_source(lay.source) if "PyArmor" in lay.detections else None
            blob, mode = found or (None, None)
        if blob is None:
            return False
        try:
            hdr = pa7.parse_header(blob)
        except ValueError as e:
            lay.notes.append(f"PyArmor <= 7 header unreadable: {e}")
            return True
        self.pyarmor = {**(self.pyarmor or {}), **hdr.info(), "layer": lay.index}
        if mode is not None:
            self.pyarmor["call_mode"] = mode
        module = pa7.plain_module(blob, hdr)
        status = "plain marshal (obf-mod 0)"
        if module is None:
            users = {self._user_key_name(i): k for i, k in enumerate(self.o.pyarmor7_keys)}
            found = pa7.decrypted_module(blob, hdr, {**pa7.KNOWN_FIX, **{n: k.fix for n, k in users.items()}})
            if found is None:
                self.pyarmor["module"] = "encrypted"
                lay.notes.append(pa7.NOTE_ENCRYPTED)
                return True
            module, fix_name = found
            self.pyarmor7_key = users.get(fix_name)
            status = f"decrypted ({fix_name} capsule key)"
            self.pyarmor["capsule_key"] = fix_name
            lay.notes.append(f"PyArmor 7: payload decrypted with the {fix_name} capsule key (AES-128-GCM)")
        self.pyarmor["module"] = status
        self.version_hint = hdr.version
        self._pyarmor7_module(lay, module)
        return True

    def _user_key_name(self, i):
        return "user" if len(self.o.pyarmor7_keys) == 1 else f"user#{i + 1}"

    def _pyarmor7_consts(self):
        """obf_code=1 / obf_code=2 constants to try: the module key's first,
        then the trial ones, then any other user-supplied ones."""
        from . import pyarmor7 as pa7
        keys = [self.pyarmor7_key] if self.pyarmor7_key else []
        keys += [k for k in self.o.pyarmor7_keys if k is not self.pyarmor7_key]
        inner = [k.inner for k in keys if k.inner]
        oc2 = [k.oc2 for k in keys if k.oc2]
        if self.pyarmor7_key is None:
            return [pa7.INNER_CONST, *inner], [pa7.OC2_CONST, *oc2]
        return list(dict.fromkeys([*inner[:1], pa7.INNER_CONST, *inner])), \
            list(dict.fromkeys([*oc2[:1], pa7.OC2_CONST, *oc2]))

    def _pyarmor7_module(self, lay, module, in_place=False):
        """Unwrap ``module``'s code objects. Plain result -> normal code layer;
        bodies still encrypted -> opaque code layer plus a source skeleton."""
        from . import pyarmor7 as pa7
        raw, stripped, encrypted, notes = pa7.unwrap(module, *self._pyarmor7_consts())
        lay.notes.extend(notes)
        self.pyarmor = {**(self.pyarmor or {}), "unwrapped_code_objects": stripped,
                        "encrypted_code_objects": encrypted}
        if raw is not None:
            module = bc.CodeBlob(code=bc.unmarshal(raw, module.version)[0], version=module.version, raw=raw,
                                 meta=module.meta)
            lay.notes.append(f"PyArmor 7: stripped the __armor_enter__/__armor_exit__ wrapper from {stripped} "
                             "code object(s)")
        if in_place and raw is None:
            target = lay
        else:
            origin = "pyarmor7-unwrap" if in_place else "pyarmor7-module"
            target = self.add_layer(lay.index, "code", module, origin)
            if target is None:
                lay.notes.append("PyArmor 7 payload already seen")
                return
            lay.wrapper = True
        if not encrypted:
            return
        target.opaque = True
        target.notes.append(f"PyArmor 7: {encrypted} code object(s) still have runtime-encrypted bytecode; "
                            "not emulated or decompiled, a skeleton of names and constants is written instead")
        self.add_layer(target.index, "source", pa7.skeleton(module), "pyarmor7-skeleton")

    def _emulate(self, lay, code, version):
        res = self._emulate_once(lay, code, version)
        if res.stop_reason == "exit() called" and not res.payloads:
            # an environment / anti-debug / licence gate decided on a fake value: retry stepping over exit guards
            first, n_events = lay.emu, len(lay.events)
            self.emu.skip_exit_guards = True
            try:
                res2 = self._emulate_once(lay, code, version)
            finally:
                self.emu.skip_exit_guards = False
            if res2.payloads:
                lay.notes.append("first emulation stopped at exit(); payload reached by skipping exit() guards")
                return res2
            tail = " | ".join(lay.events[-3:])
            lay.notes.append(f"retry skipping exit() guards: {res2.error or res2.stop_reason or 'no payload'} "
                             f"(last events: {tail[:300]})")
            lay.emu = first
            del lay.events[n_events:]
        if not res.payloads and res.globals is not None:
            n_events = len(self.emu.events)
            if self.emu.probe_uncalled(res.globals):
                res.payloads = self.emu.payloads
                lay.emu["payloads"] = len(res.payloads)
                lay.notes.append("payload reached by calling a loader function the module defines but never calls")
                lay.events.extend(self.emu.events[n_events:])
        return res

    def _emulate_once(self, lay, code, version):
        emu = self.emu
        emu.payloads = []
        emu.events = []
        emu.ctx = []
        emu.steps = 0
        emu.assumptions = 0
        emu.version_hint = self.version_hint
        g = lay.globals if lay.globals is not None else emu.new_globals()
        t0 = time.monotonic()
        res = emu.run(code, version, g)
        lay.run_globals = res.globals
        lay.emu = {"error": res.error, "stopped": res.stop_reason, "steps": res.steps,
                   "unknown_branches": res.assumptions, "seconds": round(time.monotonic() - t0, 3),
                   "payloads": len(res.payloads)}
        lay.events.extend(res.events)
        if emu.version_hint:
            self.version_hint = emu.version_hint
        return res

    def _compile_source(self, lay):
        code, err = repair.try_compile(lay.source, f"<layer{lay.index}>")
        if code is not None:
            return code
        lay.notes.append(f"source does not compile: {type(err).__name__}: {err}")
        fixed = repair.py2_fixes(lay.source)
        if fixed != lay.source:
            code, _ = repair.try_compile(fixed)
            if code is not None:
                lay.notes.append("applied Python 2 -> 3 syntax fixes for emulation")
                return code
        salvaged, notes = repair.salvage(lay.source)
        lay.notes.extend(notes[:50])
        if salvaged.strip():
            code, _ = repair.try_compile(salvaged)
            if code is not None:
                lay.notes.append("emulating the compilable subset of the source")
                dropped = [n.split(": ", 1)[1] for n in notes if n.startswith("dropped")]
                lay.salvaged = ("# pydeobf: uncompilable statements were dropped:\n"
                                + "".join(f"#   {d}\n" for d in dropped[:50]) + salvaged)
                return code
        return None

    def _use_prerun(self, lay):
        """Reuse the inline emulation the parent already did for this payload."""
        pre = lay.prerun
        if pre is None:
            return False
        if not (pre.emulated or pre.stop or (pre.raised and not pre.error)):
            if pre.error:
                lay.notes.append(f"inline emulation incomplete ({pre.error}); re-processing")
            return False
        lay.emu = {"inline": True, "error": pre.error, "raised": pre.raised, "stopped": pre.stop,
                   "payloads": len(pre.children)}
        lay.events.extend(pre.events)
        for c in pre.children:
            self._add_payload(lay, c)
        return True

    def process(self, lay: Layer):
        self._detect(lay)
        if lay.opaque:
            self._search_blobs(lay)
            return
        if self.o.pyarmor and self._try_pyarmor7(lay):
            if lay.opaque:
                self._search_blobs(lay)
                return
            if lay.children:
                return
        elif self.o.pyarmor and "PyArmor" in lay.detections:
            self._try_pyarmor(lay)
            if lay.children:
                return
            lay.notes.append(detect.PYARMOR_NOTE)
        res = None
        if self._use_prerun(lay):
            pass
        elif lay.kind == "source":
            code = self._compile_source(lay)
            if code is not None:
                res = self._emulate(lay, code, bc.HOST_VERSION)
        elif lay.blob.code.co_flags & 0x2 and (lay.blob.code.co_argcount or lay.blob.code.co_flags & 0xC):
            # CO_NEWLOCALS with parameters (or *args/**kwargs): a decrypted function body, not a module
            lay.notes.append("decrypted function body; not emulated as a module (it needs its arguments)")
        else:
            if lay.blob.version in bc.EMULATED_VERSIONS:
                res = self._emulate(lay, lay.blob.code, lay.blob.version)
            else:
                lay.notes.append(f"Python {bc.vstr(lay.blob.version)} bytecode is not emulated; "
                                 "decompiling first and emulating the decompiled source")
        if res is not None:
            for p in res.payloads:
                self._add_payload(lay, p)
        # Fallback 1: bytecode the emulator could not follow -> look for an embedded blob statically first
        # (cheap; avoids decompiling an intermediate layer), then decompile and retry at source level
        if lay.kind == "code" and not lay.children and (res is None or res.error):
            self._search_blobs(lay)
        if lay.kind == "code" and not lay.children and (res is None or res.error) and self.o.use_pylingual:
            self.decompile_layer(lay)
            if lay.decompiled:
                code = self._compile_decompiled(lay)
                if code is not None:
                    res2 = self._emulate(lay, code, bc.HOST_VERSION)
                    for p in res2.payloads:
                        self._add_payload(lay, p, origin_prefix="pylingual+")
        # Fallback 2: brute-force decode long constants
        if not lay.children:
            self._search_blobs(lay)
        elif lay.kind == "code" and self.o.blob_search and res is not None and (res.error or res.stop_reason):
            # emulation stopped early (licence gate, exit, ...): bodies it never reached, each XORed with a key
            # beside it, are still recoverable statically
            self._add_blobs(lay, blobs.search_keyed(bc.keyed_blobs(lay.blob.code, blobs.MIN_BLOB), self.version_hint))
        if lay.kind == "code" and lay.children:
            lay.wrapper = self._is_wrapper(lay)

    def _search_blobs(self, lay):
        if not self.o.blob_search:
            return
        consts = self._constants(lay)
        found = blobs.search_many(consts, self.version_hint)
        if not found and lay.kind == "code":
            found = blobs.search_keyed(bc.keyed_blobs(lay.blob.code, blobs.MIN_BLOB), self.version_hint)
        self._add_blobs(lay, found)

    def _add_blobs(self, lay, found):
        for cand in found:
            child = self.add_layer(lay.index, cand.kind, cand.value, "blob:" + "+".join(cand.chain),
                                   lay.globals)
            if child is not None:
                lay.notes.append(f"decoded embedded blob via {' -> '.join(cand.chain)}")

    def _constants(self, lay):
        if lay.kind == "code":
            return bc.string_constants(lay.blob.code, blobs.MIN_BLOB)
        try:
            tree = ast.parse(lay.source)
            return [n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                    and isinstance(n.value, (str, bytes)) and len(n.value) >= blobs.MIN_BLOB]
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return repair.literal_strings(lay.source, blobs.MIN_BLOB)

    def _compile_decompiled(self, lay):
        code, _ = repair.try_compile(lay.decompiled)
        if code is None:
            salvaged, _ = repair.salvage(lay.decompiled)
            code, _ = repair.try_compile(salvaged)
        return code

    def _add_payload(self, lay, p: V.Payload, origin_prefix=""):
        if p.kind == "source":
            if self._trivial_source(p.value):
                return
            if p.value.lstrip().startswith(("#", "\x01")) and self._trivial_source(p.value.replace("\x01", "")):
                return
            if _EMPTY_PYARMOR.fullmatch(p.value.strip()):
                # a loader assembling a PyArmor payload from files the sample does not include: nothing to recover
                lay.notes.append(f"{p.via} runs a PyArmor bootstrap with an empty payload (data from missing files)")
                return
        else:
            if self._trivial_code(p.value.code):
                return
            if p.value.version:
                self.version_hint = p.value.version
        child = self.add_layer(lay.index, p.kind, p.value, origin_prefix + p.via, p.globals)
        if child is None:
            lay.notes.append(f"{p.via} payload already seen (loop or duplicate)")
        else:
            child.prerun = p

    @staticmethod
    def _trivial_source(src):
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError):
            return len(src.strip()) < 3
        except (RecursionError, MemoryError):
            return False
        def literal(node):
            if isinstance(node, ast.Name):
                return True
            try:
                ast.literal_eval(node)  # literal parsing only
                return True
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                return False
        return all(isinstance(n, ast.Expr) and literal(n.value) for n in tree.body)

    @staticmethod
    def _trivial_code(code):
        try:
            return not code.co_names and not any(bc.is_code(c) for c in code.co_consts) and len(code.co_code) <= 12
        except Exception:
            return False

    BEHAVIOUR_PREFIXES = ("call ", "import ", "open(", "print:", "input(", "setattr", "time.sleep")

    def _is_wrapper(self, lay):
        """A bytecode layer that produced payloads but showed no behaviour of
        its own (no calls/imports/IO besides exec/eval/marshal) is a wrapper
        and is not worth decompiling."""
        if any(d in self.KNOWN_WRAPPERS for d in lay.detections):
            return True
        return not any(e.startswith(self.BEHAVIOUR_PREFIXES) for e in lay.events)

    # ------------------------------------------------------------ finish

    def decompile_layer(self, lay):
        if lay.decompiled is not None or lay.decompile_info is not None:
            return
        if not self.o.use_pylingual:
            lay.decompile_info = {"ok": False, "error": "PyLingual disabled (--no-pylingual)"}
            return
        if self.workdir is None:
            return
        self.log(f"layer {lay.index}: decompiling Python {bc.vstr(lay.blob.version)} bytecode with PyLingual")
        d = pylingual_bridge.decompile(lay.blob, self.workdir / "layers", f"L{lay.index:02d}",
                                       timeout=self.o.pylingual_timeout, redis=self.o.pylingual_redis)
        lay.decompiled = d.source
        lay.decompile_info = d.info
        if d.info.get("padded_jumps"):
            lay.notes.append("bytecode had jump targets past the end of the code (truncated/damaged sample); "
                             "padded with NOPs so PyLingual could run - decompiled output near the "
                             "padded spots is approximate: " + "; ".join(d.info["padded_jumps"]))
        if d.info.get("neutralized_makefunc"):
            lay.notes.append("bytecode had MAKE_FUNCTIONs without a code object (anti-decompiler junk); "
                             "rewritten before PyLingual: " + "; ".join(d.info["neutralized_makefunc"]))
        if d.source is None:
            lay.notes.append(f"PyLingual failed: {_last_line(d.info.get('error', '?'))[:300]}")

    workdir: Path | None = None

    def finish(self):
        for lay in self.layers:
            leaf = not lay.children
            if lay.kind == "code" and not lay.opaque and (leaf or self.o.decompile_all):
                self.decompile_layer(lay)
        self.groups = []
        for group in self._leaf_groups():
            texts = [(l.salvaged or l.source) if l.kind == "source" else l.decompiled for l in group]
            texts = [t for t in texts if t]
            if not texts:
                continue
            merged = "\n".join(t.rstrip("\n") + "\n" for t in texts)
            merged, dnotes = self._fold_decryptor_calls(group[0], merged)
            env = self._env_for(group[0])
            final, notes = cleanup.clean(merged, fold=self.o.fold, rename=self.o.rename, env=env)
            notes = dnotes + notes
            banner = "".join(_comment_header(l.salvaged)
                             for l in group if l.salvaged)
            if banner and not final.startswith(banner):
                final = banner + final
            head = group[0]
            di = head.decompile_info or {}
            rate = di.get("success_rate")
            if head.kind == "code" and di.get("ok") and rate is not None and rate < 0.5:
                final = (
                    f"# pydeobf: PyLingual decompilation was UNRELIABLE for this layer "
                    f"(equivalence {rate:.0%}) - the source below is likely wrong.\n"
                    f"# Authoritative output: the bytecode disassembly layers/L{head.index:02d}.das.txt\n"
                    f"# and the recovered standard .pyc layers/L{head.index:02d}_py"
                    f"{head.blob.version[0]}{head.blob.version[1]}.pyc (run a {bc.vstr(head.blob.version)}"
                    f"-capable decompiler on it).\n\n"
                ) + final
                head.notes.append(f"PyLingual equivalence {rate:.0%}; see the disassembly (authoritative)")
            head.final = final
            head.notes.extend(notes)
            if len(group) > 1:
                head.notes.append(f"merged {len(group)} sibling exec chunks (layers {group[0].index}-{group[-1].index})")
                for other in group[1:]:
                    other.notes.append(f"merged into layer {head.index}")
            self.groups.append(group)

    def _fold_decryptor_calls(self, lay, src, budget=60.0):
        """Per-string encryption (``print(_dec('8fK2...', 'key'))`` everywhere, no hidden code layer): call each
        function the sample defines on the constant arguments it is given and put the strings back in place."""
        g = lay.run_globals
        if not g or not self.o.fold:
            return src, []
        try:
            tree = ast.parse(src)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return self._fold_decryptor_calls_text(g, src, budget)
        by_fn = {}
        for n in ast.walk(tree):
            if not (isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and not n.keywords and n.args
                    and isinstance(g.get(n.func.id), V.VMFunction) and hasattr(n, "end_lineno")):
                continue
            if not all(isinstance(a, ast.Constant) and isinstance(a.value, (str, bytes, int)) for a in n.args):
                continue
            if any(isinstance(a.value, (str, bytes)) and len(a.value) >= 8 for a in n.args):
                by_fn.setdefault(n.func.id, []).append(n)
        if not by_fn:
            return src, []
        lines = re.findall(r"[^\n]*\n|[^\n]+$", src)  # str.splitlines also breaks at \x0c, \x1c, ... unlike ast
        starts = [0]
        for ln in lines:
            starts.append(starts[-1] + len(ln))

        def pos(lineno, col):  # ast columns count UTF-8 bytes
            return starts[lineno - 1] + len(lines[lineno - 1].encode("utf-8")[:col].decode("utf-8", "ignore"))

        edits, counts = [], {}
        deadline = time.monotonic() + budget
        for name, calls in by_fn.items():
            fn, ok = g[name], []
            for i, n in enumerate(calls[:2000]):
                if time.monotonic() > deadline or i == 5 and not ok:  # not a decryptor: stop early
                    break
                v = self.emu.eval_call(fn, [a.value for a in n.args])
                if isinstance(v, str) and v.isprintable() or isinstance(v, bytes) and v:
                    if all(v != a.value for a in n.args):
                        ok.append((n, v))
            if ok and len(ok) * 2 >= len(calls):  # a decryptor, not a helper that happened to return a str once
                counts[name] = len(ok)
                for n, v in ok:
                    edits.append((pos(n.lineno, n.col_offset), pos(n.end_lineno, n.end_col_offset), repr(v)))
        if not edits:
            return src, []
        out, last = [], len(src)
        for a, b, text in sorted(edits, reverse=True):
            if b > last:  # nested in an already-replaced call
                continue
            out.append(src[b:last])
            out.append(text)
            last = a
        out.append(src[:last])
        new = "".join(reversed(out))
        try:
            ast.parse(new)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return src, []
        total = sum(counts.values())
        return new, [f"decrypted {total} encrypted string constants in place by calling "
                     + ", ".join(f"{k}() ({c}x)" for k, c in counts.items())]

    _LIT = r"""(?:[rRbBuU]{0,2}(?:'(?:[^'\\\n]|\\.)*'|"(?:[^"\\\n]|\\.)*")|-?\d+)"""

    def _fold_decryptor_calls_text(self, g, src, budget):
        """_fold_decryptor_calls for source that does not parse: literal-argument calls found lexically."""
        names = [k for k, v in g.items() if isinstance(v, V.VMFunction) and isinstance(k, str) and k.isidentifier()]
        if not names:
            return src, []
        call = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, names)) + r")\(\s*(" + self._LIT
                          + r"(?:\s*,\s*" + self._LIT + r")*)\s*\)")
        by_fn = {}
        for m in call.finditer(src):
            try:
                args = ast.literal_eval("(" + m.group(2) + ",)")
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                continue
            if any(isinstance(a, (str, bytes)) and len(a) >= 8 for a in args):
                by_fn.setdefault(m.group(1), []).append((m, args))
        edits, counts = [], {}
        deadline = time.monotonic() + budget
        for name, calls in by_fn.items():
            ok = []
            for i, (m, args) in enumerate(calls[:2000]):
                if time.monotonic() > deadline or i == 5 and not ok:
                    break
                v = self.emu.eval_call(g[name], list(args))
                if (isinstance(v, str) and v.isprintable() or isinstance(v, bytes) and v) and v not in args:
                    ok.append((m, v))
            if ok and len(ok) * 2 >= len(calls):
                counts[name] = len(ok)
                edits.extend((m.start(), m.end(), repr(v)) for m, v in ok)
        if not edits:
            return src, []
        out, last = [], len(src)
        for a, b, text in sorted(edits, reverse=True):
            out.append(src[b:last])
            out.append(text)
            last = a
        out.append(src[:last])
        return "".join(reversed(out)), [f"decrypted {sum(counts.values())} encrypted string constants in place by "
                                        "calling " + ", ".join(f"{k}() ({c}x)" for k, c in counts.items())]

    def _leaf_groups(self):
        """Consecutive leaf siblings (same parent) form one program, e.g. code
        that was exec'd statement-by-statement (Hyperion's shell layer)."""
        groups = []
        for parent in [None] + list(range(len(self.layers))):
            kids = [self.layers[0]] if parent is None else [self.layers[i] for i in self.layers[parent].children]
            run = []
            for k in kids:
                if not k.children:
                    run.append(k)
                elif run:
                    groups.append(run)
                    run = []
            if run:
                groups.append(run)
            if parent is None and kids and kids[0].children:
                groups = [g for g in groups if g[0] is not kids[0]]
        return groups

    def _env_for(self, lay):
        g = lay.prerun.globals if lay.prerun is not None and lay.prerun.globals is not None else lay.globals
        return g if isinstance(g, dict) else None

    # ----------------------------------------------------------- output

    def leaves(self):
        return [l for l in self.layers if not l.children]

    def write(self, outdir: Path):
        outdir.mkdir(parents=True, exist_ok=True)
        ld = outdir / "layers"
        ld.mkdir(exist_ok=True)
        for lay in self.layers:
            stem = f"L{lay.index:02d}"
            if lay.kind == "source":
                p = ld / f"{stem}.py"
                p.write_text(lay.source, encoding="utf-8", errors="surrogateescape")
                lay.files["source"] = str(p)
            elif lay.blob.raw is not None:
                p = ld / f"{stem}_py{lay.blob.version[0]}{lay.blob.version[1]}.pyc"
                p.write_bytes(bc.make_pyc(lay.blob.raw, lay.blob.version))
                lay.files["pyc"] = str(p)
            if lay.decompiled:
                p = ld / f"{stem}.decompiled.py"
                p.write_text(lay.decompiled, encoding="utf-8", errors="surrogateescape")
                lay.files["decompiled"] = str(p)
            if lay.final:
                p = ld / f"{stem}.final.py"
                p.write_text(lay.final, encoding="utf-8", errors="surrogateescape")
                lay.files["final"] = str(p)
            for i, (arch, elf) in enumerate(lay._bcc):
                p = ld / f"{stem}.bcc.{arch}.{i}.elf"
                p.write_bytes(elf)
                lay.files.setdefault("bcc", []).append(str(p))
            # always-correct disassembly for code layers (reliable when PyLingual is noisy)
            if lay.kind == "code":
                try:
                    das = bc.disassemble(lay.blob.code, lay.blob.version)
                    p = ld / f"{stem}.das.txt"
                    p.write_text(das, encoding="utf-8", errors="surrogateescape")
                    lay.files["disassembly"] = str(p)
                except Exception:
                    pass
        finals = [l for l in self.layers if l.final]
        if finals:
            parts = []
            for l in finals:
                if len(finals) > 1:
                    parts.append(f"# ===== pydeobf: layer {l.index} ({l.origin}) =====\n")
                parts.append(l.final)
            (outdir / "final.py").write_text("\n".join(parts), encoding="utf-8", errors="surrogateescape")
        report = self.report()
        (outdir / "report.json").write_text(json.dumps(report, indent=2, default=str))
        (outdir / "report.txt").write_text(self.render(report))
        return report

    def decompile_failures(self):
        """Leaf bytecode layers that did not come back as usable source: [{layer, reason}]."""
        out = []
        for l in self.leaves():
            if l.kind != "code":
                continue
            di = l.decompile_info or {}
            if l.opaque:
                reason = "bytecode is still encrypted (PyArmor <= 7); only a skeleton of names and constants was written"
            elif not l.decompiled:
                reason = _last_line(di.get("error") or "decompilation was not attempted")[:300]
            elif di.get("ok") and (di.get("success_rate") is not None and di["success_rate"] < 0.5):
                reason = f"output is unreliable (equivalence {di['success_rate']:.0%}); use the disassembly instead"
            else:
                continue
            out.append({"layer": l.index, "reason": reason})
        return out

    def report(self):
        events = []
        for l in self.layers:
            for e in l.events:
                if e.startswith(("call ", "import ", "open(", "print:", "input(", "time.sleep", "setattr")):
                    events.append(f"L{l.index}: {e}")
        return {
            "input": str(self.input_path),
            "layers": [l.summary() for l in self.layers],
            "detected_obfuscators": sorted({d for l in self.layers for d in l.detections}),
            "decompile_failures": self.decompile_failures(),
            "final_layers": [l.index for l in self.layers if l.final] or [l.index for l in self.leaves()],
            "pyarmor": self.pyarmor,
            "recovered_strings": self._recovered_strings(),
            "interesting_events": events[:1000],
        }

    _IOC_RE = __import__("re").compile(r"https?://|\\\\|%[A-Za-z]+%|\.(?:php|json|exe|dll|bin|ps1|bat)\b"
                                       r"|discord|webhook|token|api|AppData|[A-Za-z]:\\")

    def _recovered_strings(self, limit=200):
        """Notable string constants recovered from every code layer: URLs, paths,
        and other IOC-ish or long strings. Pure data pulled from the bytecode."""
        import re
        seen, urls, iocs, other = set(), [], [], []
        for lay in self.layers:
            if lay.kind != "code" or lay.blob is None:
                continue
            for s in bc.string_constants(lay.blob.code, 4):
                if not isinstance(s, str) or s in seen or "pyarmor" in s:
                    continue
                if s.endswith((".<locals>.<lambda>", ".<locals>.<genexpr>", ".<locals>.<listcomp>")):
                    continue
                seen.add(s)
                if re.match(r"https?://", s):
                    urls.append(s)
                elif self._IOC_RE.search(s):
                    iocs.append(s)
                elif len(s) >= 8:
                    other.append(s)
        other.sort(key=len, reverse=True)
        return {"urls": urls[:limit], "iocs": iocs[:limit], "other": other[:limit]}

    @staticmethod
    def render(report):
        out = [f"input: {report['input']}",
               f"detected: {', '.join(report['detected_obfuscators']) or 'nothing specific'}", ""]
        out.append(f"{'#':>3} {'parent':>6} {'kind':6} {'py':5} {'size':>9}  origin / notes")
        for l in report["layers"]:
            par = "" if l["parent"] is None else str(l["parent"])
            out.append(f"{l['index']:>3} {par:>6} {l['kind']:6} {l['python_version'] or '':5} {l['size'] or 0:>9}  "
                       f"{l['origin']}{'  [wrapper]' if l['wrapper'] else ''}"
                       f"{'  [FINAL]' if l['index'] in report['final_layers'] else ''}")
            emu = l["emulation"] or {}
            if emu.get("error") or emu.get("stopped"):
                out.append(f"{'':28}emulation: {emu.get('error') or emu.get('stopped')}")
            for n in l["notes"][:8]:
                out.append(f"{'':28}- {n[:160]}")
            if l["decompile"]:
                d = l["decompile"]
                out.append(f"{'':28}pylingual: " + (f"ok, equivalence {d.get('success_rate', 0):.0%}" if d.get("ok")
                                                    else f"failed: {_last_line(d.get('error'))[:160]}"))
        for f in report.get("decompile_failures") or []:
            out.append(f"DECOMPILATION FAILED (layer {f['layer']}): {f['reason']}")
        if report["pyarmor"]:
            out += ["", f"PyArmor: {report['pyarmor']}"]
        rs = report.get("recovered_strings") or {}
        if rs.get("urls") or rs.get("iocs") or rs.get("other"):
            out += ["", "recovered strings (IOC candidates, from the decrypted/decoded bytecode):"]
            for u in rs.get("urls", []):
                out.append(f"  URL  {u[:200]}")
            for s in rs.get("iocs", []):
                out.append(f"  IOC  {s[:200]!r}")
            for s in rs.get("other", [])[:40]:
                out.append(f"       {s[:200]!r}")
        if report["interesting_events"]:
            out += ["", "behaviour observed during emulation (nothing was executed):"]
            out += [f"  {e[:200]}" for e in report["interesting_events"][:200]]
        return "\n".join(out) + "\n"
