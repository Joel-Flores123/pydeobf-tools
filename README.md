# pydeobf

Static deobfuscator for Python malware and protected scripts. It peels off
obfuscation layers **without ever running the sample**, then optionally
decompiles the recovered bytecode back to source.

## What it handles

Specter, Berserker, Kramer, Kyrie-Eleison, PyObfuscate, pyminifier, Hyperion,
PyArmor 8/9, and PyArmor ≤7 (partly, see [PyArmor ≤7](#pyarmor-7)).
Names renamed by pyminifier or Hyperion can't be recovered.

It works by:

- **Emulating** the script's bytecode in a sandbox (CPython 3.6–3.15) and following every `exec`/`eval`/`marshal.loads` into the next layer.
- **Decoding blobs**: base64, base32, hex, zlib, bz2, lzma, marshal, rot13, shifts.
- **Unpacking PyArmor** by reading the runtime library as bytes.
- **Cleaning up** the result: folds encoded strings, inlines aliases, removes dead code, renames confusable identifiers.
- **Reporting IOCs**: URLs, paths, other strings, and every file, OS or network call the sample tried.

## Install

```
uv sync                       # core
uv sync --extra decompile     # + PyLingual, for bytecode -> source
```

Needs Python 3.12+. PyLingual pulls in torch and uses the GPU if it sees one;
set `CUDA_VISIBLE_DEVICES=""` to force CPU.

## Usage

```
pydeobf sample.py                              # -> deobfuscated_sample.py/
pydeobf samples/ -o out/                       # a whole directory, recursively
pydeobf armored.py --pyarmor-runtime pyarmor_runtime.so
```

Input can be a `.pyc` (even if named `.py`) or a possibly broken `.py`.

If bytecode can't be turned back into source (PyLingual missing, failed, timed
out, unreliable, or PyArmor ≤7 still encrypted), pydeobf prints
`DECOMPILATION FAILED` with the reason, adds it to `report.txt`/`report.json`,
and exits with code 1. The `.pyc` and disassembly are still in `layers/`.

Output folder (`deobfuscated_<input>/`):

| file | contents |
|---|---|
| `final.py` | recovered source |
| `report.txt` / `report.json` | layers found, IOCs, logged behaviour |
| `layers/` | every intermediate layer as `.py`, `.pyc` and disassembly (`.das.txt`) |

## Options

| option | what it does | example |
|---|---|---|
| `inputs` | Files or directories to process (`.py` / `.pyc`). | `pydeobf a.py b.pyc samples/` |
| `-o, --out DIR` | Output directory. Default is `deobfuscated_<input>/` next to the input; with several inputs each gets its own subfolder. | `pydeobf a.py -o out/` |
| `--py-version X.Y` | Python version hint for marshal blobs that have no header. | `pydeobf dump.bin --py-version 3.9` |
| `--no-pylingual` | Skip decompilation. Bytecode layers are written as `.pyc` plus a disassembly. | `pydeobf a.py --no-pylingual` |
| `--decompile-all` | Also decompile intermediate layers, not just the final one. | `pydeobf a.py --decompile-all` |
| `--pylingual-timeout SEC` | Time limit per decompile (default 600). | `pydeobf a.py --pylingual-timeout 120` |
| `--pylingual-redis HOST[:PORT]` | Cache PyLingual translations in Redis across runs. Also read from `PYDEOBF_PYLINGUAL_REDIS`. | `pydeobf samples/ --pylingual-redis localhost:6379` |
| `--max-steps N` | Emulator instruction budget per layer (default 300M). | `pydeobf a.py --max-steps 50000000` |
| `--max-seconds S` | Emulator time budget per layer (default 120). | `pydeobf a.py --max-seconds 30` |
| `--max-layers N` | Stop after this many layers (default 400). | `pydeobf a.py --max-layers 50` |
| `--platform windows\|linux` | OS the emulated `sys`/`os` pretend to be (default windows). Useful when a sample branches on the OS. | `pydeobf a.py --platform linux` |
| `--pyarmor-runtime FILE` | `pyarmor_runtime.{so,pyd,dylib}` to take the key from. Auto-detected next to the input; otherwise the public trial key is used. | `pydeobf a.py --pyarmor-runtime ./pyarmor_runtime.so` |
| `--pyarmor-runtime-dir DIR` | Folder of runtimes. The one whose key decrypts the sample is used. | `pydeobf samples/ --pyarmor-runtime-dir runtimes/` |
| `--pyarmor7-key FIX[:INNER[:OC2]]` | PyArmor ≤7 key in hex, tried if the trial key fails. Repeatable. `INNER` and `OC2` are optional. | `pydeobf a.py --pyarmor7-key 6e9ca788…` |
| `--no-pyarmor` | Don't try static PyArmor decryption. | `pydeobf a.py --no-pyarmor` |
| `--no-fold` | Keep encoded constant expressions as they are. | `pydeobf a.py --no-fold` |
| `--no-rename` | Keep non-Latin identifiers instead of renaming them. | `pydeobf a.py --no-rename` |
| `--no-blob-search` | Skip the blob decoder. | `pydeobf a.py --no-blob-search` |
| `--mem-limit-gb N` | Soft memory cap (default 8, `0` = none). | `pydeobf a.py --mem-limit-gb 16` |
| `-q, --quiet` | Less console output. | `pydeobf samples/ -q` |

## PyArmor ≤7

Version 7 and older encrypt the payload with the closed-source `_pytransform`
library, and its cipher isn't reimplemented here. What you get depends on the
sample:

- **Plain marshal payload** (`--obf-mod 0`): module fully recovered.
- **Plain bytecode** (`--obf-code 0`, or a `.pyc` dumped from memory): the `__armor_enter__`/`__armor_exit__` wrapper is stripped.
- **Still encrypted**: a header report (Python version, restrict mode, runtime tag), and `final.py` is a skeleton of signatures, names and constants. If you have the key, pass it with `--pyarmor7-key`.

## Decompiler caveat

PyArmor decryption is exact, but PyLingual is weak on PyArmor output for Python
3.8–3.10. When that happens `final.py` says so and points to `layers/*.das.txt`,
the disassembly, which is always correct.

## Credits

PyArmor unpacking follows the algorithm of
[Pyarmor-Static-Unpack-1shot](https://github.com/Lil-House/Pyarmor-Static-Unpack-1shot)
and cyber.wtf's "Unpacking Pyarmor v8+ scripts". PyArmor ≤7 wrapper removal follows
[PyArmor-Unpacker](https://github.com/Svenskithesource/PyArmor-Unpacker), done statically. Bytecode is decoded with
[xdis](https://github.com/rocky/python-xdis) and decompiled with
[PyLingual](https://github.com/syssec-utd/pylingual).

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
