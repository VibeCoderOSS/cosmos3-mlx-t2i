from __future__ import annotations

import py_compile
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
PYCACHE = Path("/private/tmp/cosmos3_mlx_pycompile")


def iter_python_files():
    for path in BACKEND.rglob("*.py"):
        if path.name.startswith("._") or path.name.startswith(".__"):
            continue
        if "__pycache__" in path.parts:
            continue
        yield path


def main() -> int:
    failed = False
    for path in iter_python_files():
        relative = path.relative_to(ROOT)
        cfile = PYCACHE / (str(relative).replace("/", "__") + ".pyc")
        cfile.parent.mkdir(parents=True, exist_ok=True)
        try:
            py_compile.compile(str(path), cfile=str(cfile), doraise=True)
        except py_compile.PyCompileError as exc:
            print(exc, file=sys.stderr)
            failed = True
    if failed:
        return 1
    print("backend python files ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
