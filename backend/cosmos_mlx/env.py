from __future__ import annotations

import importlib.util
import json
import os
import platform
import subprocess
import sys


REQUIRED_MODULES = [
    "mlx",
    "safetensors",
    "huggingface_hub",
    "numpy",
    "PIL",
    "transformers",
    "jinja2",
]

CONVERSION_MODULES = {"safetensors", "huggingface_hub", "numpy"}
GENERATION_MODULES = {"mlx", "safetensors", "numpy", "PIL", "transformers", "jinja2"}


def module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def import_probe(name: str) -> dict:
    if not module_available(name):
        return {"name": name, "available": False, "importable": False, "error": "module not installed"}
    code = (
        "import importlib, json\n"
        f"name = {name!r}\n"
        "try:\n"
        "    importlib.import_module(name)\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'importable': False, 'error': str(exc)}))\n"
        "else:\n"
        "    print(json.dumps({'importable': True, 'error': None}))\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception as exc:
        return {"name": name, "available": True, "importable": False, "error": str(exc)}
    try:
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    except Exception:
        payload = {"importable": result.returncode == 0, "error": result.stderr.strip() or result.stdout.strip()}
    return {
        "name": name,
        "available": True,
        "importable": bool(payload.get("importable")),
        "error": payload.get("error"),
    }


def mlx_runtime_probe() -> dict:
    if not module_available("mlx"):
        return {"ok": False, "metal_available": False, "error": "mlx is not installed", "stderr": ""}
    code = (
        "import json\n"
        "try:\n"
        "    import mlx.core as mx\n"
        "    try:\n"
        "        info = mx.metal.device_info()\n"
        "    except Exception as exc:\n"
        "        print(json.dumps({'ok': False, 'metal_available': True, 'error': str(exc)}))\n"
        "    else:\n"
        "        print(json.dumps({'ok': True, 'metal_available': True, 'device_info': info}))\n"
        "except Exception as exc:\n"
        "    print(json.dumps({'ok': False, 'metal_available': False, 'error': str(exc)}))\n"
    )
    try:
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )
    except Exception as exc:
        return {"ok": False, "metal_available": False, "error": str(exc), "stderr": ""}
    try:
        payload = json.loads(result.stdout.strip().splitlines()[-1])
    except Exception:
        payload = {"ok": False, "metal_available": False, "error": result.stdout.strip()}
    payload["stderr"] = result.stderr.strip()
    return payload


def total_memory_bytes() -> int | None:
    if platform.system() != "Darwin":
        return None
    try:
        result = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            check=True,
            capture_output=True,
            text=True,
        )
    except Exception:
        return total_memory_bytes_sysconf()
    try:
        return int(result.stdout.strip())
    except ValueError:
        pass

    return total_memory_bytes_sysconf()


def total_memory_bytes_sysconf() -> int | None:
    try:
        page_size = os.sysconf("SC_PAGE_SIZE")
        pages = os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None
    try:
        return int(page_size) * int(pages)
    except (TypeError, ValueError):
        return None


def collect_status() -> dict:
    dependencies = [import_probe(name) for name in REQUIRED_MODULES]
    missing = [item["name"] for item in dependencies if not item["available"]]
    import_failures = [item for item in dependencies if item["available"] and not item["importable"]]
    dependency_by_name = {item["name"]: item for item in dependencies}
    conversion_failures = [
        item
        for name, item in dependency_by_name.items()
        if name in CONVERSION_MODULES and (not item["available"] or not item["importable"])
    ]
    generation_failures = [
        item
        for name, item in dependency_by_name.items()
        if name in GENERATION_MODULES and (not item["available"] or not item["importable"])
    ]
    mlx_runtime = mlx_runtime_probe()
    machine = platform.machine()
    system = platform.system()
    memory = total_memory_bytes()
    ready_for_mlx_runtime = not generation_failures and bool(mlx_runtime.get("ok"))
    generation_note = (
        "Q8 MLX generation is enabled when using a converted manifest with inference_ready=true."
        if ready_for_mlx_runtime
        else "Generation requires MLX Metal access; the current session cannot run the final MLX path."
    )
    return {
        "backend_ok": True,
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "system": system,
        "machine": machine,
        "apple_silicon": system == "Darwin" and machine == "arm64",
        "memory_bytes": memory,
        "memory_gb": round(memory / (1024**3), 2) if memory else None,
        "dependencies": dependencies,
        "missing": missing,
        "import_failures": import_failures,
        "conversion_failures": conversion_failures,
        "generation_failures": generation_failures,
        "mlx_runtime": mlx_runtime,
        "ready_for_conversion": not conversion_failures,
        "ready_for_mlx_runtime": ready_for_mlx_runtime,
        "ready_for_generation": ready_for_mlx_runtime,
        "generation_note": generation_note,
    }
