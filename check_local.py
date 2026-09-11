"""Read-only readiness check for the local STEELY AI demo."""
from __future__ import annotations

import importlib
import os
import socket
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
REQUIRED_MODULES = ('fastapi', 'uvicorn', 'faster_whisper', 'reportlab', 'xlsxwriter')


def local_ollama_ready() -> bool:
    try:
        with socket.create_connection(('127.0.0.1', 11434), timeout=0.5):
            return True
    except OSError:
        return False


def main() -> int:
    failed = False
    for module in REQUIRED_MODULES:
        try:
            importlib.import_module(module)
            print(f'[ready] Python module: {module}')
        except ImportError:
            print(f'[missing] Python module: {module}')
            failed = True

    for folder in ('static', 'core', 'samples'):
        path = ROOT / folder
        print(f'[{"ready" if path.is_dir() else "missing"}] Directory: {path.name}')
        failed = failed or not path.is_dir()

    offline = all(os.environ.get(name) == '1' for name in ('HF_HUB_OFFLINE', 'TRANSFORMERS_OFFLINE', 'OLLAMA_NO_CLOUD'))
    print(f'[{"ready" if offline else "warning"}] Offline flags: {"enabled" if offline else "set them before launch"}')
    ollama_ready = local_ollama_ready()
    print(f'[{"ready" if ollama_ready else "warning"}] Ollama on 127.0.0.1:11434: {"reachable" if ollama_ready else "not reachable"}')
    if failed:
        print('Fix missing local dependencies before starting; this script never downloads models or packages.')
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
