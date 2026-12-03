#!/usr/bin/env bash
set -euo pipefail
export PYTHONUTF8=1 PYTHONIOENCODING=utf-8
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
if ! command -v python3 >/dev/null; then
    if command -v apt-get >/dev/null; then
        sudo apt-get update
        sudo apt-get install -y python3 python3-venv python3-pip
    else
        echo 'Python 3.12+ is required on this Linux distribution.' >&2
        exit 1
    fi
fi
if [[ "${1:-}" != "--help" ]] && ! command -v g++ >/dev/null; then
    if command -v apt-get >/dev/null; then
        sudo apt-get update
        sudo apt-get install -y build-essential python3-venv pkg-config
    else
        echo 'Install a C++ build toolchain for your distribution, then rerun this command.' >&2
        exit 1
    fi
fi
exec python3 tools/oneclick/launch_1m.py "$@"
