#!/bin/bash
set -euo pipefail

mkdir -p dist
. .beagle/llama.cpp.lock
cache_url="${TOOLS_DOWNLOAD_BASE_URL:-https://cache.ali.wodcloud.com/vscode}/gpustack/llama.cpp/${LLAMA_CPP_PACKAGE}.tar.gz"
curl -fSL --retry 3 --connect-timeout 30 "${cache_url}" -o dist/llama.cpp.tar.gz
python3 .beagle/cuda_llama_cpp.py validate dist/llama.cpp.tar.gz .beagle/llama.cpp.lock
