#!/bin/bash
set -euo pipefail

LLAMA_CPP_REPOSITORY="https://github.com/ggml-org/llama.cpp.git"
DIST_DIR=/workspace/dist
LOCK_FILE=/workspace/.beagle/llama.cpp.lock
BUILD_ROOT="$(mktemp -d)"
trap 'rm -rf "${BUILD_ROOT}"' EXIT

# 按锁定版本重建，避免远端最新标签变化导致源码与缓存名称不一致。
. "${LOCK_FILE}"
[[ "${LLAMA_CPP_VERSION}" =~ ^b[0-9]+(-[A-Za-z0-9._-]+)?$ ]]
[[ "${LLAMA_CPP_COMMIT}" =~ ^[0-9a-f]{40}$ ]]
test "${LLAMA_CPP_PACKAGE}" = "llama-cpp-cuda-${CUDA_VERSION}-${LLAMA_CPP_VERSION}-linux-x64"

if [[ "${LLAMA_CPP_VERSION}" == *-mix-* ]]; then
    # 使用带 MXFP8/Engram 支持的增强版构建；它仍是通用 llama.cpp
    # 运行时，可加载普通 GGUF，不应在产品层标记为模型专用程序。
    RELEASE_ASSET="app-${LLAMA_CPP_VERSION}-linux-x64-cuda13-portable.tar.gz"
    RELEASE_URL="https://github.com/unslothai/llama.cpp/releases/download/${LLAMA_CPP_VERSION}/${RELEASE_ASSET}"
    mkdir -p "${DIST_DIR}"
    curl -fL --retry 3 --connect-timeout 30 "${RELEASE_URL}" -o "${BUILD_ROOT}/unsloth.tar.gz"
    mkdir -p "${BUILD_ROOT}/unsloth"
    tar -xzf "${BUILD_ROOT}/unsloth.tar.gz" -C "${BUILD_ROOT}/unsloth"
    PACKAGE_ROOT="${BUILD_ROOT}/${LLAMA_CPP_PACKAGE}"
    mkdir -p "${PACKAGE_ROOT}"
    for file in llama-server llama-cli ggml-rpc-server; do
        install -m 0755 "${BUILD_ROOT}/unsloth/${file}" "${PACKAGE_ROOT}/${file}"
    done
    find "${BUILD_ROOT}/unsloth" -maxdepth 1 \
        \( -type f -o -type l \) \
        \( -name 'lib*.so' -o -name 'lib*.so.*' \) -exec cp -a {} "${PACKAGE_ROOT}/" \;
    export LLAMA_CPP_VERSION LLAMA_CPP_COMMIT CUDA_VERSION CUDA_ARCHITECTURES PACKAGE_ROOT
    python3 - <<'PY'
import json
import os
from pathlib import Path
keys = ('LLAMA_CPP_VERSION', 'LLAMA_CPP_COMMIT', 'CUDA_VERSION', 'CUDA_ARCHITECTURES')
(Path(os.environ['PACKAGE_ROOT']) / 'build-info.json').write_text(
    json.dumps({key: os.environ[key] for key in keys}, indent=2) + '\n'
)
PY
    tar -czf "${DIST_DIR}/llama.cpp.tar.gz" -C "${PACKAGE_ROOT}" .
    LOCK_TMP="$(mktemp "${LOCK_FILE}.XXXXXX")"
    sed '/^LLAMA_CPP_SHA256=/d' "${LOCK_FILE}" > "${LOCK_TMP}"
    printf 'LLAMA_CPP_SHA256=%s\n' "$(sha256sum "${DIST_DIR}/llama.cpp.tar.gz" | awk '{print $1}')" >> "${LOCK_TMP}"
    python3 /workspace/.beagle/cuda_llama_cpp.py validate "${DIST_DIR}/llama.cpp.tar.gz" "${LOCK_TMP}"
    chmod a+r "${DIST_DIR}/llama.cpp.tar.gz" "${LOCK_TMP}"
    mv -f "${LOCK_TMP}" "${LOCK_FILE}"
    cat "${LOCK_FILE}"
    exit 0
fi

sed -i \
    -e 's|http://archive.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g' \
    -e 's|http://security.ubuntu.com/ubuntu|https://mirrors.aliyun.com/ubuntu|g' \
    /etc/apt/sources.list.d/ubuntu.sources
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends \
    build-essential ca-certificates cmake git libssl-dev pkg-config \
    cuda-nvml-dev-13-0
rm -rf /var/lib/apt/lists/*
mkdir -p "${DIST_DIR}"

CUDA_STUB_DIR=/usr/local/cuda/lib64/stubs
if [ ! -e "${CUDA_STUB_DIR}/libcuda.so.1" ] && [ -e "${CUDA_STUB_DIR}/libcuda.so" ]; then
    ln -s "${CUDA_STUB_DIR}/libcuda.so" "${CUDA_STUB_DIR}/libcuda.so.1"
fi
export LD_LIBRARY_PATH="${CUDA_STUB_DIR}:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="${CUDA_STUB_DIR}:${LIBRARY_PATH:-}"

git clone --branch "${LLAMA_CPP_VERSION}" --depth 1 \
    "${LLAMA_CPP_REPOSITORY}" "${BUILD_ROOT}/llama.cpp"
test "$(git -C "${BUILD_ROOT}/llama.cpp" rev-parse HEAD)" = "${LLAMA_CPP_COMMIT}"
cmake -S "${BUILD_ROOT}/llama.cpp" -B "${BUILD_ROOT}/llama.cpp-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_BUILD_RPATH="\$ORIGIN" \
    -DCMAKE_INSTALL_RPATH="\$ORIGIN" \
    -DCMAKE_BUILD_WITH_INSTALL_RPATH=ON \
    -DGGML_CUDA=ON -DGGML_RPC=ON -DGGML_NATIVE=OFF \
    -DLLAMA_OPENSSL=ON -DLLAMA_USE_PREBUILT_UI=OFF -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_APP=OFF \
    -DCMAKE_CUDA_ARCHITECTURES="${CUDA_ARCHITECTURES}"
cmake --build "${BUILD_ROOT}/llama.cpp-build" --config Release \
    --target llama-server llama-cli ggml-rpc-server \
    --parallel "${BUILD_JOBS:-$(nproc)}"

PACKAGE_ROOT="${BUILD_ROOT}/${LLAMA_CPP_PACKAGE}"
mkdir -p "${PACKAGE_ROOT}"
for file in llama-server llama-cli ggml-rpc-server 'lib*.so*'; do
    find "${BUILD_ROOT}/llama.cpp-build/bin" -maxdepth 1 -name "${file}" \
        -exec cp -a {} "${PACKAGE_ROOT}/" \;
done
for file in llama-server llama-cli ggml-rpc-server; do
    test -x "${PACKAGE_ROOT}/${file}"
done
export LLAMA_CPP_VERSION LLAMA_CPP_COMMIT CUDA_VERSION CUDA_ARCHITECTURES PACKAGE_ROOT
python3 - <<'PY'
import json
import os
from pathlib import Path
keys = ('LLAMA_CPP_VERSION', 'LLAMA_CPP_COMMIT', 'CUDA_VERSION', 'CUDA_ARCHITECTURES')
(Path(os.environ['PACKAGE_ROOT']) / 'build-info.json').write_text(
    json.dumps({key: os.environ[key] for key in keys}, indent=2) + '\n'
)
PY
# 验证成功前不覆盖锁文件，失败的构建不能成为下次下载的依据。
tar -czf "${DIST_DIR}/llama.cpp.tar.gz" -C "${PACKAGE_ROOT}" .
LOCK_TMP="$(mktemp "${LOCK_FILE}.XXXXXX")"
sed '/^LLAMA_CPP_SHA256=/d' "${LOCK_FILE}" > "${LOCK_TMP}"
printf 'LLAMA_CPP_SHA256=%s\n' "$(sha256sum "${DIST_DIR}/llama.cpp.tar.gz" | awk '{print $1}')" >> "${LOCK_TMP}"
python3 /workspace/.beagle/cuda_llama_cpp.py validate "${DIST_DIR}/llama.cpp.tar.gz" "${LOCK_TMP}"
chmod a+r "${DIST_DIR}/llama.cpp.tar.gz" "${LOCK_TMP}"
mv -f "${LOCK_TMP}" "${LOCK_FILE}"
cat "${LOCK_FILE}"
