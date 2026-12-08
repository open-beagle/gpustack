#!/usr/bin/env bash

set -Eeuo pipefail

TOOLS_DOWNLOAD_BASE_URL="${TOOLS_DOWNLOAD_BASE_URL:-https://cache.ali.wodcloud.com/vscode}"
GPUSTACK_THIRD_PARTY_BIN="${GPUSTACK_THIRD_PARTY_BIN:-/opt/gpustack/third_party/bin}"
HOST_SYSTEM="$(uname -s | tr '[:upper:]' '[:lower:]')"
HOST_ARCH="$(uname -m)"
[[ "${HOST_ARCH}" == "x86_64" ]] && HOST_ARCH="amd64"
TOOLS_SYSTEM="${SYSTEM:-${HOST_SYSTEM}}"
TOOLS_ARCH="${ARCH:-${HOST_ARCH}}"
TOOLS_DEVICE="${DEVICE:-corex}"

LLAMA_BOX_VERSION="v0.0.171"
GGUF_PARSER_VERSION="v0.22.1"
FASTFETCH_VERSION="2.25.0.1"
LLAMA_BOX_PACKAGE="dl-llama-box-linux-amd64-cpu"
LLAMA_BOX_DIR="llama-box-${LLAMA_BOX_VERSION}-linux-amd64-corex"

fail() {
    echo "错误：$*" >&2
    exit 1
}

[[ "${TOOLS_SYSTEM}" == "linux" ]] || fail "仅支持 linux，当前为 ${TOOLS_SYSTEM}"
[[ "${TOOLS_ARCH}" == "amd64" ]] || fail "仅支持 amd64，当前为 ${TOOLS_ARCH}"
[[ "${TOOLS_DEVICE}" == "corex" ]] || fail "仅支持 corex，当前为 ${TOOLS_DEVICE}"

if command -v curl >/dev/null 2>&1; then
    download() {
        curl --fail --location --retry 3 --connect-timeout 15 --max-time 180 \
            --header 'Accept: application/octet-stream' --output "$2" "$1"
    }
elif command -v wget >/dev/null 2>&1; then
    download() {
        wget --tries=4 --timeout=180 --header='Accept: application/octet-stream' \
            --output-document="$2" "$1"
    }
else
    fail "需要 curl 或 wget 才能下载工具"
fi

command -v python3 >/dev/null 2>&1 || fail "需要 python3 才能安全更新 versions.json"

TOOLS_ROOT="${GPUSTACK_THIRD_PARTY_BIN}"
WORK_DIR="$(mktemp -d "${TMPDIR:-/tmp}/gpustack-corex-tools.XXXXXX")"
cleanup() {
    rm -rf -- "${WORK_DIR}"
}
trap cleanup EXIT

LLAMA_URL="${TOOLS_DOWNLOAD_BASE_URL%/}/gpustack/llama-box/releases/download/${LLAMA_BOX_VERSION}/${LLAMA_BOX_PACKAGE}.zip"
# 发布 API 已核实该资产 ID 属于 v0.0.171 的 CPU ZIP，避免依赖 GitHub 网页下载入口。
LLAMA_OFFICIAL_URL="https://api.github.com/repos/gpustack/llama-box/releases/assets/283047142"
GGUF_URL="${TOOLS_DOWNLOAD_BASE_URL%/}/gpustack/gguf-parser-go/releases/download/${GGUF_PARSER_VERSION}/gguf-parser-linux-amd64"
FASTFETCH_URL="${TOOLS_DOWNLOAD_BASE_URL%/}/gpustack/fastfetch/releases/download/${FASTFETCH_VERSION}/fastfetch-linux-amd64.zip"

echo "下载 llama-box ${LLAMA_BOX_VERSION}（CPU）"
if ! download "${LLAMA_URL}" "${WORK_DIR}/${LLAMA_BOX_PACKAGE}.zip"; then
    echo "缓存下载失败：${LLAMA_URL}；回退到官方 CPU 发布资产：${LLAMA_OFFICIAL_URL}" >&2
    download "${LLAMA_OFFICIAL_URL}" "${WORK_DIR}/${LLAMA_BOX_PACKAGE}.zip" \
        || fail "缓存与官方 llama-box CPU 发布资产均下载失败"
fi
mkdir -p "${WORK_DIR}/llama-box"
python3 - "${WORK_DIR}/${LLAMA_BOX_PACKAGE}.zip" "${WORK_DIR}/llama-box" <<'PY'
import pathlib
import sys
import zipfile

archive_path, destination = map(pathlib.Path, sys.argv[1:])
with zipfile.ZipFile(archive_path) as archive:
    for member in archive.infolist():
        path = pathlib.PurePosixPath(member.filename)
        if path.is_absolute() or ".." in path.parts:
            raise SystemExit(f"错误：llama-box 压缩包包含不安全路径：{member.filename}")
        target = destination.joinpath(*path.parts)
        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, target.open("wb") as output:
            output.write(source.read())
PY
[[ -f "${WORK_DIR}/llama-box/llama-box" ]] || fail "llama-box 压缩包缺少根目录下的 llama-box 可执行文件"

echo "下载 gguf-parser ${GGUF_PARSER_VERSION}"
download "${GGUF_URL}" "${WORK_DIR}/gguf-parser"
[[ -s "${WORK_DIR}/gguf-parser" ]] || fail "gguf-parser 下载文件为空"

echo "下载 fastfetch ${FASTFETCH_VERSION}"
download "${FASTFETCH_URL}" "${WORK_DIR}/fastfetch-linux-amd64.zip"
mkdir -p "${WORK_DIR}/fastfetch"
python3 - "${WORK_DIR}/fastfetch-linux-amd64.zip" "${WORK_DIR}/fastfetch" <<'PY'
import pathlib
import sys
import zipfile

archive_path, destination = map(pathlib.Path, sys.argv[1:])
with zipfile.ZipFile(archive_path) as archive:
    for member in archive.infolist():
        path = pathlib.PurePosixPath(member.filename)
        if path.is_absolute() or ".." in path.parts:
            raise SystemExit(f"错误：fastfetch 压缩包包含不安全路径：{member.filename}")
        target = destination.joinpath(*path.parts)
        if member.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(member) as source, target.open("wb") as output:
            output.write(source.read())
PY
FASTFETCH_BINARY="${WORK_DIR}/fastfetch/fastfetch-linux-amd64/usr/bin/fastfetch"
[[ -f "${FASTFETCH_BINARY}" ]] || fail "fastfetch 压缩包中缺少 fastfetch-linux-amd64/usr/bin/fastfetch"

LLAMA_TARGET="${TOOLS_ROOT}/llama-box/${LLAMA_BOX_DIR}"
mkdir -p "${LLAMA_TARGET}" "${TOOLS_ROOT}/gguf-parser" "${TOOLS_ROOT}/fastfetch"
cp -a "${WORK_DIR}/llama-box/." "${LLAMA_TARGET}/"
install -m 0755 "${WORK_DIR}/gguf-parser" "${TOOLS_ROOT}/gguf-parser/gguf-parser"
install -m 0755 "${FASTFETCH_BINARY}" "${TOOLS_ROOT}/fastfetch/fastfetch"
chmod 0755 "${LLAMA_TARGET}/llama-box"

RPC_LINK="${LLAMA_TARGET}/llama-box-rpc-server"
if [[ -e "${RPC_LINK}" && ! -L "${RPC_LINK}" ]]; then
    fail "${RPC_LINK} 已存在且不是软链，为避免覆盖现有文件已停止"
fi
ln -sfn "llama-box" "${RPC_LINK}"

DEFAULT_LINK="${TOOLS_ROOT}/llama-box/llama-box-default"
if [[ -e "${DEFAULT_LINK}" && ! -L "${DEFAULT_LINK}" ]]; then
    fail "${DEFAULT_LINK} 已存在且不是软链，为避免覆盖现有目录或文件已停止"
fi
ln -sfn "${LLAMA_BOX_DIR}" "${DEFAULT_LINK}"

VERSIONS_FILE="${TOOLS_ROOT}/versions.json"
python3 - "${VERSIONS_FILE}" "${LLAMA_BOX_DIR}" "${LLAMA_BOX_VERSION}" "${GGUF_PARSER_VERSION}" "${FASTFETCH_VERSION}" <<'PY'
import json
import os
import sys
import tempfile

versions_path, llama_key, llama_version, gguf_version, fastfetch_version = sys.argv[1:]
versions = {}
if os.path.exists(versions_path):
    try:
        with open(versions_path, encoding="utf-8") as source:
            versions = json.load(source)
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"错误：无法读取现有 versions.json：{exc}")
    if not isinstance(versions, dict):
        raise SystemExit("错误：现有 versions.json 顶层必须是 JSON 对象")

versions.update({
    llama_key: llama_version,
    "gguf-parser": gguf_version,
    "fastfetch": fastfetch_version,
})
directory = os.path.dirname(versions_path)
fd, temporary_path = tempfile.mkstemp(prefix=".versions.json.", dir=directory)
try:
    with os.fdopen(fd, "w", encoding="utf-8") as target:
        json.dump(versions, target, indent=4)
        target.write("\n")
    os.replace(temporary_path, versions_path)
except BaseException:
    try:
        os.unlink(temporary_path)
    except FileNotFoundError:
        pass
    raise
PY

[[ -x "${LLAMA_TARGET}/llama-box" ]] || fail "llama-box 未安装为可执行文件"
[[ -x "${LLAMA_TARGET}/llama-box-rpc-server" ]] || fail "llama-box RPC 软链无效"
[[ -x "${DEFAULT_LINK}/llama-box" ]] || fail "llama-box-default 软链无效"
[[ -x "${TOOLS_ROOT}/gguf-parser/gguf-parser" ]] || fail "gguf-parser 未安装为可执行文件"
[[ -x "${TOOLS_ROOT}/fastfetch/fastfetch" ]] || fail "fastfetch 未安装为可执行文件"

echo "CoreX 基础工具预装完成：${TOOLS_ROOT}"
echo "限制：本脚本校验归档结构和可执行权限，尚未执行文件哈希校验。"
