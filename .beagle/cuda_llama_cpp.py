#!/usr/bin/env python3
"""校验并安装锁定的 CUDA llama.cpp 缓存包。"""

import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile


def read_lock(path):
    values = dict(
        line.strip().split("=", 1)
        for line in Path(path).read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    )
    for key, pattern in {
        "LLAMA_CPP_VERSION": r"b\d+(?:-[A-Za-z0-9._-]+)?",
        "LLAMA_CPP_COMMIT": r"[0-9a-f]{40}",
        "LLAMA_CPP_SHA256": r"[0-9a-f]{64}",
    }.items():
        if not re.fullmatch(pattern, values.get(key, "")):
            raise ValueError(f"锁文件字段无效：{key}")
    values = {key: value.strip('"') for key, value in values.items()}
    expected = (
        f"llama-cpp-cuda-{values['CUDA_VERSION']}-"
        f"{values['LLAMA_CPP_VERSION']}-linux-x64"
    )
    if values.get("LLAMA_CPP_PACKAGE") != expected:
        raise ValueError("缓存包名称与锁定版本不一致")
    return values


def validate(archive_path, lock, root):
    digest = hashlib.sha256()
    with open(archive_path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != lock["LLAMA_CPP_SHA256"]:
        raise ValueError("llama.cpp 缓存包 SHA256 校验失败")
    executables = {"llama-server", "llama-cli", "ggml-rpc-server"}
    with tarfile.open(archive_path, "r:gz") as archive:
        names = set()
        for entry in archive.getmembers():
            if entry.isdir() and entry.name in (".", "./"):
                continue
            name = entry.name.removeprefix("./")
            if (
                "/" in name
                or name in ("", ".", "..")
                or name in names
                or not (
                    name in executables | {"build-info.json"}
                    or re.fullmatch(r"lib[^/]+\.so(?:\.[^/]+)*", name)
                )
                or not (entry.isfile() or entry.issym())
            ):
                raise ValueError(f"缓存包包含不支持的条目：{entry.name}")
            if entry.issym() and (
                "/" in entry.linkname or entry.linkname in ("", ".", "..")
            ):
                raise ValueError(f"缓存包软链接无效：{entry.name}")
            names.add(name)
        archive.extractall(root)
    for name in executables:
        path = root / name
        if not path.is_file() or path.is_symlink() or not os.access(path, os.X_OK):
            raise ValueError(f"缓存包缺少可执行文件：{name}")
    info = json.loads((root / "build-info.json").read_text())
    for key in (
        "LLAMA_CPP_VERSION",
        "LLAMA_CPP_COMMIT",
        "CUDA_VERSION",
        "CUDA_ARCHITECTURES",
    ):
        if info.get(key) != lock.get(key):
            raise ValueError(f"缓存包构建信息不一致：{key}")
    for path in root.iterdir():
        if path.name == "build-info.json" or path.is_symlink():
            continue
        dynamic = subprocess.check_output(["readelf", "-d", str(path)], text=True)
        for dependency in re.findall(r"Shared library: \[([^\]]+)\]", dynamic):
            if (
                dependency.startswith(("libggml", "libllama", "libmtmd"))
                and not (root / dependency).is_file()
            ):
                raise ValueError(f"缓存包缺少动态库：{dependency}")
        if re.search(r"NEEDED.*lib(?:cudart|cublas).*\.so\.12", dynamic):
            raise ValueError(f"缓存包错误地依赖 CUDA 12：{path.name}")
        if path.name in executables and not re.search(
            r"\((?:RPATH|RUNPATH)\).*\$ORIGIN", dynamic
        ):
            raise ValueError(f"可执行文件缺少相对动态库路径：{path.name}")


def main():
    action, archive, lock_path, *args = sys.argv[1:]
    if action not in ("validate", "install"):
        raise ValueError("仅支持 validate 或 install")
    lock = read_lock(lock_path)
    with tempfile.TemporaryDirectory(prefix="llama-cpp-") as temporary:
        root = Path(temporary)
        validate(archive, lock, root)
        if action == "install":
            tools = Path(args[0])
            key = f"llama.cpp-{lock['LLAMA_CPP_VERSION']}-linux-amd64-cuda"
            target = tools / "llama.cpp" / key
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(root, target, symlinks=True)
            versions_file = tools / "versions.json"
            versions = (
                json.loads(versions_file.read_text()) if versions_file.exists() else {}
            )
            # 更新 CUDA 默认记录，同时保留其他后端和平台的版本信息。
            versions = {
                name: version
                for name, version in versions.items()
                if not (
                    name.startswith("llama.cpp-") and name.endswith("-linux-amd64-cuda")
                )
            }
            versions[key] = lock["LLAMA_CPP_VERSION"]
            versions_file.write_text(json.dumps(versions, indent=2) + "\n")
            shutil.copyfile(lock_path, tools / "llama.cpp.lock")
        print(f"llama.cpp 缓存包{('安装' if action == 'install' else '校验')}成功")


if __name__ == "__main__":
    main()
