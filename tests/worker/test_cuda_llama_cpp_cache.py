import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import tarfile

import pytest


TOOLS = runpy.run_path(str(Path(__file__).parents[2] / ".beagle/cuda_llama_cpp.py"))


@pytest.fixture
def cached_package(tmp_path):
    root = tmp_path / "package"
    root.mkdir()
    engine = root / "llama-server"
    subprocess.run(
        ["gcc", "-x", "c", "-", "-Wl,-rpath,$ORIGIN", "-o", str(engine)],
        input="int main(void) { return 0; }",
        text=True,
        check=True,
    )
    for name in ("llama-cli", "ggml-rpc-server"):
        (root / name).write_bytes(engine.read_bytes())
        (root / name).chmod(0o755)
    info = {
        "LLAMA_CPP_VERSION": "b13146",
        "LLAMA_CPP_COMMIT": "a" * 40,
        "CUDA_VERSION": "13.0.3",
        "CUDA_ARCHITECTURES": "75;80;86;89;90;100;120",
    }
    (root / "build-info.json").write_text(json.dumps(info))
    archive = tmp_path / "llama.cpp.tar.gz"
    with tarfile.open(archive, "w:gz") as target:
        for path in root.iterdir():
            target.add(path, arcname=path.name)
    lock = tmp_path / "llama.cpp.lock"
    lock.write_text(
        "\n".join(
            f'{key}="{value}"' if key == "CUDA_ARCHITECTURES" else f"{key}={value}"
            for key, value in info.items()
        )
        + "\nLLAMA_CPP_PACKAGE=llama-cpp-cuda-13.0.3-b13146-linux-x64\n"
        + f"LLAMA_CPP_SHA256={hashlib.sha256(archive.read_bytes()).hexdigest()}\n"
    )
    return archive, lock


def test_cache_install_updates_cuda_default_and_preserves_other_backends(
    cached_package, tmp_path
):
    archive, lock = cached_package
    tools = tmp_path / "tools"
    tools.mkdir()
    (tools / "versions.json").write_text(
        json.dumps(
            {
                "llama.cpp-b10331-linux-amd64-cuda": "b10331",
                "llama-box-v0.0.171-linux-amd64-cuda": "v0.0.171",
                "llama.cpp-b10331-linux-arm64-metal": "b10331",
            }
        )
    )
    subprocess.run(
        [
            "python3",
            str(Path(__file__).parents[2] / ".beagle/cuda_llama_cpp.py"),
            "install",
            str(archive),
            str(lock),
            str(tools),
        ],
        check=True,
    )
    versions = json.loads((tools / "versions.json").read_text())
    assert versions == {
        "llama.cpp-b13146-linux-amd64-cuda": "b13146",
        "llama-box-v0.0.171-linux-amd64-cuda": "v0.0.171",
        "llama.cpp-b10331-linux-arm64-metal": "b10331",
    }
    assert (
        tools / "llama.cpp/llama.cpp-b13146-linux-amd64-cuda/llama-server"
    ).is_file()
    assert (tools / "llama.cpp.lock").read_bytes() == lock.read_bytes()


def test_cache_rejects_corrupt_download(cached_package, tmp_path):
    archive, lock = cached_package
    archive.write_bytes(archive.read_bytes() + b"corrupt")
    with pytest.raises(ValueError, match="SHA256"):
        TOOLS["validate"](archive, TOOLS["read_lock"](lock), tmp_path / "extract")


def test_cache_rejects_wrong_build_architectures(cached_package, tmp_path):
    archive, lock = cached_package
    lock.write_text(lock.read_text().replace('75;80;86;89;90;100;120', '80'))
    output = tmp_path / "extract"
    output.mkdir()
    with pytest.raises(ValueError, match="CUDA_ARCHITECTURES"):
        TOOLS["validate"](archive, TOOLS["read_lock"](lock), output)


def test_cache_rejects_escaping_symlink(cached_package, tmp_path):
    archive, lock_path = cached_package
    with tarfile.open(archive, "w:gz") as target:
        item = tarfile.TarInfo("libggml.so")
        item.type = tarfile.SYMTYPE
        item.linkname = "../outside"
        target.addfile(item)
    lock = TOOLS["read_lock"](lock_path)
    lock["LLAMA_CPP_SHA256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
    with pytest.raises(ValueError, match="软链接"):
        TOOLS["validate"](archive, lock, tmp_path / "extract")
