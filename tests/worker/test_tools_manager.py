import json
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import pytest

from gpustack.schemas.models import BackendEnum
from gpustack.worker.tools_manager import (
    BUILTIN_LLAMA_BOX_VERSION,
    is_disabled_dynamic_link,
    ToolsManager,
)


def test_install_llama_cpp_discovers_built_in_version(tmp_path, monkeypatch):
    third_party_bin = tmp_path / "third-party"
    version = "b8322"
    version_dir = f"llama.cpp-{version}-linux-amd64-cuda"
    command = third_party_bin / "llama.cpp" / version_dir / "llama-server"
    command.parent.mkdir(parents=True)
    command.write_text("#!/bin/sh\n", encoding="utf-8")
    (third_party_bin / "versions.json").write_text(
        json.dumps({version_dir: version}),
        encoding="utf-8",
    )
    monkeypatch.setenv("GPUSTACK_THIRD_PARTY_BIN", str(third_party_bin))

    manager = ToolsManager(system="linux", arch="amd64", device="cuda")

    assert manager.install_llama_cpp() == command


def test_llama_cpp_lock_takes_precedence_over_old_versions(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_THIRD_PARTY_BIN", str(tmp_path))
    old_dir = "llama.cpp-b8322-linux-amd64-cuda"
    new_dir = "llama.cpp-b13146-linux-amd64-cuda"
    for directory in (old_dir, new_dir):
        command = tmp_path / "llama.cpp" / directory / "llama-server"
        command.parent.mkdir(parents=True)
        command.touch()
    (tmp_path / "versions.json").write_text(
        json.dumps({old_dir: "b8322", new_dir: "b13146"})
    )
    (tmp_path / "llama.cpp.lock").write_text('LLAMA_CPP_VERSION="b13146"\n')
    manager = ToolsManager(system="linux", arch="amd64", device="cuda")
    assert (
        manager.install_llama_cpp() == tmp_path / "llama.cpp" / new_dir / "llama-server"
    )


def test_llama_cpp_lock_is_never_executed(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_THIRD_PARTY_BIN", str(tmp_path))
    marker = tmp_path / "executed"
    (tmp_path / "llama.cpp.lock").write_text(
        f'LLAMA_CPP_VERSION="b13146"\ntouch {marker}\n'
    )
    manager = ToolsManager(system="linux", arch="amd64", device="cuda")
    assert manager._get_installed_llama_cpp_version() == "b13146"
    assert not marker.exists()


def test_download_llama_box_reuses_bundled_cuda_build(tmp_path, monkeypatch):
    third_party_bin = tmp_path / "third-party"
    version_dir = f"llama-box-{BUILTIN_LLAMA_BOX_VERSION}-linux-amd64-cuda"
    command = third_party_bin / "llama-box" / version_dir / "llama-box"
    command.parent.mkdir(parents=True)
    command.write_text("#!/bin/sh\n", encoding="utf-8")
    command.chmod(0o755)
    (third_party_bin / "versions.json").write_text(
        json.dumps({version_dir: BUILTIN_LLAMA_BOX_VERSION}),
        encoding="utf-8",
    )
    monkeypatch.setenv("GPUSTACK_THIRD_PARTY_BIN", str(third_party_bin))
    monkeypatch.setenv("GPUSTACK_DISABLE_DYNAMIC_LINK_LLAMA_BOX", "true")
    monkeypatch.setattr(
        "gpustack.worker.tools_manager.platform.system", lambda: "linux"
    )
    monkeypatch.setattr("gpustack.worker.tools_manager.platform.arch", lambda: "amd64")
    monkeypatch.setattr("gpustack.worker.tools_manager.platform.device", lambda: "cuda")

    manager = ToolsManager(system="linux", arch="amd64", device="cuda")

    with patch.object(manager, "_download_llama_box") as download:
        manager.download_llama_box()

    download.assert_not_called()
    assert is_disabled_dynamic_link(BUILTIN_LLAMA_BOX_VERSION) is False
    assert (command.parent / "llama-box-rpc-server").resolve() == command
    assert (
        third_party_bin / "llama-box" / "llama-box-default"
    ).resolve() == command.parent


def test_dynamic_link_disable_env_is_preserved_without_bundled_cuda_build(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("GPUSTACK_THIRD_PARTY_BIN", str(tmp_path / "third-party"))
    monkeypatch.setenv("GPUSTACK_DISABLE_DYNAMIC_LINK_LLAMA_BOX", "true")
    monkeypatch.setattr(
        "gpustack.worker.tools_manager.platform.system", lambda: "linux"
    )
    monkeypatch.setattr("gpustack.worker.tools_manager.platform.arch", lambda: "amd64")
    monkeypatch.setattr("gpustack.worker.tools_manager.platform.device", lambda: "cuda")

    assert is_disabled_dynamic_link(BUILTIN_LLAMA_BOX_VERSION) is True


def test_bundled_override_is_not_applied_to_other_platforms(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_THIRD_PARTY_BIN", str(tmp_path / "third-party"))
    monkeypatch.setenv("GPUSTACK_DISABLE_DYNAMIC_LINK_LLAMA_BOX", "true")
    monkeypatch.setattr(
        "gpustack.worker.tools_manager.platform.system", lambda: "darwin"
    )
    monkeypatch.setattr("gpustack.worker.tools_manager.platform.arch", lambda: "arm64")
    monkeypatch.setattr("gpustack.worker.tools_manager.platform.device", lambda: "mps")

    assert is_disabled_dynamic_link(BUILTIN_LLAMA_BOX_VERSION) is True


def test_prepare_versioned_backend_supports_vllm_omni():
    manager = ToolsManager(data_dir="/tmp/gpustack", bin_dir="/tmp/gpustack/bin")

    with patch.object(manager, "install_versioned_package_by_pipx") as install:
        manager.prepare_versioned_backend(BackendEnum.VLLM_OMNI, "v0.22.0")

    install.assert_called_once_with("vllm-omni", "v0.22.0")


def test_install_versioned_package_adds_sitecustomize_to_pipx_venv(tmp_path):
    bin_dir = tmp_path / "bin"
    venv_bin = tmp_path / "pipx" / "venvs" / "vllm-omni-v0-22-0" / "bin"
    site_packages = tmp_path / "site-packages"
    bin_dir.mkdir()
    venv_bin.mkdir(parents=True)
    command = venv_bin / "vllm-omni"
    python = venv_bin / "python"
    command.write_text("#!/bin/sh\n", encoding="utf-8")
    command.chmod(0o755)
    python.symlink_to(sys.executable)
    target = bin_dir / "vllm-omni_v0.22.0"
    target.symlink_to(command)

    manager = ToolsManager(data_dir=str(tmp_path), bin_dir=str(bin_dir))

    with patch("gpustack.worker.tools_manager.subprocess.run") as run:
        run.return_value = subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=f"{site_packages}\n",
            stderr="",
        )
        manager._install_sitecustomize_for_versioned_package(target)

    installed = site_packages / "sitecustomize.py"
    assert installed.exists()
    source = Path(__file__).resolve().parents[2] / "gpustack" / "_sitecustomize.py"
    assert installed.read_text(encoding="utf-8") == source.read_text(encoding="utf-8")


@pytest.mark.parametrize("failure", [None, "checksum", "manifest"])
def test_download_llama_cpp_validates_locked_cache(tmp_path, monkeypatch, failure):
    import hashlib
    import io
    import shutil
    import tarfile

    tools = tmp_path / "tools"
    tools.mkdir()
    monkeypatch.setenv("GPUSTACK_THIRD_PARTY_BIN", str(tools))
    info = {
        "LLAMA_CPP_VERSION": "b13146",
        "LLAMA_CPP_COMMIT": "a" * 40,
        "CUDA_VERSION": "13.0.3",
        "CUDA_ARCHITECTURES": "75;80;86;89;90;100;120",
    }
    source = tmp_path / "cached.tar.gz"
    with tarfile.open(source, "w:gz") as archive:
        for name, payload in {
            "llama-server": b"test-engine",
            "build-info.json": json.dumps(info).encode(),
        }.items():
            entry = tarfile.TarInfo(name)
            entry.size = len(payload)
            entry.mode = 0o755
            archive.addfile(entry, io.BytesIO(payload))
    lock = dict(info)
    lock["LLAMA_CPP_SHA256"] = hashlib.sha256(source.read_bytes()).hexdigest()
    if failure == "checksum":
        lock["LLAMA_CPP_SHA256"] = "0" * 64
    if failure == "manifest":
        lock["LLAMA_CPP_COMMIT"] = "b" * 40
    (tools / "llama.cpp.lock").write_text(
        "\n".join(f'{key}="{value}"' for key, value in lock.items())
    )
    manager = ToolsManager(
        system="linux",
        arch="amd64",
        device="cuda",
        tools_download_base_url="https://cache.example",
    )
    monkeypatch.setattr(
        manager, "_download_file", lambda _, target: shutil.copyfile(source, target)
    )
    target = tools / "llama.cpp/llama.cpp-b13146-linux-amd64-cuda"
    if failure:
        with pytest.raises(
            ValueError, match="SHA256" if failure == "checksum" else "构建信息"
        ):
            manager._download_llama_cpp("b13146", target)
        assert not (target / "llama-server").exists()
    else:
        manager._download_llama_cpp("b13146", target)
        assert (target / "llama-server").is_file()
        assert not (target / "tmp-llama.cpp").exists()


def test_cuda_llama_cpp_lock_does_not_override_other_platforms(tmp_path, monkeypatch):
    monkeypatch.setenv("GPUSTACK_THIRD_PARTY_BIN", str(tmp_path))
    key = "llama.cpp-b8322-darwin-arm64-metal"
    command = tmp_path / "llama.cpp" / key / "llama-server"
    command.parent.mkdir(parents=True)
    command.touch()
    (tmp_path / "versions.json").write_text(json.dumps({key: "b8322"}))
    (tmp_path / "llama.cpp.lock").write_text("LLAMA_CPP_VERSION=b13146\n")
    manager = ToolsManager(system="darwin", arch="arm64", device="metal")
    assert manager._get_installed_llama_cpp_version() == "b8322"
