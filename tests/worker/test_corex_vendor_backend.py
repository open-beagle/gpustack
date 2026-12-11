import json
import subprocess
from unittest.mock import Mock

import pytest

from gpustack.utils.command import get_versioned_command
from gpustack.worker.tools_manager import ToolsManager


@pytest.fixture
def vendor_backend(tmp_path, monkeypatch):
    cli = tmp_path / "vendor" / "bin" / "vllm"
    cli.parent.mkdir(parents=True)
    cli.write_text("#!/vendor/bin/python3\n", encoding="utf-8")
    cli.chmod(0o755)
    manager = ToolsManager(device="corex", bin_dir=str(tmp_path / "app-bin"))
    run = Mock(
        return_value=subprocess.CompletedProcess(
            args=[],
            returncode=0,
            stdout=json.dumps({"version": "0.27.1+corex.5.0.0", "cli": str(cli)}),
        )
    )
    install = Mock(side_effect=AssertionError("不允许调用 pipx"))
    monkeypatch.setattr("gpustack.worker.tools_manager.subprocess.run", run)
    monkeypatch.setattr(manager, "install_versioned_package_by_pipx", install)
    monkeypatch.delenv("GPUSTACK_COREX_VENDOR_PYTHON", raising=False)
    return manager, cli, run, install


@pytest.mark.parametrize("version", ["0.27.1", "v0.27.1", "0.27.1+corex.5.0.0"])
def test_corex_matching_version_preserves_vendor_cli(vendor_backend, version):
    manager, cli, run, install = vendor_backend
    manager.prepare_versioned_backend("vllm", version)
    target = cli.parents[2] / "app-bin" / get_versioned_command("vllm", version)
    assert target.is_symlink()
    assert target.readlink() == cli
    assert target.read_text(encoding="utf-8") == "#!/vendor/bin/python3\n"
    manager.prepare_versioned_backend("vllm", version)
    assert target.resolve() == cli
    install.assert_not_called()
    command = run.call_args.args[0]
    assert command[0] == "/usr/local/bin/python3"
    assert "importlib.metadata.version('vllm')" in command[-1]
    assert "import vllm" not in command[-1]


def test_corex_uses_configured_vendor_python(vendor_backend, monkeypatch):
    manager, _, run, _ = vendor_backend
    monkeypatch.setenv("GPUSTACK_COREX_VENDOR_PYTHON", "/vendor/python3")
    manager.install_versioned_vllm_with_deps("0.27.1")
    assert run.call_args.args[0][0] == "/vendor/python3"


@pytest.mark.parametrize(
    "version", ["0.28.0", "无效版本", "0.27.1rc1", "0.27.1.post1", "0.27.1+corex.4.0.0"]
)
def test_corex_rejects_other_versions(vendor_backend, version):
    manager, _, _, install = vendor_backend
    with pytest.raises(RuntimeError, match="禁止自动安装"):
        manager.install_versioned_vllm_with_deps(version)
    install.assert_not_called()


@pytest.mark.parametrize(
    "error", [FileNotFoundError(), subprocess.TimeoutExpired("python", 30)]
)
def test_corex_metadata_failure_never_falls_back_to_pipx(vendor_backend, error):
    manager, _, run, install = vendor_backend
    run.side_effect = error
    with pytest.raises(RuntimeError, match="GPUSTACK_COREX_VENDOR_PYTHON"):
        manager.install_versioned_vllm_with_deps("0.27.1")
    install.assert_not_called()


def test_corex_requires_executable_vendor_cli(vendor_backend):
    manager, cli, _, install = vendor_backend
    cli.chmod(0o644)
    with pytest.raises(RuntimeError, match="不可执行"):
        manager.install_versioned_vllm_with_deps("0.27.1")
    install.assert_not_called()


@pytest.mark.parametrize("output", ["非 JSON", "{}", '{"version": null, "cli": null}'])
def test_corex_rejects_invalid_metadata(vendor_backend, output):
    manager, _, run, install = vendor_backend
    run.return_value.stdout = output
    with pytest.raises(RuntimeError, match="禁止自动安装"):
        manager.install_versioned_vllm_with_deps("0.27.1")
    install.assert_not_called()


def test_corex_preserves_existing_regular_command(vendor_backend):
    manager, cli, _, install = vendor_backend
    target = cli.parents[2] / "app-bin" / get_versioned_command("vllm", "0.27.1")
    target.parent.mkdir()
    target.write_text("现有命令", encoding="utf-8")
    with pytest.raises(RuntimeError, match="不是软链"):
        manager.install_versioned_vllm_with_deps("0.27.1")
    assert target.read_text(encoding="utf-8") == "现有命令"
    install.assert_not_called()


def test_corex_replaces_stale_symlink(vendor_backend):
    manager, cli, _, _ = vendor_backend
    target = cli.parents[2] / "app-bin" / get_versioned_command("vllm", "0.27.1")
    target.parent.mkdir()
    target.symlink_to("/不存在的旧命令")
    manager.install_versioned_vllm_with_deps("0.27.1")
    assert target.readlink() == cli


def test_corex_rejects_omni_without_metadata_or_pipx(vendor_backend):
    manager, _, run, install = vendor_backend
    with pytest.raises(RuntimeError, match="尚无 vllm-omni 支持证据"):
        manager.prepare_versioned_backend("vllm-omni", "0.27.1")
    run.assert_not_called()
    install.assert_not_called()


@pytest.mark.parametrize("backend", ["vllm", "vllm-omni"])
def test_cuda_retains_existing_installation_path(monkeypatch, tmp_path, backend):
    manager = ToolsManager(device="cuda", bin_dir=str(tmp_path))
    monkeypatch.setattr(
        "gpustack.worker.tools_manager.platform.system", lambda: "linux"
    )
    monkeypatch.setattr("gpustack.worker.tools_manager.platform.arch", lambda: "amd64")
    monkeypatch.setattr("gpustack.worker.tools_manager.platform.device", lambda: "cuda")
    install = Mock()
    monkeypatch.setattr(manager, "install_versioned_package_by_pipx", install)
    manager.prepare_versioned_backend(backend, "v0.27.1")
    install.assert_called_once_with(backend, "v0.27.1")
