"""验证 CoreX 构建配置不会污染通用源码与厂商运行时。"""

import email
import importlib.util
from pathlib import Path
import subprocess
import sys
import zipfile
from types import SimpleNamespace
from packaging.requirements import Requirement
from packaging.utils import parse_wheel_filename

import pytest


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location(
    "corex_requirements", ROOT / ".beagle/export_corex_requirements.py"
)
PROFILE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(PROFILE)


def test_corex_filters_target_markers_and_optional_backends():
    values = [
        'pywin32>=308; platform_system == "Windows"',
        'vllm==0.26.0; extra == "vllm"',
        'requests>=2; python_version >= "3.12"',
        'ray[default]==2.48.0',
    ]
    actual = PROFILE.export_requirements(values, "2.58.0")
    assert actual == ["argcomplete>=1.9.4", "ray[default]==2.58.0", "requests>=2"]


@pytest.mark.parametrize(
    "requirement", ["torch>=2", "vllm==0.27.1", "nvidia-cublas-cu12"]
)
def test_corex_rejects_vendor_packages_in_app(requirement):
    with pytest.raises(ValueError, match="厂商推理包"):
        PROFILE.export_requirements([requirement], "2.58.0")


def test_vendor_validator_rejects_additional_metadata_errors(monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "corex_validator", ROOT / ".beagle/prepare_corex_base.py"
    )
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    distributions = [
        SimpleNamespace(metadata={"Name": "vllm"}, requires=["torch==2.13.0"])
    ]
    monkeypatch.setattr(
        validator.metadata, "distributions", lambda **kwargs: distributions
    )
    assert len(validator.dependency_issues({"torch": "2.10.0+corex.5.0.0"})) == 1
    distributions.append(
        SimpleNamespace(metadata={"Name": "ixformer"}, requires=["torch==2.13.0"])
    )
    with pytest.raises(RuntimeError, match="新增依赖错误"):
        validator.dependency_issues({"torch": "2.10.0+corex.5.0.0"})


def test_vendor_manifest_ignores_ray_injected_metadata(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location(
        "corex_metadata", ROOT / ".beagle/prepare_corex_base.py"
    )
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    physical = tmp_path / "physical"
    injected = tmp_path / "ray-thirdparty"
    for path, name in [(physical, "corex-test-runtime"), (injected, "ray-test-extra")]:
        info = path / (name.replace("-", "_") + "-1.0.dist-info")
        info.mkdir(parents=True)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n"
        )
    monkeypatch.syspath_prepend(str(injected))
    monkeypatch.setattr(validator.sysconfig, "get_path", lambda _: str(physical))
    assert validator.installed_versions() == {"corex-test-runtime": "1.0"}


def test_local_cache_preserves_constraints_extras_and_source_builds(
    tmp_path, monkeypatch
):
    spec = importlib.util.spec_from_file_location(
        "corex_install", ROOT / ".beagle/prepare_corex_base.py"
    )
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    wheel_name = "ray-2.58.0-cp312-cp312-manylinux2014_x86_64.whl"
    monkeypatch.setattr(
        validator, "sys_tags", lambda: iter(parse_wheel_filename(wheel_name)[3])
    )
    cache = tmp_path / "cache"
    cache.mkdir()
    for name in [
        wheel_name,
        "ray-2.48.0-cp312-cp312-manylinux2014_x86_64.whl",
        "xmlsec-1.3.14-cp312-cp312-manylinux2014_x86_64.whl",
        "xmlsec-1.3.14.tar.gz",
        "ray-2.58.0.tar.gz",
    ]:
        (cache / name).touch()
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("ray[default]==2.58.0\nxmlsec==1.3.14\nrequests>=2\n")
    constraints = tmp_path / "constraints.txt"
    constraints.write_text("ray==2.58.0\n")
    output = tmp_path / "install.txt"
    validator.prepare_install(requirements, constraints, cache, output)
    ray, xmlsec, requests = map(Requirement, output.read_text().splitlines())
    assert ray.extras == {"default"}
    assert ray.url == (cache / wheel_name).as_uri()
    assert xmlsec.url.endswith("xmlsec-1.3.14.tar.gz")
    assert requests.url is None
    assert str(requests.specifier) == ">=2"
    assert (
        requirements.read_text()
        == "ray[default]==2.58.0\nxmlsec==1.3.14\nrequests>=2\n"
    )


def test_corex_wheel_keeps_source_and_matches_base_requirements(tmp_path):
    sources = [ROOT / "pyproject.toml", ROOT / "gpustack/__init__.py"]
    previous = [p.read_bytes() for p in sources]
    wheels_dir = tmp_path / "wheels"
    wheels_dir.mkdir()
    historical = wheels_dir / "gpustack-0.7.5-py3-none-any.whl"
    historical.write_bytes("历史构建产物".encode())
    subprocess.run(
        [
            sys.executable,
            ".beagle/export_corex_requirements.py",
            "--output",
            str(tmp_path / "base.txt"),
        ],
        cwd=ROOT,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            ".beagle/build_corex_wheel.py",
            "--version",
            "v0.7.17",
            "--ui-version",
            "v0.7.11",
            "--output",
            str(tmp_path / "wheels"),
        ],
        cwd=ROOT,
        check=True,
    )
    assert [p.read_bytes() for p in sources] == previous
    assert historical.read_bytes() == "历史构建产物".encode()
    assert (wheels_dir / "requirements-corex.txt").is_file()
    with zipfile.ZipFile(wheels_dir / "gpustack-0.7.17-py3-none-any.whl") as wheel:
        metadata = email.message_from_bytes(
            wheel.read(
                next(p for p in wheel.namelist() if p.endswith(".dist-info/METADATA"))
            )
        )
        requirements = PROFILE.export_requirements(
            metadata.get_all("Requires-Dist"), "2.58.0"
        )
        assert "gpustack/ui/index.html" in wheel.namelist()
        assert metadata["Version"] == "0.7.17"
        assert "ray[default] (==2.58.0)" in metadata.get_all("Requires-Dist")
    assert (tmp_path / "base.txt").read_text().splitlines() == requirements
