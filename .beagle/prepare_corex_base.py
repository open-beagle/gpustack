"""以厂商 Python 校验隔离环境，记录并复核 CoreX 运行时。"""

import argparse
import hashlib
from importlib import metadata
import json
from pathlib import Path
import subprocess
import sysconfig

from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import sys_tags
from packaging.utils import (
    canonicalize_name,
    parse_sdist_filename,
    parse_wheel_filename,
)

EXPECTED = {
    "vllm": "0.27.1+corex.5.0.0",
    "vllm-iluvatar": "0.27.1",
    "torch": "2.10.0+corex.5.0.0",
    "triton": "3.6.0+corex.5.0.0.rc.3.20260917",
    "ixformer": "0.7.0+corex.5.0.0",
    "ray": "2.58.0",
}
# 固定厂商镜像中 vLLM 的 CUDA 上游元数据差异，其他包和新增差异必须失败。
VENDOR_METADATA_EXCEPTIONS = {
    "fastsafetensors",
    "flashinfer-python",
    "humming-kernels",
    "nvidia-cudnn-frontend",
    "nvidia-cutlass-dsl",
    "nvtx",
    "pynvvideocodec",
    "quack-kernels",
    "tilelang",
    "tokenspeed-mla",
    "torchcodec",
    "apache-tvm-ffi",
    "compressed-tensors",
    "mistral-common",
    "opencv-python-headless",
    "torch",
    "torchaudio",
    "torchvision",
}


def prepare_install(requirements, constraints, wheelhouse, output):
    """将满足约束的本地包写为直接引用，避免同版本被软件源候选覆盖。"""
    limits = {}
    for line in constraints.read_text().splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            req = Requirement(line)
            limits[canonicalize_name(req.name)] = req.specifier
    compatible = set(sys_tags())
    cached = {}
    for path in wheelhouse.iterdir():
        if path.name.endswith(".whl"):
            name, version, _, tags = parse_wheel_filename(path.name)
            if not compatible.intersection(tags) or name in {"lxml", "xmlsec"}:
                continue
        elif path.name.endswith((".tar.gz", ".zip")):
            name, version = parse_sdist_filename(path.name)
        else:
            continue
        cached.setdefault(name, []).append((version, path))
    result = []
    root_specs = {}
    hits = 0
    for line in requirements.read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        req = Requirement(line)
        name = canonicalize_name(req.name)
        root_specs[name] = req.specifier
        candidates = [
            item
            for item in cached.get(name, [])
            if req.specifier.contains(item[0], prereleases=True)
            and limits.get(name, SpecifierSet()).contains(item[0], prereleases=True)
        ]
        if candidates and req.url is None:
            _, path = max(
                candidates,
                key=lambda item: (item[0], item[1].suffix == ".whl", item[1].name),
            )
            req.url = path.resolve().as_uri()
            req.specifier = SpecifierSet()
            hits += 1
        result.append(str(req))
    output.write_text("\n".join(result) + "\n")
    # 约束间接依赖的缓存来源；有冲突时 Dockerfile 会回退完整的软件源解析。
    cache_constraints = []
    for name, values in sorted(cached.items()):
        candidates = [
            item
            for item in values
            if limits.get(name, SpecifierSet()).contains(item[0], prereleases=True)
            and root_specs.get(name, SpecifierSet()).contains(item[0], prereleases=True)
        ]
        if candidates:
            _, path = max(
                candidates,
                key=lambda item: (item[0], item[1].suffix == ".whl", item[1].name),
            )
            cache_constraints.append(f"{name} @ {path.resolve().as_uri()}")
    output.with_suffix(".constraints.txt").write_text(
        "\n".join(cache_constraints) + "\n"
    )
    print(f"已准备应用安装清单，本地依赖命中 {hits} 项")


def runtime_distributions():
    # Ray 会向 sys.path 注入 thirdparty_files，只核对环境实际安装目录。
    paths = sorted({sysconfig.get_path("purelib"), sysconfig.get_path("platlib")})
    return metadata.distributions(path=paths)


def installed_versions():
    return {
        canonicalize_name(dist.metadata["Name"]): dist.version
        for dist in runtime_distributions()
        if dist.metadata["Name"]
    }


def dependency_issues(versions):
    issues = []
    unexpected = []
    for dist in runtime_distributions():
        name = canonicalize_name(dist.metadata["Name"])
        for raw in dist.requires or []:
            req = Requirement(raw)
            if req.marker and not req.marker.evaluate({"extra": ""}):
                continue
            dep = canonicalize_name(req.name)
            actual = versions.get(dep)
            if actual is not None and (
                not req.specifier or req.specifier.contains(actual, prereleases=True)
            ):
                continue
            issue = {"package": name, "requirement": str(req), "installed": actual}
            issues.append(issue)
            if name != "vllm" or dep not in VENDOR_METADATA_EXCEPTIONS:
                unexpected.append(issue)
    if unexpected:
        raise RuntimeError(f"厂商环境存在新增依赖错误：{unexpected}")
    return sorted(issues, key=lambda value: value["requirement"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate-app", action="store_true")
    parser.add_argument("--prepare-install", action="store_true")
    parser.add_argument(
        "--constraints", type=Path, default=Path("/tmp/corex-constraints.txt")
    )
    parser.add_argument(
        "--wheelhouse", type=Path, default=Path("/tmp/corex-wheelhouse")
    )
    parser.add_argument(
        "--install-requirements",
        type=Path,
        default=Path("/tmp/requirements-corex-install.txt"),
    )
    parser.add_argument("--venv", type=Path, default=Path("/opt/gpustack/venv"))
    parser.add_argument(
        "--requirements", type=Path, default=Path("/tmp/requirements-corex.txt")
    )
    parser.add_argument(
        "--manifest", type=Path, default=Path("/opt/gpustack/corex-runtime.json")
    )
    args = parser.parse_args()
    if args.prepare_install:
        prepare_install(
            args.requirements,
            args.constraints,
            args.wheelhouse,
            args.install_requirements,
        )
        return
    versions = installed_versions()
    for name, expected in EXPECTED.items():
        if versions.get(name) != expected:
            raise RuntimeError(
                f"厂商 {name} 版本变化：{versions.get(name)}，预期 {expected}"
            )
    issues = dependency_issues(versions)
    python = args.venv / "bin/python"
    state = json.loads(
        subprocess.check_output(
            [
                str(python),
                "-c",
                "import json,sys,sysconfig; from importlib import metadata; print(json.dumps({'prefix':sys.prefix,'base_prefix':sys.base_prefix,'packages':{d.metadata['Name'].lower().replace('_','-'):d.version for d in metadata.distributions(path=sorted({sysconfig.get_path('purelib'),sysconfig.get_path('platlib')}))}}))",
            ],
            text=True,
        )
    )
    if (
        Path(state["prefix"]) != args.venv
        or state["prefix"] == state["base_prefix"]
        or "include-system-site-packages = false"
        not in (args.venv / "pyvenv.cfg").read_text()
    ):
        raise RuntimeError("应用必须使用独立 venv")
    if state["packages"].get("ray") != EXPECTED["ray"]:
        raise RuntimeError("应用与厂商 Ray 版本不一致")
    if any(
        name in state["packages"]
        for name in ("vllm", "torch", "vllm-iluvatar", "ixformer", "triton")
    ):
        raise RuntimeError("应用 venv 混入厂商推理包")
    for name in ("vllm", "ray"):
        command = args.venv / "bin" / name
        if (
            not command.is_symlink()
            or command.resolve() != Path(f"/usr/local/bin/{name}").resolve()
        ):
            raise RuntimeError(f"{command} 未链接厂商 CLI")
    subprocess.run([str(python), "-m", "pip", "check"], check=True)
    current = {
        "vendor_packages": versions,
        "vendor_metadata_exceptions": issues,
        "app_packages": state["packages"],
    }
    if args.validate_app:
        saved = json.loads(args.manifest.read_text())
        if (
            saved["requirements_sha256"]
            != hashlib.sha256(args.requirements.read_bytes()).hexdigest()
        ):
            raise RuntimeError("应用依赖清单与基座不一致，请重建基座")
        if (
            saved["vendor_packages"] != versions
            or saved["vendor_metadata_exceptions"] != issues
        ):
            raise RuntimeError("厂商环境相对基座发生变化")
        changed = {
            name
            for name, version in saved["app_packages"].items()
            if state["packages"].get(name) != version
        }
        if changed:
            raise RuntimeError(f"应用覆盖基座依赖：{sorted(changed)}，请重建基座")
        if "gpustack" not in state["packages"]:
            raise RuntimeError("应用尚未安装")
    else:
        current["requirements_sha256"] = hashlib.sha256(
            args.requirements.read_bytes()
        ).hexdigest()
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(
            json.dumps(current, ensure_ascii=False, indent=2) + "\n"
        )
    print(f"CoreX 校验通过；厂商已有元数据差异 {len(issues)} 项，应用依赖检查通过")


if __name__ == "__main__":
    main()
