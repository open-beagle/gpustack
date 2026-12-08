"""从通用项目导出 Linux/Python 3.12 的 CoreX 应用依赖。"""

import argparse
import email
from pathlib import Path
import zipfile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parent.parent
VENDOR_PACKAGES = {
    "torch",
    "torchaudio",
    "torchvision",
    "vllm",
    "vllm-omni",
    "vllm-iluvatar",
    "ixformer",
    "triton",
    "bitsandbytes",
}


def ray_version(constraints):
    for line in Path(constraints).read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        req = Requirement(line)
        if canonicalize_name(req.name) == "ray":
            specs = list(req.specifier)
            if (
                len(specs) == 1
                and specs[0].operator == "=="
                and "*" not in specs[0].version
            ):
                return specs[0].version
    raise ValueError("CoreX 约束必须固定唯一 Ray 版本")


def export_requirements(values, version):
    env = {
        **default_environment(),
        "python_version": "3.12",
        "python_full_version": "3.12.11",
        "sys_platform": "linux",
        "platform_system": "Linux",
        "platform_machine": "x86_64",
        "os_name": "posix",
        "extra": "",
    }
    result = set()
    for value in values:
        req = Requirement(value)
        if req.marker and not req.marker.evaluate(env):
            continue
        name = canonicalize_name(req.name)
        if name in VENDOR_PACKAGES or name.startswith("nvidia-"):
            raise ValueError(f"应用环境不可安装厂商推理包：{req.name}")
        req.marker = None
        result.add(f"ray[default]=={version}" if name == "ray" else str(req))
    result.add("argcomplete>=1.9.4")
    return sorted(result, key=str.lower)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument(
        "--constraints", type=Path, default=ROOT / ".beagle/corex-constraints.txt"
    )
    parser.add_argument("--wheel", type=Path)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "dist/requirements-corex.txt"
    )
    args = parser.parse_args()
    if args.wheel:
        with zipfile.ZipFile(args.wheel) as archive:
            metadata = [
                p for p in archive.namelist() if p.endswith(".dist-info/METADATA")
            ]
            if len(metadata) != 1:
                raise ValueError("wheel 元数据不唯一")
            values = email.message_from_bytes(archive.read(metadata[0])).get_all(
                "Requires-Dist", []
            )
    else:
        from poetry.core.factory import Factory

        package = Factory().create_poetry(args.project).package
        values = [dep.to_pep_508() for dep in package.requires if not dep.is_optional()]
    requirements = export_requirements(values, ray_version(args.constraints))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(requirements) + "\n")
    print(f"已导出 {len(requirements)} 项应用依赖：{args.output}")


if __name__ == "__main__":
    main()
