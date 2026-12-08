"""在临时副本构建 CoreX wheel，保留通用分支及工作树原文件。"""

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen

from export_corex_requirements import ROOT, ray_version


def copy_ui(stage, ui_version):
    target = stage / "gpustack/ui"
    explicit = os.environ.get("COREX_UI_DIR")
    candidates = (
        [Path(explicit)]
        if explicit
        else [ROOT.parent / "gpustack-ui/dist", ROOT / "gpustack/ui"]
    )
    for candidate in candidates:
        if (candidate / "index.html").is_file():
            shutil.copytree(candidate, target)
            return
    if explicit:
        raise ValueError("COREX_UI_DIR 缺少 index.html")
    if not re.fullmatch(r"v?[\w.\-]+", ui_version):
        raise ValueError("UI 版本格式不合法")
    with (
        urlopen(
            f"https://cache.ali.wodcloud.com/vscode/gpustack/gpustack-ui-{ui_version}.tar.gz",
            timeout=120,
        ) as response,
        tempfile.TemporaryFile() as downloaded,
    ):
        shutil.copyfileobj(response, downloaded)
        downloaded.seek(0)
        with tarfile.open(fileobj=downloaded, mode="r:gz") as archive:
            for member in archive.getmembers():
                if not (member.isfile() or member.isdir()) or not (
                    stage / "download" / member.name
                ).resolve().is_relative_to((stage / "download").resolve()):
                    raise ValueError("UI 归档包含不安全路径或文件类型")
            archive.extractall(stage / "download")
        shutil.copytree(stage / "download/dist", target)
    if not (target / "index.html").is_file():
        raise ValueError("UI 归档缺少 dist/index.html")


def main():
    from poetry.core.masonry.api import build_wheel

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True)
    parser.add_argument("--ui-version", required=True)
    parser.add_argument("--output", type=Path, default=ROOT / "dist/corex")
    args = parser.parse_args()
    from packaging.version import Version

    version = str(Version(args.version))
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
    ).strip()
    with tempfile.TemporaryDirectory(prefix="gpustack-corex-") as temporary:
        stage = Path(temporary)
        for name in ("README.md", "gpustack.pth", "pyproject.toml"):
            shutil.copy2(ROOT / name, stage / name)
        shutil.copytree(
            ROOT / "gpustack",
            stage / "gpustack",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "ui", "bin"),
        )
        copy_ui(stage, args.ui_version)
        project = stage / "pyproject.toml"
        content = project.read_text()
        content, count = re.subn(
            r'^version = ".*?"$', f'version = "{version}"', content, count=1, flags=re.M
        )
        if count != 1:
            raise ValueError("项目版本字段不唯一")
        content, count = re.subn(
            r'^ray = .*$',
            f'ray = {{version = "{ray_version(ROOT / ".beagle/corex-constraints.txt")}", extras = ["default"]}}',
            content,
            flags=re.M,
        )
        if count != 1:
            raise ValueError("Ray 依赖字段不唯一")
        project.write_text(content)
        (stage / "gpustack/__init__.py").write_text(
            f"__version__ = {version!r}\n__git_commit__ = {commit!r}\n"
        )
        previous = Path.cwd()
        try:
            os.chdir(stage)
            built = stage / "wheel-output"
            built.mkdir()
            name = build_wheel(str(built))
            # 只清理本脚本固定的专用目录，自定义输出目录保留历史产物。
            if args.output == ROOT / "dist/corex":
                for stale in args.output.glob("gpustack-*.whl"):
                    stale.unlink()
            shutil.copy2(built / name, args.output / name)
        finally:
            os.chdir(previous)
    requirements_output = (
        ROOT / "dist/requirements-corex.txt"
        if args.output == ROOT / "dist/corex"
        else args.output / "requirements-corex.txt"
    )
    subprocess.run(
        [
            os.sys.executable,
            str(ROOT / ".beagle/export_corex_requirements.py"),
            "--wheel",
            str(args.output / name),
            "--output",
            str(requirements_output),
        ],
        check=True,
    )
    print(f"CoreX 应用包构建完成：{args.output / name}")


if __name__ == "__main__":
    main()
