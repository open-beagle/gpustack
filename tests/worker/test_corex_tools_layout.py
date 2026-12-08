import json
import os
import subprocess
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(".beagle/build-corex-tools.sh")


def _make_zip(path: Path, files: dict[str, bytes]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)


def _fake_curl(bin_dir: Path) -> None:
    curl = bin_dir / "curl"
    curl.write_text(
        "#!/usr/bin/env python3\n"
        "import os, pathlib, shutil, sys\n"
        "args = sys.argv[1:]\n"
        "output = pathlib.Path(args[args.index('--output') + 1])\n"
        "url = args[-1]\n"
        "with open(os.environ['COREX_DOWNLOAD_LOG'], 'a') as log: log.write(url + '\\n')\n"
        "if os.environ.get('COREX_FAIL_CACHE') and 'cache.example' in url and 'llama-box' in url: sys.exit(22)\n"
        "if os.environ.get('COREX_FAIL_OFFICIAL') and 'api.github.com' in url: sys.exit(22)\n"
        "name = url.rsplit('/', 1)[-1]\n"
        "if name == '283047142':\n"
        "    assert 'Accept: application/octet-stream' in args\n"
        "    name = 'dl-llama-box-linux-amd64-cpu.zip'\n"
        "shutil.copyfile(pathlib.Path(os.environ['COREX_FIXTURES']) / name, output)\n",
        encoding="utf-8",
    )
    curl.chmod(0o755)


@pytest.mark.parametrize("fail_cache", [False, True])
def test_corex_tools_script_installs_worker_layout(tmp_path, fail_cache):
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    _make_zip(fixtures / "dl-llama-box-linux-amd64-cpu.zip", {"llama-box": b"llama"})
    _make_zip(
        fixtures / "fastfetch-linux-amd64.zip",
        {"fastfetch-linux-amd64/usr/bin/fastfetch": b"fastfetch"},
    )
    (fixtures / "gguf-parser-linux-amd64").write_bytes(b"gguf-parser")

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake_curl(bin_dir)
    tools_dir = tmp_path / "third-party" / "bin"
    tools_dir.mkdir(parents=True)
    (tools_dir / "versions.json").write_text(
        json.dumps({"existing-tool": "v1"}), encoding="utf-8"
    )

    result = subprocess.run(
        ["bash", str(SCRIPT.resolve())],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "COREX_FIXTURES": str(fixtures),
            "GPUSTACK_THIRD_PARTY_BIN": str(tools_dir),
            "TOOLS_DOWNLOAD_BASE_URL": "https://cache.example/vscode",
            "COREX_DOWNLOAD_LOG": str(tmp_path / "downloads.log"),
            "COREX_FAIL_CACHE": "1" if fail_cache else "",
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    downloads = (tmp_path / "downloads.log").read_text().splitlines()
    expected = [
        "https://cache.example/vscode/gpustack/llama-box/releases/download/v0.0.171/dl-llama-box-linux-amd64-cpu.zip",
        "https://cache.example/vscode/gpustack/gguf-parser-go/releases/download/v0.22.1/gguf-parser-linux-amd64",
        "https://cache.example/vscode/gpustack/fastfetch/releases/download/2.25.0.1/fastfetch-linux-amd64.zip",
    ]
    if fail_cache:
        expected.insert(
            1,
            "https://api.github.com/repos/gpustack/llama-box/releases/assets/283047142",
        )
        assert "回退到官方" in result.stderr
    assert downloads == expected
    llama_dir = tools_dir / "llama-box" / "llama-box-v0.0.171-linux-amd64-corex"
    default_dir = tools_dir / "llama-box" / "llama-box-default"
    assert (llama_dir / "llama-box").stat().st_mode & 0o111
    assert (llama_dir / "llama-box-rpc-server").is_symlink()
    assert (llama_dir / "llama-box-rpc-server").readlink() == Path("llama-box")
    assert default_dir.is_symlink()
    assert default_dir.readlink() == Path(llama_dir.name)
    assert (tools_dir / "gguf-parser" / "gguf-parser").stat().st_mode & 0o111
    assert (tools_dir / "fastfetch" / "fastfetch").stat().st_mode & 0o111
    assert json.loads((tools_dir / "versions.json").read_text(encoding="utf-8")) == {
        "existing-tool": "v1",
        "llama-box-v0.0.171-linux-amd64-corex": "v0.0.171",
        "gguf-parser": "v0.22.1",
        "fastfetch": "2.25.0.1",
    }


def test_corex_tools_script_rejects_unsafe_archive_path(tmp_path):
    fixtures = tmp_path / "fixtures"
    fixtures.mkdir()
    _make_zip(
        fixtures / "dl-llama-box-linux-amd64-cpu.zip",
        {"../outside": b"escape"},
    )
    _make_zip(
        fixtures / "fastfetch-linux-amd64.zip",
        {"fastfetch-linux-amd64/usr/bin/fastfetch": b"fastfetch"},
    )
    (fixtures / "gguf-parser-linux-amd64").write_bytes(b"gguf-parser")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake_curl(bin_dir)

    result = subprocess.run(
        ["bash", str(SCRIPT.resolve())],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "COREX_FIXTURES": str(fixtures),
            "COREX_DOWNLOAD_LOG": str(tmp_path / "downloads.log"),
            "GPUSTACK_THIRD_PARTY_BIN": str(tmp_path / "third-party" / "bin"),
        },
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "不安全路径" in result.stderr
    assert not (tmp_path / "outside").exists()


def test_corex_tools_script_stops_when_cache_and_official_fail(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    _fake_curl(bin_dir)
    tools_dir = tmp_path / "tools"
    result = subprocess.run(
        ["bash", str(SCRIPT.resolve())],
        env={
            **os.environ,
            "PATH": f"{bin_dir}:{os.environ['PATH']}",
            "COREX_DOWNLOAD_LOG": str(tmp_path / "downloads.log"),
            "COREX_FAIL_CACHE": "1",
            "COREX_FAIL_OFFICIAL": "1",
            "TOOLS_DOWNLOAD_BASE_URL": "https://cache.example/vscode",
            "GPUSTACK_THIRD_PARTY_BIN": str(tools_dir),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
    assert "均下载失败" in result.stderr
    assert not tools_dir.exists()
