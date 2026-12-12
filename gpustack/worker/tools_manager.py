import hashlib
import json
import logging
import os
import re
import sys
import tempfile
from pathlib import Path
import shutil
import stat
import subprocess
import time
from typing import Optional, Dict, Union
import zipfile
import requests
from packaging.version import Version

from gpustack.schemas.models import BackendEnum
from gpustack.utils.command import get_versioned_command
from gpustack.utils.third_party import THIRD_PARTY_BIN_ENV, third_party_bin_path
from gpustack.utils import platform, envs
from gpustack.worker.backend_dependency_manager import BackendDependencyManager

logger = logging.getLogger(__name__)


BUILTIN_LLAMA_BOX_VERSION = "v0.0.171"
BUILTIN_GGUF_PARSER_VERSION = "v0.31.0"
BUILTIN_LLAMA_CPP_CUDA_VERSION = "13.0.3"


class ToolsManager:
    """
    ToolsManager is responsible for managing prebuilt binary tools including the following:
    - `fastfetch`
    - `gguf-parser`
    - `llama-box`

    """

    def __init__(
        self,
        tools_download_base_url: str = None,
        data_dir: Optional[str] = None,
        bin_dir: Optional[str] = None,
        pipx_path: Optional[str] = None,
        device: Optional[str] = None,
        system: Optional[str] = None,
        arch: Optional[str] = None,
    ):
        third_party_bin_env = os.getenv(THIRD_PARTY_BIN_ENV)
        if third_party_bin_env:
            self.third_party_bin_path = Path(third_party_bin_env)
        else:
            self.third_party_bin_path = third_party_bin_path()

        self.versions_file = self.third_party_bin_path.joinpath("versions.json")
        self._current_tools_version = {}
        if os.path.exists(self.versions_file):
            try:
                with open(self.versions_file, 'r', encoding='utf-8') as file:
                    self._current_tools_version = json.load(file)
            except Exception as e:
                logger.warning(f"Failed to load versions.json: {e}")

        self._os = system if system else platform.system()
        self._arch = arch if arch else platform.arch()
        self._device = device if device else platform.device()
        self._download_base_url = tools_download_base_url
        self._data_dir = data_dir
        self._bin_dir = bin_dir
        self._pipx_path = pipx_path

        # Initialize backend dependency manager
        self._dependency_manager = None

    def init_dependency_manager(
        self, backend: str, version: str, model_env: Dict[str, str]
    ):
        """
        Init dependency_manager for custom backend version and dependencies.
        No need for other scenarios.
        """
        self._dependency_manager = BackendDependencyManager(
            backend=backend, version=version, model_env=model_env
        )

    def _check_and_set_download_base_url(self):
        urls = [
            "https://github.com",
            "https://gpustack-1303613262.cos.ap-guangzhou.myqcloud.com",
        ]

        test_path = f"/gpustack/gguf-parser-go/releases/download/{BUILTIN_GGUF_PARSER_VERSION}/gguf-parser-linux-amd64"
        test_size = 512 * 1024  # 512KB
        download_tests = []
        for url in urls:
            test_url = f"{url}{test_path}"
            try:
                start_time = time.time()
                headers = {"Range": f"bytes=0-{test_size - 1}"}
                response = requests.get(
                    test_url, headers=headers, timeout=5, stream=True
                )
                response.raise_for_status()

                if "Content-Range" not in response.headers:
                    continue

                if len(response.content) == 0:
                    continue

                elapsed_time = time.time() - start_time
                download_tests.append((url, elapsed_time))
                logger.debug(f"Tested {url}, elapsed time {elapsed_time:.2f} seconds")
            except Exception as e:
                logger.debug(f"Failed to connect to {url}: {e}")

        if not download_tests:
            raise Exception(
                f"It is required to download dependency tools from the internet, but failed to connect to any of {urls}"
            )

        best_url, _ = min(download_tests, key=lambda x: x[1])
        self._download_base_url = best_url
        logger.debug(
            f"Using {best_url} as the base URL for downloading dependency tools"
        )

    def prepare_tools(self):
        """
        Prepare prebuilt binary tools.
        """
        logger.debug("Preparing dependency tools")
        logger.debug(f"OS: {self._os}, Arch: {self._arch}, Device: {self._device}")
        self.download_llama_box()
        self.download_gguf_parser()
        self.download_fastfetch()

    def remove_cached_tools(self):
        """
        Remove all cached tools.
        """
        if os.path.exists(self.third_party_bin_path):
            shutil.rmtree(self.third_party_bin_path)

    def save_archive(self, archive_path: str):
        """
        Save all downloaded tools as a tar archive.
        """
        # Ensure the directory exists
        target_dir = os.path.dirname(archive_path)
        if target_dir and not os.path.exists(target_dir):
            os.makedirs(target_dir)

        # Remove extension from archive_path for make_archive. e.g., .tar.gz
        base_name = os.path.splitext(os.path.splitext(archive_path)[0])[0]

        logger.info(f"Saving dependency tools to {archive_path}")
        shutil.make_archive(base_name, "gztar", self.third_party_bin_path)

    def load_archive(self, archive_path: str):
        """
        Load downloaded tools from a tar archive.
        """
        if not os.path.isfile(archive_path):
            raise FileNotFoundError(f"Archive file not found: {archive_path}")

        if not os.path.exists(self.third_party_bin_path):
            os.makedirs(self.third_party_bin_path)

        logger.info(f"Loading dependency tools from {archive_path}")
        shutil.unpack_archive(archive_path, self.third_party_bin_path)

        # Ensure the rpc server is linked correctly
        target_dir = self.third_party_bin_path / "llama-box" / "llama-box-default"
        target_file = get_llama_box_command(target_dir)
        file_name = os.path.basename(target_file)
        self._link_llama_box_rpc_server(target_dir, file_name)

    def prepare_versioned_backend(self, backend: str, version: str):
        if backend == BackendEnum.LLAMA_BOX:
            self.install_versioned_llama_box(version)
        elif backend == BackendEnum.LLAMA_CPP:
            self.install_llama_cpp(version)
        elif backend == BackendEnum.VLLM:
            self.install_versioned_vllm_with_deps(version)
        elif backend == BackendEnum.VLLM_OMNI:
            self.install_versioned_vllm_omni_with_deps(version)
        elif backend == BackendEnum.VOX_BOX:
            self.install_versioned_vox_box_with_deps(version)
        elif backend == BackendEnum.ASCEND_MINDIE:
            self.install_versioned_ascend_mindie(version)
        else:
            raise NotImplementedError(
                f"Auto-installation for versioned {backend} is not supported. Please install it manually."
            )

    def install_llama_cpp(self, version: Optional[str] = None) -> Path:
        if version is None:
            version = self._get_installed_llama_cpp_version()
        target_dir = (
            self.third_party_bin_path
            / "llama.cpp"
            / get_llama_cpp_version_dir_name(
                version,
                self._os,
                self._arch,
                self._device,
            )
        )
        target_file = get_llama_cpp_command(target_dir)
        version_key = target_file.parent.name

        if target_file.is_file():
            if self._current_tools_version.get(version_key) != version:
                self._update_versions_file(version_key, version)
            logger.debug(f"{target_file.name} already exists, skipping download")
            return target_file

        self._download_llama_cpp(version, target_dir)
        self._update_versions_file(version_key, version)
        return target_file

    def _get_installed_llama_cpp_version(self) -> str:
        lock_file = self.third_party_bin_path / "llama.cpp.lock"
        if lock_file.is_file() and (self._os, self._arch, self._device) == (
            "linux",
            "amd64",
            platform.DeviceTypeEnum.CUDA.value,
        ):
            content = lock_file.read_text(encoding="utf-8")
            match = re.search(
                r'''(?m)^\s*(?:export\s+)?LLAMA_CPP_VERSION\s*=\s*["']?([A-Za-z0-9][A-Za-z0-9._-]*)["']?\s*(?:#.*)?$''',
                content,
            )
            if not match:
                raise ValueError(f"llama.cpp 锁文件中的版本无效：{lock_file}")
            return match.group(1)
        for version_key, version in self._current_tools_version.items():
            expected_key = get_llama_cpp_version_dir_name(
                version,
                self._os,
                self._arch,
                self._device,
            )
            command = get_llama_cpp_command(
                self.third_party_bin_path / "llama.cpp" / expected_key
            )
            if version_key == expected_key and command.is_file():
                return version
        raise RuntimeError(
            "No built-in llama.cpp version is installed. Specify a backend version "
            "or set GPUSTACK_LLAMA_CPP_SERVER_PATH."
        )

    def download_llama_box(self):
        version = BUILTIN_LLAMA_BOX_VERSION
        disabled_dynamic_link = (
            is_disabled_dynamic_link(version) and self._bin_dir is not None
        )
        if disabled_dynamic_link:
            target_dir = (
                Path(self._bin_dir) / 'llama-box' / 'static' / f'llama-box-{version}'
            )
        else:
            target_dir = (
                self.third_party_bin_path
                / "llama-box"
                / get_llama_box_version_dir_name(version)
            )

        file_name = "llama-box.exe" if self._os == "windows" else "llama-box"
        target_file = target_dir / file_name
        version_key = target_file.parent.name

        if (
            target_file.is_file()
            and self._current_tools_version.get(version_key) == version
        ):
            logger.debug(f"{file_name} already exists, skipping download")
        else:
            self._download_llama_box(
                version,
                target_dir,
                file_name,
                disabled_dynamic_link,
            )
            # Update versions.json
            self._update_versions_file(version_key, version)

        self._link_llama_box_rpc_server(target_dir, file_name)
        if not disabled_dynamic_link:
            self._link_llama_box_default_dir(version)

    def install_versioned_ascend_mindie(self, version: str):
        if self._os != "linux":
            raise Exception("Only Linux is supported")

        target_dir = next(
            (
                rp
                for rp in envs.get_unix_available_root_paths_of_ascend()
                if rp.joinpath("mindie", version).is_dir()
            ),
            None,
        )
        if target_dir:
            # NB(thxCode): Only check mindie-service here,
            # but MindIE must work with mindie-service, mindie-rt, mindie-torch and mindie-llm.
            # We assume that the mindie-service is installed by ascend run package,
            # so that we check whether the set_env.sh exists to determine the installation.
            version = version if not version.startswith("v") else version[1:]
            target_file = target_dir.joinpath(
                "mindie", version, "mindie-service", "set_env.sh"
            )
            if target_file.exists():
                if target_file.is_file():
                    logger.debug(
                        f"Ascend MindIE {version} already exists, skipping download"
                    )
                    return
                else:
                    raise Exception(
                        f"Ascend MindIE {version} already exists, but not a file"
                    )

        target_dir = next(
            (
                rp
                for rp in envs.get_unix_available_root_paths_of_ascend(writable=True)
                if rp.joinpath("mindie").is_dir()
            ),
            None,
        )
        if target_dir is None:
            # If we cannot find an available path, pick the latest one.
            target_dir = envs.get_unix_available_root_paths_of_ascend(writable=True)[-1]
        self._download_acsend_mindie(version, target_dir)

    def install_versioned_llama_box(self, version: str):
        # Install the package to <bin_dir>/llama-box/llama-box-{version},
        # if allowing dynamic linking binary,
        # otherwise to <bin_dir>/llama-box/static/llama-box-{version}.
        disabled_dynamic_link = is_disabled_dynamic_link(version)
        target_dir = Path(self._bin_dir) / "llama-box"
        if disabled_dynamic_link:
            target_dir = target_dir / "static"
        target_dir = target_dir / f"llama-box-{version}"
        target_file = get_llama_box_command(target_dir)
        file_name = os.path.basename(target_file)

        if target_file.is_file():
            logger.debug(f"{file_name} already exists, skipping download")
            return

        self._download_llama_box(version, target_dir, file_name, disabled_dynamic_link)

    def install_versioned_vllm_with_deps(self, version: str):
        if self._device == platform.DeviceTypeEnum.COREX.value:
            self._link_corex_vendor_vllm(version)
            return

        system = platform.system()
        arch = platform.arch()
        device = platform.device()
        target_path = Path(self._bin_dir) / get_versioned_command("vllm", version)

        if system != "linux" or arch != "amd64":
            if not target_path.exists():
                raise Exception(
                    f"Auto-installation for versioned vLLM is only supported on amd64 Linux. Please install vLLM manually and link it to {target_path}."
                )
        elif device != platform.DeviceTypeEnum.CUDA.value:
            if not target_path.exists():
                raise Exception(
                    f"Auto-installation for versioned vLLM is only supported on CUDA devices. Please install vLLM manually and link it to {target_path}."
                )

        # Get custom dependencies from dependency manager
        install_args = (
            self._dependency_manager.get_pipx_install_args()
            if self._dependency_manager is not None
            else []
        )
        self.install_versioned_package_by_pipx("vllm", version, *install_args)

    def install_versioned_vllm_omni_with_deps(self, version: str):
        if self._device == platform.DeviceTypeEnum.COREX.value:
            raise RuntimeError(
                "CoreX 尚无 vllm-omni 支持证据，禁止自动安装版本化 vllm-omni。"
            )

        # Get custom dependencies from dependency manager
        install_args = (
            self._dependency_manager.get_pipx_install_args()
            if self._dependency_manager is not None
            else []
        )
        self.install_versioned_package_by_pipx("vllm-omni", version, *install_args)

    def _link_corex_vendor_vllm(self, version: str):
        vendor_python = os.getenv(
            "GPUSTACK_COREX_VENDOR_PYTHON", "/usr/local/bin/python3"
        )
        try:
            result = subprocess.run(
                [
                    vendor_python,
                    "-I",
                    "-c",
                    "import importlib.metadata, json, sysconfig; "
                    "print(json.dumps({'version': importlib.metadata.version('vllm'), "
                    "'cli': sysconfig.get_path('scripts') + '/vllm'}))",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=30,
            )
            metadata = json.loads(result.stdout)
            vendor_version = metadata["version"]
            vendor_cli = Path(metadata["cli"])
            requested = Version(version)
            installed = Version(vendor_version)
            matches = requested == installed or (
                not requested.is_prerelease
                and not requested.is_postrelease
                and requested.local is None
                and requested == Version(installed.public)
            )
        except (
            OSError,
            subprocess.SubprocessError,
            ValueError,
            KeyError,
            TypeError,
        ) as exc:
            raise RuntimeError(
                f"无法通过厂商 Python {vendor_python} 读取 CoreX vLLM 元数据或解析版本；"
                "禁止自动安装。请检查 GPUSTACK_COREX_VENDOR_PYTHON 和请求版本。"
            ) from exc

        if not matches:
            raise RuntimeError(
                f"CoreX 请求的 vLLM 版本 {version} 与厂商版本 {vendor_version} 不匹配，"
                "禁止自动安装；请使用厂商基础版本。"
            )
        if (
            not vendor_cli.is_absolute()
            or not vendor_cli.is_file()
            or not os.access(vendor_cli, os.X_OK)
        ):
            raise RuntimeError(
                f"CoreX 厂商 vLLM CLI 不存在或不可执行：{vendor_cli}；禁止自动安装。"
            )
        if not self._bin_dir:
            raise RuntimeError("CoreX 版本化 vLLM 需要设置 bin_dir。")

        target = Path(self._bin_dir) / get_versioned_command("vllm", version)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_symlink():
            if target.resolve() == vendor_cli.resolve():
                return
            target.unlink()
        elif target.exists():
            raise RuntimeError(
                f"CoreX 版本化命令已存在且不是软链：{target}；请检查现有命令。"
            )
        # 直接链接厂商 CLI，保留其 shebang 和厂商 Python 运行环境。
        target.symlink_to(vendor_cli)

    def install_versioned_vox_box_with_deps(self, version: str):
        # Get custom dependencies from dependency manager
        install_args = (
            self._dependency_manager.get_pipx_install_args()
            if self._dependency_manager is not None
            else []
        )
        self.install_versioned_package_by_pipx("vox-box", version, *install_args)

    def install_versioned_package_by_pipx(self, package: str, version: str, *args):
        """
        Install a versioned package using pipx.

        :param package: The name of the package to install.
        :param version: The version of the package to install.
        """
        target_path = Path(self._bin_dir) / get_versioned_command(package, version)
        if target_path.exists():
            logger.debug(f"{package} {version} already exists, skipping installation")
            return
        elif os.path.lexists(target_path):
            # In case of a broken symlink, remove it.
            target_path.unlink()

        pipx_path = shutil.which("pipx")
        if self._pipx_path:
            pipx_path = self._pipx_path

        if not pipx_path:
            raise Exception(
                f"pipx is required to install versioned {package} but not found in system PATH. "
                "Please install pipx first or provide the path to pipx using the server option `--pipx-path`. "
                f"Alternatively, you can install {package} manually and link it to {target_path}."
            )

        suffix = f"_{version}"
        # Remove 'v' prefix from version for PyPI package name (e.g., v0.14.1 -> 0.14.1)
        pypi_version = version[1:] if version.startswith("v") else version
        install_command = [
            pipx_path,
            "install",
            "-vv",
            "--force",
            "--suffix",
            suffix,
            f"{package}=={pypi_version}",
        ]
        install_command.extend(args)

        env = os.environ.copy()
        if self._data_dir and self._bin_dir:
            env["PIPX_HOME"] = str(Path(self._data_dir) / "pipx")
            env["PIPX_BIN_DIR"] = self._bin_dir
        else:
            raise Exception(
                "Both data_dir and bin_dir must be set to install versioned packages using pipx."
            )

        try:
            logger.info(f"Installing {package} {version} using pipx")
            subprocess.run(install_command, env=env, check=True, text=True)

            logger.info(
                f"{package} {version} successfully installed and linked to {target_path}"
            )
            self._install_sitecustomize_for_versioned_package(target_path)
        except Exception as e:
            raise Exception(f"Failed to install {package} {version} using pipx: {e}")

    def _install_sitecustomize_for_versioned_package(self, command_path: Path):
        command_path = command_path.resolve()
        venv_dir = command_path.parent.parent
        python_path = venv_dir / "bin" / "python"
        if not python_path.exists():
            logger.warning(
                f"Failed to install sitecustomize for {command_path}: {python_path} not found"
            )
            return

        try:
            result = subprocess.run(
                [
                    str(python_path),
                    "-c",
                    "import sysconfig; print(sysconfig.get_paths()['purelib'])",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            site_packages = Path(result.stdout.strip())
            site_packages.mkdir(parents=True, exist_ok=True)
            source = Path(__file__).resolve().parents[1] / "_sitecustomize.py"
            shutil.copyfile(source, site_packages / "sitecustomize.py")
        except Exception as e:
            logger.warning(f"Failed to install sitecustomize for {command_path}: {e}")

    def _get_pipx_bin_dir(self, pipx_path: str) -> Path:
        """
        Use `pipx environment --value PIPX_BIN_DIR` to get the directory where pipx installs executables.
        """
        try:
            result = subprocess.run(
                [pipx_path, "environment", "--value", "PIPX_BIN_DIR"],
                capture_output=True,
                text=True,
                check=True,
            )
            pipx_bin_dir = result.stdout.strip()
            if pipx_bin_dir:
                return Path(pipx_bin_dir)
        except subprocess.CalledProcessError as e:
            raise Exception(
                f"Failed to execute 'pipx environment --value PIPX_BIN_DIR': {e}"
            )

    def _get_pipx_local_venvs(self, pipx_path: str) -> Path:
        """
        Use `pipx environment --value PIPX_LOCAL_VENVS` to get the directory where pipx installs local virtual environments.
        """
        try:
            result = subprocess.run(
                [pipx_path, "environment", "--value", "PIPX_LOCAL_VENVS"],
                capture_output=True,
                text=True,
                check=True,
            )
            pipx_local_venv_dir = result.stdout.strip()
            if pipx_local_venv_dir:
                return Path(pipx_local_venv_dir)
        except subprocess.CalledProcessError as e:
            raise Exception(
                f"Failed to execute 'pipx environment --value PIPX_LOCAL_VENVS': {e}"
            )

    def _download_acsend_mindie(self, version: str, target_dir: Path):
        # Check if the system is supported
        if self._os != "linux" or self._arch not in ["amd64", "arm64"]:
            raise Exception(
                "Auto-installation for Ascend MindIE is only supported on Linux amd64/arm64. Please install MindIE manually."
            )

        target_file_arch = "x86_64" if self._arch == "amd64" else "aarch64"
        target_file_name = f"Ascend-mindie_{version}_linux-{target_file_arch}.run"
        if version >= "2.1.rc1":
            target_file_name = (
                f"Ascend-mindie_{version}_linux-{target_file_arch}_abi0.run"
            )

        # Construct download url, for example:
        # - https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/MindIE/MindIE%201.0.0/Ascend-mindie_1.0.0_linux-x86_64.run?response-content-type=application/octet-stream
        # - https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/MindIE/MindIE%201.0.0/Ascend-mindie_1.0.0_linux-aarch64.run?response-content-type=application/octet-stream
        base_url = "https://ascend-repo.obs.cn-east-2.myhuaweicloud.com"
        url_path = f"MindIE/MindIE%20{version}/{target_file_name}?response-content-type=application/octet-stream"

        # Create system temporary directory for downloading and installing
        tmp_dir = tempfile.mkdtemp(prefix="acsend-mindie-")

        # Download and install the MindIE package
        try:
            target_file = os.path.join(tmp_dir, target_file_name)
            logger.info(
                f"Downloading Ascend MindIE '{version}' from '{base_url}/{url_path}' to '{target_file}'"
            )

            headers = {"Referer": "https://www.hiascend.com/"}
            self._download_file(url_path, target_file, base_url, headers)

            logger.info(f"Installing Ascend MindIE '{version}'")
            target_dir.mkdir(parents=True, exist_ok=True)
            self._install_ascend_mindie_run_pkg(target_file, target_dir, version)

            logger.info(f"Postprocessing Ascend MindIE '{version}' installation")
            # Allow writing MindIE service configuration directory.
            service_path = os.path.join(
                target_dir, "mindie", version, "mindie-service", "conf"
            )
            st = os.stat(service_path)
            os.chmod(service_path, st.st_mode | stat.S_IWRITE)
        finally:
            shutil.rmtree(tmp_dir)

    def _download_llama_box(
        self,
        version: str,
        target_dir: Path,
        target_file_name: str,
        disabled_dynamic_link: bool,
    ):
        llama_box_tmp_dir = target_dir.joinpath("tmp-llama-box")

        # Clean temporary directory if it exists
        if os.path.exists(llama_box_tmp_dir):
            shutil.rmtree(llama_box_tmp_dir)
        os.makedirs(llama_box_tmp_dir, exist_ok=True)

        platform_name = self._get_llama_box_platform_name(
            version,
            disabled_dynamic_link,
        )
        tmp_file = llama_box_tmp_dir / f"llama-box-{version}-{platform_name}.zip"
        url_path = f"gpustack/llama-box/releases/download/{version}/{platform_name}.zip"
        logger.info(f"Downloading {platform_name} '{version}'")
        self._download_file(url_path, tmp_file)
        self._extract_file(tmp_file, llama_box_tmp_dir)

        target_file = target_dir / target_file_name

        def ignore_zip_files(_, names):
            return [name for name in names if name.endswith('.zip')]

        shutil.copytree(
            llama_box_tmp_dir, target_dir, dirs_exist_ok=True, ignore=ignore_zip_files
        )
        # Make the file executable (non-Windows only)
        if self._os != "windows":
            st = os.stat(target_file)
            os.chmod(target_file, st.st_mode | stat.S_IEXEC)

        # Clean up temporary directory
        shutil.rmtree(llama_box_tmp_dir)

    def _download_llama_cpp(self, version: str, target_dir: Path):
        if (
            self._os != "linux"
            or self._arch != "amd64"
            or self._device != platform.DeviceTypeEnum.CUDA.value
        ):
            raise Exception(
                "Auto-installation for llama.cpp is currently only supported "
                "on linux/amd64 CUDA workers. Please install llama-server manually "
                "and set GPUSTACK_LLAMA_CPP_SERVER_PATH."
            )

        if not self._download_base_url:
            raise Exception(
                "llama.cpp binary auto-installation requires tools_download_base_url. "
                "Set --tools-download-base-url to the S3 mirror containing "
                "gpustack/llama.cpp packages, or install llama-server manually and "
                "set GPUSTACK_LLAMA_CPP_SERVER_PATH."
            )

        llama_cpp_tmp_dir = target_dir.joinpath("tmp-llama.cpp")

        if os.path.exists(llama_cpp_tmp_dir):
            shutil.rmtree(llama_cpp_tmp_dir)
        os.makedirs(llama_cpp_tmp_dir, exist_ok=True)

        package_name = get_llama_cpp_package_name(version)
        tmp_file = llama_cpp_tmp_dir / f"{package_name}.tar.gz"
        url_path = f"gpustack/llama.cpp/{package_name}.tar.gz"
        logger.info(f"Downloading llama.cpp '{version}'")
        self._download_file(url_path, tmp_file)

        expected_build = self._verify_llama_cpp_download(version, tmp_file)
        try:
            shutil.unpack_archive(str(tmp_file), str(llama_cpp_tmp_dir))
        except Exception as e:
            raise Exception(f"error extracting {tmp_file}: {e}") from e

        if expected_build:
            info_path = llama_cpp_tmp_dir / "build-info.json"
            info = json.loads(info_path.read_text())
            for key in (
                "LLAMA_CPP_VERSION",
                "LLAMA_CPP_COMMIT",
                "CUDA_VERSION",
                "CUDA_ARCHITECTURES",
            ):
                if info.get(key) != expected_build.get(key):
                    raise ValueError(f"llama.cpp 缓存包构建信息不一致：{key}")

        def ignore_archives(_, names):
            return [
                name
                for name in names
                if name.endswith(".zip") or name.endswith(".tar.gz")
            ]

        shutil.copytree(
            llama_cpp_tmp_dir,
            target_dir,
            dirs_exist_ok=True,
            ignore=ignore_archives,
            symlinks=True,
        )

        target_file = get_llama_cpp_command(target_dir)
        if not target_file.exists():
            raise Exception(f"failed to find llama-server in {tmp_file}")

        for binary in ["llama-server", "llama-cli", "ggml-rpc-server"]:
            file = target_dir / binary
            if file.exists() and self._os != "windows":
                st = os.stat(file)
                os.chmod(file, st.st_mode | stat.S_IEXEC)

        shutil.rmtree(llama_cpp_tmp_dir)

    def _verify_llama_cpp_download(self, version: str, archive: Path):
        lock_path = self.third_party_bin_path / "llama.cpp.lock"
        if not lock_path.is_file():
            return None
        values = {}
        for line in lock_path.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.strip().partition("=")
            if separator:
                values[key.strip()] = value.strip().strip("\"'")
        # 旧镜像及用户指定的其他版本没有本次构建锁，继续使用原有安装约定。
        if values.get("LLAMA_CPP_VERSION") != version or not values.get(
            "LLAMA_CPP_SHA256"
        ):
            return None
        expected = values["LLAMA_CPP_SHA256"]
        if not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("llama.cpp 锁文件 SHA256 无效")
        digest = hashlib.sha256()
        with archive.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("llama.cpp 缓存包 SHA256 校验失败")
        return values

    def _link_llama_box_rpc_server(self, target_dir: Path, src_file_name: str):
        """
        Create a directory relative symlink for llama-box-rpc-server in the bin directory.
        This is used to help differentiate between the llama-box and llama-box-rpc-server processes.
        """
        dst_file_name = "llama-box-rpc-server"
        if self._os == "windows":
            dst_file_name += ".exe"

        src_file = target_dir / src_file_name
        dst_file = target_dir / dst_file_name

        if os.path.islink(dst_file):
            current_target = os.readlink(dst_file)
            if current_target == src_file_name:
                logger.debug(
                    f"{dst_file_name} already linked to {src_file_name} in {target_dir}, skipping"
                )
                return
            else:
                os.remove(dst_file)
        elif os.path.lexists(dst_file):
            os.remove(dst_file)

        if self._os == "windows":
            os.link(src_file, dst_file)
        else:
            target_dir_fd = os.open(target_dir, os.O_RDONLY)
            os.symlink(src_file_name, dst_file_name, dir_fd=target_dir_fd)

        logger.debug(f"Linked llama-box-rpc-server to {dst_file}")

    def _link_llama_box_default_dir(self, version: str):
        """
        Create a directory relative symlink 'llama-box-default' in bin directory.
        This enables seamless version switching between multiple llama-box installations.
        """
        base_dir = self.third_party_bin_path / "llama-box"
        src_fold_name = get_llama_box_version_dir_name(version)
        dst_fold_name = "llama-box-default"
        src_dir = base_dir / src_fold_name
        dst_dir = base_dir / dst_fold_name

        if os.path.islink(dst_dir):
            current_target = os.readlink(dst_dir)
            if current_target == src_fold_name:
                logger.debug(
                    f"{dst_fold_name} already linked to {src_fold_name} in {base_dir}, skipping"
                )
                return
            else:
                os.remove(dst_dir)

        if self._os == "windows":
            if os.path.exists(dst_dir):
                shutil.rmtree(dst_dir)
            os.makedirs(dst_dir, exist_ok=True)
            for _, _, files in os.walk(src_dir):
                for file in files:
                    src_file = src_dir / file
                    dst_file = dst_dir / file
                    os.link(src_file, dst_file)
        else:
            target_dir_fd = os.open(base_dir, os.O_RDONLY)
            os.symlink(src_fold_name, dst_fold_name, dir_fd=target_dir_fd)
        logger.debug(f"Linked from {src_dir} to {dst_dir}")

    def _get_llama_box_platform_name(  # noqa C901
        self, version: str, disabled_dynamic_link: bool
    ) -> str:
        """
        Get the platform name for llama-box based on the OS, architecture, and device type.
        """

        # Get the toolkit based on the device type.
        device_toolkit_mapper = {
            platform.DeviceTypeEnum.CUDA.value: "cuda",
            platform.DeviceTypeEnum.NPU.value: "cann",
            platform.DeviceTypeEnum.MPS.value: "metal",
            platform.DeviceTypeEnum.ROCM.value: "hip",
            platform.DeviceTypeEnum.MUSA.value: "musa",
            platform.DeviceTypeEnum.DCU.value: "dtk",
        }
        if self._device in device_toolkit_mapper:
            toolkit = device_toolkit_mapper[self._device]
        elif self._arch == "amd64":
            toolkit = "avx2" if disabled_dynamic_link else "cpu"
        elif self._arch == "arm64":
            toolkit = "neon" if disabled_dynamic_link else "cpu"
        else:
            raise Exception(
                f"unsupported platform, os: {self._os}, arch: {self._arch}, device: {self._device}"
            )

        # Get the toolkit version based on the toolkit,
        # support fetching from environment variable or using default values.
        toolkit_version = ""
        if toolkit == "cuda":
            # Since v0.0.145, llama-box no longer supports CUDA 11.8.
            toolkit_version = "12.4"
            cuda_version = platform.get_cuda_version()
            match = re.match(r"(\d+)\.(\d+)", cuda_version)
            if match:
                major, minor = map(int, match.groups())
                if major == 11 and version <= "v0.0.144":
                    toolkit_version = "11.8"
                elif major == 12 and minor >= 8:
                    toolkit_version = "12.8"
        elif toolkit == "cann":
            # Since v0.0.169, llama-box supports CANN 8.2 by default,
            # Since v0.0.145, llama-box supports CANN 8.1 by default,
            # and supports CANN 8.0 only for backward compatibility.
            toolkit_version = "8.0"
            cann_version = platform.get_cann_version()
            match = re.match(r"(\d+)\.(\d+)", cann_version)
            if match:
                major, minor = map(int, match.groups())
                if major == 8 and minor >= 2 and version > "v0.0.168":
                    toolkit_version = "8.2"
                elif major == 8 and minor >= 1 and version > "v0.0.144":
                    toolkit_version = "8.1"
            # Currently, llama-box only supports release candidate version of CANN 8.1/8.2.
            if toolkit_version in ["8.1", "8.2"]:
                match = re.search(r"\.rc\d+", cann_version)
                if match:
                    rc = match.group(0)
                    if rc:
                        toolkit_version += rc
            cann_chip = platform.get_cann_chip()
            if cann_chip and "310p" == cann_chip:
                toolkit_version += "-310p"
        elif toolkit == "hip":
            toolkit_version = "6.2"
        elif toolkit == "musa":
            # Since v0.0.169, llama-box supports MUSA rc4.2,
            # Since v0.0.150, llama-box supports MUSA rc4.0,
            # and no longer supports MUSA rc3.1.
            toolkit_version = "rc3.1"
            if version > "v0.0.168":
                toolkit_version = "rc4.2"
            elif version > "v0.0.149":
                toolkit_version = "rc4.0"
        elif toolkit == "dtk":
            toolkit_version = "24.04"
            # Since v0.0.155, llama-box supports DTK 25.04,
            # and no longer supports DTK 24.04.
            if version > "v0.0.154":
                toolkit_version = "25.04"

        # The name conversation of llama-box is `${os}-${arch}-${toolkit}[-${toolkit_version}]`,
        # for example: linux-amd64-cuda-12.4, linux-arm64-cann-8.0.rc2-310p.
        segments = [
            self._os,
            self._arch,
            toolkit,
        ]
        if toolkit_version:
            segments.append(toolkit_version)

        return (
            f"llama-box-{'-'.join(segments)}"
            if disabled_dynamic_link
            else f"dl-llama-box-{'-'.join(segments)}"
        )

    def download_gguf_parser(self):
        version = BUILTIN_GGUF_PARSER_VERSION
        gguf_parser_dir = self.third_party_bin_path.joinpath("gguf-parser")
        os.makedirs(gguf_parser_dir, exist_ok=True)

        file_name = "gguf-parser"
        suffix = ""
        if self._os == "windows":
            suffix = ".exe"
            file_name += suffix
        target_file = gguf_parser_dir.joinpath(file_name)
        if (
            os.path.isfile(target_file)
            and self._current_tools_version.get(file_name) == version
        ):
            logger.debug(f"{file_name} already exists, skipping download")
            return

        platform_name = self._get_gguf_parser_platform_name()
        url_path = f"gpustack/gguf-parser-go/releases/download/{version}/gguf-parser-{platform_name}{suffix}"

        logger.info(f"Downloading gguf-parser-{platform_name} '{version}'")
        self._download_file(url_path, target_file)

        if self._os != "windows":
            st = os.stat(target_file)
            os.chmod(target_file, st.st_mode | stat.S_IEXEC)

        # Update versions.json
        self._update_versions_file(file_name, version)

    def _get_gguf_parser_platform_name(self) -> str:
        platform_name = ""
        if self._os == "darwin":
            platform_name = "darwin-universal"
        elif self._os == "linux" and self._arch == "amd64":
            platform_name = "linux-amd64"
        elif self._os == "linux" and self._arch == "arm64":
            platform_name = "linux-arm64"
        elif self._os == "windows" and self._arch == "amd64":
            platform_name = "windows-amd64"
        elif self._os == "windows" and self._arch == "arm64":
            platform_name = "windows-arm64"
        else:
            raise Exception(f"Unsupported platform: {self._os} {self._arch}")

        return platform_name

    def download_fastfetch(self):
        version = "2.25.0.1"
        fastfetch_dir = self.third_party_bin_path.joinpath("fastfetch")
        fastfetch_tmp_dir = fastfetch_dir.joinpath("tmp")

        platform_name = self._get_fastfetch_platform_name()

        file_name = "fastfetch"
        if self._os == "windows":
            file_name += ".exe"
        target_file = os.path.join(fastfetch_dir, file_name)
        if (
            os.path.isfile(target_file)
            and self._current_tools_version.get(file_name) == version
        ):
            logger.debug(f"{file_name} already exists, skipping download")
            return

        logger.info(f"Downloading fastfetch-{platform_name} '{version}'")

        tmp_file = os.path.join(fastfetch_tmp_dir, f"fastfetch-{platform_name}.zip")
        if os.path.exists(fastfetch_tmp_dir):
            shutil.rmtree(fastfetch_tmp_dir)
        os.makedirs(fastfetch_tmp_dir, exist_ok=True)

        url_path = f"gpustack/fastfetch/releases/download/{version}/fastfetch-{platform_name}.zip"

        self._download_file(url_path, tmp_file)
        self._extract_file(tmp_file, fastfetch_tmp_dir)

        extracted_fastfetch = fastfetch_tmp_dir.joinpath(
            f"fastfetch-{platform_name}",
            "usr",
            "bin",
            "fastfetch",
        )
        if self._os == "windows":
            extracted_fastfetch = fastfetch_tmp_dir.joinpath(
                "fastfetch.exe",
            )

        if os.path.exists(extracted_fastfetch):
            shutil.copy(extracted_fastfetch, target_file)
        else:
            raise Exception("failed to find fastfetch binary in extracted archive")

        if self._os != "windows":
            st = os.stat(target_file)
            os.chmod(target_file, st.st_mode | stat.S_IEXEC)

        # Clean up.
        if os.path.exists(fastfetch_tmp_dir):
            shutil.rmtree(fastfetch_tmp_dir)

        # Update versions.json
        self._update_versions_file(file_name, version)

    def _update_versions_file(self, tool_name: str, version: str):
        updated_versions = self._current_tools_version.copy()
        updated_versions[tool_name] = version

        try:
            with open(self.versions_file, 'w', encoding='utf-8') as file:
                json.dump(updated_versions, file, indent=4)
                self._current_tools_version[tool_name] = version
        except Exception as e:
            logger.error(f"Failed to update versions.json: {e}")

    def _get_fastfetch_platform_name(self) -> str:
        platform_name = ""
        if self._os == "darwin":
            platform_name = "macos-universal"
        elif self._os == "linux" and self._arch == "amd64":
            platform_name = "linux-amd64"
        elif self._os == "linux" and self._arch == "arm64":
            platform_name = "linux-aarch64"
        elif self._os == "windows":
            platform_name = "windows-amd64"
        else:
            raise Exception(f"unsupported platform: {self._os} {self._arch}")

        return platform_name

    def _download_file(
        self,
        url_path: str,
        target_path: str,
        base_url: str = None,
        headers: Optional[Dict[str, str]] = None,
    ):
        """Download a file from the URL to the target path."""
        if not base_url and not self._download_base_url:
            self._check_and_set_download_base_url()

        final_base_url = base_url or self._download_base_url
        url = f"{final_base_url}/{url_path}"

        max_retries = 5
        retries = 0
        while retries < max_retries:
            try:
                with requests.get(
                    url,
                    stream=True,
                    timeout=30,
                    headers=headers,
                ) as response:
                    response.raise_for_status()
                    with open(target_path, 'wb') as f:
                        for chunk in response.iter_content(chunk_size=8192):
                            f.write(chunk)
                break
            except Exception as e:
                retries += 1
                if retries >= max_retries:
                    raise Exception(f"Error downloading from {url}: {e}")
                else:
                    logger.debug(
                        f"Attempt {retries} failed: {e}. Retrying in 2 seconds..."
                    )
                    time.sleep(2)

    def _extract_file(self, file_path, target_dir):
        """Extract a file to the target directory."""
        try:
            with zipfile.ZipFile(file_path, 'r') as zip_ref:
                zip_ref.extractall(target_dir)
        except zipfile.BadZipFile as e:
            raise Exception(f"error extracting {file_path}: {e}")
        except Exception as e:
            raise Exception(f"error extracting {file_path}: {e}")

    def _install_ascend_mindie_run_pkg(  # noqa: C901
        self,
        run_package_path: str,
        target_dir: Path,
        version: str,
    ):
        """Install Ascend MindIE run package to the target directory."""

        pipx_path = shutil.which("pipx")
        if self._pipx_path:
            pipx_path = self._pipx_path

        if not pipx_path:
            raise Exception(
                "pipx is required to install versioned Ascend MindIE but not found in system PATH. "
                "Please install pipx first or provide the path to pipx using the server option `--pipx-path`. "
                "Alternatively, you can install Ascend MindIE manually."
            )

        pipx_local_venvs = self._get_pipx_local_venvs(pipx_path)
        if not pipx_local_venvs:
            raise Exception(
                "Failed to determine pipx local venvs. Ensure pipx is correctly installed."
            )

        # New installation will overwrite the original Python packages,
        # so we need to create a new virtual environment for the new installation.
        # Create a virtual environment to collect the new Python packages.
        venv_dir = Path(pipx_local_venvs).joinpath(f"mindie_{version}")
        try:
            subprocess.check_call(
                [sys.executable, "-m", "venv", "--system-site-packages", venv_dir],
            )
        except subprocess.CalledProcessError as e:
            raise Exception(
                f"Failed to create a virtual environment for Ascend MindIE installation: {e}"
            )
        venv_path = venv_dir.joinpath("bin", "activate")
        logger.info(
            f"Created virtual environment for Ascend MindIE installation: {venv_dir}"
        )

        # New installation will overwrite the original latest directory symlink,
        # so we need to recover the symlink if it exists after installation.
        # Check if the latest symlink exists and save the original latest version.
        original_latest = None
        latest_dir = target_dir.joinpath("mindie", "latest")
        if latest_dir.is_dir() and latest_dir.is_symlink():
            try:
                original_latest = latest_dir.readlink()
                logger.info(
                    f"Recorded latest symlink for original Ascend MindIE: {original_latest}"
                )
            except OSError as e:
                logger.warning(
                    f"Failed to read symlink for latest MindIE directory: {e}."
                )

        # Install
        command = (
            f"source {venv_path} "
            f"&& {run_package_path} --install --install-path={target_dir} --quiet"
        )
        try:
            # Make run package executable.
            st = os.stat(run_package_path)
            os.chmod(run_package_path, st.st_mode | stat.S_IEXEC)

            # Cheat MindIE installer run package with a fake ASCEND_HOME_PATH env.
            env = os.environ.copy()
            env["ASCEND_HOME_PATH"] = str(target_dir)

            # Run
            out = None
            if logger.isEnabledFor(logging.DEBUG):
                out = sys.stdout
            subprocess.check_call(
                command,
                shell=True,
                executable="/bin/bash",
                stdout=out,
                stderr=out,
                env=env,
                cwd=target_dir,
            )
            logger.info(f"Installed Ascend MindIE '{version}' to {target_dir}")

            # Post process
            # - inject the virtual environment activation script into set_env.sh.
            logger.info(
                "Injecting virtual environment activation into Ascend MindIE launch"
            )
            set_env_script = target_dir.joinpath(
                "mindie", version, "mindie-service", "set_env.sh"
            )
            # -- Enable set_env.sh writable permission
            st = os.stat(set_env_script)
            old_mode = st.st_mode
            new_mode = old_mode | stat.S_IWUSR
            os.chmod(set_env_script, new_mode)
            with open(set_env_script, 'a', encoding='utf-8') as f:
                f.write(f"\nsource {venv_path} || true\n")
            # -- Disable set_env.sh writable permission
            os.chmod(set_env_script, old_mode)
            logger.info(
                f"Injected virtual environment activation into Ascend MindIE launch: {set_env_script}"
            )
            # - recover the latest symlink if it exists.
            if original_latest:
                mindie_dir_fd = os.open(target_dir.joinpath("mindie"), os.O_RDONLY)
                os.remove("latest", dir_fd=mindie_dir_fd)
                os.symlink(
                    original_latest,
                    "latest",
                    dir_fd=mindie_dir_fd,
                    target_is_directory=True,
                )
                logger.info(
                    f"Recovered latest symlink to '{original_latest}' for Ascend MindIE"
                )

        except subprocess.CalledProcessError as e:
            raise Exception(f"Failed to install Ascend MindIE {command}: {e}")


def get_llama_box_command(
    base_path: Union[
        str,
        Path,
    ],
) -> Path:
    command = "llama-box"
    if platform.system() == "windows":
        command += ".exe"
    if isinstance(base_path, str):
        base_path = Path(base_path)
    return base_path.joinpath(command)


def get_llama_cpp_command(
    base_path: Union[
        str,
        Path,
    ],
) -> Path:
    command = "llama-server"
    if platform.system() == "windows":
        command += ".exe"
    if isinstance(base_path, str):
        base_path = Path(base_path)
    return base_path.joinpath(command)


def get_llama_cpp_package_name(version: str) -> str:
    return f"llama-cpp-cuda-{BUILTIN_LLAMA_CPP_CUDA_VERSION}-{version}-linux-x64"


def get_llama_cpp_version_dir_name(
    version: str,
    system: str = None,
    arch: str = None,
    device: str = None,
) -> str:
    system = system or platform.system()
    arch = arch or platform.arch()
    device = device or platform.device()
    device = f"-{device}" if device else ""
    return os.path.join(f"llama.cpp-{version}-{system}-{arch}{device}")


def get_llama_box_version_dir_name(
    version: str,
) -> str:
    system = platform.system()
    arch = platform.arch()
    device = platform.device()
    device = f'-{device}' if device else ''
    dir_name = os.path.join(f"llama-box-{version}-{system}-{arch}{device}")
    return dir_name


def is_disabled_dynamic_link(version: Optional[str]) -> Optional[bool]:
    if version is None:
        version = BUILTIN_LLAMA_BOX_VERSION

    # Support dynamic linking for llama-box after v0.0.157.
    if version < "v0.0.157":
        return True

    if _has_bundled_cuda_llama_box(version):
        return False

    return envs.get_gpustack_env_bool("DISABLE_DYNAMIC_LINK_LLAMA_BOX")


def _has_bundled_cuda_llama_box(version: str) -> bool:
    if (
        platform.system() != "linux"
        or platform.arch() != "amd64"
        or platform.device() != platform.DeviceTypeEnum.CUDA.value
    ):
        return False

    version_dir = get_llama_box_version_dir_name(version)
    command = get_llama_box_command(third_party_bin_path("llama-box", version_dir))
    if not command.is_file():
        return False

    versions_file = third_party_bin_path("versions.json")
    try:
        with open(versions_file, "r", encoding="utf-8") as file:
            versions = json.load(file)
    except (OSError, ValueError):
        return False

    return versions.get(version_dir) == version
