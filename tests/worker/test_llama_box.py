from types import SimpleNamespace
import subprocess

import pytest
from pydantic import ValidationError

from gpustack.schemas.models import (
    BackendEnum,
    ModelCreate,
    SourceEnum,
    get_gguf_runtime,
)
from gpustack.utils.command import ensure_bool_parameter
from gpustack.worker import serve_manager
from gpustack.worker.backends.llama_box import (
    LlamaBoxServer,
    LlamaCppServer,
    normalize_llama_cpp_parameters,
    normalize_llama_cpp_load_mode,
    normalize_chat_template_path,
)
from gpustack.worker.tools_manager import (
    get_llama_cpp_package_name,
    get_llama_cpp_version_dir_name,
)


@pytest.mark.parametrize(
    "parameters, mode",
    [
        ([], "none"),
        (["--no-mmap"], "none"),
        (["--mmap"], "mmap"),
        (["--mlock"], "mlock"),
        (["--mmap", "--mlock"], "mmap+mlock"),
        (["--mlock", "--no-mmap"], "mlock"),
        (["--load-mode", "mmap", "--no-mmap"], "mmap"),
        (["--mmap", "--load-mode", "mlock"], "mlock"),
    ],
)
@pytest.mark.parametrize("modern", [True, False])
def test_llama_cpp_load_mode_conversion(parameters, mode, modern):
    got = normalize_llama_cpp_load_mode(parameters + ["--ctx-size", "4096"], modern)
    expected = (
        ["--load-mode", mode]
        if modern
        else {
            "none": ["--no-mmap"],
            "mmap": ["--mmap"],
            "mlock": ["--no-mmap", "--mlock"],
            "mmap+mlock": ["--mmap", "--mlock"],
        }[mode]
    )
    assert got == expected + ["--ctx-size", "4096"]


def test_llama_cpp_load_mode_unknown_on_old_engine():
    with pytest.raises(ValueError, match="不支持加载模式"):
        normalize_llama_cpp_load_mode(["--load-mode", "other"], False)


@pytest.mark.parametrize(
    "param",
    ["--chat-template-file=template.jinja", "--chat-template-file template.jinja"],
)
def test_chat_template_relative_to_model(tmp_path, param):
    template = tmp_path / "template.jinja"
    template.write_text("{{ messages }}", encoding="utf-8")
    params = normalize_llama_cpp_parameters([param])
    assert normalize_chat_template_path(params, str(tmp_path / "model.gguf")) == [
        "--chat-template-file",
        str(template),
    ]
    assert normalize_chat_template_path(
        ["--chat-template-file", str(template)], "/other/model"
    ) == ["--chat-template-file", str(template)]


def test_chat_template_missing_reports_chinese_error(tmp_path):
    with pytest.raises(ValueError, match="聊天模板文件无法读取"):
        normalize_chat_template_path(
            ["--chat-template-file", "missing"], str(tmp_path / "m.gguf")
        )


def test_help_probe_uses_runtime_environment(tmp_path):
    binary = tmp_path / "llama-server"
    binary.write_text(
        '#!/bin/sh\n[ "$LD_LIBRARY_PATH" = "$PWD:libs" ] && echo "--load-mode MODE"\n',
        encoding="utf-8",
    )
    binary.chmod(0o755)
    assert LlamaCppServer._supports_llama_cpp_load_mode(
        binary, {"LD_LIBRARY_PATH": f"{tmp_path}:libs"}, str(tmp_path)
    )
    assert not LlamaCppServer._supports_llama_cpp_load_mode(
        binary, {"LD_LIBRARY_PATH": "other"}, str(tmp_path)
    )


def test_help_probe_timeout_falls_back(monkeypatch, tmp_path):
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], kwargs["timeout"])

    monkeypatch.setattr("gpustack.worker.backends.llama_box.subprocess.run", timeout)
    assert not LlamaCppServer._supports_llama_cpp_load_mode(
        tmp_path / "server", {}, str(tmp_path)
    )


def test_llama_cpp_command_selection(tmp_path, monkeypatch):
    root = tmp_path / "tools"
    root.mkdir()
    monkeypatch.setenv("GPUSTACK_THIRD_PARTY_BIN", str(root))
    monkeypatch.setattr(
        "gpustack.worker.backends.llama_box.platform.system", lambda: "linux"
    )
    monkeypatch.setattr(
        "gpustack.worker.backends.llama_box.platform.arch", lambda: "amd64"
    )
    monkeypatch.setattr(
        "gpustack.worker.backends.llama_box.platform.device", lambda: "cuda"
    )
    path_binary = tmp_path / "path-server"
    path_binary.touch()
    monkeypatch.setattr(
        "gpustack.worker.backends.llama_box.shutil.which", lambda _: str(path_binary)
    )
    server = object.__new__(LlamaCppServer)
    server._model = SimpleNamespace(
        env={}, backend=BackendEnum.LLAMA_CPP, backend_version=None
    )
    server._config = SimpleNamespace(
        tools_download_base_url=None, data_dir=None, bin_dir=None, pipx_path=None
    )
    assert server._get_llama_cpp_command_path() == path_binary
    builtin = root / "llama.cpp" / "llama.cpp-b13146-linux-amd64-cuda" / "llama-server"
    builtin.parent.mkdir(parents=True)
    builtin.touch()
    (root / "llama.cpp.lock").write_text('LLAMA_CPP_VERSION="b13146"\n')
    assert server._get_llama_cpp_command_path() == builtin
    server._model.env = {"GPUSTACK_LLAMA_CPP_SERVER_PATH": str(path_binary)}
    server._model.backend_version = "b9999"
    assert server._get_llama_cpp_command_path() == path_binary
    server._model.env = {}
    monkeypatch.setattr(
        "gpustack.worker.tools_manager.ToolsManager._download_llama_cpp",
        lambda *args: (_ for _ in ()).throw(RuntimeError("下载指定版本")),
    )
    with pytest.raises(RuntimeError, match="下载指定版本"):
        server._get_llama_cpp_command_path()


def test_ensure_bool_parameter_adds_default_metrics_flag():
    arguments = ["--host", "0.0.0.0"]

    got = ensure_bool_parameter(arguments, "metrics")

    assert got == ["--host", "0.0.0.0", "--metrics"]
    assert arguments == ["--host", "0.0.0.0"]


def test_ensure_bool_parameter_does_not_duplicate_user_metrics_flag():
    arguments = ["--host", "0.0.0.0", "--metrics"]

    got = ensure_bool_parameter(arguments, "metrics")

    assert got is arguments


def test_ensure_bool_parameter_respects_existing_metrics_parameter():
    arguments = ["--host", "0.0.0.0"]

    got = ensure_bool_parameter(
        arguments,
        "metrics",
        existing_parameters=["--metrics"],
    )

    assert got is arguments


def test_ensure_bool_parameter_respects_existing_metrics_equals_parameter():
    arguments = ["--host", "0.0.0.0"]

    got = ensure_bool_parameter(
        arguments,
        "metrics",
        existing_parameters=["--metrics=true"],
    )

    assert got is arguments


def test_get_gguf_runtime_defaults_to_llama_box():
    assert (
        get_gguf_runtime(SimpleNamespace(env=None, backend_parameters=None))
        == "llama-box"
    )


def test_get_gguf_runtime_prefers_env():
    assert (
        get_gguf_runtime(
            SimpleNamespace(
                env={"GPUSTACK_GGUF_RUNTIME": "llama.cpp"},
                backend_parameters=["--gpustack-runtime=llama-box"],
            )
        )
        == "llama.cpp"
    )


def test_get_gguf_runtime_reads_backend_parameter():
    assert (
        get_gguf_runtime(
            SimpleNamespace(env={}, backend_parameters=["--gpustack-runtime=llama.cpp"])
        )
        == "llama.cpp"
    )


def test_get_gguf_runtime_uses_llama_cpp_backend():
    assert (
        get_gguf_runtime(
            SimpleNamespace(
                backend=BackendEnum.LLAMA_CPP,
                env=None,
                backend_parameters=None,
            )
        )
        == "llama.cpp"
    )


def test_get_gguf_runtime_uses_llama_cpp_backend_string():
    assert (
        get_gguf_runtime(
            SimpleNamespace(
                backend="llama.cpp",
                env=None,
                backend_parameters=None,
            )
        )
        == "llama.cpp"
    )


def test_llama_cpp_runtime_defaults_distributed_inference_to_false():
    model = ModelCreate(
        name="qwen-gguf",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="unsloth/Qwen-GGUF",
        huggingface_filename="qwen.gguf",
        backend=BackendEnum.LLAMA_BOX,
        env={"GPUSTACK_GGUF_RUNTIME": "llama.cpp"},
    )

    assert model.distributed_inference_across_workers is False


def test_llama_cpp_backend_defaults_distributed_inference_to_false():
    model = ModelCreate(
        name="qwen-gguf",
        source=SourceEnum.HUGGING_FACE,
        huggingface_repo_id="unsloth/Qwen-GGUF",
        huggingface_filename="qwen.gguf",
        backend=BackendEnum.LLAMA_CPP,
    )

    assert model.cpu_offloading is True
    assert model.distributed_inference_across_workers is False


def test_llama_cpp_runtime_rejects_distributed_inference():
    with pytest.raises(
        ValidationError,
        match=(
            "Distributed inference across workers is not supported "
            "for the llama.cpp backend"
        ),
    ):
        ModelCreate(
            name="qwen-gguf",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="unsloth/Qwen-GGUF",
            huggingface_filename="qwen.gguf",
            backend=BackendEnum.LLAMA_BOX,
            env={"GPUSTACK_GGUF_RUNTIME": "llama.cpp"},
            distributed_inference_across_workers=True,
        )


def test_llama_cpp_backend_rejects_distributed_inference():
    with pytest.raises(
        ValidationError,
        match=(
            "Distributed inference across workers is not supported "
            "for the llama.cpp backend"
        ),
    ):
        ModelCreate(
            name="qwen-gguf",
            source=SourceEnum.HUGGING_FACE,
            huggingface_repo_id="unsloth/Qwen-GGUF",
            huggingface_filename="qwen.gguf",
            backend=BackendEnum.LLAMA_CPP,
            distributed_inference_across_workers=True,
        )


def test_normalize_llama_cpp_parameters_preserves_metrics_flag():
    got = normalize_llama_cpp_parameters(
        [
            "--gpustack-runtime=llama.cpp",
            "--ctx-size=16384",
            "--rpc",
            "10.0.0.1:40064",
            "--images",
            "--mmproj",
            "mmproj.gguf",
            "--metrics",
        ]
    )

    assert got == ["--ctx-size", "16384", "--mmproj", "mmproj.gguf", "--metrics"]


def test_llama_cpp_arguments_enable_metrics_by_default():
    server = object.__new__(LlamaCppServer)
    server._model = SimpleNamespace(
        name="qwen-gguf",
        backend_parameters=[],
    )
    server._model_instance = SimpleNamespace(
        port=18080,
        computed_resource_claim=None,
        gpu_indexes=None,
    )
    server._model_path = "/models/qwen.gguf"

    got = server._build_llama_cpp_arguments()

    assert got.count("--metrics") == 1


def test_llama_cpp_arguments_apply_user_mode_and_template(tmp_path):
    server = object.__new__(LlamaCppServer)
    template = tmp_path / "chat.jinja"
    template.write_text("template", encoding="utf-8")
    server._model = SimpleNamespace(
        name="model",
        backend_parameters=[
            "--load-mode=mmap+mlock",
            "--no-mmap",
            "--chat-template-file=chat.jinja",
        ],
    )
    server._model_instance = SimpleNamespace(
        port=1, computed_resource_claim=None, gpu_indexes=None
    )
    server._model_path = str(tmp_path / "model.gguf")
    modern = server._build_llama_cpp_arguments(True)
    legacy = server._build_llama_cpp_arguments()
    assert modern[modern.index("--load-mode") + 1] == "mmap+mlock"
    assert "--no-mmap" not in modern
    assert "--load-mode" not in legacy
    assert "--mmap" in legacy and "--mlock" in legacy
    assert modern[modern.index("--chat-template-file") + 1] == str(template)


def test_normalize_llama_cpp_parameters_preserves_regular_runtime_flag():
    got = normalize_llama_cpp_parameters(
        [
            "--runtime",
            "some-llama-cpp-value",
        ]
    )

    assert got == ["--runtime", "some-llama-cpp-value"]


def test_get_llama_cpp_package_name_matches_uploaded_artifact():
    assert (
        get_llama_cpp_package_name("b8322") == "llama-cpp-cuda-13.0.3-b8322-linux-x64"
    )


def test_get_llama_cpp_version_dir_name():
    assert (
        get_llama_cpp_version_dir_name("b8322", "linux", "amd64", "cuda")
        == "llama.cpp-b8322-linux-amd64-cuda"
    )


def test_llama_cpp_runtime_rejects_model_level_distributed_inference():
    server = object.__new__(LlamaBoxServer)
    server._model = SimpleNamespace(distributed_inference_across_workers=True)
    server._model_instance = SimpleNamespace(distributed_servers=None)

    with pytest.raises(
        RuntimeError,
        match="does not support distributed inference across workers",
    ):
        server._ensure_llama_cpp_supported()


def test_llama_box_health_check_falls_back_to_v1_models(monkeypatch):
    requested_urls = []

    class Response:
        def __init__(self, status_code):
            self.status_code = status_code

    def fake_get(url, timeout):
        requested_urls.append(url)
        if url.endswith("/health"):
            return Response(404)
        return Response(200)

    monkeypatch.setattr(serve_manager.requests, "get", fake_get)

    assert (
        serve_manager.is_ready(
            BackendEnum.LLAMA_BOX,
            SimpleNamespace(port=18080, worker_ip="10.0.0.10"),
        )
        is True
    )
    assert requested_urls == [
        "http://127.0.0.1:18080/health",
        "http://127.0.0.1:18080/v1/models",
    ]


def test_llama_box_health_check_falls_back_after_health_exception(monkeypatch):
    requested_urls = []

    class Response:
        status_code = 200

    def fake_get(url, timeout):
        requested_urls.append(url)
        if url.endswith("/health"):
            raise RuntimeError("health endpoint failed")
        return Response()

    monkeypatch.setattr(serve_manager.requests, "get", fake_get)

    assert (
        serve_manager.is_ready(
            BackendEnum.LLAMA_BOX,
            SimpleNamespace(port=18080, worker_ip="10.0.0.10"),
        )
        is True
    )
    assert requested_urls == [
        "http://127.0.0.1:18080/health",
        "http://127.0.0.1:18080/v1/models",
    ]


def test_llama_cpp_health_check_uses_gguf_fallback(monkeypatch):
    requested_urls = []

    class Response:
        def __init__(self, status_code):
            self.status_code = status_code

    def fake_get(url, timeout):
        requested_urls.append(url)
        if url.endswith("/health"):
            return Response(404)
        return Response(200)

    monkeypatch.setattr(serve_manager.requests, "get", fake_get)

    assert (
        serve_manager.is_ready(
            BackendEnum.LLAMA_CPP,
            SimpleNamespace(port=18080, worker_ip="10.0.0.10"),
        )
        is True
    )
    assert requested_urls == [
        "http://127.0.0.1:18080/health",
        "http://127.0.0.1:18080/v1/models",
    ]


@pytest.mark.parametrize(
    "parameters",
    [
        ["--chat-template-file", "chat templates/custom=template.jinja"],
        ["--chat-template-file=chat templates/custom=template.jinja"],
    ],
)
def test_template_path_survives_full_parameter_normalization(tmp_path, parameters):
    template = tmp_path / "chat templates/custom=template.jinja"
    template.parent.mkdir()
    template.write_text("template")
    normalized = normalize_llama_cpp_parameters(parameters)
    got = normalize_chat_template_path(normalized, str(tmp_path / "model.gguf"))
    assert got == ["--chat-template-file", str(template)]


def test_template_relative_path_uses_model_snapshot_not_blob_directory(tmp_path):
    snapshot = tmp_path / "snapshot"
    blobs = tmp_path / "blobs"
    snapshot.mkdir()
    blobs.mkdir()
    (blobs / "weights").touch()
    (snapshot / "model.gguf").symlink_to(blobs / "weights")
    template = snapshot / "chat.jinja"
    template.write_text("template")
    got = normalize_chat_template_path(
        ["--chat-template-file", "chat.jinja"], str(snapshot / "model.gguf")
    )
    assert got == ["--chat-template-file", str(template)]
