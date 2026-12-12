import asyncio
from types import SimpleNamespace

from gpustack.scheduler import calculator
from gpustack.schemas.models import Model, SourceEnum


def _model():
    return Model(
        name="nested-gguf",
        source=SourceEnum.MODEL_SCOPE,
        model_scope_model_id="unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        model_scope_file_path="DeepSeek-V4.1-Flash-1017.gguf",
        backend="llama-box",
    )


def test_model_scope_mmproj_file_path_uses_model_directory(monkeypatch):
    def fake_match(model_id, file_path, extra_file_path=None):
        if file_path == "DeepSeek-V4.1-Flash-1017.gguf":
            return [
                "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017.gguf",
                "UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017.gguf",
            ]
        return [
            "UD-Q4_K_XL/mmproj-model-f16.gguf",
            "UD-Q8_K_XL/mmproj-model-f32.gguf",
        ]

    monkeypatch.setattr(calculator, "match_model_scope_file_paths", fake_match)

    assert calculator.model_scope_mmproj_file_path(_model()) == (
        "UD-Q4_K_XL/mmproj-model-f16.gguf"
    )


def test_gguf_parser_modelscope_args_keep_model_and_mmproj_directory(monkeypatch):
    monkeypatch.setattr(
        calculator,
        "get_global_config",
        lambda: SimpleNamespace(huggingface_token=None),
    )
    monkeypatch.setattr(
        calculator,
        "list_repo",
        lambda *args, **kwargs: [
            {"name": "UD-Q8_K_XL/model.gguf"},
            {"name": "UD-Q8_K_XL/mmproj-model-f32.gguf"},
            {"name": "UD-Q4_K_XL/mmproj-model-f16.gguf"},
        ],
    )

    model = _model()
    model.model_scope_file_path = "model.gguf"
    args = asyncio.run(calculator._gguf_parser_command_args_from_source(model))

    assert args == [
        "--ms-repo",
        "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        "--ms-file",
        "UD-Q8_K_XL/model.gguf",
        "--ms-mmproj-file",
        "UD-Q8_K_XL/mmproj-model-f32.gguf",
    ]


def test_gguf_parser_full_offload_uses_parser_auto_value(monkeypatch):
    monkeypatch.setattr(calculator, "third_party_bin_path", lambda *args: "/gguf-parser")
    monkeypatch.setattr(
        calculator,
        "_gguf_parser_command_args_from_source",
        lambda *args, **kwargs: asyncio.sleep(0, result=["--path", "/model.gguf"]),
    )

    command = asyncio.run(calculator._gguf_parser_command(_model()))

    assert command[command.index("--gpu-layers") + 1] == "-2"
