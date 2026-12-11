from tenacity import retry, stop_after_attempt, wait_fixed
from unittest.mock import patch
from gpustack.utils import hub
from gpustack.utils.hub import (
    FileEntry,
    get_hugging_face_model_min_gguf_path,
    get_model_scope_model_min_gguf_path,
    get_model_weight_size,
    filter_filename,
    match_file_and_calculate_size,
    match_model_scope_file_paths,
)
from gpustack.schemas.models import (
    Model,
    SourceEnum,
)


def test_get_hub_model_weight_size():
    model_to_weight_sizes = [
        (
            Model(
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="Qwen/Qwen2-0.5B-Instruct",
            ),
            988_097_824,
        ),
        (
            Model(
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="Qwen/Qwen2-VL-7B-Instruct",
            ),
            16_582_831_200,
        ),
        (
            Model(
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4",
            ),
            41_621_048_632,
        ),
        (
            Model(
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="unsloth/Llama-3.3-70B-Instruct-bnb-4bit",
            ),
            39_518_238_055,
        ),
        (
            Model(
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="deepseek-ai/DeepSeek-R1",
            ),
            688_586_727_753,
        ),
        (
            Model(
                source=SourceEnum.HUGGING_FACE,
                huggingface_repo_id="Systran/faster-whisper-large-v3",
            ),
            3_087_284_237,
        ),
        (
            Model(
                source=SourceEnum.MODEL_SCOPE,
                model_scope_model_id="Qwen/Qwen2-0.5B-Instruct",
            ),
            988_097_824,
        ),
        (
            Model(
                source=SourceEnum.MODEL_SCOPE,
                model_scope_model_id="Qwen/Qwen2-VL-7B-Instruct",
            ),
            16_582_831_200,
        ),
        (
            Model(
                source=SourceEnum.MODEL_SCOPE,
                model_scope_model_id="Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4",
            ),
            41_621_048_632,
        ),
        (
            Model(
                source=SourceEnum.MODEL_SCOPE,
                model_scope_model_id="unsloth/Llama-3.3-70B-Instruct-bnb-4bit",
            ),
            39_518_238_055,
        ),
        (
            Model(
                source=SourceEnum.MODEL_SCOPE,
                model_scope_model_id="deepseek-ai/DeepSeek-R1",
            ),
            688_586_727_753,
        ),
        (
            Model(
                source=SourceEnum.MODEL_SCOPE,
                model_scope_model_id="gpustack/faster-whisper-large-v3",
            ),
            3_087_284_237,
        ),
        (
            Model(
                source=SourceEnum.MODEL_SCOPE,
                model_scope_model_id="gpustack/CosyVoice2-0.5B",
            ),
            2_557_256_546,
            # The CosyVoice2-0.5B repository contains a subdirectory named CosyVoice-BlankEN,
            # which is optional and should be excluded from weight calculations.
        ),
    ]

    for model, expected_weight_size in model_to_weight_sizes:
        computed = get_hub_model_weight_size_with_retry(model)
        assert (
            computed == expected_weight_size
        ), f"weight_size mismatch for {model}, computed: {computed}, expected: {expected_weight_size}"


@retry(stop=stop_after_attempt(3), wait=wait_fixed(2))
def get_hub_model_weight_size_with_retry(model: Model) -> int:
    return get_model_weight_size(model)


def test_get_model_weight_size_can_include_nested_diffusers_weights():
    model = Model(
        source=SourceEnum.MODEL_SCOPE,
        model_scope_model_id="Qwen/Qwen-Image-2512",
    )
    files = [
        {"name": "model.safetensors", "size": 10},
        {"name": "transformer/diffusion_pytorch_model.safetensors", "size": 20},
        {"name": "text_encoder/model.safetensors", "size": 30},
        {"name": "README.md", "size": 40},
    ]

    def fake_list_repo(*args, **kwargs):
        if kwargs.get("root_dir_only"):
            return [file for file in files if "/" not in file["name"]]
        return files

    with patch.object(hub, "list_repo", side_effect=fake_list_repo) as list_repo:
        assert get_model_weight_size(model) == 10
        list_repo.assert_called_once_with(
            "Qwen/Qwen-Image-2512",
            SourceEnum.MODEL_SCOPE,
            token=None,
            root_dir_only=True,
        )

    with patch.object(hub, "list_repo", side_effect=fake_list_repo) as list_repo:
        assert get_model_weight_size(model, recursive=True) == 60
        list_repo.assert_called_once_with(
            "Qwen/Qwen-Image-2512",
            SourceEnum.MODEL_SCOPE,
            token=None,
            root_dir_only=False,
        )

    with patch.object(hub, "list_repo", side_effect=fake_list_repo):
        assert (
            get_model_weight_size(
                model,
                recursive=True,
                file_name_prefixes=("transformer/", "vae/"),
            )
            == 20
        )


def test_get_hf_min_gguf_file():
    model_to_gguf_file_path = [
        (
            "Qwen/Qwen2-0.5B-Instruct-GGUF",
            "qwen2-0_5b-instruct-q2_k.gguf",
        ),
        (
            "bartowski/Qwen2-VL-7B-Instruct-GGUF",
            "Qwen2-VL-7B-Instruct-IQ2_M.gguf",
        ),
        (
            "Qwen/Qwen2.5-72B-Instruct-GGUF",
            "qwen2.5-72b-instruct-q2_k-00001-of-00007.gguf",
        ),
        (
            "unsloth/Llama-3.3-70B-Instruct-GGUF",
            "Llama-3.3-70B-Instruct-UD-IQ1_M.gguf",
        ),
        (
            "unsloth/DeepSeek-R1-GGUF",
            "DeepSeek-R1-UD-IQ1_M/DeepSeek-R1-UD-IQ1_M-00001-of-00004.gguf",
        ),
    ]

    for model, expected_file_path in model_to_gguf_file_path:
        got = get_hugging_face_model_min_gguf_path(model)
        assert (
            got == expected_file_path
        ), f"min GGUF file path mismatch for huggingface model {model}, got: {got}, expected: {expected_file_path}"


def test_get_ms_min_gguf_file():
    model_to_gguf_file_path = [
        (
            "Qwen/Qwen2-0.5B-Instruct-GGUF",
            "qwen2-0_5b-instruct-q2_k.gguf",
        ),
        (
            "bartowski/Qwen2-VL-7B-Instruct-GGUF",
            "Qwen2-VL-7B-Instruct-IQ2_M.gguf",
        ),
        (
            "Qwen/Qwen2.5-72B-Instruct-GGUF",
            "qwen2.5-72b-instruct-q2_k-00001-of-00007.gguf",
        ),
        (
            "unsloth/Llama-3.3-70B-Instruct-GGUF",
            "Llama-3.3-70B-Instruct-UD-IQ1_M.gguf",
        ),
        (
            "unsloth/DeepSeek-R1-GGUF",
            "DeepSeek-R1-UD-IQ1_M/DeepSeek-R1-UD-IQ1_M-00001-of-00004.gguf",
        ),
    ]

    for model, expected_file_path in model_to_gguf_file_path:
        got = get_model_scope_model_min_gguf_path(model)
        assert (
            got == expected_file_path
        ), f"min GGUF file path mismatch for modelscope model {model}, got: {got}, expected: {expected_file_path}"


def test_match_model_scope_file_paths_does_not_pass_root(monkeypatch):
    class MockHubApi:
        def get_model_files(self, model_id, **kwargs):
            assert model_id == "unsloth/Qwen3.6-35B-A3B-GGUF"
            assert kwargs == {"recursive": True}
            return [
                {"Path": "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf"},
                {"Path": "Qwen3.6-35B-A3B-mmproj-f32.gguf"},
            ]

    monkeypatch.setattr(hub, "HubApi", MockHubApi)

    got = match_model_scope_file_paths(
        "unsloth/Qwen3.6-35B-A3B-GGUF",
        "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
        "*mmproj*.gguf",
    )

    assert got == [
        "Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf",
        "Qwen3.6-35B-A3B-mmproj-f32.gguf",
    ]


def test_match_model_scope_file_paths_filters_extra_file_to_same_root(monkeypatch):
    class MockHubApi:
        def get_model_files(self, model_id, **kwargs):
            assert kwargs == {"recursive": True}
            return [
                {"Path": "Q4/model.gguf"},
                {"Path": "Q4/mmproj-f16.gguf"},
                {"Path": "Q8/model.gguf"},
                {"Path": "Q8/mmproj-f32.gguf"},
            ]

    monkeypatch.setattr(hub, "HubApi", MockHubApi)

    got = match_model_scope_file_paths(
        "example/repo",
        "Q4/model.gguf",
        "*mmproj*.gguf",
    )

    assert got == [
        "Q4/model.gguf",
        "Q4/mmproj-f16.gguf",
    ]


def test_nested_modelscope_file_name_matches_and_keeps_mmproj_in_same_directory(
    monkeypatch,
):
    class MockHubApi:
        def get_model_files(self, model_id, **kwargs):
            assert kwargs == {"recursive": True}
            return [
                {"Path": "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017.gguf"},
                {"Path": "UD-Q4_K_XL/mmproj-model-f16.gguf"},
                {"Path": "UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017.gguf"},
                {"Path": "UD-Q8_K_XL/mmproj-model-f32.gguf"},
            ]

    monkeypatch.setattr(hub, "HubApi", MockHubApi)

    got = match_model_scope_file_paths(
        "unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        "DeepSeek-V4.1-Flash-1017.gguf",
        "*mmproj*.gguf",
    )

    assert got == [
        "UD-Q4_K_XL/DeepSeek-V4.1-Flash-1017.gguf",
        "UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017.gguf",
        "UD-Q4_K_XL/mmproj-model-f16.gguf",
    ]


def test_filter_filename_matches_nested_file_by_name():
    assert filter_filename(
        "model.gguf",
        [
            "model.gguf",
            "UD-Q8_K_XL/model.gguf",
            "foo/bar/model.gguf",
            "UD-Q8_K_XL/other.gguf",
        ],
    ) == ["UD-Q8_K_XL/model.gguf", "foo/bar/model.gguf", "model.gguf"]


def test_prefer_same_parent_paths_does_not_cross_bind_extra_file():
    assert hub.prefer_same_parent_paths(
        ["UD-Q4_K_XL/model.gguf"],
        ["UD-Q8_K_XL/mmproj-model-f32.gguf"],
    ) == []


def test_match_file_and_calculate_size_matches_nested_modelscope_files():
    model = Model(
        name="nested-gguf",
        source=SourceEnum.MODEL_SCOPE,
        model_scope_model_id="unsloth/DeepSeek-V4.1-Flash-1017-GGUF",
        model_scope_file_path="DeepSeek-V4.1-Flash-1017.gguf",
        backend="llama-box",
    )
    size, paths = hub.match_file_and_calculate_size(
        [
            FileEntry("UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017.gguf", 10),
            FileEntry("UD-Q8_K_XL/mmproj-model-f32.gguf", 3),
            FileEntry("UD-Q4_K_XL/mmproj-model-f16.gguf", 7),
        ],
        model,
        "/cache",
    )

    assert size == 13
    assert paths == [
        "/cache/model_scope/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/UD-Q8_K_XL/DeepSeek-V4.1-Flash-1017.gguf",
        "/cache/model_scope/unsloth/DeepSeek-V4.1-Flash-1017-GGUF/UD-Q8_K_XL/mmproj-model-f32.gguf",
    ]
