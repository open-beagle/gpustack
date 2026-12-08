import fnmatch
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest

from gpustack.schemas.models import Model, SourceEnum
from gpustack.utils import hub


@pytest.fixture
def config_environment(monkeypatch, tmp_path):
    snapshot = Mock(return_value=str(tmp_path / "snapshot"))
    module = ModuleType("modelscope.hub.snapshot_download")
    module.snapshot_download = snapshot
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(
        hub, "get_global_config", lambda: SimpleNamespace(cache_dir=str(tmp_path))
    )
    config = Mock(return_value=SimpleNamespace(model_type="qwen3_5"))
    monkeypatch.setattr("transformers.AutoConfig.from_pretrained", config)
    model = Model(
        source=SourceEnum.MODEL_SCOPE,
        model_scope_model_id="iluvatar-corex/Qwen3.8-27B-W8A8",
    )
    return model, snapshot, config, tmp_path


def test_remote_config_only_downloads_configuration_files(config_environment):
    model, snapshot, config, root = config_environment
    hub.get_pretrained_config(model)
    kwargs = snapshot.call_args.kwargs
    assert kwargs["cache_dir"] == str(root / "model_scope")
    patterns = kwargs["allow_file_pattern"]
    assert any(fnmatch.fnmatch("config.json", pattern) for pattern in patterns)
    for name in ["tokenizer.json", "vocab.json", "model.safetensors.index.json"]:
        assert not any(fnmatch.fnmatch(name, pattern) for pattern in patterns)
    config.assert_called_once_with(
        snapshot.return_value, trust_remote_code=False, local_files_only=True
    )


def test_complete_local_config_avoids_network(config_environment):
    model, snapshot, config, root = config_environment
    repo = root / "model_scope" / model.model_scope_model_id
    repo.mkdir(parents=True)
    (repo / "config.json").write_text('{"model_type":"qwen3_5"}')
    hub.get_pretrained_config(model)
    snapshot.assert_not_called()
    config.assert_called_once_with(
        str(repo), trust_remote_code=False, local_files_only=True
    )


def test_incomplete_local_directory_does_not_prevent_config_download(
    config_environment,
):
    model, snapshot, config, root = config_environment
    (root / "model_scope" / model.model_scope_model_id).mkdir(parents=True)
    hub.get_pretrained_config(model)
    snapshot.assert_called_once()
    assert config.call_args.args[0] == snapshot.return_value


def test_qwen38_architecture_is_recognized_by_scheduler():
    from gpustack.scheduler.scheduler import detect_model_type
    from gpustack.schemas.models import CategoryEnum

    assert detect_model_type(["Qwen3_5ForConditionalGeneration"]) == CategoryEnum.LLM
