"""Ensure alternate runs cannot silently change objective or installation. No model inference."""

import sys
import shutil
import json
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training/evaluation"))
import common


def test_named_experiment_must_use_target_config(monkeypatch, tmp_path):
    base = common.TRAIN
    if not (base / "logs/dpo/reload.json").is_file():
        pytest.skip("本副本尚无已发布的主训练结果")
    assert common.adapter("dpo", "dpo").name == "dpo"
    with pytest.raises(ValueError, match="配置"):
        common.adapter("dpo", "sft")
    (tmp_path / "logs/rerun").mkdir(parents=True)
    (tmp_path / "configs").mkdir()
    for f in ["config", "spec", "summary", "reload"]:
        shutil.copyfile(base / "logs/dpo" / (f + ".json"), tmp_path / "logs/rerun" / (f + ".json"))
    shutil.copyfile(base / "configs/dpo.json", tmp_path / "configs/dpo.json")
    target = tmp_path / "adapters/rerun"
    shutil.copytree(base / "adapters/dpo", target)
    monkeypatch.setattr(common, "TRAIN", tmp_path)
    assert common.adapter("rerun", "dpo") == target
    config = target / "adapter_config.json"
    params = json.loads(config.read_text("utf8"))
    params["lora_alpha"] *= 2
    config.write_text(json.dumps(params), encoding="utf8")
    with pytest.raises(ValueError, match="参数"):
        common.adapter("rerun", "dpo")


@pytest.mark.parametrize("name", ["../dpo", "/", "a/other", "X:\\data", "dpo\n", "x" * 53])
def test_run_name_never_selects_any_path(name):
    with pytest.raises(ValueError):
        common.checked(name)
