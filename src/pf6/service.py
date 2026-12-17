"""Small local serving boundary. No training, optimizer or downloads in a web request."""

from __future__ import annotations
import json
from hashlib import file_digest
from pf6.advice import Adviser
from settings import ROOT, lines
from snapshot import original_name

HOME = ROOT / "training"
SYNTHETIC = HOME / "datasets/P2/travel_inputs.jsonl"


def references():
    return {r["claim"]["ref"]: r for r in lines(SYNTHETIC)}


def find_probe():
    """Use a whole validation microbatch from the independent reload check. Never use test predictions to start."""
    reload = json.loads((HOME / "logs/dpo/reload.json").read_text("utf8"))
    cfg = json.loads((HOME / "logs/dpo/config.json").read_text("utf8"))
    candidates = reload["records"]
    if (
        len(candidates) != cfg["validation"]
        or not candidates
        or reload["mismatch_choices"]
        or not reload["changed_vs_base"]
        or reload["scope"] != "validation only"
    ):
        raise ValueError("独立重载记录不完整或未证明动作变化")

    def margin(s):
        return abs(s["logp_Y"] - s["logp_N"])

    idx = max(
        range(len(candidates)),
        key=lambda i: min(margin(candidates[i]["base"]), margin(candidates[i]["current"]))
        if candidates[i]["base"]["choice"] != candidates[i]["current"]["choice"]
        else -1,
    )
    n = cfg["score_batch"]
    subset = candidates[idx // n * n : idx // n * n + n]
    prompts = {x["id"]: x["prompt"] for x in lines(HOME / "datasets/P2/val.jsonl")}
    return [prompts[r["id"]] for r in subset], subset, reload["adapter_sha256"]


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify_release(path=None):
    """Validate files before the CUDA or model libraries are imported. Weights are never silently substituted."""
    path = HOME / "adapters/dpo" if path is None else path
    prompts, truth, expected = find_probe()
    summary = json.loads((HOME / "logs/dpo/summary.json").read_text("utf8"))
    if not (path / "adapter_model.safetensors").is_file():
        raise FileNotFoundError("未找到 dpo 适配器权重")
    if sha256(path / "adapter_model.safetensors") != expected or expected != summary["best"]["sha256"]:
        raise ValueError("适配器与独立重载记录不一致")
    if sha256(HOME / "datasets/P2/freeze.json") != summary["freeze_sha"]:
        raise ValueError("冻结清单已改变")
    conf = json.loads((path / "adapter_config.json").read_text("utf8"))
    src = summary["config"]
    if (
        src != json.loads((HOME / "configs/dpo.json").read_text("utf8"))
        or conf["base_model_name_or_path"] != src["base"]
        or conf["revision"] != src["revision"]
        or conf["r"] != src["rank"]
        or conf["lora_alpha"] != src["alpha"]
        or conf["lora_dropout"] != src["dropout"]
        or set(conf["target_modules"]) != set(src["targets"])
        or conf["peft_type"] != "LORA"
        or conf["task_type"] != "CAUSAL_LM"
        or not conf["inference_mode"]
    ):
        raise ValueError("适配器参数不符合正式训练配置")
    frozen = json.loads((HOME / "datasets/P2/freeze.json").read_text("utf8"))
    for file in (
        SYNTHETIC,
        HOME / "datasets/P2/val.jsonl",
        HOME / "configs/qwen3_files.json",
        ROOT / "src/pf6/messages.py",
    ):
        if sha256(file) != frozen["sha256"][original_name(file)]:
            raise ValueError("输入文件校验失败")
    return path, prompts, truth, expected, summary


def load_online():
    path, prompts, truth, expected, summary = verify_release()
    from pf6.engine import Scorer, MODEL_ID, REVISION, seed_all

    seed_all(261217)
    scorer = Scorer({"dpo": path})
    if scorer.adapters.get("dpo") != expected:
        raise ValueError("推理进程与发布适配器指纹不一致")
    predictions = {}
    for name, field in [("base", "base"), ("dpo", "current")]:
        predictions[name] = [x["choice"] for x in scorer.score(prompts, name)]
        if predictions[name] != [e[field]["choice"] for e in truth]:
            raise ValueError("验证批次动作无法复现")
    changed = sum(a != b for a, b in zip(predictions["base"], predictions["dpo"], strict=True))
    if not changed:
        raise ValueError("启动核查未发现已记录的权重效果")
    state = dict(
        loaded=True,
        model=MODEL_ID,
        revision=REVISION,
        adapter="dpo",
        sha256=expected,
        step=summary["best"]["step"],
        nf4=True,
        validation_probe=len(prompts),
        different=changed,
        validation_ids=[r["id"] for r in truth],
    )
    return {key: Adviser(scorer, name) for key, name in [("E4", "base"), ("E5", "dpo")]}, state


def unavailable(message):
    return dict(loaded=False, model="Qwen/Qwen3-1.7B", adapter=None, nf4=False, warning=message)
