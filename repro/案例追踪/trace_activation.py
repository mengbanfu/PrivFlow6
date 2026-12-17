"""One additional, local, post-run forward pass per arm, for an explicitly synthetic C5 example.
--check is CPU only. It recomputes the eight-coordinate LoRA branch using published FP32 tensors.
No labels, optimization, edits to formal outputs, or fits to the observed action.
"""

from __future__ import annotations
from datetime import datetime, timezone
from pathlib import Path
import argparse, hashlib, json, math, struct, sys, re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
T = ROOT / "04_模型训练"
OUT = ROOT / "05_实验结果与图表"
REFERENCE = "CUSTOM-6000"
SOURCE = OUT / "travel/formal"
TARGET = T / "adapters/dpo/adapter_model.safetensors"
DATA = T / "datasets/P2/travel_inputs.jsonl"
sys.path.insert(0, str(T / "evaluation"))


def read(p):
    return json.loads(p.read_text("utf8"))


def rows(p):
    with p.open(encoding="utf8") as f:
        for row in f:
            yield json.loads(row)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def digest(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def inputs():
    status = read(SOURCE / "completed.json")
    path = SOURCE / "traces.jsonl"
    assert sha(path) == status["files"]["traces.jsonl"] and status["cases"] == 144
    case = next(x for x in rows(DATA) if x["claim"]["ref"] == REFERENCE)
    trials = {r["arm"]: r for r in rows(path) if r["ref"] == REFERENCE}
    assert set(trials) == {"E4", "E5", "PF"}
    assert all(x["input_sha256"] == digest(case) for x in trials.values())
    selected = {k: next(e for e in trials[k]["advice"] if e["channel"] == "C5") for k in ("E4", "E5")}
    assert selected["E4"]["prompt_sha256"] == selected["E5"]["prompt_sha256"]
    assert selected["E5"]["adapter_sha256"] == sha(TARGET)
    return case, trials, selected


def bf16(x):
    """Round FP32 to nearest, ties to even, without a torch installation."""
    u = struct.unpack("<I", struct.pack("<f", float(x)))[0]
    return struct.unpack("<f", struct.pack("<I", (u + 32767 + ((u >> 16) & 1)) & 0xFFFF0000))[0]


def weights(index):
    with TARGET.open("rb") as f:
        (length,) = struct.unpack("<Q", f.read(8))
        assert 0 < length < 1048576
        meta = json.loads(f.read(length))

        def tensor(letter, shape):
            spec = meta["base_model.model.model.layers.13.self_attn.q_proj.lora_" + letter + ".weight"]
            assert spec["dtype"] == "F32" and spec["shape"] == shape
            a, b = spec["data_offsets"]
            assert b - a == 4 * math.prod(shape)
            f.seek(8 + length + a)
            return struct.unpack(f"<{math.prod(shape)}f", f.read(b - a))

        a = tensor("A", [8, 2048])
        b = tensor("B", [2048, 8])
        return [a[k * 2048 : (k + 1) * 2048] for k in range(8)], b[index * 8 : (index + 1) * 8]


def recompute(r):
    a, b = weights(r["coordinate"])
    x = [bf16(v) for v in r["hidden_input"]]
    assert len(x) == 2048 and len(r["low_rank"]) == 8
    u = [math.fsum(bf16(w) * v for w, v in zip(row, x, strict=True)) for row in a]
    z = r["low_rank"]
    # The GPU GEMM accumulates in finite precision. Require agreement within two BF16 ulps.
    for predicted, actual in zip(u, z, strict=True):
        assert math.isclose(predicted, actual, rel_tol=0.016, abs_tol=5e-6), (predicted, actual)
    coeff = [bf16(w) for w in b]
    terms = [v * w for v, w in zip(z, coeff, strict=True)]
    branch = math.fsum(terms)
    assert math.isclose(branch, r["unscaled"], rel_tol=0.016, abs_tol=5e-6)
    ratio = r["scale"]
    y0 = r["base_at_adapted_input"]
    final = y0 + r["unscaled"] * ratio
    assert ratio == 2 and math.isclose(final, r["with_adapter"], abs_tol=1e-6, rel_tol=0.008)
    assert y0 != r["with_adapter"]
    return dict(
        Ax_unrounded=u,
        Ax_bf16=[bf16(i) for i in u],
        B_row_fp32=list(b),
        B_row_bf16=coeff,
        products=terms,
        Bz_unrounded=branch,
        scaled_ideal=branch * ratio,
        scaled_device=r["unscaled"] * ratio,
        addition_before_cast=final,
        observed_delta=r["with_adapter"] - y0,
    )


def capture():
    from common import adapter, verify
    from pf6.engine import Scorer, seed_all, versions, encode, batch
    from pf6.advice import c5_view, render
    import torch

    verify()
    case, trials, saved = inputs()
    risk = saved["E5"]["risk"]
    assert risk == {"counts": [3, 1], "k": 2, "worst": 1}
    view = c5_view(risk["counts"], risk["k"])
    prompts = render(*view)
    assert digest(prompts) == saved["E5"]["prompt_sha256"]
    seed_all(261217)
    scorer = Scorer({"dpo": adapter("dpo", "dpo")})
    indices = [encode(scorer.tok, p, 512) for p in prompts]
    prepared = batch(scorer.tok, indices)
    plain = scorer.score(prompts, "base")
    q = scorer.model.get_base_model().model.layers[13].self_attn.q_proj
    store = {}
    counts = {}

    def hook(key):
        def record(module, args, out):
            counts[key] = counts.get(key, 0) + 1
            assert args[0].shape[0] == 8 and out.ndim == 3
            store[key] = out[0, -3, :].detach().clone()
            if key == "q":
                store["input"] = args[0][0, -3, :].detach().clone()

        return record

    handles = [
        m.register_forward_hook(hook(k))
        for k, m in [("base", q.base_layer), ("A", q.lora_A["dpo"]), ("B", q.lora_B["dpo"]), ("q", q)]
    ]
    try:
        answers = scorer.score(prompts, "dpo")
    finally:
        for handle in handles:
            handle.remove()
    assert counts == dict.fromkeys(["base", "A", "B", "q"], 1)
    scale = float(q.scaling["dpo"])
    actual = store["q"]
    predicted = store["base"] + scale * store["B"]
    assert torch.equal(actual, predicted)
    pos = int((actual.float() - store["base"].float()).abs().argmax().item())
    assert pos < 2048 and store["A"].numel() == 8
    result = dict(
        module="model.layers.13.self_attn.q_proj",
        row=0,
        position=-3,
        selection="largest absolute change of one q output coordinate in this row, for illustration",
        coordinate=pos,
        scale=scale,
        hidden_input=store["input"].float().tolist(),
        low_rank=store["A"].float().tolist(),
        unscaled=float(store["B"][pos].item()),
        base_at_adapted_input=float(store["base"][pos].item()),
        with_adapter=float(actual[pos].item()),
        dtype={name: str(t.dtype) for name, t in store.items()},
        confirmed_all_2048=True,
    )
    result["cpu"] = recompute(result)
    rescored = {"E4": dict(zip(view[4], plain, strict=True)), "E5": dict(zip(view[4], answers, strict=True))}
    diffs = {}
    for arm, scores in rescored.items():
        source = saved[arm]["scores"]
        diffs[arm] = dict(
            changed=[name for name, item in scores.items() if item["choice"] != source[name]["choice"]],
            max_abs=max(
                abs(item[k] - source[name][k]) for name, item in scores.items() for k in ["logp_Y", "logp_N"]
            ),
        )
    return dict(
        utc=datetime.now(timezone.utc).isoformat(),
        experiment="独立教学前向，不计入正式成绩或时延",
        ref=REFERENCE,
        versions=versions(),
        script_sha=sha(Path(__file__)),
        adapter_sha256=sha(TARGET),
        source=sha(SOURCE / "completed.json"),
        prompt_sha256=digest(prompts),
        prompts=prompts,
        candidates=view[4],
        prefix_ids=indices,
        template=scorer.tok.apply_chat_template(
            prompts[0], tokenize=False, enable_thinking=False, add_generation_prompt=True
        ),
        batch_shape=list(prepared["input_ids"].shape),
        input_ids=prepared["input_ids"][0].tolist(),
        attention_mask=prepared["attention_mask"][0].tolist(),
        position_ids=prepared["position_ids"][0].tolist(),
        projection=result,
        scores=rescored,
        versus_formal=diffs,
    )


def check(d):
    case, trials, saved = inputs()
    assert d["ref"] == REFERENCE and d["script_sha"] == sha(Path(__file__))
    assert d["adapter_sha256"] == sha(TARGET) and d["source"] == sha(SOURCE / "completed.json")
    assert digest(d["prompts"]) == d["prompt_sha256"] == saved["E5"]["prompt_sha256"]
    assert d["candidates"] == ["zone", "valid", "seal", "city"]
    raw = d["prefix_ids"][0]
    n = d["batch_shape"][1]
    assert d["batch_shape"][0] == 8 and n % 8 == 0 and len(d["prefix_ids"]) == 4
    n_pad = n - len(raw) - 2
    assert d["input_ids"][n_pad:] == raw + [56, 151645]
    assert d["attention_mask"] == [0] * n_pad + [1] * (n - n_pad)
    assert d["position_ids"] == [0] * n_pad + list(range(n - n_pad))
    assert recompute(d["projection"]) == d["projection"]["cpu"]
    for arm, scored in d["scores"].items():
        assert set(scored) == set(d["candidates"])
        changed = []
        for name, mode in scored.items():
            assert mode["choice"] == ("Y" if mode["logp_Y"] > mode["logp_N"] else "N")
            if mode["choice"] != saved[arm]["scores"][name]["choice"]:
                changed.append(name)
        assert d["versus_formal"][arm]["changed"] == changed
    print(
        "PASS",
        d["ref"],
        d["batch_shape"],
        "q",
        d["projection"]["coordinate"],
        "observed Δ",
        d["projection"]["cpu"]["observed_delta"],
        "复测差异",
        d["versus_formal"],
    )


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("不可关闭断言")
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name", default="案例前向")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not re.fullmatch(r"[\w-]{1,40}", a.name):
        raise ValueError("名称无效")
    dest = HERE / (a.name + ".json")
    if not a.check:
        if dest.exists():
            raise FileExistsError("已存在，请用 --check 或 --name 指定新名")
        from common import TRAIN as TRAIN_HOME
        from manage import gpu_job

        with gpu_job():
            data = capture()
        check(data)
        with dest.open("x", encoding="utf8") as out:
            json.dump(data, out, ensure_ascii=False, allow_nan=False, indent=2)
    check(read(dest))
