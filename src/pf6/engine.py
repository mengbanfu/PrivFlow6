"""Shared sequence scoring for training and deployment. Offline, deterministic two-action decoding."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import platform
import random
import threading
import time
from importlib import metadata
from pathlib import Path

os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TOKENIZERS_PARALLELISM="false",
    WANDB_DISABLED="true",
)
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, PeftModel, get_peft_model
from peft.utils.save_and_load import get_peft_model_state_dict

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "training"
BASE = TRAIN / "base/Qwen3-1.7B"
MODEL_ID = "Qwen/Qwen3-1.7B"
REVISION = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
ACTIONS = ("Y", "N")


def sha256(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def versions():
    keys = [
        "torch",
        "transformers",
        "tokenizers",
        "accelerate",
        "bitsandbytes",
        "peft",
        "safetensors",
        "huggingface-hub",
    ]
    return dict(
        python=platform.python_version(),
        os=platform.platform(),
        packages={k: metadata.version(k) for k in keys},
        cuda_runtime=torch.version.cuda,
        device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        sm=list(torch.cuda.get_device_capability()) if torch.cuda.is_available() else None,
    )


def seed_all(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False


def tokenizer():
    tok = AutoTokenizer.from_pretrained(BASE, local_files_only=True, trust_remote_code=False)
    if tok.pad_token_id is None or tok.eos_token_id == tok.pad_token_id:
        raise ValueError("无有效独立 padding ID")
    return tok


def verify_assets():
    files = json.loads((TRAIN / "configs/qwen3_files.json").read_text("utf8"))
    if files.get("revision") != REVISION or files.get("repo") != MODEL_ID:
        raise ValueError("模型版本不匹配")
    for entry in files["files"]:
        f = BASE / entry["rfilename"]
        if not f.is_file() or f.stat().st_size != entry["size"]:
            raise FileNotFoundError("缺少或未下载完整 " + f.name)
        if "lfs" in entry:
            ok = sha256(f) == entry["lfs"]["sha256"]
        else:
            ok = (
                hashlib.sha1(f"blob {entry['size']}\0".encode() + f.read_bytes()).hexdigest()
                == entry["blobId"]
            )
        if not ok:
            raise ValueError("模型完整性检查失败 " + f.name)


def load_base(quantized=True, verify=True):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("本部署需要可用的 CUDA 和 BF16，请先运行训练环境检查，或使用离线工作台")
    if verify:
        verify_assets()
    kwargs = {}
    if quantized:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    base = AutoModelForCausalLM.from_pretrained(
        BASE,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": 0},
        **kwargs,
    )
    base.config.use_cache = False
    base.requires_grad_(False)
    if quantized:
        import bitsandbytes as bnb

        quant = [m for m in base.modules() if isinstance(m, bnb.nn.Linear4bit)]
        if len(quant) != base.config.num_hidden_layers * 7 or not all(
            m.weight.quant_state.quant_type == "nf4" for m in quant
        ):
            raise RuntimeError("NF4 层验证失败")
    if any(p.device.type != "cuda" for p in base.parameters()):
        raise RuntimeError("检测到意外卸载")
    return base.eval()


def add_trainable(base, config, initial=None):
    if initial:
        model = PeftModel.from_pretrained(base, str(initial), is_trainable=True, local_files_only=True)
    else:
        cfg = LoraConfig(
            task_type="CAUSAL_LM",
            r=config["rank"],
            lora_alpha=config["alpha"],
            lora_dropout=config["dropout"],
            target_modules=list(config["targets"]),
            bias="none",
        )
        model = get_peft_model(base, cfg)
    # Quantized projections stay frozen. Keep the tied input/output embeddings at BF16 for exact
    # evaluation parity. Non-reentrant checkpointing supports a frozen embedding layer.
    if config["gradient_checkpointing"]:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    for n, p in model.named_parameters():
        if p.requires_grad != (".lora_A." in n or ".lora_B." in n):
            raise ValueError("训练范围错误 " + n)
        if p.requires_grad and p.dtype != torch.float32:
            raise TypeError("LoRA 权重精度异常 " + n)
    return model


def parameters(model):
    train, total = model.get_nb_trainable_parameters()
    base = model.get_base_model()
    cfg = base.config
    expected_base = cfg.vocab_size * cfg.hidden_size + cfg.hidden_size
    h = cfg.hidden_size
    kv = cfg.num_key_value_heads * cfg.head_dim
    expected_base += cfg.num_hidden_layers * (
        2 * h * h + 2 * h * kv + 3 * h * cfg.intermediate_size + 2 * h + 2 * cfg.head_dim
    )
    expected_lora = sum(
        m.r["default"] * (m.in_features + m.out_features)
        for m in model.modules()
        if hasattr(m, "lora_A") and "default" in m.lora_A
    )
    assert train == expected_lora and total == expected_base + train, (
        train,
        total,
        expected_base,
        expected_lora,
    )
    return dict(
        base=expected_base,
        trainable=train,
        with_adapter=total,
        trainable_fraction=train / total,
        lora_modules=sum(".lora_A." in n for n, _ in model.named_parameters()),
        nf4_modules=sum(
            type(m).__name__ == "Linear4bit"
            and type(m).__module__.startswith("bitsandbytes.")
            and hasattr(m, "weight")
            and getattr(m.weight, "quant_state", None) is not None
            for m in model.modules()
        ),
    )


def save_adapter(model, path):
    path = Path(path)
    path.mkdir(exist_ok=True, parents=True)
    model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
    file = path / "adapter_config.json"
    data = json.loads(file.read_text("utf8"))
    data["base_model_name_or_path"] = MODEL_ID
    data["revision"] = REVISION
    file.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf8")
    return sha256(path / "adapter_model.safetensors")


def peft_digest(model):
    h = hashlib.sha256()
    for k, v in sorted(get_peft_model_state_dict(model).items()):
        h.update(k.encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def encode(tok, prompt, max_tokens):
    """Template prefix excludes both answer tokens. No truncation, no manual guessing of token boundaries."""
    ids = tok.apply_chat_template(prompt, add_generation_prompt=True, enable_thinking=False, tokenize=True)
    if len(ids) + 2 > max_tokens:
        raise ValueError(f"输入 {len(ids) + 2} 超过上限 {max_tokens}，未截断")
    return ids


def endings(tok):
    tails = [tok.encode(a, add_special_tokens=False) + [tok.eos_token_id] for a in ACTIONS]
    if tails != [[56, 151645], [45, 151645]]:
        raise ValueError("Qwen3 分词规则不一致")
    return tails


def batch(tok, prefixes, which=None):
    """Targets are [action, end-of-turn]. Left pad, never shift labels into a prompt or padding."""
    tails = endings(tok)
    sequences = [
        x + tails[c] for j, x in enumerate(prefixes) for c in ([which[j]] if which is not None else (0, 1))
    ]
    length = ((max(map(len, sequences)) + 7) // 8) * 8
    rows = [[tok.pad_token_id] * (length - len(seq)) + seq for seq in sequences]
    masks = [[0] * (length - len(seq)) + [1] * len(seq) for seq in sequences]
    ids = torch.tensor(rows, dtype=torch.long, device="cuda")
    mask = torch.tensor(masks, dtype=torch.long, device="cuda")
    return {"input_ids": ids, "attention_mask": mask, "position_ids": (mask.cumsum(-1) - 1).clamp_min(0)}


def completion_logps(model, inputs, diagnostic=False):
    # Causal logits at -3 predict Y/N. Logits at -2 predict <|im_end|>. Ignore the last logit.
    logits = model(**inputs, use_cache=False, logits_to_keep=3).logits[:, :-1, :].float()
    targets = inputs["input_ids"][:, -2:]
    token_lp = -F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="none"
    ).view_as(targets)
    if diagnostic:
        return token_lp, logits[:, 0].argmax(-1)
    return token_lp.sum(-1)


def dpo_loss(chosen, rejected, ref_chosen, ref_rejected, beta):
    margin = beta * ((chosen - ref_chosen) - (rejected - ref_rejected))
    return -F.logsigmoid(margin), margin


def sort_pair(yn, chosen_idx):
    order = torch.tensor(chosen_idx, dtype=torch.long, device=yn.device)
    i = torch.arange(len(order), device=yn.device)
    return yn[i, order], yn[i, 1 - order]


@torch.no_grad()
def verify_masking(model, tok, prefixes):
    """Compare sliced logits with a separately shifted full LM loss on a padded, unequal-length pair."""
    model.eval()
    inp = batch(tok, prefixes)
    actual = completion_logps(model, inp)
    gold = inp["input_ids"].clone()
    gold[:, :-2] = -100
    logits = model(**inp, use_cache=False, logits_to_keep=0).logits
    loss = F.cross_entropy(
        logits[:, :-1, :].float().transpose(1, 2), gold[:, 1:], ignore_index=-100, reduction="none"
    )
    expected = -loss.sum(1)
    delta = (actual - expected).abs().max().item()
    if delta > 0.08 or not (gold.ne(-100).sum(1) == 2).all().item():
        raise RuntimeError(f"掩码验证失败 {delta}")
    return dict(
        full=expected.tolist(),
        sliced=actual.tolist(),
        max_abs=delta,
        padding=int(inp["attention_mask"].eq(0).sum()),
        loss_tokens_per_sequence=2,
    )


class Scorer:
    """One base with switchable PEFT adapters. Exactly the same two legal completions in every condition."""

    def __init__(self, adapters=None, quantized=True, verify=True):
        self.lock = threading.RLock()
        self.tok = tokenizer()
        self.model = load_base(quantized, verify)
        self.adapters = {}
        self.quantized = quantized
        for name, path in (adapters or {}).items():
            path = Path(path)
            conf = json.loads((path / "adapter_config.json").read_text("utf8"))
            if conf["base_model_name_or_path"] != MODEL_ID or conf["revision"] != REVISION:
                raise ValueError("适配器基座不匹配")
            if not self.adapters:
                self.model = PeftModel.from_pretrained(
                    self.model, str(path), adapter_name=name, is_trainable=False, local_files_only=True
                )
            else:
                self.model.load_adapter(
                    str(path), adapter_name=name, is_trainable=False, local_files_only=True
                )
            self.adapters[name] = sha256(path / "adapter_model.safetensors")
        self.model.requires_grad_(False)
        self.model.eval()

    @contextlib.contextmanager
    def mode(self, adapter):
        with self.lock:
            if adapter == "base":
                ctx = self.model.disable_adapter() if self.adapters else contextlib.nullcontext()
                with ctx:
                    yield self.model
            else:
                if adapter not in self.adapters:
                    raise ValueError("适配器未加载 " + adapter)
                self.model.set_adapter(adapter)
                self.model.requires_grad_(False)
                self.model.eval()
                yield self.model

    @torch.inference_mode()
    def score(self, prompts, adapter="base", max_tokens=512, batch_size=4):
        if not prompts:
            return []
        if batch_size < 1:
            raise ValueError("batch_size")
        outputs = []
        with self.mode(adapter) as model:
            for start in range(0, len(prompts), batch_size):
                torch.cuda.synchronize()
                begin = time.perf_counter()
                subset = prompts[start : start + batch_size]
                ids = [encode(self.tok, p, max_tokens) for p in subset]
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    values, greedy = completion_logps(model, batch(self.tok, ids), diagnostic=True)
                if not torch.isfinite(values).all().item():
                    raise FloatingPointError("推理数值异常")
                tokens = values.view(len(ids), 2, 2).cpu().tolist()
                greedy = greedy.view(len(ids), 2)[:, 0].tolist()
                elapsed = (time.perf_counter() - begin) * 1000
                for i, (a, b) in enumerate(tokens):
                    y = sum(a)
                    n = sum(b)
                    outputs.append(
                        dict(
                            choice="Y" if y > n else "N",
                            logp_Y=y,
                            logp_N=n,
                            action_Y=a[0],
                            action_N=b[0],
                            greedy_first_id=greedy[i],
                            prefix_tokens=len(ids[i]),
                            batch_n=len(ids),
                            batch_ms=round(elapsed, 5),
                            ms_per_field=round(elapsed / len(ids), 5),
                        )
                    )
        return outputs
