"""只读解析本项目保存的 F32 LoRA 与 PyTorch 2.5 ZIP 检查点。

仅用标准库。pickletools 负责拆分操作码，下面的解释器只构建字面量与
TensorRef，不调用 pickle.load，不加载模型，不执行文件中指定的函数或类。
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import pickletools
import struct
import sys
from zipfile import ZipFile


def require(ok, message):
    if not ok:
        raise ValueError(message)


def no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out, f"重复键 {key}")
        out[key] = value
    return out


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def architecture(base, cfg):
    """依照 Qwen3 的投影矩阵和共享词嵌入计算参数量，逐层给出 LoRA 张量名与形状。"""
    require(base["model_type"] == "qwen3" and base["tie_word_embeddings"]
            and not base["attention_bias"], "仅支持当前无偏置、共享词嵌入的 Qwen3")
    layers, h, d = base["num_hidden_layers"], base["hidden_size"], base["head_dim"]
    q = d * base["num_attention_heads"]
    kv = d * base["num_key_value_heads"]
    attention = {"q_proj": (h, q), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (q, h)}
    attention_size = sum(a * b for a, b in attention.values())
    mlp_size = 3 * h * base["intermediate_size"]
    norms = 2 * h + 2 * d
    n = (base["vocab_size"] + 1) * h + layers * (attention_size + mlp_size + norms)
    shapes = {}
    rank = cfg["rank"]
    require(len(set(cfg["targets"])) == len(cfg["targets"]) and rank > 0, "LoRA 目标或秩无效")
    for layer in range(layers):
        for module in cfg["targets"]:
            inputs, outputs = attention[module]
            key = f"base_model.model.model.layers.{layer}.self_attn.{module}.lora_"
            shapes[key + "A.weight"] = (rank, inputs)
            shapes[key + "B.weight"] = (outputs, rank)
    count = sum(math.prod(shape) for shape in shapes.values())
    return shapes, dict(base=n, trainable=count, with_adapter=n + count,
                        trainable_fraction=count / (n + count), lora_modules=len(shapes) // 2,
                        nf4_modules=layers * (len(attention) + 3))


def floats(buf, where):
    require(sys.byteorder == "little", "仅支持小端 CPU")
    values = memoryview(buf).cast("f")
    require(all(map(math.isfinite, values)), f"{where} 有非有限数")
    return values


def tensor_digest(tensors):
    h = hashlib.sha256()
    for key, data in sorted(tensors.items()):
        h.update(key.encode())
        h.update(data)
    return h.hexdigest()


def read_adapter(path: Path, shapes):
    with path.open("rb") as stream:
        n, = struct.unpack("<Q", stream.read(8))
        require(0 < n < 2**20, "safetensors 头部异常")
        meta = json.loads(stream.read(n), object_pairs_hook=no_duplicates)
        meta.pop("__metadata__", None)
        require(meta.keys() == shapes.keys(), f"{path.name} 张量名称缺失或多余")
        payload = memoryview(stream.read())
    tensors = {}
    end = 0
    nonzero_b = 0
    for key, desc in sorted(meta.items(), key=lambda x: x[1]["data_offsets"][0]):
        begin, stop = desc["data_offsets"]
        shape = shapes[key]
        require(desc["dtype"] == "F32" and tuple(desc["shape"]) == shape, f"{key} 形状或精度不符")
        require(begin == end and stop - begin == 4 * math.prod(shape) and stop <= len(payload),
                f"{key} 偏移或字节数异常")
        tensors[key] = payload[begin:stop]
        values = floats(tensors[key], key)
        if ".lora_B." in key:
            require(any(values), f"{key} 仍为全零")
            nonzero_b += 1
        end = stop
    require(end == len(payload), "存在未声明的权重字节")
    return dict(sha256=sha256(path), tensor_digest=tensor_digest(tensors),
                tensors=len(tensors), trainable=end // 4, nonzero_B=nonzero_b)


@dataclass(frozen=True)
class TensorRef:
    number: str
    dtype: str
    shape: tuple


def literal_metadata(raw):
    """读取此项目 torch.save 默认协议 2 的受限子集。只允许预期张量描述。"""
    stack, memo, marks = [], {}, []
    allowed = {"torch._utils _rebuild_tensor_v2", "collections OrderedDict",
               "torch FloatStorage", "torch ByteStorage"}
    for op, arg, pos in pickletools.genops(raw):
        k = op.name
        if k == "PROTO":
            require(pos == 0 and arg == 2, "last.pt 不是协议 2")
        elif k in {"BININT1", "BININT2", "BININT", "BINFLOAT", "BINUNICODE"}:
            stack.append(arg)
        elif k == "GLOBAL":
            require(arg in allowed, f"不支持的元数据对象 {arg}")
            stack.append(arg)  # 仅字符串，绝不解析为函数
        elif k in {"EMPTY_DICT", "EMPTY_LIST", "EMPTY_TUPLE", "NEWFALSE", "NEWTRUE", "NONE"}:
            stack.append({"EMPTY_DICT": {}, "EMPTY_LIST": [], "EMPTY_TUPLE": (),
                          "NEWFALSE": False, "NEWTRUE": True, "NONE": None}[k])
        elif k in {"BINPUT", "LONG_BINPUT"}:
            memo[arg] = stack[-1]
        elif k in {"BINGET", "LONG_BINGET"}:
            stack.append(memo[arg])
        elif k == "MARK":
            marks.append(len(stack))
        elif k in {"SETITEMS", "APPENDS", "TUPLE"}:
            start = marks.pop()
            items, stack[start:] = stack[start:], []
            if k == "SETITEMS":
                require(len(items) % 2 == 0, "字段数异常")
                stack[-1].update(no_duplicates(zip(items[::2], items[1::2])))
            elif k == "APPENDS":
                stack[-1].extend(items)
            else:
                stack.append(tuple(items))
        elif k == "APPEND":
            item = stack.pop()
            stack[-1].append(item)
        elif k in {"TUPLE1", "TUPLE2", "TUPLE3"}:
            n = int(k[-1])
            stack[-n:] = [tuple(stack[-n:])]
        elif k == "BINPERSID":
            require(stack[-1][0] == "storage", "未知张量存储")
        elif k == "REDUCE":
            args, name = stack.pop(), stack.pop()
            if name == "collections OrderedDict" and args == ():
                stack.append({})
            else:
                require(name == "torch._utils _rebuild_tensor_v2", "仅接受张量描述")
                storage, offset, shape, stride, grad, hooks = args
                marker, dtype, number, device, size = storage
                require(marker == "storage" and dtype in {"torch FloatStorage", "torch ByteStorage"}
                        and number.isdecimal() and device in {"cpu", "cuda:0"}, "张量描述无效")
                require(offset == 0 and not grad and not hooks and math.prod(shape) == size,
                        f"非独立连续存储 {number}")
                require(tuple(math.prod(shape[i + 1:]) for i in range(len(shape))) == stride,
                        f"张量步幅异常 {number}")
                stack.append(TensorRef(number, dtype, shape))
        elif k == "STOP":
            require(len(stack) == 1 and not marks and pos == len(raw) - 1, "检查点结构不完整")
            return stack[0]
        else:
            raise ValueError(f"未支持的检查点操作码 {k}，字节 {pos}")
    raise ValueError("缺少检查点结束标记")


def read_last(path, shapes, progress, signature, cfg, final_lr):
    """交叉核对最终步模型、AdamW 矩、步数、随机数状态、进度和签名。"""
    with ZipFile(path) as z:
        entries = z.infolist()
        require(len(z.namelist()) == len(set(z.namelist())), "ZIP 存在重名记录")
        require(sum(x.file_size for x in entries) < 256 * 2**20, "检查点尺寸异常")
        require(z.read("archive/byteorder") == b"little", "检查点字节序不符")
        doc = literal_metadata(z.read("archive/data.pkl"))
        require(doc["signature"] == signature and doc["state"] == progress, "last.pt 与 spec 或进度不符")
        seen = set()

        def data(ref, shape, dtype="torch FloatStorage"):
            require(ref.shape == shape and ref.dtype == dtype, f"存储 {ref.number} 形状或精度异常")
            require(ref.number not in seen, f"复用存储 {ref.number}")
            seen.add(ref.number)
            buf = z.read("archive/data/" + ref.number)
            width = 4 if dtype == "torch FloatStorage" else 1
            require(len(buf) == width * math.prod(shape), f"存储 {ref.number} 长度有误")
            return buf

        model = doc["model"]
        require(model.keys() == shapes.keys(), "last.pt 的 LoRA 张量名称不一致")
        weights = {key: data(ref, shapes[key]) for key, ref in model.items()}
        for key, buf in weights.items():
            floats(buf, key)
        opt = doc["optimizer"]
        group, = opt["param_groups"]
        require(group["lr"] == final_lr and group["weight_decay"] == cfg["weight_decay"]
                and tuple(group["betas"]) == (0.9, 0.999) and group["eps"] == 1e-8, "AdamW 配置不符")
        require(group["params"] == list(range(len(model))) and set(opt["state"]) == set(group["params"]),
                "AdamW 参数清单异常")
        for i, key in enumerate(model):
            state = opt["state"][i]
            step, = struct.unpack("<f", data(state["step"], ()))
            require(step == progress["step"], f"{key} AdamW 步数异常")
            floats(data(state["exp_avg"], shapes[key]), key + " 一阶矩")
            squared = floats(data(state["exp_avg_sq"], shapes[key]), key + " 二阶矩")
            require(min(squared) >= 0, f"{key} AdamW 二阶矩有负值")
        for kind in ("cpu_rng", "gpu_rng"):
            ref = doc[kind]
            require(len(ref.shape) == 1 and any(data(ref, ref.shape, "torch ByteStorage")),
                    f"缺失或无效的 {kind}")
        require({p.removeprefix("archive/data/") for p in z.namelist() if p.startswith("archive/data/")}
                == seen, "last.pt 存在未引用的存储")
    return dict(sha256=sha256(path), tensor_digest=tensor_digest(weights),
                optimizer_tensors=len(opt["state"]), step=progress["step"])
