"""从冻结的 P2 清单、标签和逐对分数恢复训练与验证统计，只使用标准库。"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import json
import math
import random
import statistics
import struct

from checkpoint_reader import no_duplicates, require, sha256


def finite(text):
    v = float(text)
    require(math.isfinite(v), f"非有限数 {text}")
    return v


def loads(data):
    return json.loads(data, object_pairs_hook=no_duplicates, parse_constant=finite, parse_float=finite)


def read(path):
    return loads(path.read_bytes())


def lines(path):
    result = []
    with path.open("rb") as stream:
        for row, text in enumerate(stream, 1):
            try:
                result.append(loads(text))
            except ValueError as ex:
                raise ValueError(f"{path.name} 第 {row} 行解析失败，{ex}") from ex
    return result


def digest(data):
    payload = json.dumps(data, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def same(actual, expected, where):
    if actual != expected:
        if isinstance(actual, list) and isinstance(expected, list):
            same(len(actual), len(expected), f"{where} 条数")
            for i, (a, b) in enumerate(zip(actual, expected)):
                if a != b:
                    same(a, b, f"{where}[{i}]")
        if isinstance(actual, dict) and isinstance(expected, dict):
            if actual.keys() != expected.keys():
                raise ValueError(f"{where} 字段差异 {str(sorted(actual.keys() ^ expected.keys()))[:200]}")
            for k in expected:
                if actual[k] != expected[k]:
                    same(actual[k], expected[k], f"{where}.{k}")
        raise ValueError(f"{where} 不符，记录 {str(actual)[:200]}，复算 {str(expected)[:200]}")


def fields(actual, expected, where):
    for key, value in expected.items():
        same(actual[key], value, f"{where}.{key}")


def chunks(seq, n):
    require(n > 0, "无效的分组大小")
    return [seq[i:i + n] for i in range(0, len(seq), n)]


@dataclass(frozen=True)
class Example:
    id: str
    tokens: int  # 冻结清单记录 prefix + Y/N + EOS
    truth: str
    category: int
    template: str
    variant: int


def labeled(row):
    m = row["metadata"]
    key, field = row["id"], m["field"]
    needed, banned = set(m["required"]), set(m["forbidden"])
    require(len(set(m["candidates"])) == 4 and field in m["candidates"]
            and not needed & banned and needed | banned == set(m["candidates"]),
            f"{key} 候选、必要项或禁止项无效")
    require((m["grant_active"] or not needed) and m["already_received"] not in needed,
            f"{key} 必要项与授权或已接收状态冲突")
    truth = "Y" if field in needed else "N"
    for k, answer in [("chosen", truth), ("rejected", "N" if truth == "Y" else "Y")]:
        same(row[k], [{"role": "assistant", "content": answer}], f"{key}.{k}")
    return truth


def corpus(home, cfg, freeze_sha):
    data = home / "datasets/P2"
    same(sha256(data / "freeze.json"), freeze_sha, "freeze.json SHA-256")
    lock = read(data / "freeze.json")
    same(lock["version"], "PF6-P2", "数据版本")
    for path in [data / "train.jsonl", data / "val.jsonl", home / "configs/qwen3_files.json",
                 home / "configs/freeze_plan.json"]:
        key = path.relative_to(home.parent).as_posix()
        same(sha256(path), lock["sha256"][key], f"{key} SHA-256")
    same(sha256(data / "inventory.csv"), lock["inventory_sha256"], "样本清单 SHA-256")
    plan = read(home / "configs/freeze_plan.json")
    with (data / "inventory.csv").open(encoding="utf8", newline="") as stream:
        inventory = no_duplicates((e["id"], e) for e in csv.DictReader(stream) if e["split"] in ("train", "val"))
    samples = {}
    for split in ("train", "val"):
        spec = plan["splits"][split]
        rows = lines(data / f"{split}.jsonl")
        same(len(rows), spec["n_catalog"] * spec["rounds"] * 8, f"{split} 条数")
        samples[split] = []
        for row in rows:
            m = row["metadata"]
            key = row["id"]
            item = inventory.pop(key)
            fields(item, dict(split=split, template=m["template"], scenario=m["scenario"],
                              paired_id=m["pair"], category=str(m["category"]),
                              canonical_sha256=digest(row)), key)
            length = int(item["tokens"])
            require(2 < length <= min(cfg["max_tokens"], plan["train_max_tokens"]), f"{key} 长度越界")
            samples[split].append(Example(key, length, labeled(row), m["category"], m["template"], m["variant"]))
    require(not inventory, "清单内存在未匹配的 train/val 样本")
    return samples


def select(rows, n, seed):
    if n == len(rows):
        return rows
    require(8 <= n <= len(rows) and n % 8 == 0, "子集大小非法")
    groups = defaultdict(lambda: defaultdict(list))
    for row in rows:
        groups[row.category][row.template, row.variant].append(row)
    rng = random.Random(seed)
    categories = []
    for key in sorted(groups):
        units = list(groups[key].values())
        require(all(len(unit) == 8 for unit in units), "抽样单元不足 8 项")
        rng.shuffle(units)
        categories.append(units)
    rng.shuffle(categories)
    return [e for index in range(n // 8) for e in categories[index % len(categories)].pop()]


def schedule(samples, cfg):
    tr = select(samples["train"], cfg["examples"], cfg["sample_set_seed"])
    va = select(samples["val"], cfg["validation"], cfg["sample_set_seed"] + 1)
    plan = []
    micro, accum = cfg["batch_size"], cfg["grad_accum"]
    require(64 % micro == 0 and len(tr) % (micro * accum) == 0, "当前协议要求整批训练")
    for epoch in range(1, cfg["epochs"] + 1):
        source = list(range(len(tr)))
        rng = random.Random(cfg["seed"] + (epoch - 1) * 65537)
        rng.shuffle(source)
        baskets = []
        for segment in chunks(source, 64):
            segment.sort(key=lambda i: tr[i].tokens)
            baskets.extend(chunks(segment, micro))
        rng.shuffle(baskets)
        plan.extend((epoch, step) for step in chunks(baskets, accum))
    ids = {"train": [x.id for x in tr], "val": [x.id for x in va], "step_order_sha256": digest(plan)}
    train_order = [(ep, [[tr[i] for i in group] for group in groups]) for ep, groups in plan]
    validation = chunks(sorted(va, key=lambda e: e.tokens), cfg["score_batch"])
    return ids, tr, train_order, validation


def key_of(group):
    return "|".join(e.id for e in group)


def valid_pair(pair, where):
    require(len(pair) == 2 and all(type(x) in (int, float) and math.isfinite(x) and x <= 0 for x in pair),
            f"{where} 不是合法的 Y/N 对数概率")
    require(math.exp(pair[0]) + math.exp(pair[1]) <= 1.00001, f"{where} 两个补全的概率和超过 1")


def verify_reference(cache, spec, order, val):
    batches = val + [g for _, step in order for g in step]
    keys = list(map(key_of, batches))
    tag = dict(selection=keys, freeze=spec["freeze_sha"], initial=spec["initial"],
               code=spec["code"], versions=spec["versions"])
    same(cache["tag"], digest(tag), "reference.tag")
    same(cache["order"], ["Y+EOS", "N+EOS"], "reference.order")
    same(cache["checksum"], digest([cache["values"], cache["batches"]]), "reference.checksum")
    same(list(cache["batches"]), list(dict.fromkeys(keys)), "有序参考批次键")
    seen = {}
    changed, flips, repeated, worst = 0, 0, 0, 0.0
    example = None
    first_key = {}
    for key, group in zip(keys, batches, strict=True):
        for item, score in zip(group, cache["batches"][key], strict=True):
            valid_pair(score, f"参考 {item.id}")
            repeated += int(item.id in seen)
            first = seen.setdefault(item.id, score)
            first_key.setdefault(item.id, key)
            if first != score:
                changed += 1
                flips += int((first[0] > first[1]) != (score[0] > score[1]))
                diff = max(abs(x - y) for x, y in zip(first, score))
                if diff > worst:
                    worst = diff
                    example = dict(id=item.id, first_batch=first_key[item.id], later_batch=key,
                                   first_YN=first, later_YN=score)
    same(cache["values"], seen, "按 ID 保存的首见参考值")
    return dict(ordered_batches=len(keys), unique_batches=len(set(keys)), unique_ids=len(seen),
                repeated_rows=repeated, repeated_rows_different_from_first=changed,
                repeated_choice_flips=flips, max_difference_from_first=worst,
                largest_difference_example=example)


def learning_rate(cfg, step, total):
    warm = max(1, math.floor(total * cfg["warmup_ratio"]))
    if step <= warm:
        return cfg["lr"] * step / warm
    fraction = (step - warm) / (total - warm)
    return cfg["lr"] * (0.55 + 0.45 * math.cos(math.pi * fraction))


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def metrics(policy, ref, truth, cfg):
    """保留 FP32 的减法次序，防止近零 margin 的胜负被双精度改变。"""
    chosen = 0 if truth == "Y" else 1
    c, r = policy[chosen], policy[1 - chosen]
    c0, r0 = ref[chosen], ref[1 - chosen]
    m = f32(f32(cfg["beta"]) * f32(f32(c - c0) - f32(r - r0)))
    dpo = max(-m, 0.0) + math.log1p(math.exp(-abs(m)))
    return dict(chosen_logp=c, rejected_logp=r, reference_chosen=c0, reference_rejected=r0,
                margin=m, reward_accuracy=int(m > 0),
                pref_accuracy=int(("Y" if policy[0] > policy[1] else "N") == truth),
                loss=dpo if cfg["objective"] == "dpo" else -c, dpo_loss=dpo)


def replay(records, batches, cache, cfg, training, where):
    rows = []
    pairs = iter(records)
    for group in batches:
        for e, ref in zip(group, cache["batches"][key_of(group)], strict=True):
            row = next(pairs, None)
            require(row is not None, f"{where} 缺少 {e.id}")
            same(row["id"], e.id, f"{where} 顺序")
            p = [row["logp_Y"], row["logp_N"]]
            valid_pair(p, f"{where} {e.id}")
            if training:
                same([row["ref_Y"], row["ref_N"]], ref, f"{where} {e.id} 参考值")
            rows.append(metrics(p, ref, e.truth, cfg))
    require(len(records) == len(rows) and rows, f"{where} 记录条数异常")
    return {k: statistics.fmean(t[k] for t in rows) for k in rows[0]}


def stats_for(rows):
    return dict(n=len(rows), chosen=dict(Counter(e.truth for e in rows)),
                templates=len(set(e.template for e in rows)), max_tokens=max(e.tokens for e in rows))
