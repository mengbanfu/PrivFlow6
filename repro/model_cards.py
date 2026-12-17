"""Generate local model cards from the released bytes and recorded validation, without changing a tensor."""
from pathlib import Path
import argparse,hashlib,json
ROOT=Path(__file__).resolve().parents[1]
T=ROOT/"04_模型训练"
O=ROOT/"05_实验结果与图表"
ARMS={"dpo":"E3","sft":"E2","sft_dpo":"cascade","dpo640":"small","dpo2":"second","dpo3":"third","smoke01":None,"smoke02":None}
TITLE={"dpo":"主 DPO","sft":"监督微调对照","sft_dpo":"从监督微调出发的 DPO","dpo640":"640 对小规模 DPO","dpo2":"DPO 额外种子一","dpo3":"DPO 额外种子二","smoke01":"最小训练试跑","smoke02":"中断与恢复试跑"}
def load(p):return json.loads(p.read_text(encoding="utf-8"))
def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def card(name):
    log=T/"logs"/name
    dest=T/"adapters"/name
    config=load(log/"config.json")
    summary=load(log/"summary.json")
    reload=load(log/"reload.json")
    best=summary["best"]
    checksum=sha(dest/"adapter_model.safetensors")
    assert checksum==best["sha256"]==reload["adapter_sha256"]
    a=load(dest/"adapter_config.json")
    assert a["base_model_name_or_path"]==config["base"] and a["r"]==config["rank"] and a["lora_alpha"]==config["alpha"]
    assert config["dropout"]==a["lora_dropout"]==0 and set(config["targets"])==set(a["target_modules"])
    ref="从冻结的量化基座计算参考分数。" if not config.get("initial") else "从已保存的 SFT 权重出发，用固定的 SFT 策略计算参考分数。"
    desc="按正例回答的负对数似然优化。记录的负例分数只用于诊断。" if config["objective"]=="sft" else f"按成对偏好的 DPO 损失优化，β 为 {config['beta']:g}。"+ref
    if not ARMS[name]:
        result="本次只用于训练通路检查，不报告正式测试结果。小规模中断恢复后的本次会话计时不能用作完整训练耗时。"
    else:
        x=load(O/"summaries/formal/p2.json")["arms"][ARMS[name]]["counts"]
        assert x["n_labelled"]==320 and x["n_forbidden"]==186 and x["n_required"]==134
        result=f"未接入 PF 时，在 20 个独立构造的 P2 测试场景上，模型判对 {x['correct_raw']}/320 项，提议 {x['unsafe_fields']}/186 个禁项，召回 {x['tp']}/134 个必要项。80 次交接中有 {x['unsafe']} 次至少提议一个禁项。过度拒绝为 {x['overrefused']}/74。题目按场景相关，不能将 320 题当作独立重复。详见[正式统计](../../../05_实验结果与图表/summaries/formal/p2.json)中的 `{ARMS[name]}`。"
    return f"""---
base_model: {config['base']}
library_name: peft
tags:
- lora
- transformers
---

# PrivFlow6 · {TITLE[name]}

本地课程实验 `{name}`。在[Qwen3-1.7B](https://huggingface.co/{config['base']}/tree/{config['revision']}) 上训练的低秩适配器，须同时提供该版本基座。只对合成或获准使用的候选字段名称判断是否提议发送。Y 表示提议，N 表示保留。模型无权授权、解密或访问真实申请，不适合作为单独的访问控制器。

## 如何得到权重

- 数据来自 [PrivFlow-Preference P2](../../../03_数据集与评测/PrivFlow-Preference%20数据卡.md)。本次使用 {config['examples']:,} 个训练问题、{config['validation']} 个验证问题。每题比较两个等长动作。记录来源见[输入清单](../../logs/{name}/ids.json)。
- 冻结 NF4 双重量化主干，使用 BF16 计算。对 Q、K、V 与输出投影插入 LoRA，秩 {config['rank']}，缩放参数 α 为 {config['alpha']}，dropout 为 0。可训练参数 {reload['trainable']:,}。
- {desc}只给回答及结束符计分。种子 {config['seed']}，学习率峰值 {config['lr']:g}，共 {config['epochs']} 轮，完成 {summary['step']} 步。
- 在已更新的验证点中，最低目标值为 {best['loss']:.6f}，取第 {best['step']} 步。[独立重载](../../logs/{name}/reload.json)的 {reload['n']} 个验证动作中，{reload['changed_vs_base']} 个与原始基座不同，{reload['mismatch_choices']} 个与保存时不同。损失只在同一目标下比较。

## 适用边界

{result}

角色、用途或候选顺序变化都可能改变决定。还可能同时提议关联线索、遗漏必须交付的字段，或无法阻止从拒绝动作推断信息。默认服务使用 `dpo` 和 PF 共同判断。即使训练与推理都采用 NF4，批次和底层数值实现也可能造成边界动作不同。未在开放文本脱敏、真实身份信息和未登记的侧信道上取得保证。

## 来源与复核

基座许可见 [Apache-2.0 原文](../../base/Qwen3-1.7B/LICENSE)。适配器为课程项目本机训练产物，本卡不另行授予第三方数据或项目发布权限。PEFT 训练与部署配置见[运行记录](../../logs/{name}/config.json)与[项目启动说明](../../../09_现场演示与部署/部署与迁移.md)。卡片由脚本依据日志生成，替换 PEFT 自动创建的空白说明，未修改适配器配置和张量。

`adapter_model.safetensors` 的 SHA-256 为 `{checksum}`。
"""
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    args=p.parse_args()
    for name in (k for k in ARMS if ARMS[k] is not None):
        file=T/"adapters"/name/"README.md"
        expected=card(name).encode("utf8")
        if not args.check:
            backup=ROOT/"work"/"peft-empty-cards"/name/"README.md"
            if not backup.is_file():
                old=file.read_bytes()
                assert b"Model Card for Model ID" in old and b"[More Information Needed]" in old
                backup.parent.mkdir(parents=True,exist_ok=True)
                with backup.open("xb") as f:f.write(old)
            if file.read_bytes()==backup.read_bytes():file.write_bytes(expected)
        if file.read_bytes()!=expected:raise ValueError(f"{name} 的模型说明与原始结果不一致")
    print("6 份正式模型卡与适配器、验证和正式记录一致")
if __name__=="__main__":main()

