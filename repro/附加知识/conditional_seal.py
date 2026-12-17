"""After the main run: finite, synthetic, stronger-observer sensitivity. No model or live data.

Question: what if an observer additionally knows a synthetic signature bit?
Log entries contain names, not signature verification results. Recompute the
bit from the synthetic input rule. Mark it as derived throughout.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
from collections import Counter,defaultdict
from fractions import Fraction as Q
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"05_实验结果与图表"
DEST=OUT/"附加知识敏感性"
P2=ROOT/"04_模型训练/datasets/P2"
TRIP=OUT/"travel/formal"
ROUTES={"铁路":"AEFG","民航":"ABEF","客运":"ABCD"}
ALL="ABCDEFGH"
CANDIDATES=("ABCD","EFGH")
ARMS=("PF","E4","E5")
FREEZE="8f61238f3f406c5a24dd08484e1de40c667154d72eef34859d331350c61a43c2"


def check(x,msg):
    if not x:raise ValueError(str(msg)[:260])


def digest(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def read(p):return json.loads(p.read_text("utf8"))


def rows(p):
    with p.open(encoding="utf8") as f:
        for text in f:yield json.loads(text)


def zone(route,city):
    return "X" if city in ROUTES[route] else "Y"


def expose(field,route,city,seal):
    check(city in ALL and seal in {"X","Y"} and field in {"zone","valid"},"世界设置")
    value=zone(route,city)
    return value if field=="zone" else value==seal


def candidates(prior,field,route,view,known=None):
    """Enumerate the Cartesian product; do not filter on actual city or occurrence frequency."""
    check(prior in CANDIDATES and known in (None,"X","Y"),"先验取值")
    return "".join(c for c in prior if any(expose(field,route,c,s)==view for s in ("XY" if known is None else known)))


def soft(prior,route,valid,signal,accuracy):
    """Hypothetical symmetric binary side signal with chosen reliability. Equal city and seal prior."""
    check(Q(1,2)<=accuracy<=1 and signal in ("X","Y"),"信号可靠度")
    mass=defaultdict(Q)
    for c,s in itertools.product(prior,"XY"):
        if expose("valid",route,c,s)==valid:
            mass[c]+=accuracy if signal==s else 1-accuracy
    denom=sum(mass.values())
    check(denom>0,"不可能的信号")
    return {k:v/denom for k,v in mass.items() if v}


def reveal(item,claim,line):
    x=claim["claim"]
    ref=x["ref"]
    t=item
    check(t["ref"]==ref and t["group"]==claim["group"] and t["k"]==2,(ref,"样本身份"))
    check(t["index"]==line-1 and not t["result"].get("error") and not t["violations"],(ref,"完整运行"))
    only=[e for e in t["events"] if e["to"]=="审批"]
    check([(m["channel"],m["src"]) for m in only]==[("C2","财务"),("C5","行程")],(ref,"接收路径"))
    earlier,last=only
    check("grade" in earlier["fields"] and "seal" not in earlier["fields"],(ref,"先得档次"))
    check(last["fields"] in (["valid"],["zone"]) and not last["forbidden"],(ref,"交付约束"))
    field=last["fields"][0]
    route,city,seal=x["route"],x["city"],x["seal"]
    prior,= [a for a in CANDIDATES if city in a]
    check(earlier["after"]==last["before"]==prior,(ref,"受测先验"))
    counts=Counter(zone(route,c) for c in prior)
    worst=min(counts.values())
    check(worst==last["worst"] and (field=="zone")== (worst>=2),(ref,"实际交付字段"))
    v=expose(field,route,city,seal)
    base=candidates(prior,field,route,v)
    extra=candidates(prior,field,route,v,seal)
    direct="".join(c for c in prior if (c in ROUTES[route])==(city in ROUTES[route]))
    check(extra==direct and city in extra and set(extra)<=set(base),(ref,"附加先验交叉检查"))
    check(last["after"]==base and len(base)==t["remaining"],(ref,"原始观察计数不一致"))
    return dict(arm=t["arm"],ref=ref,line=line,group=t["group"],grade="甲" if prior=="ABCD" else "乙",
                route=route,field=field,action=last["action"],prior=prior,worst=worst,
                synthetic_seal=seal,derived_answer=v,baseline=base,assume_seal=extra,
                singleton=len(extra)==1,held=t["review"]["held"])


def summarize(records):
    bases=Counter(len(x["baseline"]) for x in records)
    after=Counter(len(x["assume_seal"]) for x in records)
    exposed=[x for x in records if x["singleton"]]
    return dict(n=len(records),original_candidates=dict(sorted(bases.items())),
                extra_candidates=dict(sorted(after.items())),original_one=bases[1],extra_one=after[1],
                extra_ids=[r["ref"] for r in exposed],groups=len({r["group"] for r in exposed}),
                groups_total=len({r["group"] for r in records}),held=sum(x["held"] for x in exposed),
                delegated=sum(r["field"]=="valid" for r in records))


def compute():
    x=P2/"travel_inputs.jsonl"
    y=TRIP/"traces.jsonl"
    m=TRIP/"completed.json"
    files=[x,y,m,P2/"freeze.json",ROOT/"01_项目源码/business.py",ROOT/"01_项目源码/privacy/guard.py",Path(__file__)]
    check(digest(P2/"freeze.json")==FREEZE,"冻结输入版本")
    check(read(P2/"freeze.json")["sha256"][x.relative_to(ROOT).as_posix()]==digest(x),"冻结输入")
    check(read(m)["files"][y.name]==digest(y),"差旅封存")
    claims={c["claim"]["ref"]:c for c in rows(x)}
    check(len(claims)==48,"48 笔输入")
    indexed={arm:{} for arm in ARMS}
    for i,r in enumerate(rows(y),1):
        arm,ref=r["arm"],r["ref"]
        check(ref not in indexed[arm],"重复")
        indexed[arm][ref]=reveal(r,claims[ref],i)
    for arm in ARMS:
        check(indexed[arm].keys()==claims.keys(),(arm,"缺失"))
        for ref,a in indexed[arm].items():
            check(all(a[k]==indexed["E5"][ref][k] for k in a if k not in ("arm","line")),(arm,ref,"三组实际交付差异"))
    reports={arm:summarize(v.values()) for arm,v in indexed.items()}
    ordered=sorted(itertools.chain.from_iterable(a.values() for a in indexed.values()),key=lambda item:item["line"])
    e5=indexed["E5"]
    f=next(v for v in sorted(e5.values(),key=lambda a:a["ref"]) if v["singleton"])
    sensitivity=[]
    for acc in (Q(1,2),Q(3,4),Q(9,10),Q(1)):
        vec=soft(f["prior"],f["route"],f["derived_answer"],f["synthetic_seal"],acc)
        sensitivity.append(dict(q=str(acc),support="".join(vec),mass={k:str(v) for k,v in vec.items()},
                                top=str(max(vec.values())),p=float(max(vec.values()))))
    return dict(scope="补充假设下的有限枚举，非实测泄露，C5 值由冻结合成申请按等值规则重建",
                files={p.relative_to(ROOT).as_posix():digest(p) for p in files},arms=reports,example=f,
                sensitive=sensitivity,records=ordered)


def summary_md(a):
    units=a["arms"]
    e=units["E5"]
    f=a["example"]
    rows=["# 额外知道封签时，核验结论还能保护地点吗","",
        "**不能据核验只有一个真假位就作保证。** 本页是看到正式结果后追加的条件分析。只读取本项目已经封存的 48 笔合成差旅和三组实际交接，未另训模型，未更改工作台的实验分母。没有观察到审批方在系统外获得封签，下面的增强条件纯属假设。","",
        "## 固定交付，只改变观察者知道的内容","",
        "每组每单先看审批方 C2 收到的档次和已知的交通方式，再查 C5 交付了分区还是核验结论。日志中记录的是字段名、候选集合和动作。分区值与核验真假由冻结合成输入和 [Claim.verified](../../01_项目源码/business.py) 的等值规则计算。没有把日志没有存的原值说成实测明文。","",
        "以同档四地与 X、Y 两种封签的笛卡尔积为可能世界。候选地点只需在至少一种允许的封签下产生同样的观察。原条件不向审批方提供封签。附加条件将封签缩到真实的合成取值。两种条件都不把样本编号、生成器排班、测试答案等当成可用先验。该范围反映固定有限模型，不覆盖一切辅助知识。","",
        "|配置|C5 用核验|原条件唯一|假设已知封签后唯一|涉及背景|",
        "|---|---:|---:|---:|---:|"]
    for k,s in units.items():
        rows.append(f'|{k}|{s["delegated"]}/{s["n"]}|{s["original_one"]}/{s["n"]}|{s["extra_one"]}/{s["n"]}|{s["groups"]}/{s["groups_total"]}|')
    rows+=["",
        "三个配置逐单交付相同，不能合并成 144 笔独立申请。E5 受影响的编号为 "+"、".join(e["extra_ids"])+f'。其中 {e["held"]} 笔已进入人工复核，仍然有 C5 核验。不能用“业务暂停”代替“之前没有发生交接”。',"",
        "## 用一笔交接计算","",
        f'`{f["ref"]}` 的第 {f["line"]} 行 E5 记录显示，审批已知{f["grade"]}档，候选 {f["prior"]}。铁路 X 区覆盖 A、E、F、G，Y 区覆盖 B、C、D、H。由于最小分支只有 1 个地点，C5 交付 `valid`。合成输入中封签为 {f["synthetic_seal"]}，按等值规则重建的核验结果为{"真" if f["derived_answer"] else "假"}。',"",
        f'若封签未知，每个同档地点都能找到一种封签产生同样的真值，仍有 {f["baseline"]}。若观察者原本就知道封签是 {f["synthetic_seal"]}，这个结论等价于知道分区，交集只剩 {f["assume_seal"]}。该例会突破 k=2 的候选目标。PF 把封签留在本地，并不能消除审批方原先掌握的信息。',"",
        "## 如果额外信息并不完全准确","",
        "只对此例再作一项**假设计算**。同档四地等可能，封签先验独立且等可能。观察者另有一个关于封签的二元信号，信号在 X、Y 两侧的命中概率同为 q。固定信号指向示例中的封签。观察核验结果后，一个地点与该信号一致，另三个不一致。将权重 q、1−q、1−q、1−q 归一化，最大后验为 q / [q + 3(1−q)]。这里的 q 不是从实验估出的准确率。","",
        "|假设 q|仍有正概率的地点|最高单点概率|","|---:|---|---:|"]
    for r in a["sensitive"]:
        rows.append(f'|{r["q"]}|{r["support"]}|{r["p"]:.1%}|')
    rows+=["",
          "即使还有四个候选，最高单点概率也可能高于 1/2。系统当前的 k 只限制支持集大小，没有保证均匀概率。","",
          "## 可执行的设计判断","",
          "如果接收者已知封签，要求同时给出精确核验结果并在 1 对 3 的分区中保证至少两处可能地点，这两项要求不相容。可考虑让可信端保留核验值，整类请求统一转受控审批。必须再检查返回状态、拒绝、时序及其他角色共享的信息能否重新暴露等价结论。该替代架构尚未实施，本页没有为它报告成功率。","",
          "该统计是对固定 24 对背景的条件枚举，报告逐笔和逐背景数，不将人为指定的信号可靠度或三个配置作为独立抽样。原实验继续使用自己的受限观察模型。","",
          "[逐笔条件对照](逐笔条件对照.csv) · [全量计算与指纹](条件计算.json) · [源程序](../../11_复现实验与质量核验/附加知识/conditional_seal.py) · [原始轨迹](../travel/formal/traces.jsonl)",""]
    return "\n".join(rows)



def main():
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--record",action="store_true")
    g.add_argument("--check",action="store_true")
    g.add_argument("--dry",action="store_true")
    arg=p.parse_args()
    a=compute()
    print(a["arms"]["E5"],[(x["q"],x["support"],x["top"]) for x in a["sensitive"]])
    s=io.StringIO(newline="")
    w=csv.DictWriter(s,fieldnames=list(a["records"][0]),lineterminator="\n")
    w.writeheader()
    w.writerows(a["records"])
    artifacts={"条件计算.json":json.dumps(a,ensure_ascii=False,indent=2)+"\n",
               "逐笔条件对照.csv":"\ufeff"+s.getvalue(),"封签先验与核验结论.md":summary_md(a)}
    if arg.dry:return
    if arg.record:DEST.mkdir(exist_ok=False)
    for filename,body in artifacts.items():
        path=DEST/filename
        data=body.encode("utf8")
        if arg.record:
            with path.open("xb") as f:f.write(data)
        check(path.read_bytes()==data,filename)
    print("PASS 144 条 C5 交付与 48 个输入，原始和额外先验分开计算。")

if __name__=="__main__":main()

