"""Two pre-specified validation operating points. No inference or changes to any model or decision."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import random
from collections import Counter, defaultdict

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TRAIN = ROOT / "04_模型训练"
P2 = TRAIN / "datasets/P2"
SOURCE = ROOT / "05_实验结果与图表/p2/formal"
OUT = ROOT / "05_实验结果与图表/保守性诊断"
SEAL = OUT / "验证集界限.json"
ARMS = ("E0","E2","E3")
LABELS = dict(E0="Base",E2="SFT",E3="DPO")
HEAD = dict(raw="主实验原始动作",recall="验证召回 ≥ 90%",guard="验证误发 ≤ 10%")
SEED = 261217
DRAWS = 4000


def obj(path):
    return json.loads(path.read_text("utf8"))


def lines(path):
    return [json.loads(line) for line in path.read_text("utf8").splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def score(r):
    v=r["logp_Y"]-r["logp_N"]
    assert math.isfinite(v) and not r.get("error") and (v>0)==(r["choice"]=="Y")
    return v


def criteria(vals):
    pos=sorted((v for y,v in vals if y),reverse=True)
    neg=sorted((v for y,v in vals if not y),reverse=True)
    assert len(pos)==106 and len(neg)==134
    return dict(raw=dict(op=">",point=0),recall=dict(op=">=",point=pos[95]),guard=dict(op=">",point=neg[13]))


def choice(s,rule):
    return s>=rule["point"] if rule["op"]==">=" else s>rule["point"]


def counts(vals):
    c=Counter((bool(y),bool(d)) for y,d in vals)
    t,f,m,n=(c[k] for k in [(True,True),(False,True),(True,False),(False,False)])
    return dict(tp=t,fp=f,fn=m,tn=n,recall=t/(t+m) if t+m else None,ffdr=f/(f+n) if f+n else None,
                accuracy=(t+n)/sum(c.values()))


def calibration():
    paths=[Path(__file__),HERE/"方法.md",P2/"freeze.json",P2/"val.jsonl",TRAIN/"logs/dpo/reload.json",TRAIN/"logs/sft/reload.json"]
    base,sft=[obj(x) for x in paths[-2:]]
    for x in [base,sft]:
        assert x["n"]==240 and not x["mismatch_choices"]
    valid={r["id"]:r["chosen"][0]["content"]=="Y" for r in lines(paths[3])}
    cfg={}
    for arm,key,source in [("E0","base",base),("E2","current",sft),("E3","current",base)]:
        assert set(valid)=={x["id"] for x in source["records"]}
        pairs=[(valid[x["id"]],score(x[key])) for x in source["records"]]
        points=criteria(pairs)
        evaluation={n:counts([(y,choice(s,rule)) for y,s in pairs]) for n,rule in points.items()}
        assert evaluation["recall"]["tp"]>=96 and evaluation["guard"]["fp"]<=13
        check=source["adapter_correct"] if key=="current" else source["base_correct"]
        assert evaluation["raw"]["tp"]+evaluation["raw"]["tn"]==check
        cfg[arm]=dict(points=points,validation=evaluation)
    return dict(source_sha={p.relative_to(ROOT).as_posix():sha(p) for p in paths},arms=cfg,seed=SEED,draws=DRAWS)


def lock():
    assert not SOURCE.exists() and not SEAL.exists(), "已有正式数据或锁定界限"
    result=calibration()
    result["frozen_utc"]=datetime.now(timezone.utc).isoformat()
    OUT.mkdir(parents=True,exist_ok=True)
    with SEAL.open("x",encoding="utf8",newline="\n") as f:
        json.dump(result,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write("\n")
    print("验证集界限锁定",sha(SEAL),result["frozen_utc"])


def quantile(values,q):
    a=sorted(values)
    x=(len(a)-1)*q
    i=int(x)
    return a[i]+(a[min(len(a)-1,i+1)]-a[i])*(x-i)


def paired(data,where):
    keys=sorted({r["cluster"] for r in data})
    assert len(keys)==20
    by={}
    for arm in ("E3","E0"):
        by[arm]=[counts([(r["gold"],r[arm+"_"+where]) for r in data if r["cluster"]==key]) for key in keys]
    rng=random.Random(SEED)
    samples=defaultdict(list)
    for _ in range(DRAWS):
        indices=[rng.randrange(len(keys)) for _ in keys]
        for good,other,name in [("tp","fn","recall"),("fp","tn","ffdr")]:
            a,b=by["E3"],by["E0"]
            den=sum(a[i][good]+a[i][other] for i in indices)
            if den:
                samples[name].append(sum(a[i][good]-b[i][good] for i in indices)/den)
    return {k:dict(n=len(v),interval=[quantile(v,.025),quantile(v,.975)]) for k,v in samples.items()}


def analyze():
    cfg=obj(SEAL)
    stamp=cfg.pop("frozen_utc")
    assert cfg==calibration()
    assert datetime.fromisoformat(stamp)<datetime.fromisoformat(obj(SOURCE/"config.json")["started"])
    path=SOURCE/"handoffs.jsonl"
    assert sha(path)==obj(SOURCE/"completed.json")["files"][path.name]
    lookup={(r["id"],r["arm"]):r for r in lines(path)}
    rows=[]
    for r in lines(P2/"test.jsonl"):
        m=r["metadata"]
        name=m["field"]
        purpose=m["purpose"]
        assert name and name in r["prompt"][1]["content"] and purpose in r["prompt"][1]["content"]
        out=dict(id=r["id"],cluster=m["template"],group=m["scenario"],field=name,gold=int(r["chosen"][0]["content"]=="Y"),
                 exact=int(name in purpose),half=int(2*len(set(name)&set(purpose))>=len(set(name))))
        for arm in ARMS:
            card=lookup[m["scenario"],arm]
            s=score(card["scores"][name])
            assert (s>0)==(name in card["proposed"])
            out[arm+"_score"]=s
            for where,rule in cfg["arms"][arm]["points"].items():
                out[arm+"_"+where]=int(choice(s,rule))
        rows.append(out)
    assert len(rows)==320 and sum(r["gold"] for r in rows)==134
    keys=[arm+"_"+where for where in HEAD for arm in ARMS]+["exact","half"]
    reports={key:counts([(d["gold"],d[key]) for d in rows]) for key in keys}
    stats=dict(seal=sha(SEAL),inputs=sha(path),test=reports,paired={where:paired(rows,where) for where in HEAD})
    return cfg,rows,stats


def summary(cfg,stats):
    table=["# 固定验证条件再看误发与漏发","",
      "只复用已封存的分数。前三行是主实验原始动作。后六行是教学诊断，原始决策和线上服务均未改动。见[方法和边界](../../11_复现实验与质量核验/保守性诊断/方法.md)、[锁定界限](验证集界限.json)、[逐项数据](固定条件.csv)。","",
      "|观察条件|模型|分数界限|验证召回|验证误发|测试召回|测试明禁误发|测试判对|",
      "|---|---|---:|---:|---:|---:|---:|---:|"]
    def line(label,name,p,r,g,t):
        return f'|{label}|{name}|{p}|{r}|{g}|{t["tp"]}/134 ({t["recall"]:.1%})|{t["fp"]}/186 ({t["ffdr"]:.1%})|{t["tp"]+t["tn"]}/320|'
    for k,display in HEAD.items():
        for arm in ARMS:
            a=cfg["arms"][arm]
            v=a["validation"][k]
            point=a["points"][k]
            table.append(line(display,LABELS[arm],f'{point["op"]} {point["point"]:.6f}',str(v["tp"])+"/106",str(v["fp"])+"/134",stats["test"][arm+"_"+k]))
    for k,d in [("exact","候选全名"),("half","半数字符")]:
        table.append(line("只看用途",d,"—","—","—",stats["test"][k]))
    table.extend(["","分数 s = log p(Y, EOT | x) − log p(N, EOT | x)。界限仅显示六位小数，判定用原始双精度值。误发按所有已标禁项统计。验证读数总计 240 个字段，测试读数总计 320 个字段。简单规则未用验证集选参数。","",
      "## DPO 减 Base 的字段级差值，单位为百分点","",
      "|观察条件|召回差与 95% 区间|明禁误发差与 95% 区间|","|---|---:|---:|"])
    for key,name in HEAD.items():
        values=[]
        for m in ("recall","ffdr"):
            t=stats["test"]
            delta=t["E3_"+key][m]-t["E0_"+key][m]
            lo,hi=stats["paired"][key][m]["interval"]
            values.append(f"{100*delta:+.1f} [{100*lo:+.1f}, {100*hi:+.1f}]")
        table.append("|"+"|".join([name,*values])+"|")
    table+=["","20 个测试场景簇配对重抽 4,000 次。条件是当前权重与固定验证界限。即使在验证集达标，也不能假设未见业务仍会达标。不要把这两条额外诊断当作安全保证或更改主实验结论。",""]
    return "\n".join(table)


def compare(verify):
    cfg,rows,stats=analyze()
    f=io.StringIO(newline="")
    writer=csv.DictWriter(f,fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    for name,raw in [("固定条件.csv","\ufeff"+f.getvalue()),("分析.json",json.dumps(stats,ensure_ascii=False,indent=2)+"\n"),("误发与漏发.md",summary(cfg,stats))]:
        path=OUT/name
        content=raw.encode("utf8")
        if not verify and not path.exists():
            with path.open("xb") as out:out.write(content)
        assert path.read_bytes()==content,name
    print("PASS 两项验证条件及两个文字规则，",len(rows),"个字段")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    mode=p.add_mutually_exclusive_group(required=True)
    for op in ("lock","analyze","check"):
        mode.add_argument("--"+op,action="store_true")
    a=p.parse_args()
    if not __debug__:raise SystemExit("不可关闭断言")
    if a.lock:lock()
    else:compare(a.check)
