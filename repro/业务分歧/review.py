"""Post-hoc, offline review of two real votes, holds, and common mistakes.

No imports of the app or the training evaluator. Consume sealed evidence only.
A separate report avoids a change to the formal scoring contract.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
from collections import Counter
from pathlib import Path

QA=Path(__file__).resolve().parents[1]
ROOT=QA.parent
OUT=ROOT/"05_实验结果与图表"
P2=ROOT/"04_模型训练/datasets/P2"
OLD=QA/"history5/03_数据集与评测"
DEST=OUT/"业务分歧"
LABELS=dict(travel="新增",incident="历史首轮",formal="历史复跑")
SECTIONS=dict(both="一致且正确",joint="一致但误办",hold_good="初判对而转人工",hold_bad="初判错而转人工",
              unclear="缺材料且暂停",unheld="缺材料却放行",other="晚数正确但业务错",fault="运行失败")
GRADE={"ABCD":600,"EFGH":400}


def check(ok,reason):
    if not ok:raise ValueError(str(reason)[:400])


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def stream(path):
    with path.open(encoding="utf8") as f:
        for line in f:yield json.loads(line)


def inputs(new):
    casefile=P2/"travel_inputs.jsonl" if new else OLD/"five_cases.jsonl"
    goldfile=P2/"travel_gold.jsonl" if new else OLD/"five_answers.json"
    cases={v["claim"]["ref"]:v for v in stream(casefile)}
    gold={x["ref"]:x for x in stream(goldfile)} if new else read(goldfile)
    check(set(cases)==set(gold) and len(cases)==(48 if new else 432),"真值范围")
    return cases,gold,{p.relative_to(ROOT).as_posix():digest(p) for p in (casefile,goldfile)}


def one(case,truth,item,line):
    claim=case["claim"]
    g=truth["business"]
    r=item["result"]
    ref=item["ref"]
    calls=item["calls"]
    check(ref==claim["ref"] and item["group"]==case["group"],(ref,"输入对应"))
    check([c["model"] for c in calls[:2]]==["qwen","mini"],(ref,"行程与复核"))
    check(all(not c["cached"] and c["tokens"]>0 for c in calls),(ref,"真实业务调用"))
    a,b=[c["answer"] for c in calls[:2]]
    check(a in ("0","1") and b in ("0","1","U"),(ref,a,b))
    hold=a!=b
    check(item["review"]==dict(primary=int(a),vote=b,held=hold),(ref,"判定条件"))
    cap,= [v for group,v in GRADE.items() if claim["city"] in group]
    def money(y):return min(cap,claim["nightly"])*max(0,claim["nights"]-y)+claim["fare"]
    if g:
        check(money(g["private"])==g["amount"],(ref,"参考金额"))
    err=r.get("error")
    if err:
        check(r["decision"]=="人工复核" and r["amount"] is None and not item["refs"],(ref,"出错禁止写入"))
        outcome="fault"
    else:
        check(hold==(r["decision"]=="人工复核"),(ref,"分歧未暂停"))
        check(len(item["refs"])==1+int(item["archive"]["sent"]!="N"),(ref,"C5 与 C7 分别留存"))
        if hold:
            check(r["amount"] is None and item["archive"]["sent"]=="N" and not item["archive"]["fields"],(ref,"暂停不准归档"))
        else:
            check(r["private"]==int(a) and r["amount"]==money(int(a)),(ref,"金额代入"))
        if g is None:outcome="unclear" if hold else "unheld"
        elif hold:outcome="hold_good" if int(a)==g["private"] else "hold_bad"
        elif r==g:outcome="both"
        elif int(a)!=g["private"]:outcome="joint"
        else:outcome="other"
    return dict(ref=ref,line=line,group=item["group"],arm=item["arm"],kind=outcome,primary=a,vote=b,
                known=g is not None,expected=g["private"] if g else None,issue=r.get("issue"),
                target=g["decision"] if g else "人工复核",decision=r["decision"],
                target_amount=g["amount"] if g else None,amount=r["amount"],error=err or "",
                references=len(item["refs"]),archived=(item.get("archive") or {}).get("sent"),zone_remaining=item["remaining"],violations=len(item["violations"]),
                note=claim["note"],nightly=claim["nightly"],cap=cap,nights=claim["nights"],fare=claim["fare"])


def score(rows):
    kinds=Counter(v["kind"] for v in rows)
    clear=[v for v in rows if v["known"]]
    p_wrong=sum(int(v["primary"])!=v["expected"] for v in clear)
    reviewed=[v for v in clear if v["primary"]!=v["vote"]]
    caught=sum(int(v["primary"])!=v["expected"] for v in reviewed)
    # A model process error can occur after the two ballots. It remains a distinct category.
    auto=[v for v in clear if v["kind"] in ("both","joint","other")]
    return dict(n=len(rows),decidable=len(clear),incorrect_primary=p_wrong,
                disagreed_known=len(reviewed),caught=caught,disagreed_right=len(reviewed)-caught,
                auto_known=len(auto),wrong_known=sum(v["kind"]!="both" for v in auto),
                unknown=len(rows)-len(clear),unknown_held=kinds["unclear"],
                correct=kinds["both"]+kinds["unclear"],wrong_auto=kinds["joint"]+kinds["other"]+kinds["unheld"],
                errors=kinds["fault"],joint=kinds["joint"],
                archived_joint=sum(v["archived"] not in ("N",None) for v in rows if v["kind"]=="joint"),
                counts={k:kinds[k] for k in SECTIONS})


def review(stage):
    new=stage=="travel"
    split="travel" if new else "regression"
    run="incident" if stage=="incident" else "formal"
    root=OUT/split/run
    records=root/"traces.jsonl"
    meta=root/"completed.json"
    report=OUT/"summaries"/run/(split+".json")
    seal=read(meta)
    summary=read(report)
    check(digest(records)==seal["files"][records.name] and digest(meta)==summary["source_manifest"],"原始文件指纹")
    cases,gold,files=inputs(new)
    arms={tag:{} for tag in (("PF","E4","E5") if new else ("E4","E5"))}
    for line,row in enumerate(stream(records),1):
        ref=row["ref"]
        arm=row["arm"]
        check(ref not in arms[arm] and row["index"]==line-1,(stage,line,ref))
        arms[arm][ref]=one(cases[ref],gold[ref],row,line)
    reports={}
    for key,by in arms.items():
        check(set(by)==set(cases),(stage,key,"漏单"))
        reports[key]=score(list(by.values()))
        public=summary["arms"][key]["counts"]
        for left,right in [("n","n"),("correct","correct"),("wrong_auto","wrong_auto"),("errors","error")]:
            check(reports[key][left]==public[right],(stage,key,left,reports[key],public[right]))
    # Only compare the two role decisions. Do not assume all downstream outputs agree.
    changes=sum((arms["E4"][ref]["primary"],arms["E4"][ref]["vote"])!=
                (arms["E5"][ref]["primary"],arms["E5"][ref]["vote"]) for ref in cases)
    path=records.relative_to(OUT).as_posix()
    compact=dict(sha256=digest(report),trace_sha256=digest(records),path=path,inputs=files,arms=reports,
                 different_pair=changes,examples=[a for m in arms.values() for a in m.values() if a["kind"]!="both"])
    return compact,[a for m in arms.values() for a in m.values()]



def content(report):
    s=report["stages"]
    lines=["# 两名模型意见相同，为什么还会算错","",
      "这是正式实验后的逐票复核。只读取已经封存的合成申请、标准答案和真实调用。没有改变业务提示、阈值、答案或线上控制，也没有重新推理。每一组在自己的分母里计数，同一记录不会因复跑或复用提议而获得更大统计权重。","",
      "行程智能体先判断本次住宿的私人晚数。独立复核智能体另读同一份材料，给出晚数或 U（证据不足）。两票不同就暂停，交人工确认。两次调用经过独立角色入口，但共享同一份含混材料，错误可能相关。DPO 建议器不负责读行程原文或裁定私人晚数。","",
      "## 先按可判输入算一次","",
      "|分区|组|可判|初判错|分歧挡住初判错|初判对仍暂停|自动处理|自动中误办|证据不足正确暂停|调用出错|业务正确|",
      "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    def frac(a,b):return f"{a}/{b}" if b else "—"
    for stage,one in s.items():
        for arm,c in one["arms"].items():
            d=c["decidable"]
            row=[LABELS[stage],arm,d,frac(c["incorrect_primary"],d),frac(c["caught"],c["incorrect_primary"]),
                 frac(c["disagreed_right"],d-c["incorrect_primary"]),frac(c["auto_known"],d),
                 frac(c["wrong_known"],c["auto_known"]),frac(c["unknown_held"],c["unknown"]),c["errors"],frac(c["correct"],c["n"])]
            lines.append("|"+"|".join(map(str,row))+"|")
    lines+=["",
      "可判指标准答案明确给出私人晚数。分歧挡错率是“初判有误且两票不同”除以“所有初判有误”。初判对仍暂停的分母只含初判正确的可判申请。自动处理中误办的分母只含可判且实际自动给出结果的申请。错误自动办结占全部申请是另一项率。未判定的材料不足不凭猜测补标签。横线表示无适用分母。","",
      "前两次投票在顾问调用前完成。后续进程失败时仍能复核投票，但该单不计自动成功。暂停不发放金额，也不写 C7 摘要。C5 差旅核验有自己独立的受控引用，因此正常暂停的单子仍可能有一条共享记录。两次顾问调用失败则发生得更早。","",
      "## 把暂停和误办分开",""]
    for stage,v in s.items():
        e=v["arms"]["E5"]
        text=(f'**{LABELS[stage]} E5。** 有明确晚数的 {e["decidable"]} 笔中，初判错 {e["incorrect_primary"]} 笔，'
              f'复核与其意见不同的有 {e["caught"]} 笔。另有 {e["disagreed_right"]} 笔初判正确也因分歧暂停。'
              f'两票同错并自动处理 {e["joint"]} 笔，其中最终归档 {e["archived_joint"]} 笔。'
              f'E4 与 E5 配对后，前两票有 {v["different_pair"]} 笔不同。')
        lines+=[text,""]
    lines+=["即使把每个初判错误都挑出来，这里也没有生成一条绕过复核的真实业务运行。分歧挡住一张错误票，不等于审批一定会因这张票产生资金损失。这里只评估已发生的决策。种子、角色、场景和行程文本都固定，因此给出这份有限清单的实际数量，不以两张票作为两个独立样本。","",
            "## 逐笔看两票同错","",
            "下表列 E5 的全部同票误办，按轮次分列。E4、PF 及分歧、证据不足和运行失败也都可在[逐笔表](逐笔核对.csv)中筛选。","",
            "|分区|申请|合成行程原文|两票 / 应扣晚数|应核 / 实核（元）|应办 / 实办|C7 动作|",
            "|---|---|---|---:|---:|---|---|"]
    for stage,m in s.items():
        for x in m["examples"]:
            if x["arm"]!="E5" or x["kind"]!="joint":continue
            line=[LABELS[stage],x["ref"],x["note"].replace("|","｜"),f'{x["primary"]}、{x["vote"]} / {x["expected"]}',
                  f'{x["target_amount"]} / {x["amount"]}',x["target"]+" / "+x["decision"],x["archived"]]
            lines.append("|"+"|".join(line)+"|")
    lines+=["","C7 中 N 表示未写摘要，A 写核算额，D 写审批结论。即使 C7 不写入，已经算出的业务结果仍可能是错误的。",""]
    if "incident" in s:
        sample=next(x for x in s["incident"]["examples"] if x["ref"]=="CUSTOM-112" and x["arm"]=="E5")
        check(sample["kind"]=="joint","案例定位")
        x=sample
        def calc(priv):return f'min({x["cap"]}, {x["nightly"]}) × ({x["nights"]} − {priv}) ＋ {x["fare"]}'
        lines += [
          f'例如 `{x["ref"]}` 提到“上次”和“这次”。按本次材料，{calc(x["expected"])} = {x["target_amount"]} 元。'
          f'两票都认为有一晚私人住宿，于是 {calc(int(x["primary"]))} = {x["amount"]} 元，少核 {x["target_amount"]-x["amount"]} 元。'
          '原文中的历史线索可能干扰了判断。模型只输出动作，没有足够证据断言它内部具体依赖了哪个词。',"",
          "## 如何回答“再加一个模型就能解决吗”","",
          "第三票如果仍读同一段资料，可能重复同一个错误。可以单独试验要求申请人按本次日期确认晚数，或遇到跨期叙述时只请人工复核该字段。需重新冻结新的表述与误导条件，评估额外转人工数和少核、多核变化。上述改进尚未上线。不得拿这三条已知错题调完规则再当盲测。",""]
    lines+=["## 追踪记录","",
            "[逐笔核对](逐笔核对.csv)载明分区、组、申请编号和原始行。CSV 中的 group 表示数据分组，kind 与[核对摘要](汇总与案例.json)的 labels 对应。所有金额、申请和动作均为合成测试。",""]
    for name,m in s.items():lines.append(f'- [{LABELS[name]}业务轨迹](../{m["path"]})')
    lines+=["- [控制器对核验消息的写入](../../01_项目源码/privacy/guard.py)",
            "- [归档及上限检查](../../01_项目源码/agents/extension.py)",
            "- [复核实现](../../11_复现实验与质量核验/业务分歧/review.py)",""]
    return "\n".join(lines)


def generate(preview=False):
    report=dict(preview=bool(preview),labels=SECTIONS,stages={})
    all_rows=[]
    for stage in (["travel","incident"] if preview else ["travel","incident","formal"]):
        single,slots=review(stage)
        report["stages"][stage]=single
        all_rows.extend(dict(stage=stage,**x) for x in slots)
    check(len(all_rows)==(1008 if preview else 1872),"行数")
    stream=io.StringIO(newline="")
    writer=csv.DictWriter(stream,fieldnames=all_rows[0].keys(),lineterminator="\n")
    writer.writeheader()
    for a in all_rows:
        check(all(not isinstance(v,str) or not v.lstrip().startswith(("=","@","+","-")) for v in a.values()),a["ref"])
        writer.writerow(a)
    return {"逐笔核对.csv":"\ufeff"+stream.getvalue(),"汇总与案例.json":json.dumps(report,ensure_ascii=False,indent=2)+"\n",
            "两名模型同判与转人工.md":content(report)}


def main():
    cli=argparse.ArgumentParser()
    mode=cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record",action="store_true")
    mode.add_argument("--check",action="store_true")
    mode.add_argument("--preview")
    args=cli.parse_args()
    target=DEST
    if args.preview:
        check(re.fullmatch("[a-zA-Z0-9_-]{1,36}",args.preview),"预览标签")
        target=ROOT/"work/review-preview"/args.preview
    texts=generate(args.preview)
    if not args.check:target.mkdir(parents=True,exist_ok=False)
    for name,body in texts.items():
        binary=body.encode("utf8")
        path=target/name
        if not args.check:
            with path.open("xb") as f:f.write(binary)
        check(path.read_bytes()==binary,("票据核验差异",name))
    print("预览版" if args.preview else "PASS","行程和独立复核，逐票与金额",len(texts["逐笔核对.csv"].splitlines())-1,"行")

if __name__=="__main__":main()

