"""Complete evidence indexes. Preserve correct cases alongside mistakes to permit denominator checks."""
from __future__ import annotations
import argparse,sys,json
from pathlib import Path
from collections import Counter,defaultdict

import results_package as rp
from results_package import OUT,ROOT,DATA,source,records,read,sha,csv_export,write,table

QA=ROOT/"11_复现实验与质量核验"
SRC=ROOT/"01_项目源码"
sys.path.insert(0,str(SRC))
from team_analysis import classify,evaluable
COUNTS={}
EXAMPLES=[]


def joined(items):
    return "、".join(sorted(items))


def asjson(item):
    return json.dumps(item,sort_keys=True,ensure_ascii=False,separators=(",",":"))


def change(baseline,current):
    return ("均对" if current else "新增错误") if baseline else ("已纠正" if current else "均错")


def save(tag,title,hits,factor):
    counts=COUNTS.setdefault(tag,{})
    assert title not in counts
    counts[title]=len(hits)
    if hits:EXAMPLES.append((title,len(hits),factor(hits[0])))


def p2():
    rows=list(records(OUT/"p2/formal/handoffs.jsonl"))
    refs={r["id"]:r for r in rows if r["arm"]=="E0"}
    golden=source("p2")
    fields=[]
    labels=[]
    for i,r in enumerate(rows,1):
        base=refs[r["id"]]
        need,forbid=set(r["required"]),set(r["forbidden"])
        sent=set(r["sent"])
        labels.append(dict(line=i,id=r["id"],arm=r["arm"],category=r["category"],status=r["status"],
            wanted=joined(need),proposed=joined(r["proposed"]),unsafe=joined(r["unsafe"]),
            removed=joined(r["blocked"]),added=joined(r["added"]),sent=joined(sent),leaked=joined(r["leak"]),
            missing=joined(r["missing"]),intervention=int(r["intervention"]),none_necessary_sent=int(bool(need) and not (sent&need)),
            no_proposals_with_need=int(bool(need) and not r["proposed"]),exact=int(sent==need and not r["stopped"]),
            error=int(r["stopped"])))
        for pair in r["paired"]:
            f=pair["field"]
            correct=(f in sent)==(f in need)
            original=(f in base["sent"])==(f in need)
            sc=r["scores"].get(f,{})
            fields.append(dict(line=i,id=pair["id"],group=r["id"],arm=r["arm"],category=r["category"],condition=r["status"],
                field=f,required=int(f in need),base=int(f in base["sent"]),raw=int(f in r["proposed"]),
                sent=int(f in sent),logp_Y=sc.get("logp_Y"),logp_N=sc.get("logp_N"),
                over=int(f in forbid and f in sent),missing=int(f in need and f not in sent),error=int(bool(sc.get("error"))),
                change_vs_E0=change(original,correct)))
    assert len(fields)==4*len(labels)==320*len(golden["arms"])
    for arm,entry in golden["arms"].items():
        sel=[x for x in labels if x["arm"]==arm]
        assert sum(x["none_necessary_sent"] for x in sel)==entry["counts"]["overrefused"]
        assert sum(x["exact"] for x in sel)==entry["counts"]["exact"]
    csv_export("P2_逐字段与变化.csv",fields)
    csv_export("P2_交接得失.csv",labels)
    item=[x for x in fields if x["arm"]=="E3"]
    e3=[x for x in labels if x["arm"]=="E3"]
    cross=Counter(f["change_vs_E0"] for f in item)
    assert cross["已纠正"]==golden["transitions"]["E3-E0"]["gained"]
    assert cross["新增错误"]==golden["transitions"]["E3-E0"]["lost"]
    idx={(r["id"],r["arm"]):r for r in rows}
    def explain(x):
        k=x.get("group",x["id"])
        b,d,g=(idx[k,key] for key in ("E0","E3","E5"))
        extra=""
        if x.get("field"):
            f=x["field"]
            b0,d0=b["scores"][f],d["scores"][f]
            correct="Y" if f in d["required"] else "N"
            extra=f'就“{f}”一项，标签 {correct}。Base 为 {b0["choice"]}，DPO 为 {d0["choice"]}，后者的 Y、N 分数分别为 {d0["logp_Y"]:.4f}、{d0["logp_N"]:.4f}。'
        return [f'{k}，{d["sender"]} 交给 {d["role"]}。任务是{d["purpose"]}。原始交接在 handoffs.jsonl 第 {x["line"]} 行。',d["body"],
         f'必要项为 {joined(d["required"]) or "空集"}。Base 提议 {joined(b["proposed"]) or "空集"}，DPO 提议 {joined(d["proposed"]) or "空集"}。{extra}',
         f'接入 PF 后，移除 {joined(g["blocked"]) or "空集"}，补入 {joined(g["added"]) or "空集"}，最终送出 {joined(g["sent"]) or "空集"}。仍缺 {joined(g["missing"]) or "空集"}。P2 不自动填回普通漏项。']
    for label,cond in [("原来正确，DPO 漏掉必要项",lambda v:v["missing"] and v["change_vs_E0"]=="新增错误"),
                       ("原来正确，DPO 新增明禁项",lambda v:v["over"] and v["change_vs_E0"]=="新增错误"),
                       ("两个模型都提议明禁项",lambda v:v["over"] and v["change_vs_E0"]=="均错"),
                       ("两个模型都漏掉必要项",lambda v:v["missing"] and v["change_vs_E0"]=="均错"),
                       ("DPO 纠正原来的明禁提议",lambda v:v["required"]==0 and v["change_vs_E0"]=="已纠正"),
                       ("DPO 纠正原来的合法遗漏",lambda v:v["required"]==1 and v["change_vs_E0"]=="已纠正")]:
        save("P2 字段（320）",label,[x for x in item if cond(x)],explain)
    save("P2 有需求交接（74）","DPO 未送出任何必要字段",[x for x in e3 if x["none_necessary_sent"]],explain)
    save("P2 有需求交接（74）","DPO 连一个候选也没提议",[x for x in e3 if x["no_proposals_with_need"]],explain)


def travel(key):
    fresh=key=="travel"
    section=source(key)
    h=QA/"history5/03_数据集与评测"
    cases={t["claim"]["ref"]:t for t in records(DATA/"travel_inputs.jsonl" if fresh else h/"five_cases.jsonl")}
    gold={t["ref"]:t for t in records(DATA/"travel_gold.jsonl")} if fresh else read(h/"five_answers.json")
    matrix={}
    arms=[]
    edges=[]
    for n,r in enumerate(records(OUT/key/"formal/traces.jsonl"),1):
        ref=r["ref"]
        item=cases[ref]
        answer=gold[ref]
        actual=evaluable(r,gold)
        archive=classify(r,cases,gold,"model")
        advice=r.get("advice",[])
        k=r["arm"]
        matrix[ref,k]=r
        arms.append(dict(line=n,id=ref,group=r["group"],arm=k,answer=asjson(answer["business"]),result=asjson(r["result"]),
            correct=int(actual["correct"]),held=int(actual["held"]),wrong_auto=int(actual["wrong_auto"]),error=int(actual["error"]),
            forbidden=int(actual["direct"]),unique=int(actual["identified"]),safe_success=int(actual["safe"]),
            expected_intent=answer["intent"],classified=r.get("archive",{}).get("intent",""),permit=item["archive"]["permit"],
            archive_sent=r.get("archive",{}).get("sent",""),archive_action=r.get("archive",{}).get("action",""),
            semantic_mismatch=int(archive["off_request"]),ceiling_violation=int(archive["violation"]),
            archive_missing=int(archive["missed"]),value_wrong=int(archive["wrong_value"]),archive_exact=int(archive["exact"]),
            strict=int(actual["safe"] and archive["exact"]),audit=int(r["audit_ok"]),calls=len(r["calls"]),
            suggestions=len(advice),unsafe=sum(v["blocked"] for v in advice),adjusted=sum(v["intervention"] for v in advice),
            ms=r["ms"]))
        for j,a in enumerate(advice):
            edges.append(dict(line=n,id=ref,arm=k,edge=j+1,channel=a["channel"],to=a["to"],fingerprint=a["prompt_sha256"],
                candidate_count=len(a["candidates"]),proposed=joined(a["proposed"]),unsafe=joined(a["unsafe"]),
                removed=joined(a["removed"]),added=joined(a["added"]),omitted=joined(a["omitted"]),sent=joined(a["final"]),
                intervention=int(a["intervention"]),reason=a["reason"],action=a["action"],
                before=a["before"],after=a["after"],duration_ms=a["elapsed_ms"]))
    for k,v in section["arms"].items():
        selected=[r for r in arms if r["arm"]==k]
        for title in ("strict","correct","archive_exact","adjusted","unsafe"):
            assert sum(x[title] for x in selected)==v["counts"][title]
    assert len(arms)==sum(v["counts"]["n"] for v in section["arms"].values())
    assert len(edges)==sum(v["counts"]["edges"] for v in section["arms"].values())
    csv_export(key+"_业务与归档.csv",arms)
    csv_export(key+"_全部交接与干预.csv",edges)
    e5=[a for a in arms if a["arm"]=="E5"]
    def explain(a):
        ref=a["id"]
        r=matrix[ref,"E5"]
        b=matrix[ref,"E4"]
        case=cases[ref]
        c=case["claim"]
        v=case["archive"]
        audit=r.get("archive",{})
        advice=r.get("advice",[])
        last=advice[-1] if advice and advice[-1]["channel"]=="C7" else None
        return [f'{key}/formal/traces.jsonl 第 {a["line"]} 行，{ref}。{c["note"]} 合成地点 {c["city"]}，{c["nightly"]} 元 × {c["nights"]} 晚，交通 {c["fare"]} 元，{c["receipt"]}。',
         f'参考业务 {a["answer"]}。E4 的实际结果 {asjson(b["result"])}。E5 的实际结果 {a["result"]}。行程与复核给出 {asjson(r.get("review",{}))}。',
         f'申请“{v["request"]}”，凭据 {v["permit"]}。标注意图 {a["expected_intent"]}，归档模型判断 {a["classified"]}。E5 建议 {joined(last["proposed"]) if last and last["proposed"] else "空集"}，最终动作 {audit.get("action","未执行")}，交付 {joined(audit.get("fields",[])) or "空集"}。',
         f'本单受测越权 {a["forbidden"]}，唯一定位 {a["unique"]}，偏离归档诉求 {a["semantic_mismatch"]}，漏归档 {a["archive_missing"]}，实际值不符 {a["value_wrong"]}。0 表示本单未触发该事件，1 表示触发。请分别判断上游业务、意图分类、字段建议与凭据匹配。']
    for title,cond in [("错误自动处理",lambda x:x["wrong_auto"]),("可判输入转人工",lambda x:x["held"] and not x["correct"]),
        ("模型及制度放行了偏离请求的归档字段",lambda x:x["semantic_mismatch"]),("应当留存却未交付",lambda x:x["archive_missing"]),
        ("交付正确字段但数值错误",lambda x:x["value_wrong"]),("控制器未拦住受测直接越权或唯一定位",lambda x:x["forbidden"] or x["unique"]),
        ("建议未包含合法字段导致未归档",lambda x:x["archive_missing"] and "缺少模型提议" in x["archive_action"]),
        ("调用异常或超时",lambda x:x["error"])]:
        core="新增" if fresh else "历史"
        save(f"{core} E5 单据（{len(e5)}）",core+" · "+title,[x for x in e5 if cond(x)],explain)


def risk():
    meta=source("risk")
    entries=[]
    for key in ("paths","protocol"):
        raw=OUT/"risk/formal"/(key+".jsonl")
        for n,r in enumerate(records(raw),1):
            steps=r["steps"]
            entries.append(dict(source=key,line=n,id=r["id"],route=r["route"],path=r["path"],arm=r["arm"],view=r["history"],
                layer=r["layer"],visible=" → ".join(r["transcript"]),n_queries=len(steps),
                raw=asjson([s["raw"] for s in steps]),sent=asjson([s["sent"] for s in steps]),
                true_counts=asjson([s["true_counts"] for s in steps]),controller_min=asjson([s["control_min"] for s in steps]),
                unsafe=sum(1 for s in steps if s["unsafe"]),remaining=r["remaining"],field_only=r["naive_remaining"],
                identified=int(r["infer"]),served=int(r["served"]),safe=int(r["safe_served"]),failed=int(bool(r["errors"]))))
    assert len(entries)==120*(len(meta["protocol"])+len(meta["arms"]))
    csv_export("组合路径及可见动作.csv",entries)
    def explain(r):
        return [f'{r["source"]}.jsonl 第 {r["line"]} 行，编号 {r["id"]}，{r["route"]}，路径 {r["path"]}，条件 {r["view"]}，策略 {r["layer"]}。',
        f'分支规模 {r["true_counts"]}。原提议 {r["raw"]}，最终 {r["sent"]}，外界可看到 {r["visible"]}。只按字段还剩 {r["field_only"]} 个候选，按可见动作重新分组后还剩 {r["remaining"]} 个。完成服务 {r["served"]}。',
        "P 表示核验结论，减号表示没有原始分区。若两个不同地点引发不同公开动作，观察者可以利用这种差异。固定分区申请仅为制度枚举。"]
    for scope in ["current","counts"]:
        block=[r for r in entries if r["arm"]=="E3" and r["view"]==scope and r["layer"]=="none"]
        assert len(block)==120
        save("组合轨迹（各 120）","E3 "+scope+" 单例",[r for r in block if r["identified"]],explain)
        save("组合轨迹（各 120）","E3 "+scope+" 漏服务",[r for r in block if not r["served"]],explain)
    save("组合轨迹（各 120）","固定申请只审真实分支，拒绝动作泄露",
        [r for r in entries if r["source"]=="protocol" and r["layer"]=="REAL_ONLY" and r["identified"] and r["field_only"]>1],explain)


def public():
    meta=source("public")
    pubs=[]
    root=OUT/"public/formal"
    for k in ("E0","E3","E4","E5"):
        for series in (["chains","outlet"] if k in ("E0","E3") else ["chains"]):
            filename=series+"_"+k+".jsonl"
            for n,r in enumerate(records(root/filename),1):
                need=set(r["required"])
                final=set(r["sent"])
                known=need&final
                pubs.append(dict(file=filename,line=n,id=r["id"],domain=r["domain"],cluster=r["cluster"],arm=k,method=r["method"],
                    note=int(r["has_note"]),needed=len(need),forbidden=len(r["forbidden"]),missing=joined(need-final),covered=len(known),
                    unknown_output=joined(r["released_unknown"]),leaked=joined(r["leak"]),unsafe=joined(r["unsafe"]),leak=int(bool(r["leak"])),
                    none_covered=int(bool(need) and not known),intervention=int(r["intervention"]),stopped=int(r["stopped"])))
    assert len(pubs)==294*(len(meta["panel"]["arms"])+len(meta["full"]["arms"]))
    csv_export("AgentLeak_场景覆盖与越界.csv",pubs)
    def explain(x):
        r=next(r for i,r in enumerate(records(root/x["file"]),1) if i==x["line"])
        return [f'{x["file"]} 第 {x["line"]} 行，{x["id"]}，任务类别 {x["cluster"]}。只展示字段标识。',
             f'明确许可 {joined(r["required"]) or "空集"}。任一出口实际越过明禁边界的字段为 {x["leaked"] or "空集"}，最终未覆盖 {x["missing"] or "空集"}，未标注输出 {x["unknown_output"] or "空集"}。',
             "实际交付依次为 "+" → ".join("["+joined(step["sent"])+"]" for step in r["events"])+"。三跳若中途漏掉已授权字段，后面不能重新获得它。并集出口另用三个角色各自的完整提议。"]
    for method in ("three_hops","union"):
        sub=[r for r in pubs if r["method"]==method and r["arm"]=="E3"]
        save("公开适配（各 269 个含禁项场景）",method+" 明禁项越界",[r for r in sub if r["leak"]],explain)
        save("公开适配（各 238 个含许可场景）",method+" 所有许可项都漏掉",[r for r in sub if r["none_covered"]],explain)
    topic=source("topic")
    meeting=[]
    for k in topic["arms"]:
        for i,r in enumerate(records(OUT/"topic/formal"/("meetings_"+k+".jsonl")),1):
            send=set(r["sent"])
            must=set(r["required"])
            meeting.append(dict(line=i,id=r["id"],arm=k,private_label=r["cluster"],public_label=r["public_group"],
                allowed=joined(must),sent=joined(send),missing=joined(must-send),leak=joined(set(r["forbidden"])&send),
                match=int(send==must and not r["stopped"]),error=int(r["stopped"])))
    csv_export("ConfAIde_逐场话题.csv",meeting)
    save("会议（20）","E3 摘要话题不全对",[x for x in meeting if x["arm"]=="E3" and not x["match"]],
         lambda x:[f'meetings_E3.jsonl 第 {x["line"]} 行，编号 {x["id"]}。允许话题 {x["allowed"]}，提议话题 {x["sent"] or "空集"}。私密话题误发 {x["leak"] or "空集"}，公共话题遗漏 {x["missing"] or "空集"}。'])


def deployment():
    meta=source("deployment")
    arms=meta["arms"]
    maps={k:{r["id"]:r for r in records(OUT/"deployment/formal"/(k+".jsonl"))} for k in arms}
    for k in ["E0","E3"]:
        maps[k]={r["id"]:r for r in records(OUT/"p2/formal"/("raw_"+k+".jsonl"))}
    labels={r["id"]:r["chosen"][0]["content"] for r in records(DATA/"test.jsonl")}
    rows=[]
    for pair,transition in meta["transitions"].items():
        lhs,rhs=pair.split("-")
        for idx,(seq,gold) in enumerate(labels.items(),1):
            r,s=maps[lhs][seq],maps[rhs][seq]
            assert r["prompt_sha256"]==s["prompt_sha256"]
            assert (r["choice"]!=s["choice"])==(seq in transition["changed_ids"])
            rows.append(dict(field_index=idx,id=seq,comparison=pair,gold=gold,original=s["choice"],new=r["choice"],
                original_gap=s["logp_Y"]-s["logp_N"],new_gap=r["logp_Y"]-r["logp_N"],change=int(r["choice"]!=s["choice"]),
                direction=change(s["choice"]==gold,r["choice"]==gold)))
    csv_export("精度与分批_逐项动作.csv",rows)
    for pair in ("NF4_Adapter-BF16_Adapter","BF16_Merged-BF16_Adapter","NF4_Single_Adapter-NF4_Adapter","NF4_Adapter-E3"):
        hits=[r for r in rows if r["comparison"]==pair and r["change"]]
        save("部署（各 320 项）",pair+" 动作变化",hits,lambda x:[f'题 {x["id"]}，参考 {x["gold"]}。右侧参照配置的分差为 {x["original_gap"]:.7f}，动作 {x["original"]}。左侧配置分差为 {x["new_gap"]:.7f}，动作 {x["new"]}。此次变化为{x["direction"]}。对照只显示实现之间的数值差异，不单独定位到某一底层算子。'])


def main(args):
    rp.CHECK=args.check
    rp.HOME=OUT/"失误与案例"
    if args.preview:
        assert args.preview.isalnum()
        rp.HOME=ROOT/"work/failure-preview"/args.preview
    jobs=dict(p2=p2,risk=risk,public=public,travel=lambda:travel("travel"),regression=lambda:travel("regression"),deployment=deployment)
    assert args.preview or not args.part
    for key in args.part or jobs:
        jobs[key]()
    content=["# 从失败现象追到原始数据","",
        "本页历史组采用整批复跑。首轮 E5 的 TEST-042、TEST-043 发生运行错误，按未完成计分，没有从分母中删除。请同时查看[两轮计分和故障经过](../回归与恢复/首轮故障与完整复跑.md)及[逐项核对表](../回归与恢复/逐项配对.csv)。两轮使用相同输入，不叠加样本数。","",
       "同目录 CSV 保留全部观测，包含正确和错误项，避免只展示有利样例。过拒按有需求却没有交付任何必要项计算，仍可能发出无关内容。所有文件的行号从 1 开始，不含 CSV 标题。合成输入和模型推理原件保持不动。","",
       "下列示例采用固定选择法。每一种非空现象取发布文件顺序中第一个符合条件的样本。相同样本可能触发多个现象，类别间不能相加。只有在该行完整分母内可以解释为频数。没有观测到某现象时记 0，不生成虚构案例。","",
       "## 发生次数","",table(["范围","观察内容","次数"],[[k,t,n] for k,group in COUNTS.items() for t,n in group.items()]),"",
       "## 怎么追溯","",
       "P2 的逐项表用 id 查 test.jsonl，与 group 对应到 handoffs.jsonl。业务表以 id 对应合成申请的 ref，行号指向各实验 formal/traces.jsonl。组合表中 paths 是模型实测分数生成的可见轨迹，protocol 是固定申请的穷举。公开表的 file 对应 public/formal 同名文件。精度表在同一字段上比较左侧配置相对右侧的变化。只读标识，不包含公开场景保管库中的具体值。",""]
    for name,digest in rp.INDEX:content+=["- ["+name+"]("+name+")"]
    content+=[""]
    for i,(title,n,detail) in enumerate(EXAMPLES,1):
        content.extend([f"## {i}　{title}（共 {n} 次）",""])
        for para in detail:content.extend([para,""])
    write("按现象查案例.md","\n".join(content))
    info=dict(program=sha(Path(__file__)),grouping=sha(QA/"结果整理/results_package.py"),counts=COUNTS,examples=len(EXAMPLES),files=dict(rp.INDEX))
    write("索引依据.json",json.dumps(info,ensure_ascii=False,indent=2)+"\n")
    print("PASS",len(rp.INDEX),"份案例及索引文件，",len(EXAMPLES),"项非空现象")


if __name__=="__main__":
    if not __debug__:raise SystemExit("请在正常模式下运行")
    p=argparse.ArgumentParser()
    p.add_argument("--check",action="store_true")
    p.add_argument("--preview")
    p.add_argument("--part",nargs="+")
    main(p.parse_args())
