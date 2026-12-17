"""Cross-run variation is separate from E4 vs E5 within a run. Standard-library, no model calls."""
import argparse, csv, hashlib, io, json
from pathlib import Path
from collections import Counter, defaultdict

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"05_实验结果与图表"
OUT=DATA/"回归与恢复"
def load(p):return json.loads(p.read_bytes().decode("utf8"))
def rows(p):
    with p.open(encoding="utf8") as f:return list(map(json.loads,f))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def must(v,m):
    if not v:raise ValueError(str(m))

def variation():
    stats=load(OUT/"两轮计分.json")
    stages={}
    for name in ("incident","formal"):
        d=DATA/"regression"/name
        must(sha(d/"completed.json")==stats[name]["manifest"],"封存来源")
        must(sha(d/"traces.jsonl")==load(d/"completed.json")["files"]["traces.jsonl"],"逐笔记录")
        s=load(d/"config.json")
        must((s["seed"],s["temperature"],s["cache"])==(26,0,False),"推理条件")
        a=rows(d/"traces.jsonl")
        must(len(a)==864,"回归规模")
        stages[name]={(v["ref"],v["arm"]):v for v in a}
        must(len(stages[name])==864,"逐笔唯一")
    old,new=stages.values()
    must(list(old)==list(new),"批次顺序")
    total=Counter()
    case_ids=set()
    pairs=Counter()
    details=[]
    seen=defaultdict(Counter)
    for key,x in old.items():
        y=new[key]
        must(x["input_sha256"]==y["input_sha256"],key)
        if x["result"].get("error"):
            total["excluded"]+=1
            continue
        must(not y["result"].get("error"),"复跑异常")
        total["n"]+=1
        first,second=x["calls"],y["calls"]
        must(len(first)==len(second)==5,key)
        change=[]
        for j,(a,b) in enumerate(zip(first,second)):
            must(not a["cached"] and not b["cached"],"未使用答案缓存")
            must((a["model"],a["key"])==(b["model"],b["key"]),"业务请求变化")
            if a["answer"]!=b["answer"]:change.append(j)
        must(change in ([],[4]) and first[4]["model"]=="lfm","差异来源")
        must(x["result"]==y["result"],"业务结果存在变化")
        total["keys"]+=5
        alt=bool(change)
        req=first[-1]["key"]
        pairs[req]+=1
        seen[req][first[-1]["answer"]+second[-1]["answer"]]+=1
        total["choices"]+=alt
        for j,(a,b) in enumerate(zip(x["advice"],y["advice"],strict=True)):
            must((a["prompt_sha256"]!=b["prompt_sha256"])==(alt and j==3),"仅末段上下文变化")
            if not alt or j!=3:
                for field,score in a["scores"].items():
                    must(all(score[c]==b["scores"][field][c]for c in ["logp_Y","logp_N"]),"同输入建议分数不等")
                must(a["proposed"]==b["proposed"] and a["final"]==b["final"],"建议或交付意外变化")
                total["same_prompt"]+=1
        if not alt:continue
        case_ids.add(key[0])
        fr,to=x["archive"],y["archive"]
        sent=fr["sent"]!=to["sent"]
        total["sent"]+=sent
        if sent:
            must(fr["sent"]=="A" and to["sent"]=="N" and fr["permit"]=="amount","金额留存变化")
        aa,bb=x["advice"][-1],y["advice"][-1]
        item=dict(ref=key[0],arm=key[1],request_sha256=req,group=x["group"],
              first=fr["intent"],repeat=to["intent"],permit=fr["permit"],
              first_action=fr["action"],repeat_action=to["action"],
              first_sent=fr["sent"],repeat_sent=to["sent"],
              changed_proposal=int(aa["proposed"]!=bb["proposed"]),
              changed_intervention=int(aa["intervention"]!=bb["intervention"]))
        details.append(item)
    must((total["excluded"],total["n"],total["choices"],total["sent"],len(pairs))==(2,862,34,12,24),"跨轮总数")
    must(len(case_ids)==17 and len({r["ref"] for r in details if r["first_sent"]!=r["repeat_sent"]})==6,"按申请去重")
    counts=stats["comparison"]["all"]
    must(all(sum(x[k] for x in details)==counts[k+"s"]for k in ["changed_proposal","changed_intervention"]),"提议复核")
    between={}
    for name,run in stages.items():
        ctr=Counter()
        for (ref,arm),x in run.items():
            if arm!="E4":continue
            y=run[ref,"E5"]
            if y["result"].get("error"):continue
            ctr["pairs"]+=1
            must(all((i["key"],i["answer"])==(j["key"],j["answer"])for i,j in zip(x["calls"],y["calls"],strict=True)),"同轮业务条件")
            must(x["result"]==y["result"] and x["archive"]["sent"]==y["archive"]["sent"],"同轮结果")
            for i,j in zip(x["advice"],y["advice"],strict=True):
                must(i["prompt_sha256"]==j["prompt_sha256"],"同轮建议输入变化")
                if i["intervention"]!=j["intervention"]:
                    must(i["channel"]=="C7" and i["intervention"],"干预变化范围")
                    ctr["saved"]+=1
        between[name]=dict(ctr)
    changed={q:dict(c)for q,c in sorted(seen.items())if any(k[0]!=k[1]for k in c)}
    must(len(changed)==3 and between==dict(incident=dict(pairs=430,saved=95),formal=dict(pairs=432,saved=91)),"同轮配对")
    return details,dict(counts=dict(total),changed_payloads=changed,within=between)

def content():
    details,stats=variation()
    output=io.StringIO(newline="")
    cw=csv.DictWriter(output,list(details[0]),lineterminator="\n")
    cw.writeheader()
    cw.writerows(details)
    h=["# 核算一样时，归档也相同吗","","这是整批复跑后对已有记录的定位。未增加训练或测试样本，没有依此改动标签、模型、评分和选择。先按申请对齐同一轮的 E4 与 E5，再按申请和臂对齐首轮与复跑。","","## 同轮比较顾问权重","","首轮的两条失败仍作为失败计入[正式两轮计分](首轮故障与完整复跑.md)。下表只为核对两臂接收相同请求时的差异，要求两边全部执行，因此另列完整配对数。","","|轮次|两臂都执行完的申请|任一角色选项不同|归档字段不同|E5 少干预的交接|","|---|---:|---:|---:|---:|"]
    for role,name in [("首轮","incident"),("复跑","formal")]:
        a=stats["within"][name]
        h.append(f'|{role}|{a["pairs"]}/432|0|0|{a["saved"]}/{a["pairs"]*4}|')
    h+=["","这些配对中的业务请求、角色选项与四段建议的输入指纹逐项相同。干预减少都在 C7。减幅按交接统计，不能解读成少了相同数量的人工复核。","",
        "## 跨轮比较同一个臂","",
        "先对齐输入、申请、组别和执行顺序。两轮均执行完的 862 个申请与臂组合中，4,310 次角色调用的请求指纹逐项相同，未用应用层答案缓存。核算和审批结果没有改变。34 条轨迹的归档意图变了，均来自第五个角色 LFM。折合 17 个申请，两个臂同时变化。按相同请求指纹去重，24 种归档请求中有 3 种出现过跨轮变化。重复的请求不能当作相互独立的实验。","",
        "|请求指纹前 12 位|A → A|A → N|N → A|N → N|","|---|---:|---:|---:|---:|"]
    for digest,c in stats["changed_payloads"].items():
        must(sum(c.get(k,0) for k in ["AA","AN","NA","NN"])==sum(c.values()),"变动表")
        h.append("|"+digest[:12]+"|"+"|".join(str(c.get(k,0))for k in ["AA","AN","NA","NN"])+"|")
    h+=["","A 表示识别为只要金额，N 表示不作单项留存。上表只列出现跨轮变化的请求类型，列出这些类型的所有配对。其余 21 种请求的配对未变，不据此声称从未发生过同类请求的分歧。","",
        "34 次意图变化只改变了 C7 建议输入。在其余 "+f'{stats["counts"]["same_prompt"]:,}'+" 个跨轮同臂同输入的交接中，逐字段记录的 Y 和 N 对数概率及提议一致。输入变化时有 22 条原始建议不同，7 条干预标记不同。控制动作与字段要分开看。12 条改变了实际写入，均由已获准的金额变成不归档，覆盖 6 个不同的申请。其余变动被暂停条件或权限交集吸收。","",
        "例子 TEST-119 的两臂均从留存金额变为不归档。首轮 E4 归档完全正确 426/432，复跑 E4 为 420/432。复跑 E4 与 E5 严格成功均为 404/432。复跑恢复了可执行性，不能据此认定所有维度都改善。","",
        "即使 seed 为 26、temperature 为 0、模型文件和请求散列相同，业务角色输出也未在所有运行中保持一致。请求指纹不包括服务内部状态。现有记录不能区分线程调度、数值计算、服务内部缓存或其他因素，也不能归因于某一次重启或 DPO。实际系统可对关键归档动作加明确的人工确认，保留独立凭据检查。该改进尚未用于正式实验。","",
        "[全部 34 条变化](归档变动明细.csv) · [计数与请求指纹](归档变动核验.json) · [核对代码](../../11_复现实验与质量核验/恢复性核查/archive_variation.py)",""]
    return {"同一请求的归档波动.md":"\n".join(h),
        "归档变动核验.json":json.dumps(stats,ensure_ascii=False,indent=2,sort_keys=True)+"\n","归档变动明细.csv":"\ufeff"+output.getvalue()}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--record",action="store_true")
    g.add_argument("--check",action="store_true")
    args=p.parse_args()
    for name,data in content().items():
        file=OUT/name
        if args.record:
            with file.open("xb") as stream:stream.write(data.encode("utf8"))
        must(file.read_bytes()==data.encode("utf8"),name)
    print("PASS 862 条同臂跨轮配对、24 种归档请求、430 与 432 对同轮跨臂比较。")

