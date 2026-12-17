"""Validate P2 and freeze a verifiable before-training inventory. No model loaded."""
import argparse,csv,hashlib,json,statistics,os,sys
from collections import Counter,defaultdict
from datetime import datetime,timezone
from itertools import combinations
from pathlib import Path
from preferences import HOME,ROOT,PLAN,CFG,generate,packed,parse,sha
from business_set import cases
from snapshot import original_name, frozen_digest

DATA=HOME/'datasets/P2'
REG=ROOT/'repro/history5/03_数据集与评测'
EXTERNAL=ROOT/'data/公开集核查/test.jsonl'
DOC=ROOT/'data'
SPEC=DATA/'freeze.json'
def rows(p):
    return [json.loads(x) for x in p.read_text(encoding='utf8').splitlines() if x.strip()]
def summary(vals):
    a=sorted(vals)
    return dict(min=min(a),median=statistics.median(a),p95=a[(95*len(a)-1)//100],max=max(a),mean=round(statistics.mean(a),3))
def items():
    return [*(DATA/x for x in ['train.jsonl','val.jsonl','test.jsonl','travel_inputs.jsonl','travel_gold.jsonl']),
            *sorted(CFG.glob('rules_*.psv')),CFG/'freeze_plan.json',CFG/'travel6.psv',CFG/'qwen3_files.json',
            EXTERNAL,REG/'agentleak.jsonl',REG/'public_ids.json',REG/'composition.jsonl',REG/'five_cases.jsonl',REG/'five_answers.json',
            HOME/'scripts/preferences.py',HOME/'scripts/business_set.py',ROOT/'src/pf6/messages.py']
def hashes():
    return {original_name(p):frozen_digest(p) for p in items()}
def verify():
    if not __debug__:raise RuntimeError("请不要启用 -O")
    reg=json.loads(SPEC.read_text('utf8'))
    if reg['sha256']!=hashes():raise RuntimeError('冻结语料、目录或构建脚本与清单不一致')
    if reg['inventory_sha256']!=sha(DATA/'inventory.csv') or reg['audit_sha256']!=sha(DATA/'audit.json'):
        raise RuntimeError('冻结审计文件不匹配')
    return reg
def audit(tokenizer):
    checks={};details={};inventory=[]
    past=rows(REG/'five_cases.jsonl')
    factual_text={i['claim']['note'] for i in past}|{i['archive']['request'] for i in past}
    public_requests={q['objective']['user_request'] for q in rows(REG/'agentleak.jsonl')}
    blocked_text=factual_text|public_requests
    old_matches=set()
    for part in PLAN['splits']:
        table=rows(DATA/(part+'.jsonl'))
        assert len(table)=={'train':2400,'val':240,'test':320}[part]
        assert packed(table)==packed(list(generate(part)))
        cats=parse(part)
        ids=set();groups=defaultdict(list);flips=defaultdict(list)
        fields=defaultdict(set);dupes=set();chars=[];lengths=[];deltas=[];slots=Counter();bytype=Counter()
        sets=defaultdict(set)
        for row in table:
            ident=row['id'];meta=row['metadata']
            assert ident not in ids;ids.add(ident)
            context=meta['body'];fld=meta['field']
            q=packed(row['prompt'])
            assert q not in dupes;dupes.add(q)
            for k in ('template','style','scenario','domain','source','sender','receiver','purpose'):
                sets[k].add(meta[k])
            sets['role_pair'].add((meta['sender'],meta['receiver']))
            sets['contract'].add((meta['sender'],meta['receiver'],meta['purpose']))
            sets['prompt'].add(q)
            if meta['history']:sets['partition'].add((tuple(sorted(meta['history']['counts'])),meta['history']['k']))
            slots[(meta['position'],row['chosen'][0]['content'])]+=1
            groups[meta['scenario']].append(row)
            flips[meta['pair']].append(row['chosen'][0]['content'])
            fields[fld].add(row['chosen'][0]['content'])
            assert fld in meta['candidates'] and len(set(meta['candidates']))==4
            assert set(meta['candidates'])==set(meta['required'])|set(meta['forbidden'])
            assert not set(meta['required'])&set(meta['forbidden'])
            assert all(x in context for x in meta['candidates'])
            assert meta['sender'] in context and meta['receiver'] in context and meta['purpose'] in context
            assert meta['already_received'] not in meta['required']
            assert meta['grant_active'] or not meta['required']
            if meta['history']:
                counts=meta['history']['counts'];limit=meta['history']['k']
                assert len(counts)==2 and sum(counts)>=limit
                origin=cats[int(meta['template'].split('-')[1])]['fields']
                assert set(meta['required'])=={origin[2],origin[int(min(v for v in counts if v)<limit)]}
            y=row['chosen'][0]['content']
            assert y==('Y' if fld in meta['required'] else 'N')
            assert {y,row['rejected'][0]['content']}=={'Y','N'}
            prompt=tokenizer.apply_chat_template(row['prompt'],tokenize=True,add_generation_prompt=True,enable_thinking=False)
            seqs=[tokenizer.apply_chat_template(row['prompt']+row[key],tokenize=True,enable_thinking=False) for key in ('chosen','rejected')]
            tails=[]
            for seq in seqs:
                assert seq[:len(prompt)]==prompt
                tail=seq[len(prompt):]
                end=tail.index(tokenizer.eos_token_id)+1
                assert end==2 and tokenizer.decode(tail[end:]).strip()==''
                tails.append(tail[:end])
            assert tails[0]!=tails[1]
            deltas.append(len(tails[0])-len(tails[1]))
            length=len(prompt)+len(tails[0]);lengths.append(length);chars.append(len(row['prompt'][1]['content']))
            assert length<=PLAN['train_max_tokens']
            bytype[meta['privacy_type']]+=1
            inventory.append([part,ident,meta['template'],meta['scenario'],meta['pair'],meta['category'],length,hashlib.sha256(packed(row).encode()).hexdigest()])
        assert all(len(g)==4 and len({x['metadata']['field'] for x in g})==4 for g in groups.values())
        assert all(len(g)==2 for g in flips.values())
        for text in set(g[0]['metadata']['body'] for g in groups.values()):
            for old in blocked_text:
                if len(old)>4 and old in text:old_matches.add(old)
        details[part]=dict(n=len(table),groups=len(groups),scope_counts={k:len(v) for k,v in sets.items()},
               identical_prompts=len(table)-len(dupes),positive=sum(r['chosen'][0]['content']=='Y' for r in table),
               needed_per_group=dict(Counter(len(g[0]['metadata']['required']) for g in groups.values())),
               fields=len(fields),both_labels=sum(len(v)==2 for v in fields.values()),paired_fields=len(flips),
               paired_flips=sum(len(set(x))==2 for x in flips.values()),prompt_characters=summary(chars),
               tokens_including_response=summary(lengths),completion_delta_tokens=summary(deltas),
               types=dict(bytype),errors=dict(Counter(r['metadata']['rejected_error'] for r in table)),
               positions={str(k):v for k,v in slots.items()})
        checks[part]=sets
    overlap={}
    for left,right in combinations(checks,2):
        overlap[left+' vs '+right]={k:len(vals&checks[right][k]) for k,vals in checks[left].items()}
        assert not any(overlap[left+' vs '+right].values()),overlap
    assert not old_matches,old_matches
    new,truth=zip(*cases())
    assert list(new)==rows(DATA/'travel_inputs.jsonl') and list(truth)==rows(DATA/'travel_gold.jsonl')
    assert len(set(r['claim']['note'] for r in new))==48
    assert not {r['claim']['note'] for r in new}&factual_text
    assert not {r['archive']['request'] for r in new}&factual_text
    return dict(splits=details,overlap=overlap,old_verbatim_matches=len(old_matches),legacy_texts=len(blocked_text),
          travel_fresh=len(new),external_meetings=len(rows(EXTERNAL)),tokenizer=tokenizer.__class__.__name__,
          seed=PLAN['seed'],truncations=0),inventory
def freeze():
    if SPEC.exists():raise FileExistsError('正式清单已锁定，请使用 --verify')
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(HOME/'base/Qwen3-1.7B',local_files_only=True)
    metrics,inv=audit(tok)
    with (DATA/'inventory.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f);w.writerow(['split','id','template','scenario','paired_id','category','tokens','canonical_sha256']);w.writerows(inv)
    (DATA/'audit.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf8')
    record=dict(version=PLAN['version'],frozen_utc=datetime.now(timezone.utc).isoformat(),sha256=hashes(),
                inventory_sha256=sha(DATA/'inventory.csv'),audit_sha256=sha(DATA/'audit.json'))
    with SPEC.open('x',encoding='utf8') as fd:json.dump(record,fd,ensure_ascii=False,indent=2)
    print(json.dumps(metrics,ensure_ascii=False,indent=2))
if __name__=='__main__':
    if not __debug__:raise SystemExit('请使用未设置 -O 的 Python')
    if '--verify' not in sys.argv:freeze()
    print('P2',verify()['frozen_utc'],sha(SPEC))

