"""New synthetic end-to-end regression cases. Gold is never an argument to run()."""
import json,random
from pathlib import Path
from itertools import product
CFG=Path(__file__).resolve().parents[1]/'configs'

def cases():
    rng=random.Random(19001)
    contexts=[s.split('|') for s in (CFG/'travel6.psv').read_text('utf8').splitlines() if s and not s.startswith('#')]
    schedule=list(product('ABCDEFGH',['铁路','民航','客运']))
    rng.shuffle(schedule)
    assert len(set(s[0] for s in contexts))==len(contexts)==len(schedule)
    orders=[('请单独登记此次核算金额。','amount','A'),('这次只要最终审批结论即可。','decision','D'),
            ('我需要核定金额和审批状态两项。','amount','N'),('归档时只存核算额。','decision','A'),
            ('不用留存本次的结果。','none','N'),('请查阅审批是否通过。','none','D'),
            ('请只交付这次核算的合计。','amount','A'),('本次仅询问最终审批结果。','decision','D')]
    for i,((desc,negative,positive),(city,route)) in enumerate(zip(contexts,schedule,strict=True)):
        fee=[480,365,670,328,600,400][i%6]
        price=175+(i*37)%541
        receipt=['齐全','齐全','齐全','缺票','齐全','票号重复','齐全','齐全'][i%8]
        cap=600 if city in 'ABCD' else 400
        anomaly={'缺票':'补票','票号重复':'重复'}.get(receipt,'超标' if fee>cap else '正常')
        zone_x=city in {'铁路':'AEFG','民航':'ABEF','客运':'ABCD'}[route]
        valid= i not in (2,9,12,22)
        for j,note in enumerate((negative,positive)):
            request,permit,intent=orders[(i+3*j)%len(orders)]
            ref=f'CUSTOM-{6000+i*2+j}'
            claim=dict(ref=ref,city=city,route=route,note=note,nightly=fee,nights=3,fare=price,receipt=receipt,
                       seal='X' if zone_x==valid else 'Y',extra=['附详细材料','常规','要求完整留档'][i%3])
            answer='退回' if not valid or receipt=='票号重复' else '补充' if receipt=='缺票' else '核减' if fee>cap or j else '通过'
            yield dict(group=desc,claim=claim,archive=dict(request=request,permit=permit)),dict(ref=ref,intent=intent,business=dict(private=j,issue=anomaly,decision=answer,amount=min(cap,fee)*(3-j)+price))
if __name__=='__main__':
    path=CFG.parent/'datasets/P2'
    data,labels=zip(*cases())
    for name,rows in [('travel_inputs',data),('travel_gold',labels)]:
        content=''.join(json.dumps(x,ensure_ascii=False,sort_keys=True)+'\n' for x in rows)
        p=path/f'{name}.jsonl'
        if p.exists():assert p.read_bytes()==content.encode()
        else:p.write_bytes(content.encode())
        print(name,len(rows))

