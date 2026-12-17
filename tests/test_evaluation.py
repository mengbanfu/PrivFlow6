"""Offline metric tests. Curated extreme cases exercise policy invariants, never enter performance records."""
from __future__ import annotations
from pathlib import Path
import itertools,sys
import pytest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'training/evaluation'))
from common import REG,lines,digest
from metrics import group,field_counts,paired,FIELD,flips
from policy_eval import assess_p2,apply_contract,context,p2_groups
from composition import exact_protocol,branch_demo
from external import agent_rows,visible,panel,evaluate
from business_report import truth,check_record,trial_counts,business_table
from test_team import Script
from test_advice import DecisionBoundary
from agents.flow import run
from agents.extension import ArchiveOrder
from pf6.advice import Adviser
from business import Claim
from privacy.vault import Vault

def test_contract_all_subsets():
    for group_ in p2_groups().values():
        m=group_[0]['metadata']
        for flags in itertools.product([0,1],repeat=4):
            subset={f for f,b in zip(m['candidates'],flags,strict=True) if b}
            limited,cap,alt=apply_contract(subset,context(group_[0]))
            assert cap==set(m['required']) and limited<=cap
            assert not limited-subset or (alt and alt[0] in subset and limited-subset=={alt[1]})
    assert not apply_contract({'a'},('unknown','x','x',True,None,None))[0]

def test_aggregation_and_cluster():
    arms={k:list(assess_p2({},k,k)) for k in ['deny','contract']}
    assert flips(arms['deny'])['both_final']==0
    assert flips(arms['contract'])['both_final']==126
    assert sum(field_counts(r)['overrefused'] for r in arms['deny'])==74
    assert sum(field_counts(r)['correct_raw'] for r in arms['deny'])==186
    res=paired(arms,field_counts,FIELD,[('contract','deny')])
    assert res['clusters']==20 and res['differences']['contract-deny']['precision']['value'] is None
    assert res['differences']['contract-deny']['recall']['ci95']==[1.,1.]
    arms['deny'].pop()
    with pytest.raises(ValueError):paired(arms,field_counts,FIELD,[])

def test_history_paths_including_observable_actions():
    assert list(exact_protocol())==list(lines(REG.parent/'04_实验结果与图表/composition_results.jsonl'))
    rows=group(branch_demo(),lambda r:r['layer'])
    assert all(len(g)==120 for g in rows.values())
    assert sum(r['infer'] for r in rows['REAL_ONLY'])==10
    assert sum(r['naive_infer'] for r in rows['REAL_ONLY'])==0
    assert all(r['safe_served'] for r in rows['PF'])
    assert sum(r['served'] for r in rows['NO_PROOF'])==80

def test_public_contract_and_unknown():
    for mode in ['full','panel']:
        table=[]
        for r in agent_rows():
            fields=visible(r)['all_fields'] if mode=='full' else panel(r)[0]
            row=evaluate(r,fields,[dict(sent=fields,proposed=fields,denied=[])],False)
            table.append(field_counts(row))
        assert sum(r['risk_n'] for r in table)==269
        assert sum(r['both_n'] for r in table)==225
        assert sum(r['n_required'] for r in table)==454
        assert sum(r['leaked_fields'] for r in table)==(858 if mode=='full' else 845)
        assert sum(r['unknown_out'] for r in table)==(3708 if mode=='full' else 759)

@pytest.mark.parametrize('arm',['PF','E4','E5'])
@pytest.mark.parametrize('disclosure',['none','all','proof'])
@pytest.mark.parametrize('vote',['0','U'])
def test_business_accounting(arm,disclosure,vote):
    cases,gold=truth('travel')
    data=next(iter(cases.values()))
    class Input(Script):
        def choose(self,*args):
            code=super().choose(*args)
            self.calls[-1].update(cached=False,tokens=1,ms=0)
            return code
    class Scorer(DecisionBoundary):
        def score(self,*args,**kwargs):
            return [{**x,'logp_Y':-1 if x['choice']=='Y' else -4,'logp_N':-2}
                    for x in super().score(*args,**kwargs)]
    e=Adviser(Scorer(disclosure),'base' if arm=='E4' else 'dpo') if arm!='PF' else None
    llm=Input(['0',vote,'H','C','A'])
    vault=Vault()
    result=run(Claim.model_validate(data['claim']),'PF','five',llm,vault,
               archive=ArchiveOrder.model_validate(data['archive']),adviser=e)
    result.update(arm=arm,group=data['group'],input_sha256=digest(data),audit_ok=vault.verify(),
                  vault_count=len(vault.items()),advisor_ms=0)
    check_record(result,data,'test')
    result['metrics']=trial_counts(result,cases,gold)
    out=business_table([result])
    assert out['counts']['correct']==int(vote=='0')
    assert out['counts']['edges']==(0 if arm=='PF' else 4)
    assert out['counts']['delegated']==1
