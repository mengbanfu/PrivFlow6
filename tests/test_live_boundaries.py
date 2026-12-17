"""Preflight on the HTTP boundary. Real model evidence is logged by the separate browser preflight."""
from collections import OrderedDict
import time
import pytest
from fastapi.testclient import TestClient
from backend import app as console
from pf6.advice import Adviser
from test_advice import DecisionBoundary
from test_team import Script,trip
from privacy.vault import Vault
from pf6.service import references,unavailable

@pytest.fixture
def console_api(monkeypatch):
    monkeypatch.setattr(console,'vault',Vault())
    monkeypatch.setattr(console,'jobs',OrderedDict())
    monkeypatch.setattr(console,'runtime',dict(profile='lab-unit-test',owned=False,advisers={},
                        status=unavailable('单元测试：未加载权重')))
    with TestClient(console.app,headers={'X-PrivFlow':'local'}) as client:yield client

def test_refuses_offline_arms_and_undeclared_claims(console_api):
    api=console_api
    assert api.get('/api/health').json()['privacy']['loaded'] is False
    assert api.post('/api/dual',json={'ref':'CUSTOM-6000'}).status_code==503
    for mode in ('E0','E1','E2','E3','NO_HIST'):
        assert api.post('/api/dual',json={'ref':'CUSTOM-6000','mode':mode}).status_code==422
    for payload in ({'ref':'CUSTOM-6900'},{'ref':'CUSTOM-6000','k':1},{'ref':'CUSTOM-6000','note':'非登记输入'}):
        assert api.post('/api/dual',json=payload).status_code==422
    for policy in ('B0','B4','NO_HIST','NO_JOIN'):
        assert api.post('/api/jobs',json={'claim':trip().model_dump(),'strategies':[policy]}).status_code==422
    assert not any(api.get('/api/health').json()['models'].values())
    assert not api.get('/api/audit').json()['items']

def test_both_arms_use_one_case(console_api,monkeypatch):
    api=console_api
    monkeypatch.setattr(console,'health',lambda:dict(qwen=True,mini=True,lfm=True))
    monkeypatch.setattr(console,'Local',lambda:Script(['0','0','H','C','A']*2))
    console.runtime['advisers']={'E4':Adviser(DecisionBoundary('all'),'base'),'E5':Adviser(DecisionBoundary('none'),'dpo')}
    console.runtime['status']={'loaded':True}
    jid=api.post('/api/dual',json={'ref':'CUSTOM-6000'}).json()['id']
    for _ in range(80):
        job=api.get('/api/jobs/'+jid).json()
        if job['done']:break
        time.sleep(.05)
    assert job['done'] and not job.get('failure')
    assert [x['arm'] for x in job['outputs']]==['E4','E5']
    assert len([x for x in job['stream'] if x['kind']=='advice'])==8
    assert references()['CUSTOM-6000']['claim']['note'] not in api.get('/api/jobs/'+jid).text
    assert api.get('/api/audit').json()['verified']
    assert all(x['profile']=='five' and x['k']==2 and x['policy']=='PF' for x in job['outputs'])
