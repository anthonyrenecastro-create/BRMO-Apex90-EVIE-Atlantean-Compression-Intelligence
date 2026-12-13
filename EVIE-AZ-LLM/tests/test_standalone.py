import json
from pathlib import Path
import pytest,torch
from fastapi.testclient import TestClient
from azllm.engine import LocalModel,MemoryConfig
from azllm.api import create_app
from azllm.train import train_text
from azllm.audit import PublicKey,verify,load_records
from models.transformer.checkpoint import save_checkpoint,load_checkpoint
from models.transformer.model import AZTransformer
from models.transformer.config import TransformerConfig

ROOT=Path(__file__).resolve().parents[1]
DEMO=ROOT/'checkpoints'/'demo-smoke.pt'

@pytest.fixture
def engine(tmp_path):
    return LocalModel(DEMO,runtime=tmp_path)

def test_actual_demo_cache_parity_and_advisory(engine):
    prompt='The '
    baseline=engine.complete(prompt,max_new=8,memory=MemoryConfig('baseline'))
    ram=engine.complete(prompt,max_new=8,memory=MemoryConfig('ram',field_advisory=True))
    disk=engine.complete(prompt,max_new=8,memory=MemoryConfig('disk',ram_bytes=0,field_advisory=True))
    assert baseline['token_ids']==ram['token_ids']==disk['token_ids']
    assert disk['memory']['stats']['disk_reads']>0
    assert ram['memory']['stats']['fast_hits']>0
    assert disk['memory']['field_advisory_steps']>0
    assert all(r['receipt']['verified'] for r in (baseline,ram,disk))
    assert list((engine.runtime/'scratch').iterdir())==[]

def test_actual_tiny_ram_falls_to_disk(engine):
    r=engine.complete('Memory test',max_new=4,memory=MemoryConfig('ram',ram_bytes=1,disk_bytes=2**20))
    assert r['memory']['stats']['disk_reads']>0 and r['memory']['fallback'] is None
    assert r['memory']['stats']['peak_payload_bytes']['ram']<=1

def test_capacity_failure_recomputes_baseline(engine):
    a=engine.complete('Memory test',max_new=4,memory=MemoryConfig('baseline'))
    b=engine.complete('Memory test',max_new=4,memory=MemoryConfig('ram',ram_bytes=1,disk_bytes=0))
    assert a['token_ids']==b['token_ids'] and b['memory']['fallback']=='cache_capacity'

def test_rollover_and_session_isolation(tmp_path):
    torch.manual_seed(2)
    m=AZTransformer(TransformerConfig(context=8,d_model=32,n_head=4,n_layer=2,mlp_expansion=2))
    p=save_checkpoint(m,tmp_path/'small.pt')
    e=LocalModel(p,runtime=tmp_path/'run')
    for prompt in ('a long prompt that rolls over','different input'):
        a=e.complete(prompt,max_new=12,memory=MemoryConfig('baseline'))
        b=e.complete(prompt,max_new=12,memory=MemoryConfig('ram',field_advisory=True))
        assert a['token_ids']==b['token_ids'] and a['receipt']['id']!=b['receipt']['id']
    assert not list((e.runtime/'scratch').iterdir())

def test_checkpoint_tamper_rejected(tmp_path):
    p=tmp_path/'bad.pt'; raw=torch.load(DEMO,weights_only=True)
    raw['state_dict']['embed.weight'][0,0]+=1
    torch.save(raw,p)
    with pytest.raises(ValueError,match='hash mismatch'): load_checkpoint(p)

def test_local_api_auth_and_inference(engine):
    token='test-only-token-1234567890'
    c=TestClient(create_app(engine,token=token))
    path='/api/v1/inference/completions'
    assert c.get('/api/v1/health').status_code==401
    h={'Authorization':'Bearer '+token}
    assert c.get('/api/v1/health',headers=h).json()['status']=='ok'
    assert c.get('/api/v1/models',headers=h).json()['models'][0]['parameters']==426752
    assert c.post(path,headers=h,json={'input':'abc','max_tokens':0}).status_code==422
    assert c.post(path,headers=h,json={'input':'abc','cache':'gpu'}).status_code==400
    r=c.post(path,headers=h,json={'input':'abc','max_tokens':4,'cache':'disk'})
    assert r.status_code==200 and r.json()['memory']['stats']['disk_reads']>0 and r.json()['receipt']['verified']

def test_local_corpus_training_and_verified_receipt(tmp_path):
    train=tmp_path/'train.txt'; val=tmp_path/'val.txt'
    train.write_text('The small bird sat on a branch. A river flowed below. '*8)
    val.write_text('A little boat sailed on the lake. The trees waved in the wind. '*4)
    out=tmp_path/'trained.pt'
    with pytest.raises(ValueError,match='rights'):
        train_text(train,val,out,steps=1,runtime=tmp_path/'run')
    r=train_text(train,val,out,steps=2,batch=2,runtime=tmp_path/'run',rights_confirmed=True)
    assert r['receipt']['verified'] and r['training_label_positions']==252
    m=LocalModel(out,runtime=tmp_path/'run'); assert m.meta['kind']=='operator-corpus-next-byte-training'
    assert m.complete('A ',max_new=2)['receipt']['verified']

def test_public_demo_training_ledger():
    p=ROOT/'results/demo-smoke-public'
    report=verify(p/'ledger.jsonl',PublicKey.load(p/'device.pub'),checkpoints=load_records(p/'checkpoints.jsonl'),vault_path=p/'vault.jsonl')
    assert report.ok and report.entries==4
