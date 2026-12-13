"""Integration gates: causal LM, explicit state, gradient flow, exact storage."""
from dataclasses import replace
from pathlib import Path
import pytest
import torch
from fastapi.testclient import TestClient
from models.transformer import AZTransformer, TransformerConfig, load_checkpoint, save_checkpoint, lm_loss, model_hash
from research.pvram.manager import TieredMemory, IntegrityError
from research.pvram.kv_adapter import CachedInference, decode_tensor
from azllm.engine import LocalModel, MemoryConfig
from azllm.api import create_app
from azllm.train import train_text

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT/'checkpoints/demo-smoke.pt'


def config(**kw):
    return replace(TransformerConfig(context=8,d_model=32,n_head=4,n_layer=1,mlp_expansion=2,
                                     spi_mode='coupled',spi_grid=4), **kw)


def make(**kw):
    torch.manual_seed(71)
    return AZTransformer(config(**kw)).eval()


def test_legacy_checkpoint_and_exact_zero_coupling():
    old, payload=load_checkpoint(DEMO)
    assert old.cfg.spi_mode=='off' and model_hash(old)==payload['model_hash']
    a=make(spi_mode='off'); b=make(spi_scale=0.)
    x=torch.tensor([[4,7,31,2,6]])
    assert torch.equal(a(x),b(x))
    assert b.num_parameters()==b.cfg.parameter_count()
    assert a.num_parameters()==a.cfg.parameter_count()
    assert all(torch.equal(t,b.state_dict()[k]) for k,t in a.state_dict().items())


@pytest.mark.parametrize('mode',['coupled','lif','static','excitability','resource','feedback_off'])
def test_causal_prefix_and_batch_independence(mode):
    m=make(spi_mode=mode)
    x=torch.tensor([[1,2,3,4,5,6],[9,8,7,6,5,4]])
    with torch.no_grad():
        out=m(x); prefix=m(x[:,:3]); alone=m(x[:1]); reversed_batch=m(x.flip(0))
    assert torch.allclose(out[:,:3],prefix,atol=2e-6,rtol=1e-5)
    assert torch.allclose(out[:1],alone,atol=2e-6,rtol=1e-5)
    assert torch.allclose(out,reversed_batch.flip(0),atol=2e-6,rtol=1e-5)
    assert m.num_parameters()==m.cfg.parameter_count()


def test_right_padding_and_invalid_masks():
    m=make(spi_aux=True)
    x=torch.tensor([[1,2,3,0,0],[4,5,6,7,8]])
    with torch.no_grad():
        a=m(x,torch.tensor([[1,1,1,0,0],[1,1,1,1,1]]))
        b=m(x[:1,:3])
    assert torch.allclose(a[:1,:3],b,atol=2e-6,rtol=1e-5)
    with pytest.raises(ValueError,match='right-padded'):
        m(x,torch.tensor([[1,0,1,0,0],[1,1,1,1,1]]))


def test_active_fields_change_logits_and_gradients():
    m=make(spi_aux=True); plain=make(spi_mode='off'); lif=make(spi_mode='lif',spi_aux=True)
    x=torch.tensor([[65,2,89,42,32,34],[66,4,9,2,15,1]])
    y=m(x); loss=lm_loss(y,x); loss.backward()
    assert not torch.allclose(y,plain(x)) and not torch.allclose(y,lif(x))
    for name in ('atlantean.spi.field_update.input_projection.weight',
                 'atlantean.spi.field_update.recurrent.weight',
                 'atlantean.spi.field_update.readout.weight',
                 'atlantean.input_projection.weight','atlantean.output_projection.weight','embed.weight'):
        g=dict(m.named_parameters())[name].grad
        assert g is not None and torch.isfinite(g).all() and g.abs().sum()>0, name
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())


@pytest.mark.parametrize('tier',['ram','disk'])
def test_incremental_logits_parity_storage_rollover_and_clear(tmp_path,tier):
    m=make(spi_aux=True)
    with TieredMemory(tmp_path,ram_bytes=2**20 if tier=='ram' else 0,disk_bytes=2**20) as memory:
        cache=CachedInference(m,memory,tier=tier)
        ids=[1,2,3,4,5,6,7,8,9,10,11,12]
        for i in range(1,len(ids)+1):
            window=ids[:i][-m.cfg.context:]
            expected=m(torch.tensor([window]))[0,-1]
            got=cache.logits(window)
            assert torch.allclose(expected,got,atol=3e-6,rtol=2e-5), (tier,i,(expected-got).abs().max())
        e=next(e for e in memory.snapshot() if e.group=='spi')
        assert e.tier==tier and e.reads>0
        packed=decode_tensor(memory.get(e.key),'cpu')
        state=m.atlantean.unpack_state(packed,len(cache.ids))
        assert (state.field.rho>0).all() and torch.isfinite(packed).all()
        assert torch.allclose(state.field.rho.sum(),torch.tensor(float(m.cfg.spi_grid**2)),atol=1e-4)
        assert cache.spi_reads>0 and cache.spi_writes>0
        cache.clear(); assert not memory.snapshot()
        assert torch.allclose(cache.logits([18,19]),m(torch.tensor([[18,19]]))[0,-1],atol=3e-6,rtol=2e-5)


def test_field_cache_tampering_fails_closed(tmp_path):
    m=make()
    with TieredMemory(tmp_path,ram_bytes=0,disk_bytes=2**20) as memory:
        cache=CachedInference(m,memory,tier='disk'); cache.logits([1,2,3])
        entry=memory._entries[cache.spi_key]
        path=entry.value; path.write_bytes(b'broken')
        with pytest.raises(IntegrityError): cache.logits([1,2,3,4])
        assert not memory.snapshot()


def test_checkpoint_mode_and_weight_integrity(tmp_path):
    m=make(); x=torch.tensor([[1,2,3]])
    p=save_checkpoint(m,tmp_path/'model.pt'); r,_=load_checkpoint(p)
    assert torch.equal(m(x),r(x))
    raw=torch.load(p,weights_only=True); raw['config']['spi_mode']='lif'; torch.save(raw,p)
    with pytest.raises(ValueError,match='hash mismatch'): load_checkpoint(p)


def test_engine_audit_api_and_capacity_fallback(tmp_path):
    p=save_checkpoint(make(),tmp_path/'m.pt'); e=LocalModel(p,runtime=tmp_path/'run')
    a=e.complete('abc',max_new=4)
    b=e.complete('abc',max_new=4,memory=MemoryConfig('disk',ram_bytes=0))
    c=e.complete('abc',max_new=4,memory=MemoryConfig('ram',ram_bytes=1,disk_bytes=0))
    assert a['token_ids']==b['token_ids']==c['token_ids']
    assert b['memory']['spi_cache_reads']>0 and b['memory']['spi_cache_writes']>0
    assert c['memory']['fallback']=='cache_capacity'
    assert all(r['receipt']['verified'] for r in (a,b,c))
    assert not list((e.runtime/'scratch').iterdir())
    token='test-token-1234567890'; client=TestClient(create_app(e,token=token))
    h={'Authorization':'Bearer '+token}; path='/api/v1/inference/completions'
    assert client.get('/api/v1/health').status_code==401
    assert client.get('/api/v1/health',headers=h).json()['model']=='az-transformer-atlantean'
    assert client.post(path,headers=h,json={'input':'abc','model':'az-transformer'}).status_code==400
    res=client.post(path,headers=h,json={'input':'abc','model':'az-transformer-atlantean','max_tokens':2,'cache':'ram'})
    assert res.status_code==200 and res.json()['memory']['spi_cache_reads']>0


def test_warmstart_training_preserves_audit_and_saves_hybrid(tmp_path):
    p=tmp_path/'trained.pt'
    r=train_text(ROOT/'data/example_train.txt',ROOT/'data/example_validation.txt',p,
                 steps=1,batch=1,spi_mode='coupled',spi_grid=4,init_checkpoint=DEMO,
                 rights_confirmed=True,runtime=tmp_path/'runtime')
    assert r['receipt']['verified'] and r['initial_model_hash']==load_checkpoint(DEMO)[1]['model_hash']
    m,payload=load_checkpoint(p); assert m.cfg.spi_active and payload['meta']['architecture']['spi_grid']==4
    assert r['parameters']==m.cfg.parameter_count()


def test_bundled_hybrid_checkpoint_and_actual_cache(tmp_path):
    path=ROOT/'checkpoints/demo-atlantean.pt'
    m,payload=load_checkpoint(path)
    assert m.cfg.spi_mode=='coupled' and m.cfg.spi_grid==8
    assert m.num_parameters()==677888 and payload['meta']['steps']==3
    ids=list(b'Local EVIE')
    with TieredMemory(tmp_path,ram_bytes=0,disk_bytes=2**20) as memory:
        cache=CachedInference(m,memory,tier='disk')
        for i in range(1,len(ids)+1):
            window=ids[:i]
            assert torch.allclose(m(torch.tensor([window]))[0,-1],cache.logits(window),atol=1e-5,rtol=2e-5)
        assert cache.spi_reads==len(ids)-1 and cache.spi_writes==len(ids)
