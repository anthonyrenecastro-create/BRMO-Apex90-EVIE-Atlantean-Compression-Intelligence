import numpy as np
import pytest
import torch
from research.pvram import TieredMemory, CapacityError, IntegrityError
from research.pvram.fields import FieldAdvisor
from research.pvram.kv_adapter import CachedInference
from models.transformer.model import AZTransformer
from models.transformer.config import TransformerConfig

@pytest.fixture
def mem(tmp_path):
    with TieredMemory(tmp_path,ram_bytes=8,disk_bytes=100) as m: yield m

def test_tiers_and_accounting(mem):
    mem.put('a',b'aaaaaaaa'); mem.put('b',b'bbbbbbbb',tier='disk')
    assert mem.promote('b') and mem.get('a')==b'aaaaaaaa' and mem.get('b')==b'bbbbbbbb'
    assert mem.stats()['used_payload_bytes']['ram']==8
    assert mem.stats()['moves']==2

def test_compression_and_integrity(tmp_path):
    with TieredMemory(tmp_path,ram_bytes=0,disk_bytes=200) as m:
        m.put('a',b'x'*4096,tier='disk'); assert m.stats()['used_payload_bytes']['disk']<200
        assert m.get('a')==b'x'*4096
        next(m.directory.glob('*.bin')).write_bytes(b'bad')
        with pytest.raises(IntegrityError): m.get('a')

def test_reconstruction(mem):
    mem.put('a',b'abc',tier='recompute',rebuild=lambda:b'abc'); assert mem.get('a')==b'abc'
    mem.put('bad',b'abc',tier='recompute',rebuild=lambda:b'xyz')
    with pytest.raises(IntegrityError): mem.get('bad')

def test_failed_replace_preserves_old(mem):
    mem.put('a',b'abcd')
    with pytest.raises(CapacityError): mem.put('a',b'x'*9)
    assert mem.get('a')==b'abcd'

def test_full_disk_no_data_loss(tmp_path):
    with TieredMemory(tmp_path,ram_bytes=4,disk_bytes=4) as m:
        m.put('a',b'abcd'); m.put('b',b'efgh',tier='disk')
        assert not m.promote('b'); assert m.get('a')==b'abcd' and m.get('b')==b'efgh'

def test_fields_bounded_and_advisory(tmp_path):
    with TieredMemory(tmp_path,ram_bytes=100,disk_bytes=100) as m:
        for i in range(8): m.put(str(i),b'x',group='g')
        advisor=FieldAdvisor(); before=m.stats()
        for i in range(100): assert set(advisor.propose(m.snapshot(),pressure=.8))==set(str(j) for j in range(8))
        assert m.stats()==before
        assert all(np.isfinite(p) and 0<r<4 for p,r in advisor.state.values())

def test_event_redaction_and_failure(tmp_path):
    events=[]
    with TieredMemory(tmp_path,ram_bytes=10,disk_bytes=100,event_sink=events.append) as m:
        m.put('private-key',b'private'); m.get('private-key')
    assert len(events)==2 and 'private' not in repr(events)
    def fail(_): raise OSError('unavailable')
    with TieredMemory(tmp_path,ram_bytes=10,disk_bytes=100,event_sink=fail) as m:
        m.put('k',b'x'); assert m.stats()['audit_failures']==1

@pytest.mark.parametrize('tier',['ram','disk'])
def test_kv_parity_and_rollover(tmp_path,tier):
    torch.set_num_threads(1); torch.manual_seed(1234)
    model=AZTransformer(TransformerConfig(context=8,d_model=32,n_layer=2,n_head=4,mlp_expansion=2)).eval()
    with TieredMemory(tmp_path,ram_bytes=30000,disk_bytes=30000) as m:
        cache=CachedInference(model,m,tier=tier)
        for ids in ([1,2,3],[1,2,3,4],[1,2,3,4,5,6,7,8],[1,2,3,4,5,6,7,8,9],[7,6]):
            with torch.no_grad(): ref=model(torch.tensor([ids[-8:]]))[0,-1]
            torch.testing.assert_close(cache.logits(ids),ref,atol=1e-6,rtol=1e-5)
        cache.clear(); assert not m.snapshot()

@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA not available')
def test_gpu_roundtrip(tmp_path):
    with TieredMemory(tmp_path,ram_bytes=10,disk_bytes=100,gpu_bytes=10) as m:
        m.put('g',b'gpu',tier='gpu'); assert m.get('g')==b'gpu'; m.move('g','ram'); assert m.get('g')==b'gpu'

def test_blackbox_signed_bridge(tmp_path,monkeypatch):
    from pathlib import Path
    from research.pvram.manager import blackbox_sink
    root=Path(__file__).resolve().parents[1]
    monkeypatch.syspath_prepend(str(root/'services/accountability/blackbox-py'))
    from blackbox.crypto import FileSigner,PublicKey
    from blackbox.recorder import Recorder
    from blackbox.verify import verify
    signer=FileSigner.generate(); ledger=tmp_path/'ledger.jsonl'; vault=tmp_path/'vault.jsonl'
    recorder=Recorder(ledger,signer,vault=vault)
    with TieredMemory(tmp_path,ram_bytes=100,disk_bytes=100,event_sink=blackbox_sink(recorder)) as m:
        m.put('secret-name',b'secret-value'); m.move('secret-name','disk'); assert m.get('secret-name')==b'secret-value'
        assert m.stats()['audit_failures']==0
    recorder.close()
    report=verify(ledger,PublicKey.of(signer),vault_path=vault)
    assert report.ok and report.entries==3 and report.vault_checked==3
    assert 'secret' not in vault.read_text()
