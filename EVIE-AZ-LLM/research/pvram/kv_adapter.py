"""Optional correctness-first incremental inference for the Gate 1 model.
Not a replacement for the scientific control or an optimized production cache.
Single session, batch size one, no padding; rebuild on context rollover.
Uses lossless tensor serialization and manager placement, with no pickle.
"""
from __future__ import annotations
import io
import numpy as np
import torch
import torch.nn.functional as F
from models.transformer.model import apply_rope
from .manager import CapacityError, IntegrityError


def encode_tensor(t):
    if t.dtype not in (torch.float32,torch.float16,torch.float64): raise TypeError('reference adapter supports float16/32/64')
    f=io.BytesIO(); np.save(f,t.detach().cpu().contiguous().numpy(),allow_pickle=False); return f.getvalue()


def decode_tensor(payload,device):
    arr=np.load(io.BytesIO(payload),allow_pickle=False)
    if not isinstance(arr,np.ndarray) or arr.dtype not in (np.float16,np.float32,np.float64): raise ValueError('invalid tensor payload')
    return torch.from_numpy(arr.copy()).to(device)

class CachedInference:
    def __init__(self,model,manager,*,tier='ram'):
        self.model=model; self.manager=manager; self.tier=tier; self.ids=[]; self.last=None
        self.keys=[f'kv-layer-{i}' for i in range(model.cfg.n_layer)]
        self.spi_key = 'spi-recurrent-state' if model.cfg.spi_active else None
        self.spi_reads = self.spi_writes = 0
        if self.spi_key: self.keys.append(self.spi_key)
        if any(e.key in self.keys for e in manager.snapshot()): raise ValueError('use a fresh manager per session')

    def clear(self):
        for e in self.manager.snapshot():
            if e.key in self.keys: self.manager.remove(e.key)
        self.ids=[]; self.last=None

    def _store(self,key,payload,group='kv'):
        tiers = {'gpu': ('gpu', 'ram', 'disk'), 'ram': ('ram', 'disk'), 'disk': ('disk',)}[self.tier]
        for tier in tiers:
            try:
                self.manager.put(key, payload, tier=tier, group=group)
                return
            except CapacityError:
                if tier == tiers[-1]: raise

    @torch.inference_mode()
    def logits(self, ids):
        model=self.model; model.eval(); cfg=model.cfg
        if not ids: raise ValueError('nonempty context required')
        ids=list(ids)[-cfg.context:]
        if self.ids!=ids[:len(self.ids)] or len(self.ids)>len(ids): self.clear()
        device=next(model.parameters()).device
        try:
            for pos in range(len(self.ids),len(ids)):
                token=torch.tensor([[ids[pos]]],dtype=torch.long,device=device)
                x=model.drop(model.embed(token))
                for i,block in enumerate(model.blocks):
                    attn=block.attn; qkv=attn.qkv(block.norm1(x)).view(1,1,3,cfg.n_head,cfg.head_dim)
                    q,k,v=(a.transpose(1,2) for a in qkv.unbind(dim=2))
                    cos=attn.rope_cos[pos:pos+1]; sin=attn.rope_sin[pos:pos+1]
                    q=apply_rope(q,cos,sin); k=apply_rope(k,cos,sin)
                    key=self.keys[i]
                    if pos:
                        old=decode_tensor(self.manager.get(key),device)
                        k=torch.cat((old[0],k),dim=2); v=torch.cat((old[1],v),dim=2)
                    self._store(key,encode_tensor(torch.stack((k,v))))
                    scores=(q@k.transpose(-2,-1))/(cfg.head_dim**.5)
                    y=F.softmax(scores.float(),dim=-1).to(q.dtype)@v
                    y=y.transpose(1,2).contiguous().view(1,1,cfg.d_model)
                    x=x+attn.out(y); x=x+block.mlp(block.norm2(x))
                if self.spi_key:
                    branch = model.atlantean
                    if pos:
                        try:
                            state = branch.unpack_state(decode_tensor(self.manager.get(self.spi_key), device), pos)
                        except (KeyError, ValueError, TypeError, OSError) as exc:
                            raise IntegrityError('invalid or missing cached SPI state') from exc
                        self.spi_reads += 1
                    else:
                        state = branch.initial_state(1)
                    y, state, _ = branch.step(x[:, 0], state)
                    self._store(self.spi_key, encode_tensor(branch.pack_state(state)), group='spi')
                    self.spi_writes += 1
                    x = y[:, None]
                self.last=F.linear(model.norm_f(x),model.embed.weight)[0,-1].clone()
                self.ids.append(ids[pos])
            return self.last.clone()
        except Exception:
            self.clear(); raise
