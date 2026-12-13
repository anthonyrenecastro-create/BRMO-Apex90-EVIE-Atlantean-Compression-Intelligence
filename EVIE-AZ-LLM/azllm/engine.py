"""Standalone generation with actual lossless pVRAM KV offloading.
Cache state is scoped to a request. No gradient-bearing tensor is offloaded.
"""
from __future__ import annotations
import math, time
from dataclasses import dataclass
from pathlib import Path
import torch
from models.transformer.generate import _filter_logits
from models.transformer.checkpoint import load_checkpoint, model_hash
from tokenizer import ByteTokenizer
from research.pvram.manager import TieredMemory, CapacityError, IntegrityError
from research.pvram.kv_adapter import CachedInference
from research.pvram.fields import FieldAdvisor
from .audit import Audit

@dataclass(frozen=True)
class MemoryConfig:
    mode: str = 'baseline'  # full-context control; opt in to reference cache
    ram_bytes: int = 32 * 1024**2
    disk_bytes: int = 256 * 1024**2
    gpu_bytes: int = 0
    field_advisory: bool = False
    def __post_init__(self):
        if self.mode not in ('baseline','ram','disk','gpu'): raise ValueError('invalid cache mode')
        if any(type(n) is not int or n < 0 for n in (self.ram_bytes,self.disk_bytes,self.gpu_bytes)):
            raise ValueError('invalid memory budget')
        if self.mode=='gpu' and not self.gpu_bytes: raise ValueError('GPU cache requires a positive GPU budget')

class LocalModel:
    def __init__(self, checkpoint, *, device='cpu', runtime='.runtime'):
        self.model, payload = load_checkpoint(checkpoint, device=device)
        self.model.eval()
        self.hash = payload['model_hash']
        self.meta = payload.get('meta',{})
        self.runtime = Path(runtime)
        self.tokenizer = ByteTokenizer()
        self.device = next(self.model.parameters()).device
    @property
    def model_id(self):
        return 'az-transformer-atlantean' if self.model.cfg.spi_mode != 'off' else 'az-transformer'
    def info(self):
        cfg=self.model.cfg
        return {'id':self.model_id, 'parameters':self.model.num_parameters(),
                'context':self.model.cfg.context, 'model_hash':self.hash,
                'device':str(self.device), 'training_metadata':self.meta,
                'spi':{'mode':cfg.spi_mode,'active':cfg.spi_active,'grid':cfg.spi_grid,
                       'scale':cfg.spi_scale,'auxiliary':cfg.spi_aux},
                'trainable_parameters':sum(p.numel() for p in self.model.parameters() if p.requires_grad),
                'capability':'experimental next-byte completion; not a validated chat assistant'}
    def complete(self, prompt, *, max_new=32, temperature=0.0, top_p=1.0, seed=1234,
                 memory=None):
        if not isinstance(prompt,str) or not prompt or len(prompt.encode('utf-8'))>65536:
            raise ValueError('prompt must contain 1-65536 UTF-8 bytes')
        if type(max_new) is not int or not 1<=max_new<=512: raise ValueError('max_new must be 1-512')
        if type(seed) is not int or not 0<=seed<2**63: raise ValueError('seed out of range')
        if not isinstance(temperature,(float,int)) or not math.isfinite(temperature) or not 0<=temperature<=5:
            raise ValueError('temperature must be 0-5')
        if not isinstance(top_p,(float,int)) or not math.isfinite(top_p) or not 0<top_p<=1:
            raise ValueError('top_p must be in (0,1]')
        memory=memory or MemoryConfig()
        if memory.gpu_bytes and self.device.type!='cuda': raise ValueError('GPU cache requires CUDA model device')
        audit=Audit(self.runtime/'audit','inference')
        mem=None
        used_mode=memory.mode; fallback=None; advisory_steps=0; advisory_failures=0
        peak={}; counts={}; generated=[]; stopped=False; spi_reads=spi_writes=0; cache_instance=None
        ids=self.tokenizer.encode(prompt,add_eos=False)[-self.model.cfg.context:]
        kept=len(ids); gen=torch.Generator(device=self.device).manual_seed(seed)
        start=time.perf_counter()
        try:
            audit.note({'event':'inference_start','model_hash':self.hash,'prompt_tokens':kept,
                        'requested_cache':memory.mode,'max_new':max_new,'seed':seed,'model':self.model_id,
                        'spi_mode':self.model.cfg.spi_mode,'spi_scale':self.model.cfg.spi_scale})
            cache=None; advisor=None
            if memory.mode!='baseline':
                mem=TieredMemory(self.runtime/'scratch',ram_bytes=memory.ram_bytes,
                    disk_bytes=memory.disk_bytes,gpu_bytes=memory.gpu_bytes,device=str(self.device),
                    event_sink=audit.note)
                cache=cache_instance=CachedInference(self.model,mem,tier=memory.mode)
                if memory.field_advisory: advisor=FieldAdvisor()
            with torch.inference_mode():
                for _ in range(max_new):
                    window=ids[-self.model.cfg.context:]
                    if cache is not None:
                        try: logits=cache.logits(window).float()
                        except CapacityError:
                            # Only a capacity failure allows baseline fallback. Corruption fails closed.
                            fallback='cache_capacity'; used_mode='baseline-fallback'; cache=None
                            audit.note({'event':'cache_fallback','reason':fallback})
                        if cache is not None and advisor is not None:
                            target='gpu' if memory.mode=='gpu' else 'ram'
                            stats=mem.stats(); budget=mem.budgets[target]
                            pressure=stats['used_payload_bytes'][target]/budget if budget else 1.0
                            proposal=advisor.propose(mem.snapshot(),pressure=pressure,target=target)
                            advisory_steps+=1; advisory_failures+=int(proposal is None)
                            # Advisory only: never apply the ranking to live data.
                    if cache is None:
                        x=torch.tensor([window],dtype=torch.long,device=self.device)
                        logits=self.model(x)[0,-1].float()
                    if not torch.isfinite(logits).all(): raise RuntimeError('non-finite model logits')
                    if temperature==0: nxt=int(logits.argmax())
                    else:
                        logits=_filter_logits(logits,temperature,0,top_p)
                        nxt=int(torch.multinomial(logits.softmax(-1),1,generator=gen))
                    if nxt==self.model.cfg.eos_id: stopped=True; break
                    generated.append(nxt); ids.append(nxt)
            if cache_instance is not None:
                spi_reads,spi_writes=cache_instance.spi_reads,cache_instance.spi_writes
            if mem is not None:
                stats=mem.stats(); peak=stats['peak_payload_bytes']; counts=stats
                if stats['audit_failures']: raise RuntimeError('memory event audit failed; no completion released')
                mem.close(); mem=None
            elapsed=time.perf_counter()-start
            audit.note({'event':'inference_end','model_hash':self.hash,'completion_tokens':len(generated),
                        'finish_reason':'eos' if stopped else 'length','cache':used_mode,
                        'peak_payload_bytes':peak,'field_advisory_steps':advisory_steps,
                        'spi_cache_reads':spi_reads,'spi_cache_writes':spi_writes})
            receipt=audit.finish()
            return {'model':self.model_id,'model_hash':self.hash,'spi':self.info()['spi'],'response':self.tokenizer.decode(generated),
                    'token_ids':generated,'finish_reason':'eos' if stopped else 'length',
                    'usage':{'prompt_tokens':kept,'completion_tokens':len(generated)},
                    'memory':{'requested':memory.mode,'used':used_mode,'fallback':fallback,
                              'stats':counts,'spi_cache_reads':spi_reads,'spi_cache_writes':spi_writes,
                              'field_advisory_steps':advisory_steps,
                              'field_advisory_failures':advisory_failures},
                    'elapsed_seconds':elapsed,'receipt':receipt,'capability':self.info()['capability']}
        except BaseException:
            if mem is not None: mem.close()
            # Best-effort failure record; original exception is never hidden by an audit failure.
            try: audit.note({'event':'inference_failed'}); audit.finish()
            except Exception: pass
            raise
