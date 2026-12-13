"""Deterministic synthetic trace, real byte transfers; not LLM or GPU benchmark."""
import json, random, tempfile, time, statistics
from pathlib import Path
from research.pvram import TieredMemory
from research.pvram.fields import FieldAdvisor


def run(mode, seed=17):
    rng=random.Random(seed); objects={f'o{i}':rng.randbytes(8192) if i%2 else bytes([i])*8192 for i in range(24)}
    trace=[f'o{(rng.randrange(6)+6*((t//60)%4)) if rng.random()<.85 else rng.randrange(24)}' for t in range(240)]
    advisor=FieldAdvisor(); controller_seconds=0.; lat=[]; disagreements=0; fallbacks=0
    with tempfile.TemporaryDirectory() as d, TieredMemory(Path(d),ram_bytes=6*8192,disk_bytes=24*8192) as mem:
        for key,data in objects.items(): mem.put(key,data,tier='disk',group=str(int(key[1:])//6))
        for key in trace:
            start=time.perf_counter(); assert mem.get(key)==objects[key]
            entries=mem.snapshot(); residents=[e for e in entries if e.tier=='ram']; baseline=sorted(residents,key=lambda e:(e.accessed,e.key))
            proposed=None
            if mode!='lru':
                t=time.perf_counter(); proposed=advisor.propose(entries,pressure=mem.stats()['used_payload_bytes']['ram']/mem.budgets['ram']); controller_seconds+=time.perf_counter()-t
                if proposed is None: fallbacks+=1
                elif baseline and proposed and baseline[0].key!=proposed[0]: disagreements+=1
            mem.promote(key,victim_order=proposed if mode=='field' and proposed is not None else ())
            lat.append((time.perf_counter()-start)*1000)
        return dict(mode=mode, seed=seed, trace_reads=len(trace), p50_ms=statistics.median(lat),p95_ms=sorted(lat)[int(.95*(len(lat)-1))],controller_ms=controller_seconds*1000,disagreements=disagreements,fallbacks=fallbacks,**mem.stats())

if __name__=='__main__': print(json.dumps([run(m) for m in ('lru','shadow','field')],indent=2))
