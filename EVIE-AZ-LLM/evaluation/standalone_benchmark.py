"""Small real model inference benchmark; includes audit and cache I/O overhead.
Synthetic smoke weights, CPU only. No language-quality or GPU claims.
"""
import json, tempfile, statistics
from pathlib import Path
import torch
from azllm.engine import LocalModel,MemoryConfig

ROOT=Path(__file__).resolve().parents[1]

def run():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as d:
        e=LocalModel(ROOT/'checkpoints/demo-smoke.pt',runtime=d)
        modes={'baseline':MemoryConfig('baseline'),'ram':MemoryConfig('ram'),
               'disk':MemoryConfig('disk',ram_bytes=0),'ram_with_T3n_advice':MemoryConfig('ram',field_advisory=True),
               'ram_budget_spill':MemoryConfig('ram',ram_bytes=1,disk_bytes=2**20)}
        reference=None; results=[]
        for name,cfg in modes.items():
            runs=[e.complete('The architecture of local intelligence is',max_new=12,memory=cfg) for _ in range(3)]
            if reference is None: reference=runs[0]['token_ids']
            parity=all(x['token_ids']==reference for x in runs)
            assert parity and all(x['receipt']['verified'] for x in runs)
            r=runs[-1]
            results.append({'mode':name,'greedy_token_parity':parity,'runs':len(runs),'generated_tokens':len(reference),
                'median_wall_ms':round(statistics.median(x['elapsed_seconds'] for x in runs)*1000,3),
                'cache_stats':r['memory']['stats'],'field_advisory_steps':r['memory']['field_advisory_steps']})
        return {'scope':'single synthetic smoke checkpoint, CPU, three repeats, includes local BlackBox recording; not a performance guarantee',
                'torch':str(torch.__version__),'parameters':e.info()['parameters'],'results':results}
if __name__=='__main__': print(json.dumps(run(),indent=2))
