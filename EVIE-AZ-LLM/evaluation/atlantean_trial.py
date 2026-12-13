"""Paired CPU integration smoke, not a language-quality benchmark.
All modes warm-start from the same synthetic Transformer checkpoint and use
identical corpus windows per seed and optimizer updates. LIF and coupled have
matched parameter counts; the off control is smaller.
"""
from __future__ import annotations
import argparse, json, statistics, tempfile
from pathlib import Path
import torch
from azllm.train import train_text
from azllm.engine import LocalModel, MemoryConfig

ROOT=Path(__file__).resolve().parents[1]

def run(*, seeds, steps, grid, batch, output, demo_output=None):
    modes=('off','lif','coupled'); runs=[]
    with tempfile.TemporaryDirectory(prefix='evie-atlantean-trial-') as tmp:
        tmp=Path(tmp)
        for seed in seeds:
            for mode in modes:
                path=tmp/f'{mode}-{seed}.pt'
                result=train_text(ROOT/'data/example_train.txt',ROOT/'data/example_validation.txt',path,
                      steps=steps,batch=batch,seed=seed,spi_mode=mode,spi_grid=grid,
                      init_checkpoint=ROOT/'checkpoints/demo-smoke.pt',runtime=tmp/'run',rights_confirmed=True)
                runs.append({k:v for k,v in result.items() if k not in ('checkpoint','receipt')})
                runs[-1].update(mode=mode,receipt_verified=result['receipt']['verified'])
                if mode=='coupled' and seed==seeds[0] and demo_output is not None:
                    dest=Path(demo_output); dest.parent.mkdir(parents=True,exist_ok=True)
                    with dest.open('xb') as f: f.write(path.read_bytes())
        parity=None
        if demo_output is not None:
            engine=LocalModel(demo_output,runtime=tmp/'inference')
            examples={}
            for mode in ('baseline','ram','disk'):
                examples[mode]=engine.complete('The garden',max_new=8,
                    memory=MemoryConfig(mode,ram_bytes=0 if mode=='disk' else 32*1024**2))
            parity={'equal_tokens':len({tuple(r['token_ids']) for r in examples.values()})==1,
                    'modes':{k:{'elapsed_seconds':v['elapsed_seconds'],'memory':v['memory'],
                                'receipt_verified':v['receipt']['verified'],'token_ids':v['token_ids']}
                             for k,v in examples.items()}}
    def stats(values):
        return {'mean':statistics.mean(values),'sample_sd':statistics.stdev(values) if len(values)>1 else None}
    summaries={}
    for mode in modes:
        rows=[r for r in runs if r['mode']==mode]
        summaries[mode]={'parameters':rows[0]['parameters'],
             'initial_validation_loss':stats([r['initial_validation_loss'] for r in rows]),
             'final_validation_loss':stats([r['final_validation_loss'] for r in rows]),
             'elapsed_seconds':stats([r['elapsed_seconds'] for r in rows])}
    paired={}
    for control in ('off','lif'):
        diffs=[next(r['final_validation_loss'] for r in runs if r['seed']==s and r['mode']=='coupled')-
               next(r['final_validation_loss'] for r in runs if r['seed']==s and r['mode']==control) for s in seeds]
        paired[control]={'differences_coupled_minus_control':diffs,**stats(diffs)}
    report={'kind':'paired integration smoke on tiny bundled corpora; no language-quality conclusion',
            'device':'cpu','torch':str(torch.__version__),'threads':torch.get_num_threads(),
            'seeds':seeds,'steps':steps,'batch':batch,'grid':grid,'summary':summaries,
            'paired_final_validation_loss':paired,'demo_cache_parity':parity,'runs':runs}
    Path(output).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--seeds',type=int,nargs='+',default=[1234,1235,1236,1237,1238]);
    p.add_argument('--steps',type=int,default=3); p.add_argument('--grid',type=int,default=8); p.add_argument('--batch',type=int,default=1)
    p.add_argument('--output',default='results/atlantean_paired_smoke.json'); p.add_argument('--demo-output'); p.add_argument('--threads',type=int,default=2)
    a=p.parse_args(); torch.set_num_threads(a.threads)
    if len(set(a.seeds))!=len(a.seeds): p.error('seeds must be distinct')
    r=run(seeds=a.seeds,steps=a.steps,grid=a.grid,batch=a.batch,output=a.output,demo_output=a.demo_output)
    print(json.dumps({k:r[k] for k in ('summary','paired_final_validation_loss','demo_cache_parity')},indent=2))
