from __future__ import annotations
import argparse,json,os,sys
from pathlib import Path
import torch
from .engine import LocalModel, MemoryConfig
from .train import train_text

ROOT=Path(__file__).resolve().parents[1]
DEMO=ROOT/'checkpoints'/'demo-smoke.pt'
SPI_DEMO=ROOT/'checkpoints'/'demo-atlantean.pt'

def main(argv=None):
    parser=argparse.ArgumentParser(prog='azllm',description='Local standalone native AZ-LLM research engine')
    parser.add_argument('--threads',type=int,default=2,help='PyTorch CPU threads')
    sub=parser.add_subparsers(dest='cmd',required=True)
    def model_args(p):
        g=p.add_mutually_exclusive_group(required=True); g.add_argument('--checkpoint'); g.add_argument('--demo',action='store_true'); g.add_argument('--atlantean-demo',action='store_true')
        p.add_argument('--device',default='cpu'); p.add_argument('--runtime',default='.runtime')
    def mem_args(p):
        p.add_argument('--cache',choices=['baseline','ram','disk','gpu'],default='baseline')
        p.add_argument('--ram-mib',type=int,default=32); p.add_argument('--disk-mib',type=int,default=256)
        p.add_argument('--gpu-mib',type=int,default=0); p.add_argument('--field-advisory',action='store_true')
    p=sub.add_parser('generate'); model_args(p); mem_args(p)
    p.add_argument('--prompt',required=True); p.add_argument('--max-new',type=int,default=32)
    p.add_argument('--temperature',type=float,default=0); p.add_argument('--top-p',type=float,default=1)
    p.add_argument('--seed',type=int,default=1234)
    p=sub.add_parser('info'); model_args(p)
    p=sub.add_parser('serve'); model_args(p); mem_args(p); p.add_argument('--port',type=int,default=8001)
    p=sub.add_parser('train'); p.add_argument('--train',required=True); p.add_argument('--validation',required=True)
    p.add_argument('--output',required=True); p.add_argument('--config',choices=['smoke','research'],default='smoke')
    p.add_argument('--steps',type=int,default=100); p.add_argument('--batch',type=int,default=4)
    p.add_argument('--lr',type=float,default=3e-4); p.add_argument('--seed',type=int,default=1234)
    p.add_argument('--device',default='cpu'); p.add_argument('--runtime',default='.runtime')
    p.add_argument('--confirm-data-rights',action='store_true')
    p.add_argument('--spi-mode',choices=['off','coupled','lif','static','excitability','resource','feedback_off'],default='off')
    p.add_argument('--spi-grid',type=int,default=8); p.add_argument('--spi-scale',type=float,default=0.1)
    p.add_argument('--spi-aux',action='store_true',help='enable optional SPI memory, syntropy, feedback, oscillation')
    p.add_argument('--init-checkpoint',help='warm-start from a matching original Transformer checkpoint')
    args=parser.parse_args(argv)
    try:
        if not 1<=args.threads<=128: raise ValueError('threads must be 1-128')
        torch.set_num_threads(args.threads)
        if args.cmd=='train':
            result=train_text(args.train,args.validation,args.output,config=args.config,steps=args.steps,batch=args.batch,
                lr=args.lr,seed=args.seed,device=args.device,runtime=args.runtime,rights_confirmed=args.confirm_data_rights,
                spi_mode=args.spi_mode,spi_grid=args.spi_grid,spi_scale=args.spi_scale,spi_aux=args.spi_aux,init_checkpoint=args.init_checkpoint)
        else:
            engine=LocalModel(DEMO if args.demo else SPI_DEMO if args.atlantean_demo else args.checkpoint,device=args.device,runtime=args.runtime)
            if args.cmd=='info': result=engine.info()
            else:
                cfg=MemoryConfig(args.cache,args.ram_mib*1024**2,args.disk_mib*1024**2,args.gpu_mib*1024**2,args.field_advisory)
                if args.cmd=='serve':
                    import uvicorn
                    from .api import create_app
                    token=os.environ.get('AZLLM_API_TOKEN','')
                    uvicorn.run(create_app(engine,token=token,memory=cfg),host='127.0.0.1',port=args.port,workers=1)
                    return 0
                result=engine.complete(args.prompt,max_new=args.max_new,temperature=args.temperature,top_p=args.top_p,
                    seed=args.seed,memory=cfg)
                result['model_training_metadata']=engine.meta
        print(json.dumps(result,indent=2,ensure_ascii=True,allow_nan=False)); return 0
    except Exception as exc:
        print(f'AZ-LLM error: {type(exc).__name__}: {exc}',file=sys.stderr); return 2

if __name__=='__main__': sys.exit(main())
