"""Local next-byte corpus trainer with a separate operator-provided validation file.
No dataset download, no external model weights. Not instruction tuning.
"""
from __future__ import annotations
import hashlib, json, math, time
from dataclasses import replace
from pathlib import Path
import torch
from models.transformer.model import AZTransformer, lm_loss
from models.transformer.config import research_config, smoke_config
from models.transformer.checkpoint import save_checkpoint, model_hash, load_checkpoint
from .audit import Audit


def _corpus(path):
    p=Path(path)
    if p.stat().st_size > 64*1024**2: raise ValueError('reference trainer accepts at most 64 MiB per file')
    raw=p.read_bytes(); raw.decode('utf-8')
    if len(raw)<2: raise ValueError('corpus must contain at least two bytes')
    return raw,hashlib.sha256(raw).hexdigest()


def train_text(train_path, validation_path, output, *, config='smoke', steps=100, batch=4,
               lr=3e-4, seed=1234, device='cpu', runtime='.runtime', rights_confirmed=False,
               spi_mode='off', spi_grid=8, spi_scale=0.1, spi_aux=False, init_checkpoint=None):
    if not rights_confirmed: raise ValueError('confirm you have the rights to use both corpora')
    if config not in ('smoke','research'): raise ValueError('invalid configuration')
    if type(steps) is not int or steps<1 or type(batch) is not int or not 1<=batch<=64:
        raise ValueError('invalid training steps or batch')
    if not math.isfinite(lr) or not 0<lr<=.1: raise ValueError('invalid learning rate')
    out=Path(output)
    if out.exists(): raise FileExistsError('choose a new checkpoint path')
    train,th=_corpus(train_path); val,vh=_corpus(validation_path)
    if th==vh: raise ValueError('training and validation files must differ; check further overlap yourself')
    base_cfg=research_config() if config=='research' else smoke_config()
    cfg=replace(base_cfg, spi_mode=spi_mode, spi_grid=spi_grid, spi_scale=spi_scale, spi_aux=spi_aux)
    if min(len(train),len(val))<cfg.context: raise ValueError(f'each corpus must have at least {cfg.context} bytes')
    device=torch.device(device)
    torch.manual_seed(seed); rng=torch.Generator().manual_seed(seed)
    model=AZTransformer(cfg).to(device)
    init_hash=None
    if init_checkpoint is not None:
        source, payload=load_checkpoint(init_checkpoint,device=device)
        if source.cfg != base_cfg:
            raise ValueError('initial checkpoint must be a matching original Transformer control')
        result=model.load_state_dict(source.state_dict(),strict=False)
        if result.unexpected_keys or any(not k.startswith('atlantean.') for k in result.missing_keys):
            raise ValueError('initial checkpoint base weights do not match')
        init_hash=payload['model_hash']; del source, payload
    opt=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=lr)
    # EOS only at actual file end, not artificially at arbitrary sampled windows.
    train=torch.tensor(list(train)+[256],dtype=torch.long)
    val=torch.tensor(list(val)+[256],dtype=torch.long)
    def windows(data, starts):
        return torch.stack([data[int(i):int(i)+cfg.context] for i in starts]).to(device)
    val_starts=list(range(0,len(val)-cfg.context+1,cfg.context-1))
    if val_starts[-1]!=len(val)-cfg.context: val_starts.append(len(val)-cfg.context)
    # Deterministic bounded validation sample of at most 64 windows.
    if len(val_starts)>64: val_starts=[val_starts[i*(len(val_starts)-1)//63] for i in range(64)]
    def evaluate():
        model.eval(); total=0.; n=0
        with torch.no_grad():
            for start in range(0,len(val_starts),batch):
                x=windows(val,val_starts[start:start+batch]); npos=x.shape[0]*(cfg.context-1)
                total+=float(lm_loss(model(x),x,torch.ones_like(x)))*npos; n+=npos
        return total/n,n
    audit=Audit(Path(runtime)/'audit','training')
    started=time.perf_counter()
    try:
        audit.note({'event':'train_start','train_sha256':th,'validation_sha256':vh,'config':cfg.to_dict(),
                    'seed':seed,'steps':steps,'batch':batch,'lr':lr,'device':str(device),
                    'rights_confirmed_by_operator':True,'initial_model_hash':init_hash})
        initial_val,nval=evaluate(); losses=[]
        model.train()
        for step in range(steps):
            starts=torch.randint(len(train)-cfg.context+1,(batch,),generator=rng)
            x=windows(train,starts); opt.zero_grad(set_to_none=True)
            loss=lm_loss(model(x),x,torch.ones_like(x))
            if not torch.isfinite(loss): raise RuntimeError('nonfinite training loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True); opt.step()
            losses.append(float(loss.detach()))
        final_val,_=evaluate()
        meta={'kind':'operator-corpus-next-byte-training','config_name':config,'steps':steps,'seed':seed,
              'train_sha256':th,'validation_sha256':vh,'initial_train_loss':losses[0],
              'architecture':cfg.to_dict(),'initial_model_hash':init_hash,
              'final_train_loss':losses[-1],'initial_validation_loss':initial_val,'final_validation_loss':final_val,
              'validation_label_positions':nval,'training_label_positions':steps*batch*(cfg.context-1)}
        out.parent.mkdir(parents=True,exist_ok=True)
        temp=out.with_name(out.name+'.tmp-'+audit.id)
        try:
            save_checkpoint(model,temp,meta=meta)
            digest=hashlib.sha256(temp.read_bytes()).hexdigest()
            audit.note({'event':'train_end',**meta,'model_hash':model_hash(model),'checkpoint_sha256':digest})
            receipt=audit.finish()
            # Publish only after audit succeeds; no overwrite intended.
            if out.exists(): raise FileExistsError(out)
            temp.replace(out)
        finally: temp.unlink(missing_ok=True)
        return {**meta,'parameters':model.num_parameters(),'checkpoint':str(out),'receipt':receipt,
                'elapsed_seconds':time.perf_counter()-started}
    except BaseException:
        try: audit.note({'event':'training_failed'}); audit.finish()
        except Exception: pass
        raise
