"""Single-model loopback API. Bearer token required; no external endpoints.
This is a development service, not a multi-tenant deployment.
"""
from __future__ import annotations
import secrets, threading
from typing import Literal
from fastapi import FastAPI, Depends, HTTPException, Header
from pydantic import BaseModel, ConfigDict, Field
from .engine import MemoryConfig
from research.pvram.manager import IntegrityError

class Completion(BaseModel):
    model_config=ConfigDict(extra='forbid', strict=True, allow_inf_nan=False)
    input: str=Field(min_length=1,max_length=65536)
    model: Literal['az-transformer','az-transformer-atlantean']|None=None
    max_tokens: int=Field(default=32,ge=1,le=512)
    temperature: float=Field(default=0.,ge=0,le=5)
    top_p: float=Field(default=1.,gt=0,le=1)
    seed: int=Field(default=1234,ge=0,lt=2**63)
    cache: Literal['baseline','ram','disk','gpu']|None=None
    field_advisory: bool=False


def create_app(engine, *, token, memory=None):
    if not isinstance(token,str) or len(token)<16: raise ValueError('set a private API token of at least 16 characters')
    default=memory or MemoryConfig(); lock=threading.Lock()
    def authorize(authorization: str|None=Header(default=None)):
        if not authorization or not secrets.compare_digest(authorization.encode(),('Bearer '+token).encode()):
            raise HTTPException(401,'authorization required',headers={'WWW-Authenticate':'Bearer'})
    app=FastAPI(title='AZ-LLM Standalone',version='0.2.0-alpha',dependencies=[Depends(authorize)],docs_url=None,redoc_url=None,openapi_url=None)
    @app.get('/api/v1/health')
    def health(): return {'status':'ok','model':engine.model_id,'local':True,'cache':default.mode}
    @app.get('/api/v1/models')
    def models(): return {'models':[engine.info()]}
    @app.post('/api/v1/inference/completions')
    def complete(body: Completion):
        try:
            if body.model is not None and body.model != engine.model_id:
                raise ValueError('requested model does not match loaded checkpoint')
            cfg=MemoryConfig(mode=body.cache or default.mode,ram_bytes=default.ram_bytes,disk_bytes=default.disk_bytes,
                gpu_bytes=default.gpu_bytes,field_advisory=body.field_advisory or default.field_advisory)
            with lock:
                return engine.complete(body.input,max_new=body.max_tokens,temperature=body.temperature,
                    top_p=body.top_p,seed=body.seed,memory=cfg)
        except ValueError as e: raise HTTPException(400,str(e)) from e
        except (IntegrityError,RuntimeError,OSError,FloatingPointError) as e: raise HTTPException(503,'inference failed; no completion released') from e
    return app
