# Copyright 2026 origami-65537
# SPDX-License-Identifier: Apache-2.0
"""Capture per-ring-slot LoSA oracle attention masks from demo-shaped runs.

This is a specialized instrumentation harness: it reuses the shared pipeline
builder, but swaps between the compiled DiT and its uncompiled original module
so ``Attention.forward_preq`` can be hooked at selected chunks.
"""

import os

import torch
from b16 import flags, fp8gmm
from b16.attention_payloads import PREQ_LAYOUT_FLASHINFER_BHSD
from b16.dit import Attention
from bench_env import env_float, env_int_list, env_str
from bench_paths import DEFAULT_AUX, DEFAULT_DIT, env_path, input_path
from harness import HarnessConfig, build_pipeline, load_fixture

DIT = env_path("B16_DIT_DIR", DEFAULT_DIT)
AUX = env_path("B16_AUX_DIR", DEFAULT_AUX)
TARGETS = env_int_list("LOSA_TARGET_CHUNKS", "6,7,8")
OUTFMT = env_str("LOSA_MASK_OUTFMT", "losa_oracle_c{}.pt")
THR = env_float("LOSA_MASS_THRESHOLD", "0.99")
DEV = env_str("B16_DEVICE", "cuda")
QB = KB = 64


def _quant_gemm_scope():
    # This harness historically defaults to the quantized demo path even
    # though the engine registry default is off. Read through the registry so
    # renamed legacy spellings fail explicitly instead of being ignored.
    scope = flags.enum("B16_QUANT_GEMM")
    return scope if os.environ.get("B16_QUANT_GEMM") is not None else "1"

def mass_from_preq(q,k8,ks,cos,sin,layout):
    q8,qs=fp8gmm.q_quant_rope(q,cos,sin)
    B,L,H,D=q.shape
    bhsd = layout == PREQ_LAYOUT_FLASHINFER_BHSD
    S = k8.shape[2] if bhsd else k8.shape[1]
    nqb=(L+QB-1)//QB
    nkb=(S+KB-1)//KB
    mass=torch.zeros((H,nqb,nkb),device=q.device,dtype=torch.float32)
    smscale=D**-0.5
    for h in range(H):
        qsc=qs[0,h].repeat_interleave(32)[:L]
        ksc=ks[0,h].repeat_interleave(64)[:S]
        qf=q8[0,:,h].float()*qsc[:,None]
        kk = k8[0,h] if bhsd else k8[0,:,h]
        kf=kk.float()*ksc[:,None]
        for a in range(0,L,512):
            rows=min(512,L-a)
            z=torch.full((rows,nkb*KB),float('-inf'),device=q.device)
            z[:,:S]=(qf[a:a+rows]@kf.T)*smscale
            p=z.softmax(-1)
            zb=p.reshape(rows,nkb,KB).sum(-1)
            pad=(-rows)%QB
            if pad:
                zb=torch.cat((zb,torch.zeros((pad,nkb),device=q.device)),0)
            rq=zb.shape[0]//QB
            mass[h,a//QB:a//QB+rq]=zb.reshape(rq,QB,nkb).sum(1)
            del z,p,zb
        del qf,kf,qsc,ksc
    torch.cuda.synchronize()
    return mass

def mask_from_masses(masses,nlayers,path,ring_slot):
    ms=torch.stack([masses[i] for i in range(nlayers)]).to(DEV)
    order=torch.argsort(ms,dim=-1,descending=True)
    ss=torch.gather(ms,-1,order)
    cs=ss.cumsum(-1)/ss.sum(-1,keepdim=True).clamp_min(1e-9)
    cnt=(cs<THR).sum(-1)+1
    cap=int(cnt.max().item())
    cnt=cnt.clamp(max=cap).to(torch.int32).cpu()
    idx=order[...,:cap].to(torch.int32).cpu()
    torch.save({'idx':idx,'counts':cnt,'cap':cap,'threshold':THR,
                'mass_mean_coverage':cnt.float().mean().item()/ms.shape[-1],
                'ring_slot':ring_slot},path)
    print('wrote',path,'cap',cap,'coverage',cnt.float().mean().item()/ms.shape[-1],
          'minmax',int(cnt.min()),int(cnt.max()),flush=True)

def main():
    cfg=HarnessConfig(
        dit_dir=DIT,aux_dir=AUX,io=input_path(),device=DEV,
        chunks=max(TARGETS)+1,warmup=0,compile_mode='reduce-overhead',
        compile_aux='0',attn='sage',cross_attn=None,
        quant_gemm=_quant_gemm_scope(),
        quant_gemm_static=True,
        steps=3,cache=18,refiner_group=5,step_indices=None)
    _,cond,ctx,rays=load_fixture(cfg)
    pipe=build_pipeline(cfg,cond,ctx,rays,include_decoder=False)
    pipe.start(cond,ctx,seed=0)
    cdit=pipe.dit
    base=cdit._orig_mod
    layer_map={blk.self_attn:i for i,blk in enumerate(base.blocks)}
    targets=set(TARGETS)
    masses={}
    orig=Attention.forward_preq
    def hook(self,q,inputs,rope=None):
        li=layer_map.get(self)
        if li is not None and li not in masses and rope is not None:
            print('mass layer',li,flush=True)
            masses[li]=mass_from_preq(
                q,inputs.k8,inputs.ks,rope[0],rope[1],inputs.layout).cpu()
            torch.cuda.empty_cache()
        return orig(self,q,inputs,rope=rope)

    for chunk in range(max(TARGETS)+1):
        instrument=chunk in targets
        masses={}
        if instrument:
            pipe.dit=base
            Attention.forward_preq=hook
        else:
            pipe.dit=cdit
        try:
            pipe.step(rays[chunk].to(DEV),next_rays=(rays[chunk+1].to(DEV) if chunk+1<len(rays) else None))
        finally:
            Attention.forward_preq=orig
        if instrument:
            print('captured chunk',chunk,'layers',len(masses),flush=True)
            if len(masses)!=len(base.blocks):
                raise RuntimeError('missing layer masses')
            ring_slot=((pipe.cache.write.stage_w-pipe.cache.sink_tokens)
                       //pipe.cache.write.last_stage_tokens)
            print("ring_slot",ring_slot,flush=True)
            mask_from_masses(masses,len(base.blocks),OUTFMT.format(chunk),ring_slot)
            del masses
            torch.cuda.empty_cache()
        pipe.dit=cdit
        print('chunk',chunk,'done',flush=True)

if __name__=='__main__':
    main()
