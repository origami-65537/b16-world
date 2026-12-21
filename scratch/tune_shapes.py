import torch, triton, triton.language as tl, time
DEV="cuda"; ITER=50
def bench(fn,w=12):
    for _ in range(w): fn()
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(ITER): fn()
    torch.cuda.synchronize(); return (time.perf_counter()-t0)/ITER*1e3

@triton.jit
def mm8(a_ptr,b_ptr,c_ptr,M,N,K,sam,sak,sbk,sbn,scm,scn,sa,sb,
        BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,GM:tl.constexpr):
    pid=tl.program_id(0)
    nm=tl.cdiv(M,BM); nn=tl.cdiv(N,BN)
    width=GM*nn; gid=pid//width; gsz=tl.minimum(nm-gid*GM,GM)
    pm=gid*GM+((pid%width)%gsz); pn=(pid%width)//gsz
    om=pm*BM+tl.arange(0,BM); on=pn*BN+tl.arange(0,BN); ok=tl.arange(0,BK)
    ap=a_ptr+om[:,None]*sam+ok[None,:]*sak
    bp=b_ptr+on[:,None]*sbn+ok[None,:]*sbk
    acc=tl.zeros((BM,BN),dtype=tl.float32)
    for k in range(0,tl.cdiv(K,BK)):
        aa=tl.load(ap,mask=om[:,None]<M,other=0.)
        bb=tl.load(bp,mask=on[:,None]<N,other=0.)
        part=tl.dot(aa,bb.T,out_dtype=tl.float16)
        acc=acc+part.to(tl.float32)
        ap+=BK*sak; bp+=BK*sbk
    sc=tl.load(sa)*tl.load(sb)
    cp=c_ptr+om[:,None]*scm+on[None,:]*scn
    tl.store(cp,(acc*sc).to(tl.bfloat16),mask=(om[:,None]<M)&(on[None,:]<N))

shapes=[("qkv",6032,1536,4608),("self_o",6032,1536,1536),
        ("cross_q",6032,1536,1536),("cross_o",6032,1536,1536),
        ("ffn0",6032,1536,8960),("ffn2",6032,8960,1536)]
cfgs=[(128,128,64,8,4,4),(128,64,64,8,4,4),(64,128,64,8,4,4),
      (64,64,64,8,4,4),(128,128,64,8,8,4),(256,128,64,8,8,4),
      (128,256,64,8,8,4),(128,64,128,8,4,4),(64,128,128,8,4,4)]
for name,M,K,N in shapes:
    a8=torch.randn(M,K,device=DEV).clamp(-3,3).to(torch.float8_e4m3fn)
    w8=torch.randn(N,K,device=DEV).clamp(-3,3).to(torch.float8_e4m3fn)
    sa=torch.tensor(1.0,device=DEV); sb=torch.tensor(1.0,device=DEV)
    c=torch.empty(M,N,device=DEV,dtype=torch.bfloat16)
    fl=2*M*K*N
    rows=[]
    for BM,BN,BK,GM,ws,ns in cfgs:
        grid=lambda META:(triton.cdiv(M,META['BM'])*triton.cdiv(N,META['BN']),)
        def run(BM=BM,BN=BN,BK=BK,GM=GM,ws=ws,ns=ns):
            mm8[grid](a8,w8,c,M,N,K,a8.stride(0),a8.stride(1),w8.stride(1),w8.stride(0),
                      c.stride(0),c.stride(1),sa,sb,BM=BM,BN=BN,BK=BK,GM=GM,
                      num_warps=ws,num_stages=ns)
        try:
            t=bench(run); rows.append((t,(BM,BN,BK,GM,ws,ns)))
        except Exception: pass
    rows.sort()
    best=rows[0]
    print(f"{name} [{M}x{K}x{N}] best {best[0]:.3f}ms {fl/best[0]/1e9:.0f}TF cfg{best[1]} | next {[round(r[0],3) for r in rows[1:3]]}")
# cublas reference
def qt(x):
    s=(x.abs().amax().clamp_min(1e-12)/448.0).float().reshape(1)
    return (x/s).clamp(-448,448).to(torch.float8_e4m3fn),s
print("--- cublas scaled_mm ---")
for name,M,K,N in shapes:
    a=torch.randn(M,K,device=DEV,dtype=torch.bfloat16); w=torch.randn(N,K,device=DEV,dtype=torch.bfloat16)
    ae,as_=qt(a); we,ws_=qt(w)
    t=bench(lambda:torch._scaled_mm(ae,we.t(),scale_a=as_,scale_b=ws_,out_dtype=torch.bfloat16))
    print(f"{name}: {t:.3f}ms {2*M*K*N/t/1e9:.0f}TF")
