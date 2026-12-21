import torch, triton, triton.language as tl, time
DEV="cuda"; ITER=60
def bench(fn,w=15):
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
        part=tl.dot(aa,bb.T,out_dtype=tl.float16)   # per-block fp16 acc
        acc=acc+part.to(tl.float32)                  # promote to fp32
        ap+=BK*sak; bp+=BK*sbk
    sc=tl.load(sa)*tl.load(sb)
    cp=c_ptr+om[:,None]*scm+on[None,:]*scn
    tl.store(cp,(acc*sc).to(tl.bfloat16),mask=(om[:,None]<M)&(on[None,:]<N))

M,K,N=6032,1536,8960
a8=torch.randn(M,K,device=DEV).clamp(-3,3).to(torch.float8_e4m3fn)
w8=torch.randn(N,K,device=DEV).clamp(-3,3).to(torch.float8_e4m3fn)
sa=torch.tensor(1.0,device=DEV); sb=torch.tensor(1.0,device=DEV)
c=torch.empty(M,N,device=DEV,dtype=torch.bfloat16)
fl=2*M*K*N
for BM,BN,BK,GM,ws,ns in [(128,128,64,8,4,4),(128,64,64,8,4,4),(128,128,64,8,8,4),
                          (64,128,64,8,4,4),(128,128,128,8,4,4),(128,128,128,8,8,4),
                          (256,128,64,8,8,4),(128,256,64,8,8,4),(64,64,64,8,4,4)]:
    grid=lambda META:(triton.cdiv(M,META['BM'])*triton.cdiv(N,META['BN']),)
    def run(BM=BM,BN=BN,BK=BK,GM=GM,ws=ws,ns=ns):
        mm8[grid](a8,w8,c,M,N,K,a8.stride(0),a8.stride(1),w8.stride(1),w8.stride(0),
                  c.stride(0),c.stride(1),sa,sb,BM=BM,BN=BN,BK=BK,GM=GM,
                  num_warps=ws,num_stages=ns)
    try:
        t=bench(run)
        print(f"BM{BM} BN{BN} BK{BK} GM{GM} w{ws} s{ns}: {t:.3f}ms {fl/t/1e9:.0f}TF")
    except Exception as e:
        print(f"BM{BM} BN{BN} BK{BK}: fail {str(e)[:80]}")
a=a8.to(torch.float32); w=w8.to(torch.float32)
ref=a@w.T
err=(c.float()-ref).abs().max().item()/ref.abs().max().item()
print("rel max err:", err)
# error vs fp32-acc version
c32=torch.empty(M,N,device=DEV,dtype=torch.bfloat16)
