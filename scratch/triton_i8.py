import sys, torch, triton, triton.language as tl, time
DEV="cuda"; ITER=50
def bench(fn,w=12):
    for _ in range(w): fn()
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(ITER): fn()
    torch.cuda.synchronize(); return (time.perf_counter()-t0)/ITER*1e3

@triton.jit
def mmi8(a_ptr,b_ptr,c_ptr,M,N,K,sam,sak,sbk,sbn,scm,scn,sa,sb,
         BM:tl.constexpr,BN:tl.constexpr,BK:tl.constexpr,GM:tl.constexpr):
    pid=tl.program_id(0)
    nm=tl.cdiv(M,BM); nn=tl.cdiv(N,BN)
    width=GM*nn; gid=pid//width; gsz=tl.minimum(nm-gid*GM,GM)
    pm=gid*GM+((pid%width)%gsz); pn=(pid%width)//gsz
    om=pm*BM+tl.arange(0,BM); on=pn*BN+tl.arange(0,BN); ok=tl.arange(0,BK)
    ap=a_ptr+om[:,None]*sam+ok[None,:]*sak
    bp=b_ptr+on[:,None]*sbn+ok[None,:]*sbk
    acc=tl.zeros((BM,BN),dtype=tl.int32)
    for _ in range(0,tl.cdiv(K,BK)):
        aa=tl.load(ap,mask=om[:,None]<M,other=0.)
        bb=tl.load(bp,mask=on[:,None]<N,other=0.)
        acc=tl.dot(aa,bb.T,acc,out_dtype=tl.int32)
        ap+=BK*sak; bp+=BK*sbk
    sc=tl.load(sa)*tl.load(sb)
    cp=c_ptr+om[:,None]*scm+on[None,:]*scn
    tl.store(cp,(acc.to(tl.float32)*sc).to(tl.bfloat16),
             mask=(om[:,None]<M)&(on[None,:]<N))

for name,M,K,N in [("qkv",6032,1536,4608),("o",6032,1536,1536),
                   ("ffn0",6032,1536,8960),("ffn2",6032,8960,1536)]:
    a=torch.randn(M,K,device=DEV)
    a=(a/a.abs().amax()*127).round().to(torch.int8)
    w=torch.randn(N,K,device=DEV)
    w=(w/w.abs().amax()*127).round().to(torch.int8)
    sa=torch.tensor(1.0,device=DEV); sb=torch.tensor(1.0,device=DEV)
    c=torch.empty(M,N,device=DEV,dtype=torch.bfloat16)
    fl=2*M*K*N
    rows=[]
    for BM,BN,BK,GM,ws,ns in [(128,128,64,8,4,4),(128,64,64,8,4,4),
                              (128,128,128,8,4,4),(256,128,64,8,8,4),
                              (128,256,64,8,8,4),(64,128,64,8,4,4),
                              (128,128,64,8,8,4),(128,64,128,8,4,4)]:
        grid=lambda META:(triton.cdiv(M,META['BM'])*triton.cdiv(N,META['BN']),)
        def run(BM=BM,BN=BN,BK=BK,GM=GM,ws=ws,ns=ns):
            mmi8[grid](a,w,c,M,N,K,a.stride(0),a.stride(1),w.stride(1),w.stride(0),
                       c.stride(0),c.stride(1),sa,sb,BM=BM,BN=BN,BK=BK,GM=GM,
                       num_warps=ws,num_stages=ns)
        try: rows.append((bench(run),(BM,BN,BK,GM,ws,ns)))
        except Exception: pass
    rows.sort()
    print(f"{name}: best {rows[0][0]:.3f}ms {fl/rows[0][0]/1e9:.0f}TF cfg{rows[0][1]}")
# correctness
a=torch.randn(6032,1536,device=DEV); w=torch.randn(8960,1536,device=DEV)
a8=(a/a.abs().amax()*127).round().to(torch.int8)
w8=(w/w.abs().amax()*127).round().to(torch.int8)
sa=torch.tensor(1.0,device=DEV); sb=torch.tensor(1.0,device=DEV)
c=torch.empty(6032,8960,device=DEV,dtype=torch.bfloat16)
grid=(triton.cdiv(6032,128)*triton.cdiv(8960,128),)
mmi8[grid](a8,w8,c,6032,8960,1536,a8.stride(0),a8.stride(1),w8.stride(1),w8.stride(0),
           c.stride(0),c.stride(1),sa,sb,BM=128,BN=128,BK=64,GM=8,num_warps=4,num_stages=4)
ref=(a8.float()@w8.float().T)
print("int8 exact?", (c.float()-ref).abs().max().item())
