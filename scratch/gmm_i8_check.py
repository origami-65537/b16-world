import sys, torch
sys.path.insert(0, "engine")
from b16 import fp8gmm
DEV="cuda"
torch.manual_seed(0)
G,S,K,N=30,6032,1536,1536
x=torch.randn(G,S,K,device=DEV,dtype=torch.bfloat16)
w=torch.randn(G,N,K,device=DEV).float()
sa8=x.abs().amax(dim=(1,2)).clamp_min(1e-12)/127.0   # [G]
sw=w.abs().amax(dim=(1,2)).clamp_min(1e-12)/127.0
w8=(w/sw[:,None,None]).round().clamp(-127,127).to(torch.int8)
sc=(sa8*sw).float()
bias=torch.randn(G,N,device=DEV,dtype=torch.bfloat16)
out=fp8gmm.gmm_i8(x, w8, (1.0/sa8).float(), sc, bias)
ref=(x.float()/sa8[:,None,None]).round().clamp(-127,127) @ w8.float().transpose(1,2)
ref=ref*sc[:,None,None]+bias.float()[:,None,:]
err=((out.float()-ref)/ref.abs().clamp_min(1)).abs().max().item()
print("i8 gmm rel err:", err)
import time
def bench(fn,it=30):
    for _ in range(5): fn()
    torch.cuda.synchronize(); t0=time.perf_counter()
    for _ in range(it): fn()
    torch.cuda.synchronize(); return (time.perf_counter()-t0)/it*1e3
t8=bench(lambda:fp8gmm.gmm_i8(x,w8,(1.0/sa8).float(),sc,bias))
print("gmm_i8 [30,6032,1536]x[1536,1536]:", round(t8,3), "ms", f"{2*G*S*K*N/t8/1e9:.0f}TF")
# fp8 version for comparison
sa=x.abs().amax(dim=(1,2)).clamp_min(1e-12)/448.0
w8f=(w/(w.abs().amax(dim=(1,2)).clamp_min(1e-12)/448.0)[:,None,None]).to(torch.float8_e4m3fn)
swf=w.abs().amax(dim=(1,2)).clamp_min(1e-12)/448.0
tf=bench(lambda:fp8gmm.gmm_fp8(x,w8f,(1.0/sa).float(),(sa*swf).float(),bias))
print("gmm_fp8:", round(tf,3), "ms", f"{2*G*S*K*N/tf/1e9:.0f}TF")
