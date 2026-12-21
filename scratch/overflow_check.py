import sys, torch, triton
sys.path.insert(0, "engine")
from b16.triton_mm import fp8_mm
DEV="cuda"
M,K,N=6032,1536,8960
a=torch.randn(M,K,device=DEV)
a=a/a.abs().amax()*448
w=torch.randn(N,K,device=DEV)
w=w/w.abs().amax()*448
a8=a.to(torch.float8_e4m3fn); w8=w.to(torch.float8_e4m3fn)
sa=torch.tensor(1.0,device=DEV); sb=torch.tensor(1.0,device=DEV)
c=fp8_mm(a8,w8,sa,sb,None)
print("max out:", c.abs().max().item(), "inf?", torch.isinf(c).any().item())
ref=(a.float()@w.float().T)
print("ref max:", ref.abs().max().item(),
      "rel err:", ((c.float()-ref).abs().max()/ref.abs().max()).item())
# what fraction of typical |c| should be ~sqrt(K)*sigma ~ sqrt(1536)*~30~1000
print("out std:", c.float().std().item(), "ref std:", ref.std().item())
