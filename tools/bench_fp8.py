import torch, time
M=7168
def bench(f,n=50):
    for _ in range(5): f()
    torch.cuda.synchronize(); t=time.time()
    for _ in range(n): f()
    torch.cuda.synchronize(); return (time.time()-t)/n*1e3
fp8=torch.float8_e4m3fn
for K,N in [(1536,1536),(1536,6144),(6144,1536),(1536,4608)]:
    x=torch.randn(M,K,device="cuda",dtype=torch.bfloat16); w=torch.randn(N,K,device="cuda",dtype=torch.bfloat16)*0.02
    wq=(w/ (w.abs().max()/448)).to(fp8); ws=(w.abs().max()/448).float()
    def quant(x):
        s=(x.abs().amax()/448).float().clamp(min=1e-12); return (x/s).to(fp8), s
    def f8():
        xq,s=quant(x); return torch._scaled_mm(xq,wq.t(),scale_a=s,scale_b=ws,out_dtype=torch.bfloat16)
    xq,s=quant(x)
    def f8only(): return torch._scaled_mm(xq,wq.t(),scale_a=s,scale_b=ws,out_dtype=torch.bfloat16)
    cq=torch.compile(f8)
    ref=x@w.t(); out=f8()
    err=((out.float()-ref.float()).norm()/ref.float().norm()).item()
    print(K,N,"bf16 %.3f  fp8gemm %.3f  fp8+quant %.3f  compiled %.3f ms  relerr %.4f"%(bench(lambda:x@w.t()),bench(f8only),bench(f8),bench(cq),err))
