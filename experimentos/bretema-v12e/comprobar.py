"""Verifica la mezcla causal en datos internos, en aislamiento sin red."""
import torch,sys,time
from transformers import AutoModelForCausalLM
@torch.inference_mode()
def run():
    net,info=AutoModelForCausalLM.from_pretrained(sys.argv[1],trust_remote_code=True,local_files_only=True,dtype=torch.float32,output_loading_info=True)
    assert not any(info.values()),str(info)[:250]
    net.eval().cuda()
    torch.manual_seed(102)
    x=torch.randint(2,net.config.vocab_size,(2,1000),device="cuda")
    x[:,0]=1
    start=time.monotonic()
    def f(ids):return net(ids).logits
    a=f(x[:1])
    other=x[:1].clone()
    other[:,613:]=other[:,613:].flip(1)
    diffs={'future':(a[:,:613]-f(other)[:,:613]).abs().max().item(),'batch':(a-f(x)[:1]).abs().max().item(),'norm':a.logsumexp(-1).abs().max().item()}
    reader=super(type(net),net).forward
    kind=net.config.bretema
    # Control con suma explícita y ponderación por ruta.
    w=[.4,.15,.15,.15,.15] if kind in ('D','G') else [.5,.125,.125,.125,.125]
    if kind!='D':
        w=[.7*t for t in w]+([.3] if kind=='E' else [0,.3])
    acc=torch.zeros_like(a,dtype=torch.float64)
    for k,t in enumerate(w):
        if t:acc.add_(reader(x[:1],route=k).logits.double().exp(),alpha=.95*t)
    for k,t in ((0,.5),(2,1/6),(3,1/6),(4,1/6)):
        acc.add_(net.anterior(x[:1],route=k).logits.double().exp(),alpha=.05*t)
    diffs['explicit']=(a-acc.clamp_min(1.e-35).log()).abs().max().item()
    print(kind,diffs,round(time.monotonic()-start,1),torch.cuda.max_memory_allocated())
    assert all(v<1e-4 for v in diffs.values())
    print('validated')
run()
