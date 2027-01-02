"""Recreate the exact two-shard export using the public checkpoint and training rows."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil

HERE=Path(__file__).resolve().parent
DATA="rubenfb23/parametro-golfo-train"
DREV="afaac338583a34e7437504a26f2bfb12f7424285"
BASE="neorichi/minigolfo-moe128g-ns5-memoria-conjunta-s101"
REV="44546f16ef2664582599a01b0c390b3bc9e58897"
ROWS={"ck_010":76480,"ck_025":191232,"ck_050":382464,"ck_075":500000,"ck_100":500000}
W="model-00001-of-00002.safetensors"
M="model-00002-of-00002.safetensors"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def require(path,h):
    if not path.is_file() or sha(path)!=h:
        raise ValueError(f"Hash mismatch for {path}")


def build(n,dest,tokenizer,cpu):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    import numpy as np
    import torch
    from safetensors.torch import save_file
    from prefix_bpe import conflicts
    from prefix_index import hash4
    file=Path(hf_hub_download(DATA,"data/train-00000-of-00004.parquet",revision=DREV,repo_type="dataset",token=False))
    require(file,"1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766")
    arr=torch.empty((n,1001),dtype=torch.int16)
    i=0
    for b in pq.ParquetFile(file).iter_batches(batch_size=4000,columns=["tokens"]):
        take=min(n-i,len(b))
        row=b.column(0).flatten().to_numpy().reshape(len(b),1001)[:take]
        arr[i:i+take].numpy()[:]=row
        i+=take
        if i==n:break
    if i!=n:raise RuntimeError("Training shard ended early")
    device="cpu" if cpu else "cuda"
    keys=torch.empty((n,997),dtype=torch.int32,device=device)
    for j in range(0,n,4096):
        x=arr[j:j+4096].to(device)
        keys[j:j+len(x)]=hash4(x[:,:997],x[:,1:998],x[:,2:999],x[:,3:1000])
    values,order=keys.flatten().sort(stable=True)
    del keys
    bins=torch.arange((1<<25)+1,device=device,dtype=torch.int32)
    offset=torch.searchsorted(values,bins,out_int32=True).cpu()
    del values,bins
    pos=torch.empty(len(order),dtype=torch.int32)
    for j in range(0,len(pos),4000000):
        v=order[j:j+4000000].int()
        pos[j:j+len(v)]=v+4*(v//997)+3
    del order
    save_file(dict(corpus=arr.flatten(),offset=offset,position=pos,invalid_bpe=torch.from_numpy(conflicts(tokenizer))),dest)


def extra(current,prior,output):
    import torch
    from safetensors.torch import save_file
    from safetensors import safe_open
    with safe_open(current,framework="pt") as a, safe_open(prior,framework="pt") as b:
        keep={}
        for name in sorted(b.keys()):
            v=b.get_tensor(name)
            if name.startswith("ng_") and not name.startswith(("ng_g1.","ng_g2.","ng_gh.")):
                if not torch.equal(v,a.get_tensor(name)):raise ValueError(name)
            else:keep["previous."+name]=v
        save_file(keep,output)
        return sum(x.numel()*x.element_size() for x in keep.values()),list(keep)



def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cut",choices=['ck_100'],default="ck_100")
    parser.add_argument("--out",type=Path,default=HERE/"models")
    parser.add_argument("--cpu",action="store_true",help="Use a stable CPU sort instead of CUDA")
    parser.add_argument("--verify-only",action="store_true",help="Verify packaged code and metadata without downloads")
    a=parser.parse_args()
    checks=json.loads((HERE/"checks.json").read_text())
    for name,h in checks.items():
        require(HERE/name,h)
    print("Package verified")
    if a.verify_only:return
    from huggingface_hub import hf_hub_download
    for cut in (ROWS if a.cut=="all" else [a.cut]):
        data=HERE/"assets"/cut
        hashes=json.loads((data/"hashes.json").read_text())
        folder=a.out/cut
        folder.mkdir(parents=True,exist_ok=True)
        for k,h in hashes.items():
            dest=folder/k
            if dest.exists():
                require(dest,h)
                continue
            if k=="earlier.safetensors":
                previous=Path(hf_hub_download(BASE,"ck_075/model.safetensors",revision=REV,token=False)).resolve()
                require(previous,"429f249eb6cb33f9651a45a758637cce11085d4a65aab6efbf51cb9d1130ad27")
                source=Path(hf_hub_download(BASE,"ck_100/model.safetensors",revision=REV,token=False)).resolve()
                require(source,hashes[W])
                tmp=dest.with_suffix(".pending")
                extra(source,previous,tmp)
                require(tmp,h)
                tmp.replace(dest)
            elif k==W:
                source=Path(hf_hub_download(BASE,cut+"/model.safetensors",revision=REV,token=False)).resolve()
                require(source,h)
                shutil.copyfile(source,dest)
            elif k==M:
                reuse=a.out/"ck_075"/M
                if cut=="ck_100" and reuse.exists() and sha(reuse)==h:
                    os.link(reuse,dest)
                else:
                    tmp=dest.with_suffix(".pending")
                    build(ROWS[cut],tmp,HERE/"assets/tokenizer.json",a.cpu)
                    require(tmp,h)
                    tmp.replace(dest)
            else:
                source=HERE/"assets"/k if k=="tokenizer.json" else data/k
                require(source,h)
                shutil.copyfile(source,dest)
            require(dest,h)
        for name in ("NOTICE","LICENSE"):
            shutil.copyfile(HERE/name,folder/name)
        print("Verified",folder)


if __name__=="__main__":
    main()
