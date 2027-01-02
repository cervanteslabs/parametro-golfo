"""Augment a local Marea checkpoint with frozen, prefix-specific spelling tables."""
import argparse
from pathlib import Path
import tempfile
import hashlib
import shutil
import json
import os

import torch
from safetensors import safe_open
from interpolar import interpolate


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False)+"\n", encoding="utf-8")


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def module(source, reader):
    # HF needs no external files or Python package at run time.
    return (source.read_bytes().rstrip()+b"\n\n"+reader.read_bytes().rstrip()+
            b"\n\n\nclass IberiaMareaLector(ReadoutMixin, IberiaMareaForCausalLM):\n    pass\n")


def link_or_copy(a,b):
    try:
        os.link(a,b)
    except OSError:
        shutil.copyfile(a,b)


def extend(src, out, lex, reader, profile, reference):
    if out.exists():
        raise FileExistsError(out)
    cfg=load(src/"config.json")
    if not cfg.get("memory_groups") or cfg.get("lexical_profile") is not None:
        raise ValueError("Expected an unmodified packaged Marea model")
    if sha(src/"modeling_marea.py")!=sha(reference):
        raise ValueError("Unrecognized model source")
    with safe_open(lex,framework="pt",device="cpu") as f:
        meta=f.metadata()
        if (meta.get("format") != "pt" or meta["version"]!="2" or int(meta["rows"])!=cfg["memory_rows"] or
                meta["tokenizer"]!=sha(src/"tokenizer.json")):
            raise ValueError("Word graph and model have different prefixes")
        sizes={k:list(f.get_slice(k).get_shape()) for k in f.keys()}
        if set(sizes)!={"forbid","lex_id","lex_inner","lex_keys","lex_ends","lex_values","lex_counts","hist"}:
            raise ValueError("Incorrect word graph")
        if sizes["hist"]!=[8,16384] or int(f.get_tensor("hist").sum())!=cfg["memory_rows"]*1000:
            raise ValueError("Incorrect source histogram")
        if sizes["lex_id"]!=[16384] or sizes["lex_inner"]!=[16384] or sizes["forbid"]!=[16384,2048]:
            raise ValueError("Word graph does not match the vocabulary")
        if sizes["lex_keys"]!=sizes["lex_ends"] or sizes["lex_values"]!=sizes["lex_counts"]:
            raise ValueError("Inconsistent sparse graph")
        n=sum(f.get_tensor(k).numel() for k in f.keys())
    if int(meta["limit"])!=256:
        raise ValueError("Incorrect neighbor limit")
    cfg.update(lexical_profile=profile,lexical_shapes=sizes,architectures=["IberiaMareaLector"])
    cfg["auto_map"]["AutoModelForCausalLM"]="modeling_marea.IberiaMareaLector"
    mapping=load(src/"model.safetensors.index.json")
    names=sorted(set(mapping["weight_map"].values()))
    if names!=["model-00001-of-00002.safetensors","model-00002-of-00002.safetensors"]:
        raise ValueError("Incorrect base shards")
    newfiles=[f"model-{i:05d}-of-00003.safetensors" for i in [1,2,3]]
    relabel=dict(zip(names,newfiles))
    m={k:relabel[file] for k,file in mapping["weight_map"].items()}
    m.update({k:newfiles[2] for k in sizes})
    with open(lex,"rb") as f:
        body=lex.stat().st_size-8-int.from_bytes(f.read(8),"little")
    mapping["metadata"]["total_size"]+=body
    mapping["weight_map"]=m
    out.parent.mkdir(parents=True,exist_ok=True)
    fusion = None
    with tempfile.TemporaryDirectory(dir=out.parent,prefix=".pack-") as tmp:
        dst=Path(tmp)/out.name
        dst.mkdir()
        for a,b in zip([src/file for file in names]+[lex],newfiles,strict=True):
            if src.name == "ck_100" and b == newfiles[0]:
                fusion = interpolate(src.parent, dst/b, reference)
            else:
                link_or_copy(a,dst/b)
        for file in ("tokenizer.json","tokenizer_config.json"):
            shutil.copyfile(src/file,dst/file)
        (dst/"modeling_marea.py").write_bytes(module(reference,reader))
        dump(dst/"model.safetensors.index.json",mapping)
        dump(dst/"config.json",cfg)
        dst.rename(out)
    return dict(rows=cfg["memory_rows"],elements=n,graph_sha256=sha(lex),
                module_sha256=sha(out/"modeling_marea.py"),interpolation=fusion)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base",type=Path,required=True)
    p.add_argument("--indices",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--reader",type=Path,default=Path(__file__).with_name("lectura.py"))
    p.add_argument("--reference",type=Path,default=Path(__file__).with_name("modeling_marea.py"))
    p.add_argument("--profile",default="low_r0.4",choices=["low_r0.4"])
    p.add_argument("--cuts",default="10,25,50,75,100")
    args=p.parse_args()
    for cut in map(int,args.cuts.split(",")):
        if cut not in (10,25,50,75,100):
            raise ValueError("Unknown checkpoint")
        ck=f"ck_{cut:03d}"
        src=args.base/ck
        rows=load(src/"config.json")["memory_rows"]
        lex=args.indices/str(rows)/"text.safetensors"
        info=extend(src,args.out/ck,lex,args.reader,args.profile,args.reference)
        dump(args.out/(ck+"_graph.json"),info)
        print(ck,info,flush=True)
