#!/usr/bin/env python3
"""Generate global probability and SEG caches."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time
from PIL import Image
import torch

from frac.stage1.data import (EXP,COUNTS,SCHEMA_GLOBAL,safe_id,sha256,
                                  atomic_json,atomic_torch,encode_prob,
                                  rgb_thumb,load_record,source_rows,cache_paths)

BASE_HF={}



def identity(args,expected):
    hf=Path(args.hf_model).resolve(strict=True)
    provenance=hf/"P4_export_provenance.json"
    if not provenance.is_file():
        raise RuntimeError("A1 requires an exported Sa2VA HF model")
    config=json.loads((hf/"config.json").read_text())
    if config.get("pcs_query_correction") is True:
        raise RuntimeError("Expected Sa2VA-SAM3 backbone")
    from frac import backbone as a0
    return dict(schema=SCHEMA_GLOBAL,dataset=args.dataset,split=args.split,
                expected=expected,hf_model=str(hf),hf_provenance_sha=sha256(provenance),
                a0_interface_sha=sha256(Path(a0.__file__)),
                prompt_style="query + segmentation instruction",
                baseline="pure Sa2VA-SAM3 SFT checkpoint",
                rgb_thumb_size=256,global_probability="uint16_quantized_zlib",
                frozen=True,no_gt_oracle_in_cache=True)


def run(args):
    rows=source_rows(args.dataset,args.split)
    expect=COUNTS[args.dataset][args.split]
    cfg=identity(args,expect)
    out=Path(args.output or cache_paths(args.dataset,args.split,"global")).resolve()
    if args.preflight:
        for row in rows[:25]:
            if not Path(row["image"]).is_file():
                raise FileNotFoundError(row["image"])
        print("A1_GLOBAL_PREFLIGHT_OK",args.dataset,args.split,len(rows),cfg,flush=True)
        return
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    from transformers import AutoModel,AutoProcessor
    from frac.backbone import global_forward,PROMPT_SUFFIX
    out.mkdir(parents=True,exist_ok=True)
    manifest=out/"manifest.json"
    if manifest.exists():
        current=json.loads(manifest.read_text())
        for key,val in cfg.items():
            if current.get(key)!=val:
                raise RuntimeError("A1 global cache config changed: "+key)
    else:
        atomic_json(manifest,{**cfg,"rows":[],"count":0,"complete":False})
    hf=Path(cfg["hf_model"])
    model=AutoModel.from_pretrained(
        hf,torch_dtype=torch.bfloat16,trust_remote_code=True,
        local_files_only=True,low_cpu_mem_usage=True).eval().cuda()
    if getattr(model,"pcs_query_corrector",None) is not None:
        raise RuntimeError("Unsupported backbone configuration")
    processor=AutoProcessor.from_pretrained(hf,trust_remote_code=True,
                                            local_files_only=True)
    start=time.time()
    completed=[]
    for index,row in enumerate(rows,1):
        rid=str(row["id"]);filename=safe_id(rid)+".pt"
        relative="records/"+filename
        path=out/relative
        if args.resume and path.is_file() and (out/"roi_compact"/filename).is_file():
            entry=load_record(path)
            if (entry.get("schema")!=SCHEMA_GLOBAL or
                entry.get("id")!=rid or entry.get("query")!=row["query"] or
                entry.get("dataset")!=args.dataset or entry.get("split")!=args.split):
                raise RuntimeError("Existing global cache ID/query/schema mismatch")
        else:
            try:
                with Image.open(row["image"]) as f:
                    image=f.convert("RGB")
                prob,seg,response=global_forward(
                    model,processor,image,row["query"]+PROMPT_SUFFIX,torch)
                if prob.shape!=(image.height,image.width):
                    raise RuntimeError("Sa2VA M0 output image size mismatch")
                if seg.ndim!=2 or seg.shape[1]!=model.grounding_encoder.hidden_dim:
                    raise RuntimeError("Frozen SEG embedding dimension mismatch")
                import torch.nn.functional as F
                thumb_prob=F.interpolate(torch.from_numpy(prob.copy())[None,None],
                          size=(256,256),mode="bilinear",align_corners=False)[0,0]
                entry=dict(schema=SCHEMA_GLOBAL,dataset=args.dataset,split=args.split,
                           id=rid,image=str(row["image"]),query=row["query"],
                           image_shape=(image.height,image.width),
                           global_probability=encode_prob(prob),
                           roi_prob_thumb=thumb_prob.half(),
                           rgb_thumb=rgb_thumb(image),
                           seg_tokens=seg.detach().float().cpu().half(),
                           seg_dim=int(model.grounding_encoder.hidden_dim),
                           prediction_text=str(response))
                atomic_torch(path,entry)
                compact={key:value for key,value in entry.items()
                         if key not in ("global_probability","prediction_text")}
                atomic_torch(out/"roi_compact"/filename,compact)
            except BaseException as exc:
                atomic_json(out/"errors"/(safe_id(rid)+".json"),
                            dict(id=rid,index=index,error=repr(exc)))
                raise
        completed.append(dict(id=rid,path=relative))
        if index<=3 or index%25==0:
            print("A1_GLOBAL_PROGRESS",args.dataset,args.split,index,expect,
                  "elapsed_min",round((time.time()-start)/60,2),flush=True)
        if index%50==0:
            atomic_json(manifest,{**cfg,"rows":completed,
                                  "count":len(completed),"complete":False})
    atomic_json(manifest,{**cfg,"rows":completed,"count":expect,"complete":True})
    print("A1_GLOBAL_COMPLETE",args.dataset,args.split,expect,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=tuple(COUNTS),required=True)
    p.add_argument("--split",choices=("train","validation","test"),required=True)
    p.add_argument("--hf-model",required=True)
    p.add_argument("--output")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--resume",action="store_true")
    args=p.parse_args()
    if args.split=="test" and not args.preflight:
        import fcntl
        target=Path(args.output or cache_paths(args.dataset,args.split,"global")).resolve()
        target.mkdir(parents=True,exist_ok=True)
        lockpath=target/"global_test.lock"
        with lockpath.open("a+") as lock:
            fcntl.flock(lock.fileno(),fcntl.LOCK_EX)
            m=target/"manifest.json"
            if m.is_file():
                recorded=json.loads(m.read_text())
                # Validate model identity even when Test cache is already complete.
                expected=identity(args,COUNTS[args.dataset][args.split])
                for key,value in expected.items():
                    if recorded.get(key)!=value:
                        raise RuntimeError("Cache configuration mismatch: "+key)
                if (args.resume and recorded.get("complete") and
                    recorded.get("count")==COUNTS[args.dataset][args.split] and
                    len(recorded.get("rows",[]))==COUNTS[args.dataset][args.split]):
                    print("GLOBAL_CACHE_COMPLETE",args.dataset,args.split,flush=True)
                    raise SystemExit(0)
            run(args)
    else:
        run(args)
