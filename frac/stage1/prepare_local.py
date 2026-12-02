#!/usr/bin/env python3
"""Generate local candidates in the predicted ROI."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

import torch
from PIL import Image

from frac.stage1.data import (COUNTS,SCHEMA_LOCAL,cache_paths,checked_manifest,
                                  safe_id,sha256,load_cache_record,
                                  atomic_json,atomic_torch,encode_prob)
from frac.stage1.model import LearnedROIHead,prepare_roi_inputs,predict_roi


def check_checkpoint(path,dataset,global_root,global_manifest):
    saved=torch.load(path,map_location="cpu",weights_only=False)
    if saved.get("schema")!="p4_a1_roi_checkpoint_v2":
        raise RuntimeError("Expected trained A1 ROI checkpoint")
    cfg=saved["run_config"]
    if cfg["dataset"]!=dataset or saved.get("epoch",0)<1:
        raise RuntimeError("Dataset/epoch mismatch in ROI checkpoint")
    train_manifest=json.loads((Path(cfg["train_global"])/"manifest.json").read_text())
    if train_manifest["hf_provenance_sha"]!=global_manifest["hf_provenance_sha"]:
        raise RuntimeError("ROI checkpoint trained with another Sa2VA checkpoint")
    if str(global_root) not in (cfg["train_global"],cfg["val_global"]):
        # Test split is allowed, but only against the identical frozen model.
        if global_manifest["split"] not in ("validation","test"):
            raise RuntimeError("ROI checkpoint/cache split mismatch")
    return saved


def run(args):
    root,manifest=checked_manifest(args.global_cache,args.dataset,args.split,"global")
    ckpt=Path(args.roi_checkpoint).resolve(strict=True)
    saved=check_checkpoint(ckpt,args.dataset,root,manifest)
    cfg=dict(schema=SCHEMA_LOCAL,dataset=args.dataset,split=args.split,
             expected=COUNTS[args.dataset][args.split],
             global_cache=str(root),global_manifest_sha=sha256(root/"manifest.json"),
             hf_model=manifest["hf_model"],hf_provenance_sha=manifest["hf_provenance_sha"],
             roi_checkpoint=str(ckpt),roi_checkpoint_sha=sha256(ckpt),
             crop_method="prediction_only_learned_roi_head",
             local_decode="A-L2 frozen local Qwen and same-crop SAM3 with global/local SEG fusion",
             local_variants=["local_qwen","global_seg","dual_seg"],
             source_model_frozen=True,no_gt_in_local_cache=True,
             semantic_code_sha=sha256(Path(__file__).parent/"semantic.py"),
             roi_model_code_sha=sha256(Path(__file__).parent/"model.py"))
    out=Path(args.output or cache_paths(args.dataset,args.split,"local")).resolve()
    if args.preflight:
        print("A1_LOCAL_PREFLIGHT_OK",cfg,flush=True)
        return
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    from transformers import AutoModel,AutoProcessor
    from frac.stage1.semantic import dual_semantic_crop,LOCAL_KEYS
    out.mkdir(parents=True,exist_ok=True)
    dest=out/"manifest.json"
    if dest.exists():
        old=json.loads(dest.read_text())
        for k,v in cfg.items():
            if old.get(k)!=v:
                raise RuntimeError("Existing A1 local cache configuration changed: "+k)
    else:
        atomic_json(dest,{**cfg,"rows":[],"count":0,"complete":False})
    roi=LearnedROIHead(**saved["model_args"]).eval().cuda()
    roi.load_state_dict(saved["model"])
    hf=Path(manifest["hf_model"]).resolve(strict=True)
    model=AutoModel.from_pretrained(hf,torch_dtype=torch.bfloat16,
        trust_remote_code=True,local_files_only=True,low_cpu_mem_usage=True).eval().cuda()
    if getattr(model,"pcs_query_corrector",None) is not None:
        raise RuntimeError("Unsupported backbone configuration")
    processor=AutoProcessor.from_pretrained(hf,trust_remote_code=True,local_files_only=True)
    start=time.time()
    completed=[]
    for index,item in enumerate(manifest["rows"],1):
        rid=str(item["id"])
        relative="records/"+safe_id(rid)+".pt"
        destrow=out/relative
        if args.resume and destrow.exists():
            existing=torch.load(destrow,map_location="cpu",weights_only=False)
            if (existing.get("id")!=rid or existing.get("schema")!=SCHEMA_LOCAL
                or existing.get("dataset")!=args.dataset
                or existing.get("split")!=args.split):
                raise RuntimeError("Existing local record mismatch")
            completed.append(dict(id=rid,path=relative))
            continue
        global_rec=load_cache_record(root,item,rid)
        try:
            rgb,prob,seg=prepare_roi_inputs(global_rec)
            with torch.inference_mode():
                p=roi(rgb.cuda(),prob.cuda(),seg.cuda())
                box,confidence=predict_roi(p,tuple(global_rec["image_shape"]),
                                           roi.model_args["min_side"])
            tokens=global_rec["seg_tokens"]
            with Image.open(global_rec["image"]) as f:
                full=f.convert("RGB")
            crops,local_tokens,_=dual_semantic_crop(
                model,processor,full.crop(box),global_rec["query"],tokens,torch)
            have_local=bool(len(tokens) or len(local_tokens))
            if not have_local:
                probabilities=None
            else:
                probabilities={key:encode_prob(crops[key])
                               for key in LOCAL_KEYS}
            entry=dict(schema=SCHEMA_LOCAL,dataset=args.dataset,split=args.split,
                       id=rid,query=global_rec["query"],box=list(box),
                       roi_heatmap_probability=float(confidence),
                       has_local=have_local,
                       local_probabilities=probabilities,
                       local_seg_tokens=local_tokens.detach().float().cpu().half(),
                       language_route="A-L2_global_and_crop_context",
                       local_probability=probabilities["dual_seg"] if have_local else None)
            atomic_torch(destrow,entry)
        except BaseException as exc:
            atomic_json(out/"errors"/(safe_id(rid)+".json"),
                        dict(id=rid,index=index,error=repr(exc)))
            raise
        completed.append(dict(id=rid,path=relative))
        if index<=3 or index%25==0:
            print("A1_LOCAL_PROGRESS",args.dataset,args.split,index,
                  len(manifest["rows"]),"has_local",have_local,
                  "elapsed_min",round((time.time()-start)/60,2),flush=True)
        if index%50==0:
            atomic_json(dest,{**cfg,"rows":completed,"count":len(completed),
                              "complete":False})
    atomic_json(dest,{**cfg,"rows":completed,"count":len(completed),"complete":True})
    print("A1_LOCAL_COMPLETE",args.dataset,args.split,len(completed),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=tuple(COUNTS),required=True)
    p.add_argument("--split",choices=("train","validation","test"),required=True)
    p.add_argument("--global-cache",required=True)
    p.add_argument("--roi-checkpoint",required=True)
    p.add_argument("--output")
    p.add_argument("--preflight",action="store_true")
    p.add_argument("--resume",action="store_true")
    run(p.parse_args())
