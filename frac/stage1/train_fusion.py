#!/usr/bin/env python3
"""Train adaptive candidate fusion."""
from __future__ import annotations
import argparse
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset,DataLoader
import torch.nn.functional as F

from frac.stage1.data import (COUNTS,cache_paths,checkpoint_paths,
                                  checked_manifest,load_cache_record,source_rows,safe_id,atomic_torch,
                                  official_gt,decode_prob,mask_metric,sha256,
                                  atomic_json)
from frac.stage1.model import (LearnedFusionHead,prepare_fusion_inputs,
                                   fuse_original,FUSION_GRID)


def aligned_caches(dataset,split,global_path,local_path):
    gr,gm=checked_manifest(global_path,dataset,split,"global")
    lr,lm=checked_manifest(local_path,dataset,split,"local")
    if lm["global_manifest_sha"]!=sha256(gr/"manifest.json"):
        raise RuntimeError("A1 local cache was generated from another global cache")
    if gm["hf_provenance_sha"]!=lm["hf_provenance_sha"]:
        raise RuntimeError("A1 frozen checkpoint provenance mismatch")
    gi={item["id"]:item for item in gm["rows"]}
    li={item["id"]:item for item in lm["rows"]}
    if set(gi)!=set(li):raise RuntimeError("Global/local cache IDs differ")
    return gr,gm,gi,lr,lm,li


class FusionTrainingDataset(Dataset):
    def __init__(self,dataset,gr,gi,lr,li):
        self.dataset=dataset
        self.gr=gr;self.gi=gi;self.lr=lr;self.li=li
        self.train_compact_dir=Path(lr)/"fusion_train_compact_gt"
        self.row_map={str(r["id"]):r for r in source_rows(dataset,"train")}
        self.valid_ids=[]
        for rid,item in li.items():
            rec=load_cache_record(lr,item,rid)
            if rec.get("has_local") and rec.get("box") is not None:
                self.valid_ids.append(rid)
        self.valid_ids.sort()
        if not self.valid_ids:
            raise RuntimeError("No predicted local crops with SEG tokens for fusion training")
        if set(self.valid_ids)-set(self.row_map):
            raise RuntimeError("Fusion cache contains unknown training examples")

    def __len__(self):
        return len(self.valid_ids)

    def __getitem__(self,index):
        rid=self.valid_ids[index]
        cache=self.train_compact_dir/(safe_id(rid)+".pt")
        if cache.is_file():
            packed=torch.load(cache,map_location="cpu",weights_only=False)
            if packed["id"]!=rid:raise RuntimeError("Fusion TRAIN compact ID changed")
            return packed["training"]
        gr=load_cache_record(self.gr,self.gi[rid],rid)
        lr=load_cache_record(self.lr,self.li[rid],rid)
        if gr["query"]!=lr["query"]:raise RuntimeError("Fusion query mismatch")
        rgb,g,l,gseg,lseg=prepare_fusion_inputs(gr,lr)
        # Construct the training mask target.
        gt=official_gt(self.row_map[rid])
        x0,y0,x1,y1=map(int,lr["box"])
        patch=torch.from_numpy(np.ascontiguousarray(gt[y0:y1,x0:x1].astype(np.float32)))[None,None]
        target=F.interpolate(patch,size=(FUSION_GRID,FUSION_GRID),
                             mode="area")[0]
        base=(g[0,0].numpy()>=.5)
        local=[l[0,j].numpy()>=.5 for j in range(3)]
        label=(target[0].numpy()>=.5)
        def iou(a):
            return np.logical_and(a,label).sum()/max(1,np.logical_or(a,label).sum())
        delta=float(max(iou(v) for v in local)-iou(base))
        gate_label=0.5 if abs(delta)<.002 else (1.0 if delta>0 else 0.0)
        result=dict(rgb=rgb[0],global_prob=g[0],local_probs=l[0],
                    global_seg=gseg[0],local_seg=lseg[0],
                    target=target,gate_target=torch.tensor(gate_label,dtype=torch.float32))
        atomic_torch(cache,dict(id=rid,training=result,
                   schema="p4_a1v2_fusion_train_only_gt_compact"))
        return result


def batch_collate(samples):
    return {k:torch.stack([s[k] for s in samples]) for k in samples[0]}


def fusion_loss(output,target,gate_target):
    prob=output["prob"].clamp(1e-5,1-1e-5)
    gt=target.float()
    bce=F.binary_cross_entropy(prob,gt)
    inter=(prob*gt).sum(dim=(1,2,3))
    union=prob.sum(dim=(1,2,3))+gt.sum(dim=(1,2,3))
    dice=(1-(2*inter+1)/(union+1)).mean()
    gate=F.binary_cross_entropy_with_logits(output["gate_logit"],gate_target.float())
    loss=bce+dice+.20*gate
    return loss,dict(bce=float(bce.detach()),dice=float(dice.detach()),
                     gate=float(gate.detach()))


@torch.no_grad()
def validate(model,dataset,gr,gi,lr,li,device,split="validation"):
    from frac.metrics import score_records
    rows=source_rows(dataset,split)
    model.eval()
    global_records=[];fused_records=[]
    for i,row in enumerate(rows,1):
        rid=str(row["id"])
        global_rec=load_cache_record(gr,gi[rid],rid)
        local_rec=load_cache_record(lr,li[rid],rid)
        # Compute the fused probability.
        prob=fuse_original(model,global_rec,local_rec,device)
        global_prob=decode_prob(global_rec["global_probability"])
        gt=official_gt(row)
        fused_records.append(mask_metric(prob>=.5,gt,row))
        global_records.append(mask_metric(global_prob>=.5,gt,row))
    expect=COUNTS[dataset][split]
    if len(fused_records)!=expect:raise RuntimeError("Incomplete Fusion Validation")
    full=score_records(dataset,split,fused_records,expect)
    reference=score_records(dataset,split,global_records,expect)
    if not full["complete"] or not reference["complete"]:
        raise RuntimeError("Validation author metric incomplete")
    key="gIoU_percent" if dataset=="DRSeg" else "mIoU_percent"
    return dict(metrics=full["metrics"],m0_metrics=reference["metrics"],
                primary_name=key,primary_value=float(full["metrics"]["ALL"][key]),
                delta_pp=float(full["metrics"]["ALL"][key]-reference["metrics"]["ALL"][key]))


def save_checkpoint(path,value):
    temp=path.with_suffix(path.suffix+".tmp")
    torch.save(value,temp);os.replace(temp,path)


def run(args):
    tr,tm,tg,tl,tlm,ti=aligned_caches(
        args.dataset,"train",args.train_global,args.train_local)
    vr,vm,vg,vl,vlm,vi=aligned_caches(
        args.dataset,args.selection_split,args.val_global,args.val_local)
    if tlm["roi_checkpoint_sha"]!=vlm["roi_checkpoint_sha"]:
        raise RuntimeError("TRAIN/Validation local caches use different ROI heads")
    if tm["hf_provenance_sha"]!=vm["hf_provenance_sha"]:
        raise RuntimeError("TRAIN/Validation frozen base checkpoints differ")
    first=load_cache_record(tr,tm["rows"][0])
    model_args=dict(seg_dim=int(first["seg_dim"]))
    out=Path(args.output or checkpoint_paths(args.dataset,"fusion")).resolve()
    cfg=dict(schema="p4_a1_fusion_train_v2",dataset=args.dataset,selection_split=args.selection_split,
             train_global=str(tr),train_local=str(tl),
             val_global=str(vr),val_local=str(vl),
             train_global_sha=sha256(tr/"manifest.json"),train_local_sha=sha256(tl/"manifest.json"),
             val_global_sha=sha256(vr/"manifest.json"),val_local_sha=sha256(vl/"manifest.json"),
             roi_checkpoint_sha=tlm["roi_checkpoint_sha"],
             model_args=model_args,
             fusion_model_sha=sha256(Path(__file__).parent/"model.py"),
             fusion_train_code_sha=sha256(Path(__file__)),
             epochs=args.epochs,batch_size=args.batch_size,
             grad_accum=args.grad_accum,workers=args.workers,
             lr=args.lr,weight_decay=args.weight_decay,seed=args.seed,
             primary_metric="official selection split gIoU or mIoU",
             frozen_base=True,predicted_roi_only=True,
             local_method="A-L2-global-local-Qwen-and-fused-SEG")
    if args.preflight:
        print("A1_FUSION_TRAIN_PREFLIGHT_OK",cfg,flush=True)
        return
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    out.mkdir(parents=True,exist_ok=True)
    config=out/"run_config.json"
    if config.exists() and json.loads(config.read_text())!=cfg:
        raise RuntimeError("Fusion configuration mismatch")
    atomic_json(config,cfg)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    device=torch.device("cuda:0")
    model=LearnedFusionHead(**model_args).to(device)
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=args.lr,weight_decay=args.weight_decay)
    data=FusionTrainingDataset(args.dataset,tr,tg,tl,ti)
    loader=DataLoader(data,batch_size=args.batch_size,shuffle=True,
                      num_workers=args.workers,pin_memory=True,
                      collate_fn=batch_collate)
    updates=math.ceil(len(loader)/args.grad_accum)*args.epochs
    warmup=max(1,int(.05*updates))
    def lr_factor(step):
        if step<warmup:return max(.02,(step+1)/warmup)
        t=min(1.,(step-warmup)/max(1,updates-warmup))
        return max(.05,.5*(1+math.cos(math.pi*t)))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_factor)
    begin=0;best=-1e9;step=0
    if args.resume:
        cp=out/"last.pt"
        if not cp.is_file():raise FileNotFoundError(cp)
        saved=torch.load(cp,map_location="cpu",weights_only=False)
        if saved.get("run_config")!=cfg:
            raise RuntimeError("Fusion resume checkpoint config mismatch")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        begin=int(saved["epoch"]);best=float(saved["best"]);step=int(saved["step"])
        torch.set_rng_state(saved["torch_rng"])
        if saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        np.random.set_state(saved["np_rng"]);random.setstate(saved["py_rng"])
    print("A1_FUSION_TRAIN_START",args.dataset,len(data),
          "parameters",sum(p.numel() for p in model.parameters()),flush=True)
    for epoch in range(begin,args.epochs):
        epoch_start=time.time()
        model.train();loss_total=0.;seen=0
        optimizer.zero_grad(set_to_none=True)
        for index,batch in enumerate(loader,1):
            b={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            output=model(b["rgb"],b["global_prob"],b["local_probs"],
                         b["global_seg"],b["local_seg"])
            loss,aux=fusion_loss(output,b["target"],b["gate_target"])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite fusion loss")
            (loss/args.grad_accum).backward()
            loss_total+=float(loss.detach())*len(b["rgb"])
            seen+=len(b["rgb"])
            if index%args.grad_accum==0 or index==len(loader):
                if index==len(loader) and index%args.grad_accum:
                    ratio=args.grad_accum/(index%args.grad_accum)
                    for p in model.parameters():
                        if p.grad is not None:p.grad.mul_(ratio)
                torch.nn.utils.clip_grad_norm_(model.parameters(),args.grad_clip)
                optimizer.step();scheduler.step()
                optimizer.zero_grad(set_to_none=True);step+=1
            if index==1 or index%100==0:
                print("A1_FUSION_PROGRESS",args.dataset,"epoch",epoch+1,
                      "batch",index,len(loader),"loss",round(loss_total/seen,5),flush=True)
        val=validate(model,args.dataset,vr,vg,vl,vi,device,args.selection_split)
        value=val["primary_value"];improved=value>best
        if improved:best=value
        cp=dict(schema="p4_a1_fusion_checkpoint_v2",run_config=cfg,
                model_args=model.model_args,model=model.state_dict(),
                optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                epoch=epoch+1,step=step,best=best,validation=val,
                torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),
                np_rng=np.random.get_state(),py_rng=random.getstate())
        save_checkpoint(out/"last.pt",cp)
        if improved:save_checkpoint(out/"best.pt",cp)
        atomic_json(out/f"epoch_{epoch+1}.json",
                    dict(epoch=epoch+1,train_loss=loss_total/seen,
                         validation=val,best=best,improved=improved,
                         duration_min=(time.time()-epoch_start)/60))
        print("A1_FUSION_EPOCH_COMPLETE",args.dataset,epoch+1,
              val["primary_name"],round(value,5),"delta_pp",round(val["delta_pp"],5),
              "best",round(best,5),flush=True)
    print("A1_FUSION_TRAIN_COMPLETE",args.dataset,args.epochs,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--selection-split",choices=("validation","test"),default="validation",help="Dataset split for checkpoint evaluation")
    p.add_argument("--dataset",choices=tuple(COUNTS),required=True)
    p.add_argument("--train-global",required=True)
    p.add_argument("--train-local",required=True)
    p.add_argument("--val-global",required=True)
    p.add_argument("--val-local",required=True)
    p.add_argument("--output")
    p.add_argument("--epochs",type=int,default=10)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--grad-accum",type=int,default=2)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--lr",type=float,default=2e-4)
    p.add_argument("--weight-decay",type=float,default=.01)
    p.add_argument("--grad-clip",type=float,default=1.)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    if a.epochs<1 or a.batch_size<1 or a.grad_accum<1 or a.lr<=0 or a.workers<0:
        p.error("Invalid Fusion training hyperparameters")
    run(a)
