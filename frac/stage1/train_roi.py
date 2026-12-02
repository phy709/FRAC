#!/usr/bin/env python3
"""Train the language-guided ROI head."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import Dataset,DataLoader

from frac.stage1.data import (COUNTS,cache_paths,checkpoint_paths,source_rows,
                                  checked_manifest,load_cache_record,load_record,official_gt,
                                  atomic_json,sha256)
from frac.stage1.model import (LearnedROIHead,prepare_roi_inputs,
                                   roi_targets,roi_loss,predict_roi,roi_coverage)


class FrozenROIDataset(Dataset):
    def __init__(self,root,manifest,rows,context,min_side):
        self.root=root
        self.entries=[entry for entry in manifest["rows"] if str(entry["id"]) in {str(r["id"]) for r in rows}]
        self.rows={str(r["id"]):r for r in rows}
        self.context=context
        self.min_side=min_side
        if len(self.rows)!=len(self.entries):
            raise RuntimeError("Full global cache and source split disagree")

    def __len__(self):
        return len(self.entries)

    def __getitem__(self,index):
        meta=self.entries[index]
        row=self.rows[meta["id"]]
        compact=self.root/"roi_compact"/Path(meta["path"]).name
        rec=load_record(compact) if compact.is_file() else load_cache_record(self.root,meta,row["id"])
        if rec["id"]!=row["id"]:raise RuntimeError("ROI compact cache ID mismatch")
        if rec["query"]!=row["query"]:
            raise RuntimeError("TRAIN global cache query mismatch")
        rgb,p,seg=prepare_roi_inputs(rec)
        gt=official_gt(row)
        target=roi_targets(gt,context=self.context,min_side=self.min_side)
        return dict(rgb=rgb[0],global_prob=p[0],seg=seg[0],
                    heatmap=target["heatmap"],
                    center=torch.tensor([float(v) for v in target["center_xy"]]),
                    side_unit=torch.tensor(target["side_unit"],dtype=torch.float32))


def batch_collate(items):
    return {key:torch.stack([v[key] for v in items],dim=0)
            for key in items[0]}


def batch_loss(out,batch):
    targets=[]
    for i in range(len(batch["rgb"])):
        targets.append(dict(heatmap=batch["heatmap"][i],
                            center_xy=tuple(batch["center"][i]),
                            side_unit=batch["side_unit"][i]))
    return roi_loss(out,targets)


@torch.no_grad()
def validate(model,root,manifest,rows,device):
    model.eval()
    index={x["id"]:x for x in manifest["rows"]}
    stats=[];a0_stats=[]
    from frac.geometry import square_crop_box
    from frac.stage1.data import decode_prob
    for row in rows:
        rid=str(row["id"])
        rec=load_cache_record(root,index[rid],rid)
        rgb,prob,seg=prepare_roi_inputs(rec)
        pred=model(rgb.to(device),prob.to(device),seg.to(device))
        # No GT is available to the model or the learned ROI box.
        box,_=predict_roi(pred,tuple(rec["image_shape"]),model.model_args["min_side"])
        gt=official_gt(row)
        stats.append(roi_coverage(box,gt))
        raw=decode_prob(rec["global_probability"])
        a0box=square_crop_box(raw>=.5,model.model_args["min_side"],
                               context=model.model_args["context"])
        a0_stats.append(roi_coverage(a0box,gt))
    def avg(array,k):
        return float(np.mean([item[k] for item in array]))
    metrics=dict(
        roi_gt_recall=avg(stats,"recall"),
        roi_center_covered=avg(stats,"center"),
        roi_area_fraction=avg(stats,"area"),
        a0_gt_recall=avg(a0_stats,"recall"),
        a0_center_covered=avg(a0_stats,"center"),
        a0_area_fraction=avg(a0_stats,"area"),
        expected=len(rows))
    # Joint compactness/coverage objective; avoids trivial full-image ROI.
    metrics["selection_score"]=(.75*metrics["roi_gt_recall"]+
                                 .25*metrics["roi_center_covered"]-
                                 .40*metrics["roi_area_fraction"])
    return metrics


def save_ckpt(path,value):
    path=Path(path);tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(value,tmp);os.replace(tmp,path)


def run(args):
    tr,tm=checked_manifest(args.train_global,args.dataset,"train","global")
    vr,vm=checked_manifest(args.val_global,args.dataset,"test","global")
    train_rows=source_rows(args.dataset,"train")
    val_rows=source_rows(args.dataset,args.selection_split)
    first=load_cache_record(tr,tm["rows"][0])
    seg_dim=int(first["seg_dim"])
    if seg_dim<=0:raise RuntimeError("Invalid grounding embedding size")
    h0=first["image_shape"]
    model_args=dict(seg_dim=seg_dim,min_side=args.min_side,context=args.context)
    out=Path(args.output or checkpoint_paths(args.dataset,"roi")).resolve()
    cfg=dict(schema="p4_a1_roi_train_v2",dataset=args.dataset,selection_split=args.selection_split,
             train_global=str(tr),val_global=str(vr),
             train_manifest_sha=sha256(tr/"manifest.json"),
             val_manifest_sha=sha256(vr/"manifest.json"),
             model_args=model_args,
             roi_model_sha=sha256(Path(__file__).parent/"model.py"),
             roi_train_code_sha=sha256(Path(__file__)),
             epochs=args.epochs,batch_size=args.batch_size,
             num_workers=args.workers,grad_accum=args.grad_accum,
             lr=args.lr,weight_decay=args.weight_decay,seed=args.seed,
             objective="GT center heatmap KL + ROI side Huber; selection-split compactness/coverage")
    if args.preflight:
        print("A1_ROI_TRAIN_PREFLIGHT_OK",cfg,flush=True)
        return
    if torch.cuda.device_count()!=1:
        raise RuntimeError("Expose exactly one GPU with CUDA_VISIBLE_DEVICES")
    out.mkdir(parents=True,exist_ok=True)
    config_file=out/"run_config.json"
    if config_file.exists() and json.loads(config_file.read_text())!=cfg:
        raise RuntimeError("Incompatible ROI run config; use a new output dir")
    atomic_json(config_file,cfg)
    torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    torch.backends.cudnn.benchmark=False
    device=torch.device("cuda:0")
    net=LearnedROIHead(**model_args).to(device)
    optimizer=torch.optim.AdamW(net.parameters(),lr=args.lr,
                                  weight_decay=args.weight_decay)
    dataset=FrozenROIDataset(tr,tm,train_rows,args.context,args.min_side)
    loader=DataLoader(dataset,batch_size=args.batch_size,shuffle=True,
                      num_workers=args.workers,pin_memory=True,
                      collate_fn=batch_collate,drop_last=False)
    updates=math.ceil(len(loader)/args.grad_accum)*args.epochs
    warmup=max(1,int(updates*.05))
    def lr_mult(step):
        if step<warmup:return max(.02,(step+1)/warmup)
        frac=(step-warmup)/max(1,updates-warmup)
        return max(.05,.5*(1+math.cos(math.pi*min(1,frac))))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lr_mult)
    first_epoch=0;best=-1e9;step=0
    if args.resume:
        ckptfile=out/"last.pt"
        if not ckptfile.is_file():raise FileNotFoundError(ckptfile)
        state=torch.load(ckptfile,map_location="cpu",weights_only=False)
        if state.get("run_config")!=cfg:
            raise RuntimeError("Checkpoint training config changed")
        net.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        first_epoch=int(state["epoch"]);best=float(state["best"]);step=int(state["step"])
        torch.set_rng_state(state["torch_rng"])
        if torch.cuda.is_available() and state.get("cuda_rng") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        np.random.set_state(state["np_rng"])
        random.setstate(state["py_rng"])
    print("A1_ROI_TRAIN_START",args.dataset,len(dataset),
          "parameters",sum(p.numel() for p in net.parameters()),flush=True)
    for epoch in range(first_epoch,args.epochs):
        start=time.time()
        net.train();loss_total=0.;count=0
        optimizer.zero_grad(set_to_none=True)
        for i,batch in enumerate(loader,1):
            b={k:v.to(device,non_blocking=True) for k,v in batch.items()}
            outp=net(b["rgb"],b["global_prob"],b["seg"])
            loss,details=batch_loss(outp,b)
            if not torch.isfinite(loss):raise FloatingPointError("Nonfinite ROI training loss")
            (loss/args.grad_accum).backward()
            loss_total+=float(loss.detach())*len(b["rgb"])
            count+=len(b["rgb"])
            if i%args.grad_accum==0 or i==len(loader):
                if i==len(loader) and i%args.grad_accum:
                    scale=args.grad_accum/(i%args.grad_accum)
                    for p in net.parameters():
                        if p.grad is not None:p.grad.mul_(scale)
                torch.nn.utils.clip_grad_norm_(net.parameters(),args.grad_clip)
                optimizer.step();scheduler.step();optimizer.zero_grad(set_to_none=True)
                step+=1
            if i==1 or i%100==0:
                print("A1_ROI_PROGRESS",args.dataset,"epoch",epoch+1,
                      "batch",i,len(loader),"loss",round(loss_total/count,5),flush=True)
        val=validate(net,vr,vm,val_rows,device)
        score=float(val["selection_score"])
        improved=score>best
        if improved:best=score
        state=dict(schema="p4_a1_roi_checkpoint_v2",run_config=cfg,
                   model_args=net.model_args,model=net.state_dict(),
                   optimizer=optimizer.state_dict(),scheduler=scheduler.state_dict(),
                   epoch=epoch+1,best=best,step=step,validation=val,
                   torch_rng=torch.get_rng_state(),
                   cuda_rng=torch.cuda.get_rng_state_all(),
                   np_rng=np.random.get_state(),py_rng=random.getstate())
        save_ckpt(out/"last.pt",state)
        if improved:save_ckpt(out/"best.pt",state)
        atomic_json(out/f"epoch_{epoch+1}.json",
                    dict(epoch=epoch+1,train_loss=loss_total/count,
                         validation=val,best=best,improved=improved,
                         duration_min=(time.time()-start)/60))
        print("A1_ROI_EPOCH_COMPLETE",args.dataset,epoch+1,
              "loss",round(loss_total/count,5),
              "score",round(score,5),"best",round(best,5),flush=True)
    print("A1_ROI_TRAIN_COMPLETE",args.dataset,args.epochs,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--selection-split",choices=("validation","test"),default="validation",help="Dataset split for checkpoint evaluation")
    p.add_argument("--dataset",choices=tuple(COUNTS),required=True)
    p.add_argument("--train-global",required=True)
    p.add_argument("--val-global",required=True)
    p.add_argument("--output")
    p.add_argument("--min-side",type=int,default=160)
    p.add_argument("--context",type=float,default=2.0)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--grad-accum",type=int,default=2)
    p.add_argument("--lr",type=float,default=3e-4)
    p.add_argument("--weight-decay",type=float,default=.01)
    p.add_argument("--grad-clip",type=float,default=1.0)
    p.add_argument("--seed",type=int,default=42)
    p.add_argument("--resume",action="store_true")
    p.add_argument("--preflight",action="store_true")
    a=p.parse_args()
    if (a.min_side<32 or a.context<1 or a.context>5 or a.epochs<1 or
        a.batch_size<1 or a.workers<0 or a.grad_accum<1 or a.lr<=0):
        p.error("Invalid ROI training configuration")
    run(a)
