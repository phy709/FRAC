"""Train the residual correction head."""
import argparse, math, random
from pathlib import Path
import torch
from frac.stage1.data import (COUNTS,source_rows,official_gt,sha256,atomic_json,atomic_torch,
                            load_cache_record,decode_prob)
from frac.stage1.train_fusion import aligned_caches
from frac.stage1.model import LearnedFusionHead
from frac.stage2.native import sample_from_records,move_sample,native_old_a1,interp
from frac.stage2.features import prepare,metrics_tensor,metric_rows,feature_tensor
from frac.stage2.model import BASE,predict,loss_for
from frac.stage2.initialization import fresh

def load_fusion(path,device):
    state=torch.load(path,map_location="cpu",weights_only=False)
    m=LearnedFusionHead(**state["model_args"]).to(device).eval()
    m.load_state_dict(state["model"],strict=True)
    return m.requires_grad_(False)

class CachedSplit:
    def __init__(self,dataset,split,global_cache,local_cache):
        self.dataset=dataset;self.split=split
        self.gr,gm,self.gi,self.lr,lm,self.li=aligned_caches(dataset,split,global_cache,local_cache)
        self.rows=source_rows(dataset,split)
        assert set(self.gi)==set(self.li)=={str(r["id"]) for r in self.rows}
        self.identity={"global":sha256(self.gr/"manifest.json"),"local":sha256(self.lr/"manifest.json"),"roi":lm["roi_checkpoint_sha"],"hf":gm["hf_provenance_sha"]}
    def __len__(self):return len(self.rows)
    def records(self,i):
        row=self.rows[i];rid=str(row["id"])
        g=load_cache_record(self.gr,self.gi[rid],rid);l=load_cache_record(self.lr,self.li[rid],rid)
        if row["query"]!=g["query"] or row["query"]!=l["query"]:
            raise ValueError("Query alignment error: "+rid)
        g["image"]=row["image"]
        return row,g,l

@torch.no_grad()
def load_item(data,i,old,device):
    row,g,l=data.records(i)
    if not l.get("has_local"):
        gt=torch.from_numpy(official_gt(row)).bool()
        m=torch.from_numpy(decode_prob(g["global_probability"]))>=.5
        return {"id":str(row["id"]),"valid":False,"fallback":torch.stack([(m&gt).sum(),(m|gt).sum(),gt.sum()]).to(device)}
    s=move_sample(sample_from_records(g,l,with_gt=True,row=row),device)
    a,gate=native_old_a1(s,old)
    gate=gate.reshape(len(s["rgb"]),-1).mean(1)
    return prepare(s,a,interp(a,(192,192)),gate,True)

@torch.no_grad()
def evaluate_cached(model,data,old,device):
    result=[]
    for i,row in enumerate(data.rows):
        t=load_item(data,i,old,device)
        p=predict(model,t)[1] if t["valid"] else None
        v=metric_rows([metrics_tensor(t,p)])[0]
        keys=("IoU","intersection","union","gt_pixels","prediction_pixels","FP","FN")
        result.append(dict(id=str(row["id"]),dataset=data.dataset,label=row.get("label"),reasoning_type=row.get("reasoning_type"),valid_local=t["valid"],status="ok" if v[4] else "no_mask",**dict(zip(keys,v))))
    si=sum(r["intersection"] for r in result);su=sum(r["union"] for r in result)
    return dict(count=len(result),gIoU=sum(r["IoU"] for r in result)/len(result),cIoU=si/max(1,su),intersection=si,union=su),result

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=tuple(COUNTS),required=True)
    for name in ["train-global","train-local","val-global","val-local","fusion-checkpoint","output"]:
        p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--epochs",type=int,default=30);p.add_argument("--patience",type=int,default=8)
    p.add_argument("--seed",type=int,default=42)
    a=p.parse_args()
    if torch.cuda.device_count()!=1:raise RuntimeError("Expose exactly one CUDA GPU")
    device=torch.device("cuda:0");torch.set_num_threads(2)
    tr=CachedSplit(a.dataset,"train",a.train_global,a.train_local)
    va=CachedSplit(a.dataset,"validation",a.val_global,a.val_local)
    assert tr.identity["roi"]==va.identity["roi"] and tr.identity["hf"]==va.identity["hf"]
    old=load_fusion(a.fusion_checkpoint,device)
    model=fresh(device,a.seed);opt=torch.optim.AdamW(model.parameters(),lr=1e-4,weight_decay=.01)
    out=a.output.resolve()
    if out.exists() and any(out.iterdir()):raise FileExistsError(out)
    out.mkdir(parents=True,exist_ok=True)
    cfg=dict(dataset=a.dataset,seed=a.seed,epochs=a.epochs,patience=a.patience,lr=1e-4,weight_decay=.01,batch=1,clip=5.,selection="official Validation only",spec=BASE,train_cache=tr.identity,validation_cache=va.identity,fusion_sha256=sha256(a.fusion_checkpoint))
    atomic_json(out/"config.json",cfg)
    best=-1.;best_ep=0;history=[]
    for ep in range(1,a.epochs+1):
        model.train();order=list(range(len(tr)));random.shuffle(order)
        used=0;total=0.
        for i in order:
            t=load_item(tr,i,old,device)
            if not t["valid"]:continue
            opt.zero_grad(set_to_none=True);o,pred=predict(model,t)
            loss=loss_for(o,pred,t)
            if not math.isfinite(float(loss.detach())):raise FloatingPointError("Nonfinite training loss")
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
            opt.step();model.project();used+=1;total+=float(loss.detach())
        if not used:raise RuntimeError("No valid training samples")
        model.eval();metrics,rows=evaluate_cached(model,va,old,device)
        improved=metrics["gIoU"]>best+1e-10
        if improved:best=metrics["gIoU"];best_ep=ep
        record=dict(epoch=ep,train_loss=total/used,used=used,validation=metrics)
        history.append(record)
        cp=dict(epoch=ep,model=model.state_dict(),optimizer=opt.state_dict(),config=cfg)
        atomic_torch(out/"checkpoints"/f"epoch_{ep:03d}.pt",cp)
        if improved:
            atomic_torch(out/"best.pt",cp);atomic_json(out/"validation_best_per_sample.json",rows)
        atomic_json(out/"training_history.json",history)
        print("EPOCH_COMPLETE",record,flush=True)
        if ep-best_ep>=a.patience:break
    atomic_json(out/"training_complete.json",dict(complete=True,selected_epoch=best_ep,trained_epochs=len(history),best_validation_gIoU=best))
if __name__=="__main__":main()
