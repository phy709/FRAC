"""Evaluate FRAC on an official dataset split."""
import argparse
from pathlib import Path
import torch
from frac.stage1.data import COUNTS,atomic_json,sha256
from frac.stage2.train import CachedSplit,load_fusion,evaluate_cached
from frac.stage2.model import Net
from frac.metrics import score_records

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--dataset",choices=tuple(COUNTS),required=True)
    p.add_argument("--split",choices=["validation","test"],required=True)
    for k in ["global-cache","local-cache","output","fusion-checkpoint","residual-checkpoint"]:
        p.add_argument("--"+k,type=Path,required=True)
    a=p.parse_args()
    device=torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    data=CachedSplit(a.dataset,a.split,a.global_cache,a.local_cache)
    old=load_fusion(a.fusion_checkpoint,device)
    state=torch.load(a.residual_checkpoint,map_location="cpu",weights_only=False)
    m=Net().to(device).eval()
    m.load_state_dict(state["model"],strict=True)
    aggregate,rows=evaluate_cached(m,data,old,device)
    report=score_records(a.dataset,a.split,rows,len(data))
    assert report["complete"]
    report.update(method="FRAC",cache=data.identity,raw_residual_metrics=aggregate,
                  fusion_sha256=sha256(a.fusion_checkpoint),
                  residual_sha256=sha256(a.residual_checkpoint))
    if a.output.exists() and any(a.output.iterdir()):
        raise FileExistsError(a.output)
    atomic_json(a.output/"per_sample.json",rows)
    atomic_json(a.output/"summary.json",report)
    print(report["metrics"]["ALL"])
if __name__=="__main__":main()
