"""Official P4 data splits and lossless-enough frozen-probability record storage."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import zlib
import numpy as np
import torch

EXP=Path(os.environ.get("FRAC_WORK_DIR", "work")).resolve()
COUNTS={"DRSeg":{"train":2999,"validation":2000,"test":5001},
        "RIS-LAD":{"train":9712,"validation":1396,"test":2763}}
SCHEMA_GLOBAL="p4_a1_global_v2"
SCHEMA_LOCAL="p4_a1_local_v2"


def safe_id(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()[:24]


def sha256(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(4<<20),b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False)+"\n")
    os.replace(tmp,path)


def atomic_torch(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    torch.save(value,tmp)
    os.replace(tmp,path)


def load_record(path):
    return torch.load(path,map_location="cpu",weights_only=False)


def source_rows(dataset,split):
    from frac.dataset import rows_for_split
    rows=rows_for_split(dataset,split)
    expected=COUNTS[dataset][split]
    if len(rows)!=expected or len({str(r["id"]) for r in rows})!=expected:
        raise RuntimeError(f"{dataset} {split} official sample count/IDs mismatch")
    return rows

def official_gt(row):
    from frac.dataset import gt_mask
    return gt_mask(row)

def encode_prob(prob):
    """Quantized 16-bit probability, zlib; no thresholding until final evaluation."""
    a=np.asarray(prob,dtype=np.float32)
    if a.ndim!=2 or not np.isfinite(a).all():
        raise ValueError("Probability should be finite HxW")
    raw=np.rint(np.clip(a,0,1)*65535).astype("<u2")
    return dict(shape=tuple(a.shape),data=zlib.compress(raw.tobytes(),level=3))


def decode_prob(record):
    h,w=map(int,record["shape"])
    raw=np.frombuffer(zlib.decompress(record["data"]),dtype="<u2")
    if raw.size!=h*w:raise RuntimeError("Corrupt probability blob")
    return raw.reshape(h,w).astype(np.float32)/65535.


def rgb_thumb(image,size=256):
    from PIL import Image
    if not isinstance(image,Image.Image):raise TypeError("Expected PIL image")
    res=image.convert("RGB").resize((size,size),Image.Resampling.BILINEAR)
    return torch.from_numpy(np.ascontiguousarray(np.asarray(res).transpose(2,0,1)))


def mask_metric(pred,gt,row):
    a=np.asarray(pred,dtype=bool)
    b=np.asarray(gt,dtype=bool)
    if a.shape!=b.shape:raise ValueError("GT and prediction sizes differ")
    inter=int(np.logical_and(a,b).sum())
    union=int(np.logical_or(a,b).sum())
    return dict(dataset=row["dataset"],id=str(row["id"]),
                label=row.get("label"),reasoning_type=row.get("reasoning_type"),
                status="ok" if a.any() else "no_mask",
                intersection=inter,union=union,IoU=inter/union if union else 0.,
                mask_pixels=int(a.sum()),gt_pixels=int(b.sum()))


def scored_summary(dataset,split,result_dir,variants):
    from frac.metrics import score_records
    rows=source_rows(dataset,split)
    seen=[]
    for r in rows:
        rp=Path(result_dir)/safe_id(r["id"])/"result.json"
        if not rp.exists():continue
        item=json.loads(rp.read_text())
        if item.get("status")=="ok" and set(item.get("variants",{}))==set(variants):
            seen.append(item)
    expected=COUNTS[dataset][split]
    complete=len(seen)==expected
    output=dict(dataset=dataset,split=split,expected=expected,
                count=len(seen),complete=complete,metrics={})
    if complete:
        for name in variants:
            metrics=score_records(dataset,split,
                    [rec["variants"][name] for rec in seen],expected)
            if not metrics["complete"]:raise RuntimeError("Author metric completeness failed")
            output["metrics"][name]=metrics["metrics"]
    else:
        output["note"]="PARTIAL: official metrics withheld until complete split"
    atomic_json(Path(result_dir)/"summary.json",output)
    return output


def cache_paths(dataset,split,stage):
    if stage not in ("global","local"):raise ValueError(stage)
    return EXP/dataset/"cache"/stage/split


def checkpoint_paths(dataset,stage):
    if stage not in ("roi","fusion"):raise ValueError(stage)
    return EXP/dataset/(stage+"_train")


def checked_manifest(path,dataset,split,stage,complete=True):
    path=Path(path).resolve(strict=True)
    obj=json.loads((path/"manifest.json").read_text())
    expected_schema={"global":SCHEMA_GLOBAL,"local":SCHEMA_LOCAL}.get(stage)
    if expected_schema is None:
        raise ValueError("Unsupported A1 cache stage: "+str(stage))
    if obj.get("schema")!=expected_schema:
        raise RuntimeError(f"Cache schema mismatch: expected {expected_schema}, got {obj.get('schema')}")
    if obj.get("dataset")!=dataset or obj.get("split")!=split:
        raise RuntimeError("Cache dataset/split mismatch")
    if len(obj.get("rows",[]))!=COUNTS[dataset][split]:
        raise RuntimeError("Full split cache size mismatch")
    if complete and not obj.get("complete"):
        raise RuntimeError("Full cache not complete")
    ids=[x["id"] for x in obj["rows"]]
    if len(set(ids))!=len(ids):raise RuntimeError("Duplicate cache IDs")
    return path,obj


def load_cache_record(root,meta,expected_id=None):
    record=load_record(Path(root)/meta["path"])
    if record.get("id")!=meta["id"] or (expected_id and record["id"]!=str(expected_id)):
        raise RuntimeError("Cache sample ID mismatch")
    return record
