import numpy as np
import torch
from torch.nn import functional as F
from PIL import Image
from frac.stage1.data import decode_prob, official_gt
GRID=192

def crop_rgb(image,box,size=GRID):
    with Image.open(image) as f:
        img=f.convert("RGB").crop(tuple(box)).resize((size,size),Image.Resampling.BILINEAR)
        a=np.asarray(img,dtype=np.uint8).copy()
    return torch.from_numpy(a.transpose(2,0,1).copy()).float().div(255.)

def interp(x,shape,mode="bilinear"):
    return F.interpolate(x, size=shape,mode=mode,
                         align_corners=False if mode=="bilinear" else None)

def seg_tensor(rec,key,dim):
    s=rec[key].float()
    if s.ndim!=2 or s.shape[1]!=dim:
        raise RuntimeError(f"Bad {key}: {tuple(s.shape)}")
    return s.mean(0) if len(s) else torch.zeros(dim)

def sample_from_records(g,l,with_gt=True,row=None):
    """Build 192px train inputs and original pixel-resolution candidate masks."""
    if not l["has_local"] or l.get("box") is None:
        raise ValueError("No local candidates; caller should skip and keep M0")
    if g["id"]!=l["id"]:
        raise ValueError("Mixed sample IDs")
    box=tuple(int(v) for v in l["box"])
    x0,y0,x1,y1=box
    h,w=map(int,g["image_shape"])
    if not(0<=x0<x1<=w and 0<=y0<y1<=h):
        raise RuntimeError("Invalid crop")
    native_m0=torch.from_numpy(decode_prob(g["global_probability"])).float()
    roi_m0=native_m0[y0:y1,x0:x1][None,None]
    local=l["local_probabilities"]
    names=("global_seg","local_qwen","dual_seg")
    if set(local)!=set(names):
        raise RuntimeError("Original PVS expert cache invalid")
    native=[torch.from_numpy(decode_prob(local[name])).float() for name in names]
    if any(x.shape!=(y1-y0,x1-x0) for x in native):
        raise RuntimeError("Local expert native resolution mismatch")
    low_rgb=crop_rgb(g["image"],box,GRID)
    low_m0=interp(roi_m0,(GRID,GRID))[0]
    low_cand=interp(torch.stack(native)[None],(GRID,GRID))[0]
    dim=int(g["seg_dim"])
    gseg=seg_tensor(g,"seg_tokens",dim)
    lseg=seg_tensor(l,"local_seg_tokens",dim)
    sample={"id":g["id"],"box":box,"image_shape":(h,w),
       "image":g["image"],"rgb":low_rgb[None],"m0":low_m0[None],
       "candidates":low_cand[None],"native_m0":native_m0,
       "native_candidates":torch.stack(native)[None],
       "global_seg":gseg[None],"local_seg":lseg[None]}
    if with_gt:
        if row is None: raise ValueError("GT requires official source row")
        gt=torch.from_numpy(np.asarray(official_gt(row),dtype=np.uint8)).bool()
        if gt.shape!=(h,w):
            raise RuntimeError("Official GT shape mismatch")
        sample["gt"]=gt
    return sample

def move_sample(sample,device):
    return {k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in sample.items()}

@torch.no_grad()
def native_old_a1(sample,old_model):
    """Exact old A1 from its weights, reconstructed at native ROI resolution."""
    n=sample["candidates"].shape[1]
    if n != 3:raise ValueError("Stage I expects three local candidates")
    old_input=torch.stack([sample["candidates"][:,1],
                           sample["candidates"][:,0],
                           sample["candidates"][:,2]],1)
    o=old_model(sample["rgb"],sample["m0"],old_input,
                sample["global_seg"],sample["local_seg"])
    h,w=sample["native_candidates"].shape[-2:]
    gate=interp(o["weight"],(h,w))
    weights=interp(o["semantic_weights"],(h,w))
    full=sample["native_candidates"][:,[1,0,2]]
    x0,y0,x1,y1=sample["box"]
    base=sample["native_m0"][y0:y1,x0:x1][None,None]
    anchor=base+gate*(weights*(full-base)).sum(1,keepdim=True)
    return anchor.clamp(0,1),o["gate"]
