"""A1 trainable language-guided ROI head and learned global/local mask fusion."""
from __future__ import annotations
import math
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

ROI_GRID=128
RGB_GRID=256
FUSION_GRID=192


def _conv(c_in,c_out,stride=1):
    return nn.Sequential(nn.Conv2d(c_in,c_out,3,stride=stride,padding=1,bias=False),
                         nn.GroupNorm(min(8,c_out),c_out),nn.SiLU(inplace=True))


class LearnedROIHead(nn.Module):
    """Coarse RGB + global M0 probability + original Sa2VA [SEG] (no GT input)."""
    def __init__(self,seg_dim=256,min_side=160,context=2.0):
        super().__init__()
        self.model_args=dict(seg_dim=int(seg_dim),min_side=int(min_side),context=float(context))
        self.stem=nn.Sequential(_conv(4,32,stride=2),_conv(32,32))
        self.down1=nn.Sequential(_conv(32,64,stride=2),_conv(64,64))
        self.down2=nn.Sequential(_conv(64,96,stride=2),_conv(96,96))
        self.seg_film=nn.Sequential(nn.LayerNorm(seg_dim),
                                    nn.Linear(seg_dim,192),nn.Tanh())
        self.middle=nn.Sequential(_conv(96,96),_conv(96,96))
        self.up1=nn.Sequential(_conv(96+64,64),_conv(64,64))
        self.up2=nn.Sequential(_conv(64+32,48),_conv(48,48))
        self.center_head=nn.Conv2d(48,1,1)
        self.scale_head=nn.Conv2d(48,1,1)
        # Relatively broad prior center map before training
        nn.init.zeros_(self.center_head.bias)
        nn.init.zeros_(self.scale_head.bias)

    def forward(self,rgb,global_prob,seg):
        """B x 3 x 256 x 256; global B x 1 x 256 x 256; seg B x D."""
        if rgb.ndim!=4 or rgb.shape[1:]!=(3,RGB_GRID,RGB_GRID):
            raise ValueError("ROI image shape must be [B,3,256,256]")
        if global_prob.shape!=(len(rgb),1,RGB_GRID,RGB_GRID):
            raise ValueError("ROI global probability shape mismatch")
        if seg.shape!=(len(rgb),self.model_args["seg_dim"]):
            raise ValueError("ROI query embedding shape mismatch")
        x=torch.cat((rgb.float(),global_prob.float()),dim=1)
        skip0=self.stem(x)       # 128x128
        skip1=self.down1(skip0) # 64x64
        x=self.down2(skip1)     # 32x32
        gamma,beta=self.seg_film(seg.float()).chunk(2,-1)
        x=x*(1.+gamma[...,None,None])+beta[...,None,None]
        x=self.middle(x)
        x=F.interpolate(x,size=skip1.shape[-2:],mode="bilinear",align_corners=False)
        x=self.up1(torch.cat((x,skip1),1))
        x=F.interpolate(x,size=skip0.shape[-2:],mode="bilinear",align_corners=False)
        x=self.up2(torch.cat((x,skip0),1))
        return dict(center_logits=self.center_head(x)[:,0],
                    log_size_logits=self.scale_head(x)[:,0])


def gt_box_and_center(gt):
    m=np.asarray(gt,dtype=bool)
    if m.ndim!=2:raise ValueError("GT must be HxW")
    ys,xs=np.nonzero(m)
    if not len(xs):raise ValueError("Empty train/val GT")
    h,w=m.shape
    x0,x1=int(xs.min()),int(xs.max())+1
    y0,y1=int(ys.min()),int(ys.max())+1
    cx=(x0+x1)/2/w
    cy=(y0+y1)/2/h
    return cx,cy,(x0,y0,x1,y1)


def roi_targets(gt,context=2.0,min_side=160,grid=ROI_GRID,device="cpu"):
    mask=np.asarray(gt,dtype=bool)
    h,w=mask.shape
    cx,cy,(x0,y0,x1,y1)=gt_box_and_center(mask)
    gx=torch.arange(grid,dtype=torch.float32,device=device)
    gy=torch.arange(grid,dtype=torch.float32,device=device)
    yy,xx=torch.meshgrid(gy,gx,indexing="ij")
    xc=torch.tensor(cx*grid-.5,dtype=torch.float32,device=device)
    yc=torch.tensor(cy*grid-.5,dtype=torch.float32,device=device)
    sigma=max(1.5, min(5.,.12*math.sqrt(((x1-x0)/w)*((y1-y0)/h))*grid))
    target=torch.exp(-((xx-xc)**2+(yy-yc)**2)/(2*sigma*sigma))
    target=target/target.sum().clamp_min(1e-10)
    side=max(int(min_side),int(math.ceil(context*max(x1-x0,y1-y0))))
    side=min(side,min(h,w))
    side_ratio=float(side)/min(h,w)
    min_ratio=min(1.,float(min_side)/min(h,w))
    # Convert physical side ratio into sigmoid head supervision.
    unit=(side_ratio-min_ratio)/max(1e-6,(1.-min_ratio))
    return dict(heatmap=target,center_xy=(xc,yc),side_ratio=side_ratio,
                side_unit=float(np.clip(unit,0.,1.)))


def roi_loss(pred,targets,weights=(1.,2.)):
    """Soft heatmap KL plus ROI side at GT center, fully differentiable."""
    heat=pred["center_logits"]
    size=pred["log_size_logits"]
    if len(targets)!=heat.shape[0] or heat.shape[1:]!=(ROI_GRID,ROI_GRID):
        raise ValueError("Bad ROI batch shapes")
    t=torch.stack([v["heatmap"] for v in targets]).to(heat.device)
    # KL has stable gradient even for very small target objects.
    center_loss=F.kl_div(F.log_softmax(heat.flatten(1),dim=1),
                         t.flatten(1),reduction="batchmean")
    sides=[]
    for j,target in enumerate(targets):
        x,y=target["center_xy"]
        xy=torch.tensor([float(x),float(y)],device=heat.device)
        norm=xy/max(1.,ROI_GRID-1.)*2.-1.
        grid=norm.reshape(1,1,1,2)
        raw=F.grid_sample(size[j:j+1,None],grid,
                          mode="bilinear",align_corners=True)[0,0,0,0]
        value=raw.sigmoid()
        gt_unit=torch.tensor(target["side_unit"],device=heat.device)
        sides.append(F.smooth_l1_loss(value,gt_unit))
    side_loss=torch.stack(sides).mean()
    return weights[0]*center_loss+weights[1]*side_loss,dict(
        center=float(center_loss.detach()),side=float(side_loss.detach()))


def _crop(cx,cy,side,h,w):
    side=int(np.clip(round(side),1,min(h,w)))
    left=int(np.clip(round(cx-side/2),0,w-side))
    top=int(np.clip(round(cy-side/2),0,h-side))
    return left,top,left+side,top+side


@torch.no_grad()
def predict_roi(pred,image_shape,min_side=160):
    """Return GT-free square source-image ROI and score for one sample."""
    h,w=image_shape
    heat=pred["center_logits"]
    sizes=pred["log_size_logits"]
    if heat.ndim==3:
        if len(heat)!=1:raise ValueError("Pass one sample")
        heat=heat[0];sizes=sizes[0]
    if heat.shape!=(ROI_GRID,ROI_GRID):raise ValueError("Bad ROI heatmap resolution")
    z=heat.reshape(-1)
    pos=int(z.argmax())
    ry,rx=divmod(pos,ROI_GRID)
    cx=(rx+.5)/ROI_GRID*w
    cy=(ry+.5)/ROI_GRID*h
    min_ratio=min(1.,float(min_side)/min(h,w))
    frac=float(torch.sigmoid(sizes[ry,rx]).clamp(0,1))
    ratio=min_ratio+(1-min_ratio)*frac
    box=_crop(cx,cy,ratio*min(h,w),h,w)
    confidence=float(torch.softmax(z,dim=0)[pos])
    return box,confidence


def roi_coverage(box,gt):
    if box is None:return dict(recall=0.,area=0.,center=0.)
    h,w=gt.shape
    x0,y0,x1,y1=box
    if not(0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError("Invalid ROI box")
    gt=np.asarray(gt,bool)
    recall=float(gt[y0:y1,x0:x1].sum()/max(1,int(gt.sum())))
    cx,cy,_=gt_box_and_center(gt)
    center=float(x0<=cx*w<x1 and y0<=cy*h<y1)
    area=float((x1-x0)*(y1-y0)/(h*w))
    return dict(recall=recall,area=area,center=center)


def prepare_roi_inputs(global_record):
    """Frozen 256px RGB + soft global probability; returns CPU batch tensors."""
    from frac.stage1.data import decode_prob
    rgb=global_record["rgb_thumb"].float().div(255)[None]
    if "roi_prob_thumb" in global_record:
        prob=global_record["roi_prob_thumb"].float()[None,None]
    else:
        prob=torch.from_numpy(decode_prob(global_record["global_probability"]))[None,None]
        prob=F.interpolate(prob,size=(RGB_GRID,RGB_GRID),
                           mode="bilinear",align_corners=False)
    tokens=global_record["seg_tokens"].float()
    if tokens.ndim!=2:raise ValueError("Expected [N,D] SEG tokens")
    seg=tokens.mean(0) if len(tokens) else torch.zeros(
        int(global_record["seg_dim"]),dtype=torch.float32)
    return rgb,prob,seg[None]


class LearnedFusionHead(nn.Module):
    """Adaptive candidate weighting and acceptance gating.
    """
    def __init__(self,seg_dim=256):
        super().__init__()
        self.model_args=dict(seg_dim=int(seg_dim))
        # RGB3 + global1 + local candidates3 + average disagreement1 + xy2
        self.c1=nn.Sequential(_conv(10,32),_conv(32,32))
        self.c2=nn.Sequential(_conv(32,64,stride=2),_conv(64,64))
        self.seg_film=nn.Sequential(nn.LayerNorm(seg_dim*2),
                                    nn.Linear(seg_dim*2,128),nn.Tanh())
        self.c3=nn.Sequential(_conv(64,64),_conv(64,64))
        self.c4=nn.Sequential(_conv(64+32,32),_conv(32,32))
        self.semantic_head=nn.Conv2d(32,3,1)
        self.accept_head=nn.Conv2d(32,1,1)
        self.gate_head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),
                                     nn.Linear(64,32),nn.SiLU(),nn.Linear(32,1))
        # Initialize the sample gate bias.
        nn.init.constant_(self.gate_head[-1].bias,-2.)

    def forward(self,rgb,global_prob,local_probs,global_seg,local_seg):
        b=len(rgb)
        if rgb.shape!=(b,3,FUSION_GRID,FUSION_GRID):
            raise ValueError("A-L2 RGB shape mismatch")
        if global_prob.shape!=(b,1,FUSION_GRID,FUSION_GRID):
            raise ValueError("A-L2 M0 crop shape mismatch")
        if local_probs.shape!=(b,3,FUSION_GRID,FUSION_GRID):
            raise ValueError("A-L2 requires 3 local semantic probability candidates")
        dim=self.model_args["seg_dim"]
        if global_seg.shape!=(b,dim) or local_seg.shape!=(b,dim):
            raise ValueError("A-L2 global/local SEG vectors mismatch")
        coord=torch.linspace(-1,1,FUSION_GRID,device=rgb.device)
        yy,xx=torch.meshgrid(coord,coord,indexing="ij")
        pos=torch.stack((xx,yy),0)[None].expand(b,-1,-1,-1)
        x=torch.cat((rgb,global_prob,local_probs,
                     (local_probs-global_prob).abs().mean(1,keepdim=True),pos),1)
        skip=self.c1(x)
        down=self.c2(skip)
        gamma,beta=self.seg_film(torch.cat((global_seg,local_seg),-1)).chunk(2,-1)
        down=self.c3(down*(1+gamma[:,:,None,None])+beta[:,:,None,None])
        sample_gate=self.gate_head(down)
        hi=F.interpolate(down,size=(FUSION_GRID,FUSION_GRID),
                         mode="bilinear",align_corners=False)
        hi=self.c4(torch.cat((hi,skip),1))
        semantic_weights=self.semantic_head(hi).softmax(dim=1)
        ensemble=(semantic_weights*local_probs).sum(dim=1,keepdim=True)
        acceptance=self.accept_head(hi).sigmoid()*sample_gate.sigmoid()[:,:,None,None]
        final=global_prob+acceptance*(ensemble-global_prob)
        return dict(prob=final.clamp(0,1),weight=acceptance,
                    semantic_weights=semantic_weights,ensemble=ensemble,
                    gate_logit=sample_gate[:,0],
                    gate=sample_gate[:,0].sigmoid())


def _segment_vector(rec,key):
    x=rec[key].float()
    if x.ndim!=2:raise ValueError(f"Expected 2D SEG tokens: {key}")
    dim=int(rec["seg_dim"])
    return x.mean(0) if len(x) else torch.zeros(dim,dtype=torch.float32)


def prepare_fusion_inputs(global_rec,local_rec,source_rgb=None):
    from frac.stage1.data import decode_prob
    from frac.stage1.semantic import LOCAL_KEYS
    box=local_rec.get("box")
    if box is None:raise RuntimeError("A-L2 requires a predicted ROI")
    x0,y0,x1,y1=map(int,box)
    h,w=global_rec["image_shape"]
    if not(0<=x0<x1<=w and 0<=y0<y1<=h):
        raise RuntimeError("Bad A-L2 crop coordinates")
    if not local_rec.get("has_local"):
        raise RuntimeError("A-L2 local probabilities unavailable")
    blobs=local_rec["local_probabilities"]
    if set(blobs)!=set(LOCAL_KEYS):
        raise RuntimeError("A-L2 local candidates incomplete")
    base=decode_prob(global_rec["global_probability"])[y0:y1,x0:x1]
    candidates=[decode_prob(blobs[key]) for key in LOCAL_KEYS]
    if any(x.shape!=base.shape for x in candidates):
        raise RuntimeError("A-L2 local ROI size differs from global crop")
    if source_rgb is None:
        from PIL import Image
        with Image.open(global_rec["image"]) as im:
            source_rgb=im.convert("RGB")
    from PIL import Image
    rgb=np.asarray(source_rgb.crop(tuple(box)).resize(
        (FUSION_GRID,FUSION_GRID),Image.Resampling.BILINEAR),
        dtype=np.float32)
    t_rgb=torch.from_numpy(rgb.transpose(2,0,1).copy())[None]/255.
    def shrink(a):
        return F.interpolate(torch.from_numpy(np.ascontiguousarray(a))[None,None],
            size=(FUSION_GRID,FUSION_GRID),mode="bilinear",align_corners=False)
    t_global=shrink(base)
    t_local=torch.cat([shrink(v) for v in candidates],dim=1)
    gseg=_segment_vector(global_rec,"seg_tokens")[None]
    lseg=_segment_vector({**local_rec,"seg_dim":global_rec["seg_dim"]},
                          "local_seg_tokens")[None]
    return t_rgb,t_global,t_local,gseg,lseg


@torch.no_grad()
def fuse_original(model,global_rec,local_rec,device):
    from frac.stage1.data import decode_prob
    from frac.stage1.semantic import LOCAL_KEYS
    base=decode_prob(global_rec["global_probability"])
    if not local_rec.get("has_local"):
        return base
    rgb,g,loc,global_seg,local_seg=prepare_fusion_inputs(global_rec,local_rec)
    result=model(rgb.to(device),g.to(device),loc.to(device),
                 global_seg.to(device),local_seg.to(device))
    x0,y0,x1,y1=map(int,local_rec["box"])
    size=(y1-y0,x1-x0)
    acceptance=F.interpolate(result["weight"],size=size,
                             mode="bilinear",align_corners=False)[0,0].cpu().numpy()
    soft=F.interpolate(result["semantic_weights"],size=size,
                       mode="bilinear",align_corners=False)[0].cpu().numpy()
    local_probs=np.stack([decode_prob(local_rec["local_probabilities"][k])
                          for k in LOCAL_KEYS],axis=0)
    ensemble=(soft*local_probs).sum(axis=0)
    result_full=base.copy()
    patch=base[y0:y1,x0:x1]
    result_full[y0:y1,x0:x1]=np.clip(
        patch+acceptance*(ensemble-patch),0,1)
    # By construction, every pixel outside the predicted ROI remains M0.
    return result_full
