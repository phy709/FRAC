"""Online inference at native resolution."""
import argparse
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from frac.backbone import global_forward,PROMPT_SUFFIX
from frac.stage1.data import rgb_thumb
from frac.stage1.model import LearnedROIHead,prepare_roi_inputs,predict_roi
from frac.stage1.semantic import dual_semantic_crop
from frac.stage2.native import interp,seg_tensor,move_sample,native_old_a1
from frac.stage2.features import feature_tensor
from frac.stage2.model import Net,predict
from frac.stage2.train import load_fusion

def quant(p):
    return np.rint(np.clip(np.asarray(p,np.float32),0,1)*65535).astype(np.uint16).astype(np.float32)/65535.

def load_models(hf,roi_path,fusion_path,residual_path,device):
    from transformers import AutoModel,AutoProcessor
    model=AutoModel.from_pretrained(hf,torch_dtype=torch.bfloat16,trust_remote_code=True,local_files_only=True,low_cpu_mem_usage=True).eval().to(device)
    if getattr(model,"pcs_query_corrector",None) is not None:raise ValueError("Expected pure Sa2VA-SAM3")
    processor=AutoProcessor.from_pretrained(hf,trust_remote_code=True,local_files_only=True)
    state=torch.load(roi_path,map_location="cpu",weights_only=False)
    roi=LearnedROIHead(**state["model_args"]).to(device).eval();roi.load_state_dict(state["model"],strict=True)
    old=load_fusion(fusion_path,device)
    state=torch.load(residual_path,map_location="cpu",weights_only=False)
    residual=Net().to(device).eval();residual.load_state_dict(state["model"],strict=True)
    return model,processor,roi,old,residual

@torch.inference_mode()
def segment(image,query,model,processor,roi,old,residual,device):
    image=image.convert("RGB");h,w=image.height,image.width
    raw,tokens,text=global_forward(model,processor,image,query+PROMPT_SUFFIX,torch)
    prob=quant(raw);m0=prob>=.5
    tokens=tokens.detach().float().cpu().half()
    glob={"rgb_thumb":rgb_thumb(image),"roi_prob_thumb":F.interpolate(torch.from_numpy(raw.copy())[None,None],size=(256,256),mode="bilinear",align_corners=False)[0,0].half(),"seg_tokens":tokens,"seg_dim":int(model.grounding_encoder.hidden_dim)}
    rgb,pr,sg=prepare_roi_inputs(glob)
    box,_=predict_roi(roi(rgb.to(device),pr.to(device),sg.to(device)),(h,w),roi.model_args["min_side"])
    x0,y0,x1,y1=map(int,box);box=(x0,y0,x1,y1);crop=image.crop(box)
    probs,ltok,_=dual_semantic_crop(model,processor,crop,query,tokens,torch)
    a1=m0.copy();final=m0.copy()
    if len(tokens) or len(ltok):
        nc=torch.from_numpy(np.stack([quant(probs[k]) for k in ("global_seg","local_qwen","dual_seg")]))[None]
        nm=torch.from_numpy(prob);base=nm[y0:y1,x0:x1][None,None]
        rgb=torch.from_numpy(np.asarray(crop.resize((192,192),Image.Resampling.BILINEAR),dtype=np.uint8).transpose(2,0,1).copy()).float().div(255.)[None]
        s={"box":box,"rgb":rgb,"m0":interp(base,(192,192)),"candidates":interp(nc,(192,192)),"native_m0":nm,"native_candidates":nc,"global_seg":seg_tensor(glob,"seg_tokens",glob["seg_dim"])[None],"local_seg":seg_tensor({"local_seg_tokens":ltok.detach().float().cpu().half()},"local_seg_tokens",glob["seg_dim"])[None]}
        s=move_sample(s,device);a,gate=native_old_a1(s,old)
        gate=gate.reshape(1,-1).mean(1)
        t={"x":feature_tensor(s,a,gate),"seg":torch.cat([s["global_seg"],s["local_seg"]],1).float(),"a":a,"logit":torch.logit(a.clamp(1e-5,1.-1e-5))}
        _,pred=predict(residual,t)
        a1[y0:y1,x0:x1]=a[0,0].cpu().numpy()>=.5
        final[y0:y1,x0:x1]=pred[0,0].cpu().numpy()>=.5
    return {"M0":m0,"A1":a1,"FRAC":final,"roi":box,"text":text}

def main():
    p=argparse.ArgumentParser()
    for k in ["hf-model","roi-checkpoint","fusion-checkpoint","residual-checkpoint","image","output"]:
        p.add_argument("--"+k,required=True,type=Path)
    p.add_argument("--query",required=True)
    a=p.parse_args()
    if torch.cuda.device_count()!=1:raise RuntimeError("Expose exactly one CUDA GPU")
    dev=torch.device("cuda:0")
    models=load_models(a.hf_model,a.roi_checkpoint,a.fusion_checkpoint,a.residual_checkpoint,dev)
    with Image.open(a.image) as image:result=segment(image,a.query,*models,dev)
    a.output.mkdir(parents=True,exist_ok=True)
    for k in ("M0","A1","FRAC"):Image.fromarray(result[k].astype(np.uint8)*255).save(a.output/(k+".png"))
    print("ROI",result["roi"],"prediction",result["text"])
if __name__=="__main__":main()
