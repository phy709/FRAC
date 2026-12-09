from __future__ import annotations
import numpy as np
import torch
from frac.backbone import global_forward,local_sam_forward,PROMPT_SUFFIX


def align_tokens(global_tokens,local_tokens):
    if global_tokens.ndim!=2 or local_tokens.ndim!=2:
        raise ValueError("Expected [N,seg_dim] SEG features")
    if global_tokens.shape[-1]!=local_tokens.shape[-1]:
        raise ValueError("Global/local grounding projection mismatch")
    if not len(global_tokens):
        return local_tokens
    if not len(local_tokens):
        return global_tokens
    g=global_tokens.mean(0,keepdim=True).float()
    l=local_tokens.mean(0,keepdim=True).float().to(g.device)
    if not torch.isfinite(g).all() or not torch.isfinite(l).all():
        raise FloatingPointError("Nonfinite global/local SEG embedding")
    norm_g=g.norm(dim=-1,keepdim=True).clamp_min(1e-6)
    norm_l=l.norm(dim=-1,keepdim=True).clamp_min(1e-6)
    return (g/norm_g+l/norm_l).div(2).div(
        (g/norm_g+l/norm_l).norm(dim=-1,keepdim=True).clamp_min(1e-6)
        ).mul((norm_g+norm_l)/2).to(global_tokens.dtype)


def dual_semantic_crop(model,processor,crop,query,global_tokens,torch_module=torch):
    with torch_module.inference_mode():
        local_qwen_prob,local_tokens,local_text=global_forward(
            model,processor,crop,query+PROMPT_SUFFIX,torch_module)
    if not len(global_tokens) and not len(local_tokens):
        empty=np.zeros((crop.height,crop.width),dtype=np.float32)
        return dict(local_qwen=empty,global_seg=empty,dual_seg=empty),local_tokens,local_text
    combined=align_tokens(global_tokens,local_tokens)
    with torch_module.inference_mode():
        global_for_decoder=global_tokens.to(
            device=model.device,dtype=model.torch_dtype)
        mixed_for_decoder=combined.to(
            device=model.device,dtype=model.torch_dtype)
        global_seg_prob=(local_sam_forward(model,crop,global_for_decoder,torch_module)
                         if len(global_for_decoder) else local_qwen_prob.copy())
        mixed_prob=(local_sam_forward(model,crop,mixed_for_decoder,torch_module)
                    if len(mixed_for_decoder) else local_qwen_prob.copy())
    return dict(local_qwen=np.asarray(local_qwen_prob,dtype=np.float32),
                global_seg=np.asarray(global_seg_prob,dtype=np.float32),
                dual_seg=np.asarray(mixed_prob,dtype=np.float32)),local_tokens,local_text


LOCAL_KEYS=("local_qwen","global_seg","dual_seg")
