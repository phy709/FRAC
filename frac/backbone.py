"""Frozen Sa2VA-SAM3 inference interface."""
from contextlib import AbstractContextManager
import numpy as np
PROMPT_SUFFIX = "\nPlease identify and segment the referred target. Return its segmentation mask."

class CaptureGlobal(AbstractContextManager):
    "Capture the same SEG embedding and SAM logits actually used by HF PVS."
    def __init__(self, model):
        self.model=model
        self.seg=[]
        self.logits=[]
        self.handle=None
        self.original=None

    def __enter__(self):
        self.handle=self.model.text_hidden_fcs.register_forward_hook(
            lambda _module,_inputs,out:self.seg.append(out.detach().clone()))
        self.original=self.model.grounding_encoder.language_embd_inference
        def wrapped(*args,**kwargs):
            out=self.original(*args,**kwargs)
            self.logits.append(out.detach().float().cpu())
            return out
        self.model.grounding_encoder.language_embd_inference=wrapped
        return self

    def __exit__(self,extype,exval,tb):
        self.model.grounding_encoder.language_embd_inference=self.original
        self.handle.remove()
        return False

def logits_to_prob(raw_logits, shape, torch):
    "Upsample logits first, then sigmoid, matching HF threshold convention."
    import torch.nn.functional as F
    h,w=shape
    probs=[]
    for logits in raw_logits:
        v=F.interpolate(logits.float(),size=(h,w),mode='bilinear',
                        align_corners=False).sigmoid()
        probs.append(v[:,0].amax(dim=0).cpu().numpy())
    return np.maximum.reduce(probs) if probs else np.zeros(shape,dtype=np.float32)

def global_forward(model, processor, image, prompt, torch):
    with torch.inference_mode():
        with CaptureGlobal(model) as capture:
            # B2 exports expose disable_pcs; the official/pure Sa2VA model
            # does not.  The latter is already PCS-free, so call it directly.
            try:
                result=model.predict_forward(image=image,text=prompt,processor=processor,
                                             disable_pcs=True)
            except TypeError as exc:
                if "disable_pcs" not in str(exc):
                    raise
                result=model.predict_forward(image=image,text=prompt,processor=processor)
    seg=capture.seg[-1] if capture.seg else torch.empty((0,model.grounding_encoder.hidden_dim))
    if seg.ndim!=2:
        raise ValueError('Unexpected SEG embedding shape '+repr(seg.shape))
    if len(capture.logits)!=len(seg):
        # In particular, no [SEG] -> neither tokens nor PVS masks.
        raise RuntimeError(f'SEG/logit mismatch {len(seg)} vs {len(capture.logits)}')
    prob=logits_to_prob(capture.logits,(image.height,image.width),torch)
    return prob,seg.detach(),result.get('prediction','')

def local_sam_forward(model, crop_image, seg, torch):
    "Run only SAM3 on the cropped source image; reuse full-scene SEG tokens."
    if not len(seg):
        return np.zeros((crop_image.height,crop_image.width),dtype=np.float32)
    encoder=model.grounding_encoder
    with torch.inference_mode():
        image=np.asarray(crop_image.convert('RGB'))
        resized=model.extra_image_processor.apply_image(image)
        pixel=torch.from_numpy(resized).permute(2,0,1).contiguous().to(model.torch_dtype)
        prepared=encoder.preprocess_image(pixel)
        batch=prepared.unsqueeze(0).to(dtype=model.torch_dtype)
        logits=[]
        for token in seg:
            # PVS tracker inference state is mutated by each decode.
            # Use a fresh state per [SEG] token to prevent cross-object pollution.
            state=encoder.get_sam2_embeddings(batch)
            res=encoder.language_embd_inference(state,[token.unsqueeze(0)])
            logits.append(res.detach().float().cpu())
            del state,res
    return logits_to_prob(logits,(crop_image.height,crop_image.width),torch)
