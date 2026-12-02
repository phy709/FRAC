"""CPU smoke test for the two-stage heads."""
import torch
from frac.stage1.model import LearnedFusionHead
from frac.stage1.model import LearnedROIHead
from frac.stage2.initialization import fresh
from frac.stage2.model import predict,loss_for
from frac.stage2.features import prepare,feature_tensor

def main():
    torch.set_num_threads(2)
    torch.manual_seed(42)
    rgb=torch.rand(1,3,192,192)
    m0=torch.rand(1,1,192,192)
    cand=torch.rand(1,3,192,192)
    gseg,lseg=torch.rand(1,256),torch.rand(1,256)
    model=LearnedFusionHead()
    o=model(rgb,m0,cand,gseg,lseg)
    assert o["prob"].shape==m0.shape
    anchor=torch.rand(1,1,40,35)
    s=dict(id="sample",box=(2,3,37,43),rgb=rgb,m0=m0,candidates=cand,global_seg=gseg,local_seg=lseg,native_m0=torch.rand(50,50),gt=torch.rand(50,50)>.5)
    gate=torch.rand(1)
    small=torch.nn.functional.interpolate(anchor,(192,192),mode="bilinear",align_corners=False)
    t=prepare(s,anchor,small,gate,True)
    assert torch.equal(t["x"],feature_tensor(s,anchor,gate))
    model=fresh("cpu")
    assert sum(p.numel() for p in model.parameters())==507717
    out,p=predict(model,t)
    assert torch.equal(p,anchor)
    loss=loss_for(out,p,t)
    loss.backward()
    assert torch.isfinite(loss) and model.signed.weight.grad.abs().sum()>0
    print("Smoke test passed")

if __name__=="__main__":main()
