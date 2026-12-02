import torch
from torch.nn import functional as F
from frac.stage2.layers import xy_grid
from frac.stage2.native import interp

@torch.no_grad()
def prepare(s,a,small,gate,valid):
 x0,y0,x1,y1=s['box'];gt=s['gt'];m=s['native_m0']>=.5
 gr=gt[y0:y1,x0:x1];mr=m[y0:y1,x0:x1]
 fi=(m&gt).sum();fu=(m|gt).sum();ri=(mr&gr).sum();ru=(mr|gr).sum()
 oi=fi-ri;ou=fu-ru;ng=gt.sum()
 if not valid:
  return {'id':str(s['id']),'valid':False,'fallback':torch.stack([fi,fu,ng])}
 b,n,h,w=s['candidates'].shape
 candidates=s['candidates'];rgb=s['rgb']
 edge=(small-F.avg_pool2d(small,3,1,1)).abs()
 diff=(candidates-small).abs();pair=candidates.unsqueeze(2)-candidates.unsqueeze(1)
 x=torch.cat([rgb,s['m0'],small,candidates,diff,edge,pair.sum(2)/2,pair.abs().mean((1,2)).unsqueeze(1),xy_grid(b,h,w,device=rgb.device,dtype=rgb.dtype),gate.view(b,1,1,1).expand(b,1,h,w)],1)
 g=gr.float()[None,None]
 protect=((a>=.5)==(g>=.5)).float()
 return {'id':str(s['id']),'valid':True,'x':x,'seg':torch.cat([s['global_seg'],s['local_seg']],1).float(),'a':a,'logit':torch.logit(a.clamp(1e-5,1.-1e-5)),'gt':g,'gr':gr,'io':fi.float()-ri.float(),'uo':fu.float()-ru.float(),'protect':protect,'protect_n':protect.sum().clamp_min(1),'edge_target':interp((g-F.avg_pool2d(g,3,1,1)).abs(),(192,192)),'oi':oi,'ou':ou,'ng':ng}

def metrics_tensor(t,p=None):
 if not t['valid']:return t['fallback']
 m=p[0,0]>=.5;gr=t['gr']
 return torch.stack([t['oi']+(m&gr).sum(),t['ou']+(m|gr).sum(),t['ng']])

def metric_rows(seq):
 if not seq:return []
 result=[]
 for ii,uu,ng in torch.stack(seq).cpu().tolist():
  np=uu+ii-ng
  result.append([ii/uu if uu else 1.,ii,uu,ng,np,np-ii,ng-ii])
 return result

def feature_tensor(s,a,gate):
    small=interp(a,(192,192))
    candidates=s["candidates"]
    rgb=s["rgb"]
    b,n,h,w=candidates.shape
    edge=(small-F.avg_pool2d(small,3,1,1)).abs()
    diff=(candidates-small).abs()
    pair=candidates.unsqueeze(2)-candidates.unsqueeze(1)
    return torch.cat([rgb,s["m0"],small,candidates,diff,edge,pair.sum(2)/2,pair.abs().mean((1,2)).unsqueeze(1),xy_grid(b,h,w,device=rgb.device,dtype=rgb.dtype),gate.view(b,1,1,1).expand(b,1,h,w)],1)
