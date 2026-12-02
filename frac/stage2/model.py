"""Relation-aware signed logit correction."""
import torch
from torch import nn
from torch.nn import functional as F
from frac.stage2.layers import conv
from frac.stage2.native import interp

BASE = dict(alpha=2.5, gain=.05, width=48, grid=192, lr=1e-4,
            wd=.01, bce=.2, protect=.15, edge=.025)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        w = BASE["width"]
        self.stem = nn.Sequential(conv(19,w),conv(w,w))
        self.down = nn.Sequential(conv(w,2*w,2),conv(2*w,2*w))
        self.film = nn.Sequential(nn.LayerNorm(512),nn.Linear(512,4*w),nn.Tanh())
        self.mid = nn.Sequential(conv(2*w,2*w),conv(2*w,2*w))
        self.up = nn.Sequential(conv(3*w,w),conv(w,w))
        self.signed = nn.Conv2d(w,1,1)
        self.signed_gate = nn.Conv2d(w,1,1)
        nn.init.constant_(self.signed_gate.bias,-1.)
        self.boundary = nn.Conv2d(w,1,1)
        self.sample = nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),
                                    nn.Linear(2*w,w),nn.SiLU(),nn.Linear(w,1))
        nn.init.constant_(self.sample[-1].bias,-1.)
        self.signed_gain = nn.Parameter(torch.tensor(BASE["gain"]))
        nn.init.zeros_(self.signed.weight)
        nn.init.zeros_(self.signed.bias)

    @torch.no_grad()
    def project(self):
        self.signed_gain.clamp_(0.)


def predict(m,t):
    x=t['x'];h,w=x.shape[-2:];b=x.shape[0]
    assert h==w==BASE['grid']
    skip=m.stem(x)
    low=m.down(skip)
    gamma,beta=m.film(t['seg']).chunk(2,1)
    low=m.mid(low*(1.+gamma[:,:,None,None])+beta[:,:,None,None])
    high=m.up(torch.cat([F.interpolate(low,size=(h,w),mode='bilinear',align_corners=False),skip],1))
    a=t['a'];shape=a.shape[-2:]
    sg=m.sample(low).sigmoid().view(b,1,1,1)
    pg=m.signed_gate(high).sigmoid()
    gate=pg*sg*m.signed_gain.clamp_min(0.).tanh()
    out={'signed_delta':torch.tanh(m.signed(high)), 'boundary':m.boundary(high)}
    gate=gate*(.5+.5*torch.sigmoid(out['boundary']))
    out['signed_gate']=gate
    delta=BASE['alpha']*interp(gate,shape)*interp(out['signed_delta'],shape)
    correction=torch.sigmoid(t['logit']+delta)-a
    return out,a+torch.where(delta==0,correction-correction.detach(),correction)


def loss_for(out,p,t):
    prob=p.clamp(1e-6,1-1e-6);g=t['gt']
    iou=(t['io']+(prob*g).sum())/(t['uo']+(prob+g-prob*g).sum()).clamp_min(1)
    bce=F.binary_cross_entropy_with_logits(torch.logit(prob.float().clamp(1e-5,1-1e-5)),g.float())
    preserve=((prob-t['a']).abs()*t['protect']).sum()/t['protect_n']
    loss=(1-iou)+BASE['bce']*bce+BASE['protect']*preserve
    loss=loss+BASE['edge']*F.binary_cross_entropy_with_logits(out['boundary'],t['edge_target'])
    return loss
