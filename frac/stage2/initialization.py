"""Residual network initialization."""
import random
import numpy as np
import torch
from torch import nn
from frac.stage2.layers import conv

class _InitializationLayers(nn.Module):
    def __init__(
        self,
        seg_dim: int = 256,
        width: int = 48,
        n_experts: int = 3,
    ):
        super().__init__()

        # RGB3 + M0 1 + A1 1 + candidates3 + |candidate-A1|3 +
        # A1 edge1 + per-candidate signed conflict3 + absolute conflict1 +
        # XY2 + anchor gate1.
        self.stem = nn.Sequential(conv(19, width), conv(width, width))
        self.down = nn.Sequential(conv(width, width * 2, 2), conv(width * 2, width * 2))
        self.film = nn.Sequential(
            nn.LayerNorm(seg_dim * 2),
            nn.Linear(seg_dim * 2, width * 4),
            nn.Tanh(),
        )
        self.mid = nn.Sequential(conv(width * 2, width * 2), conv(width * 2, width * 2))
        self.up = nn.Sequential(conv(width * 3, width), conv(width, width))

        self.pref = nn.Conv2d(width, n_experts + 1, 1)
        self.adv = nn.Conv2d(width, n_experts + 1, 1)
        self.pixel_gate = nn.Conv2d(width, 1, 1)
        self.signed = nn.Conv2d(width, 1, 1)
        self.signed_gate = nn.Conv2d(width, 1, 1)
        self.boundary = nn.Conv2d(width, 1, 1)

        self.sample = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.risk = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(width * 2, width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )
        self.budget = nn.Sequential(
            nn.Conv2d(width, width // 2, 1),
            nn.SiLU(),
            nn.Conv2d(width // 2, 1, 1),
        )

        # Candidate relation tokens use global geometry and explicit A1/M0
        # disagreement. Pairwise spatial conflict is injected separately into
        # the convolutional decoder above.
        rel_dim = 32
        self.rel_input = nn.Sequential(
            nn.Linear(12, rel_dim),
            nn.LayerNorm(rel_dim),
            nn.SiLU(),
        )
        self.rel_seg = nn.Sequential(
            nn.LayerNorm(seg_dim * 2),
            nn.Linear(seg_dim * 2, rel_dim),
            nn.Tanh(),
        )
        self.rel_attn = nn.MultiheadAttention(rel_dim, 4, batch_first=True)
        self.rel_norm1 = nn.LayerNorm(rel_dim)
        self.rel_ffn = nn.Sequential(
            nn.Linear(rel_dim, rel_dim * 2),
            nn.SiLU(),
            nn.Linear(rel_dim * 2, rel_dim),
        )
        self.rel_norm2 = nn.LayerNorm(rel_dim)
        self.rel_action = nn.Linear(rel_dim, 1)
        self.rel_quality = nn.Linear(rel_dim, 1)
        self.rel_risk = nn.Linear(rel_dim, 1)

        # mix_gain and signed_gain are non-negative at decode time. mix_gain
        # starts exactly at zero; signed starts with zero output because the
        # signed convolution is zero initialized.
        self.mix_gain = nn.Parameter(torch.zeros(()))
        self.signed_gain = nn.Parameter(torch.tensor(0.05))
        nn.init.zeros_(self.signed.weight)
        nn.init.zeros_(self.signed.bias)
        nn.init.constant_(self.signed_gate.bias, -1.0)
        nn.init.constant_(self.pixel_gate.bias, -1.0)
        nn.init.constant_(self.sample[-1].bias, -1.0)
        nn.init.zeros_(self.rel_action.weight)
        nn.init.zeros_(self.rel_action.bias)
        nn.init.zeros_(self.rel_quality.weight)
        nn.init.zeros_(self.rel_quality.bias)
        nn.init.zeros_(self.rel_risk.weight)
        nn.init.zeros_(self.rel_risk.bias)


class _TokenLayers(nn.Module):
    """Token-wise initialization layers."""
    def __init__(self):
        super().__init__()
        self.fc1=nn.Linear(32,64)
        self.act=nn.SiLU()
        self.fc2=nn.Linear(64,32)
def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def _initialization_layers():
    m=_InitializationLayers()
    m.rel_attn=_TokenLayers()
    return m

def fresh(device,seed=42):
    from frac.stage2.model import Net
    seed_all(seed)
    # Preserve the parameter initialization sequence.
    _InitializationLayers()
    _initialization_layers()
    initial=_initialization_layers()
    state=torch.get_rng_state()
    model=Net().to(device)
    model.load_state_dict({n:initial.state_dict()[n] for n in model.state_dict()},strict=True)
    torch.set_rng_state(state)
    return model
