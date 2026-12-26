"""D03 local formaldehyde model. Inputs are batches in Å, ordered C O H H.

This molecule-specific near-equilibrium potential has no dissociation limit.
Load only the matching numerical checkpoint. No training or I/O at import.
"""
import numpy as np
import torch
from torch import nn


def internal(x):
    # Unit vectors from C to O, Ha, Hb.
    v = x[:, 1:] - x[:, :1]
    r = torch.linalg.vector_norm(v, dim=2)
    a, b, c = (v / r[:, :, None]).unbind(dim=1)
    ab, ac = (a*b).sum(1), (a*c).sum(1)
    volume = (a*torch.linalg.cross(b, c)).sum(1)
    return torch.column_stack((r, ab, ac, volume))


class LocalWell(nn.Module):
    def __init__(self, reference):
        super().__init__()
        self.register_buffer("origin", internal(reference[None]))
        self.register_buffer("scale", reference.new_tensor([.1, .1, .1, .2, .2, .3]))
        self.hidden = nn.Linear(6, 24)
        self.readout = nn.Linear(24, 8, bias=False)

    def forward(self, x):
        s = (internal(x) - self.origin) / self.scale
        reflected = s * s.new_tensor([1., 1., 1., 1., 1., -1.])
        swapped = [0, 2, 1, 4, 3, 5]
        orbit = torch.stack((s, reflected, s[:, swapped], reflected[:, swapped]))
        h = torch.tanh(self.hidden(orbit)) - torch.tanh(self.hidden.bias)
        return self.readout(h).square().sum(-1).mean(0)


def load_well(path):
    """Restore D03-well.npz using float64 regardless of the default torch dtype."""
    with np.load(path, allow_pickle=False) as f:
        state = {key: torch.as_tensor(f[key], dtype=torch.float64) for key in f.files}
    # Reconstruct the planar reference from its symmetric internal coordinates.
    r, ch, _, cosine, _, _ = state["origin"][0].tolist()
    x, y = ch*cosine, ch*np.sqrt(1-cosine**2)
    reference = torch.tensor([[0., 0., 0.], [r, 0., 0.], [x, y, 0.], [x, -y, 0.]],
                             dtype=torch.float64)
    with torch.random.fork_rng(devices=[]):
        model = LocalWell(reference).double()
    if not all(torch.isfinite(t).all() for t in state.values()):
        raise ValueError("Nonfinite model parameter")
    torch.testing.assert_close(state["origin"], model.origin, atol=1.e-10, rtol=0)
    torch.testing.assert_close(state["scale"], model.scale)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False)


def energy_forces(model, xyz):
    """Return NumPy energies (kcal/mol relative to the minimum) and forces (kcal/mol/Å)."""
    r = np.asarray(xyz, dtype=float)
    if r.ndim != 3 or r.shape[1:] != (4, 3) or not len(r) or not np.isfinite(r).all():
        raise ValueError("Expected a finite (batch, 4, 3) array in C O H H order")
    if np.any(np.linalg.norm(r[:, 1:] - r[:, :1], axis=2) < 1.e-8):
        raise ValueError("Undefined unit vector from carbon")
    with torch.enable_grad():
        x = torch.tensor(r, dtype=torch.float64, requires_grad=True)
        u = model(x)
        grad, = torch.autograd.grad(u.sum(), x)
    return u.detach().numpy(), -grad.detach().numpy()
