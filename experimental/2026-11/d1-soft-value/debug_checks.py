"""GPU checks of the level-2/3 base chain against TFG and of S_x(y); prints one JSON line per check.

Usage: python debug_checks.py --model cifar10 --ckpt <pt> --tfg <TFG repo> --steps 50
"""
import argparse
import json
import math
import sys
from types import SimpleNamespace

import torch

from image_models import TFGDiffusion, tfg_timesteps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--steps', type=int, required=True)
    ap.add_argument('--batch', type=int, default=4)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    diff = TFGDiffusion(args.model, args.ckpt, args.tfg, args.steps)
    sys.path.insert(0, args.tfg)
    from diffusion.unet.openai import space_timesteps
    print(json.dumps({'check': 'timesteps', 'equal': tfg_timesteps(1000, args.steps) == space_timesteps(1000, args.steps)}))

    g = torch.Generator('cuda').manual_seed(0)
    i = args.steps // 5
    x = diff.prior(args.batch, g) * math.sqrt(1 - diff.abar[i]) + math.sqrt(diff.abar[i]) * \
        (2 * torch.rand((args.batch, *diff.shape), generator=g, device='cuda') - 1)
    z = torch.randn(x.shape, generator=g, device='cuda')
    with torch.no_grad():
        mu, eps, _ = diff.mean(x, i)
        ours = mu + diff.sigma(i) * z
    try:
        from methods.base import BaseGuidance
        dummy = SimpleNamespace(args=SimpleNamespace(clip_x0=True, clip_sample_range=1.0),
                                noise_fn=lambda v, s, **kw: v + s * z)
        dummy._predict_x_prev_from_eps = lambda *a, **k: BaseGuidance._predict_x_prev_from_eps(dummy, *a, **k)
        a, ap_ = torch.tensor(diff.abar[i], dtype=torch.float64), torch.tensor(diff.abar_prev[i], dtype=torch.float64)
        x0 = BaseGuidance._predict_x0(dummy, x, eps, a)
        theirs = BaseGuidance._predict_x_prev_from_zero(dummy, x, x0, a, ap_, 1.0, torch.tensor(diff.ts[i]))
        print(json.dumps({'check': 'tfg_step', 'max_abs_diff': (ours - theirs.float()).abs().max().item(),
                          'scale': ours.abs().max().item()}))
    except ImportError as e:
        print(json.dumps({'check': 'tfg_step', 'skipped': repr(e)}))

    # S_x(y) = J_mu^T (y - mu) / sigma^2: <S, u> against <(y - mu) / sigma^2, (mu(x + hu) - mu(x - hu)) / 2h>,
    # the directional derivative of log N(y; mu(x), sigma^2 I); contracted in float64, since summing
    # the d/2-sized log density in float32 loses the difference
    y = ours
    xr = x.detach().requires_grad_(True)
    mu_r, _, _ = diff.mean(xr, i)
    S = torch.autograd.grad(mu_r, xr, (y - mu_r.detach()) / diff.sigma(i) ** 2)[0]
    u = torch.randn(x.shape, generator=g, device='cuda')
    u /= u.flatten(1).norm(dim=1).view(-1, 1, 1, 1)

    r = ((y - mu) / diff.sigma(i) ** 2).double()
    for h in (1e-2, 1e-3):
        with torch.no_grad():
            jvp = (diff.mean(x + h * u, i)[0] - diff.mean(x - h * u, i)[0]).double() / (2 * h)
        fd = (r * jvp).flatten(1).sum(1)
        an = (S * u).flatten(1).sum(1)
        print(json.dumps({'check': 'S_vs_finite_difference', 'h': h, 'analytic': an.tolist(), 'fd': fd.tolist()}))


if __name__ == '__main__':
    main()
