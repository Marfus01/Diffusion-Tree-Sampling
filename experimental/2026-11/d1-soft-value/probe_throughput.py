"""Throughput probe on one GPU for the level-2/3 cost estimate (阶段 1 块 2–7 的单位成本).

Per model (CIFAR-10 google/ddpm-cifar10-32; ImageNet-256 OpenAI unconditional U-Net as loaded by
TFG), batch size and precision: denoiser forwards per second, VJPs J_eps^T v per second (the cost
of S_x(y) in 实验设定 §5.1), and plug-in gradients per second (forward, Tweedie x0, classifier
log p(y | x0), backward to x). Then the pool estimators (estimators.estimate_all) at the level's
dimension and pool size. Writes <out>/probe.json.

Usage (on a GPU node): python probe_throughput.py --out <dir> --tfg <TFG repo> --imagenet-ckpt <pt> --cifar-clf <bin>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import estimators as est

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]


def timed(fn, iters):
    """Median seconds per call after two warm-up calls; returns (seconds, peak GB)."""
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    ts = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    ts.sort()
    return ts[len(ts) // 2], torch.cuda.max_memory_allocated() / 1e9


def precision_ctx(name):
    torch.backends.cuda.matmul.allow_tf32 = name != 'fp32'
    torch.backends.cudnn.allow_tf32 = name != 'fp32'
    if name == 'fp16':
        return lambda: torch.autocast('cuda', dtype=torch.float16)
    return lambda: torch.autocast('cuda', enabled=False)


def probe_model(tag, eps_fn, classifier_logp, shape, batches, precisions, grad=True, abar=0.5, iters=5):
    """grad=False measures forwards only."""
    rows = []
    t = 500
    for prec in precisions:
        ctx = precision_ctx(prec)
        for b in batches:
            x = torch.randn(b, *shape, device='cuda')
            v = torch.randn_like(x)
            y = torch.zeros(b, dtype=torch.long, device='cuda')

            def fwd():
                with torch.no_grad(), ctx():
                    eps_fn(x, t)

            def vjp():
                xr = x.detach().requires_grad_(True)
                with ctx():
                    out = eps_fn(xr, t)
                torch.autograd.grad(out.float(), xr, v)

            def plug_in():
                xr = x.detach().requires_grad_(True)
                with ctx():
                    eps = eps_fn(xr, t)
                    x0 = (xr - (1 - abar) ** 0.5 * eps) / abar ** 0.5
                    lp = classifier_logp(x0.clamp(-1, 1), y)
                torch.autograd.grad(lp.float().sum(), xr)

            row = {'model': tag, 'precision': prec, 'batch': b}
            for name, fn in (('forward', fwd), ('vjp', vjp), ('plug_in', plug_in))[:3 if grad else 1]:
                try:
                    s, mem = timed(fn, iters)
                    row[f'{name}_per_s'] = b / s
                    row[f'{name}_peak_gb'] = mem
                except torch.cuda.OutOfMemoryError:
                    row[f'{name}_per_s'] = None
                    torch.cuda.empty_cache()
            rows.append(row)
            print(json.dumps(row), flush=True)
    return rows


def probe_pools(tag, d, n_per_pool, n_queries, abar=0.5, max_elems=(2 ** 24, 2 ** 27)):
    """estimate_all on random pools of the level's dimension, float32."""
    g = torch.Generator(device='cuda').manual_seed(0)
    zb = torch.randn(n_per_pool, d, device='cuda', generator=g)
    zt = torch.randn(n_per_pool, d, device='cuda', generator=g) + 0.1
    pools = est.Pools.build(zb, -zb[:, 0].abs(), zt, -zt[:, 0].abs())
    x = abar ** 0.5 * zb[:n_queries] + (1 - abar) ** 0.5 * torch.randn(n_queries, d, device='cuda', generator=g)
    rows = []
    for me in max_elems:
        orig = est.delta_variance.__defaults__
        est.delta_variance.__defaults__ = (me,)
        s, mem = timed(lambda: est.estimate_all(x, pools, abar), 3)
        est.delta_variance.__defaults__ = orig
        rows.append({'model': tag, 'd': d, 'n_per_pool': n_per_pool, 'n_queries': n_queries,
                     'delta_var_max_elems': me, 'queries_per_s': n_queries / s, 'peak_gb': mem})
        print(json.dumps(rows[-1]), flush=True)
    s, mem = timed(lambda: est.same_pool(est.kernel_logits(x, pools.z, abar, pools.z_sq)
                                         + pools.balance_log_prior(), pools.log_r, pools.z, abar), 3)
    rows.append({'model': tag, 'd': d, 'n_per_pool': n_per_pool, 'n_queries': n_queries,
                 'bar_mixture_only_queries_per_s': n_queries / s, 'peak_gb': mem})
    print(json.dumps(rows[-1]), flush=True)
    return rows


def cifar(clf_path):
    from diffusers import UNet2DModel
    sys.path.insert(0, str(REPO))
    from src.models.classifier import CIFARResNet18, load_cifar10_classifier
    unet = UNet2DModel.from_pretrained('google/ddpm-cifar10-32').cuda().eval().requires_grad_(False)
    clf = load_cifar10_classifier(CIFARResNet18.name, clf_path, device='cuda')

    def eps_fn(x, t):
        return unet(x, t).sample

    def logp(x0, y):
        return F.log_softmax(clf(x0), -1).gather(1, y[:, None])[:, 0]
    return eps_fn, logp


def imagenet(tfg, ckpt):
    sys.path.insert(0, str(tfg))
    from diffusion.unet.openai import create_model
    from transformers import ViTForImageClassification
    unet = create_model(image_size=256, num_channels=256, num_res_blocks=2, num_heads=4,
                        num_heads_upsample=-1, num_head_channels=64, attention_resolutions='32,16,8',
                        resblock_updown=True, learn_sigma=True)
    unet.load_state_dict(torch.load(ckpt, map_location='cpu'))
    # parameters stay trainable: the attention blocks always checkpoint, and the checkpoint's
    # backward differentiates with respect to them (as in TFG's own guidance gradients)
    unet = unet.cuda().eval()
    vit = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224').cuda().eval().requires_grad_(False)
    mean = torch.tensor([0.5, 0.5, 0.5], device='cuda')[:, None, None]
    std = torch.tensor([0.5, 0.5, 0.5], device='cuda')[:, None, None]

    def eps_fn(x, t):
        return unet(x, torch.full((x.shape[0],), t, device='cuda'))[:, :3]

    def logp(x0, y):
        img = F.interpolate((x0 + 1) / 2, size=224, mode='bilinear', align_corners=False)
        return F.log_softmax(vit(pixel_values=(img - mean) / std).logits, -1).gather(1, y[:, None])[:, 0]
    return eps_fn, logp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--imagenet-ckpt', required=True)
    ap.add_argument('--cifar-clf', required=True, help='pytorch_model.bin of edadaltocg/resnet18_cifar10')
    ap.add_argument('--models', default='cifar10,imagenet256')
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {'device': torch.cuda.get_device_name(0), 'torch': torch.__version__, 'rows': []}
    if 'cifar10' in args.models:
        eps_fn, logp = cifar(args.cifar_clf)
        res['rows'] += probe_model('cifar10', eps_fn, logp, (3, 32, 32), [256, 1024], ['tf32', 'fp16'])
        res['rows'] += probe_pools('cifar10', 3072, 10000, 256)
        del eps_fn, logp
        torch.cuda.empty_cache()
    if 'imagenet256' in args.models:
        # Backward through the 256x256 U-Net does not fit batch 16 in 80 GB; TFG's checkpointed
        # attention recomputes outside autocast, so fp16 is measured for forwards only.
        eps_fn, logp = imagenet(args.tfg, args.imagenet_ckpt)
        res['rows'] += probe_model('imagenet256', eps_fn, logp, (3, 256, 256), [32, 64], ['tf32', 'fp16'], grad=False)
        res['rows'] += probe_model('imagenet256', eps_fn, logp, (3, 256, 256), [2, 4, 8], ['tf32'])
        res['rows'] += probe_pools('imagenet256', 196608, 4096, 64)
    (out / 'probe.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
