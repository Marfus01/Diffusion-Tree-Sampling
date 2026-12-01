"""Base chains and rewards of levels 2 and 3 (实验设定 §1): TFG's OpenAI U-Nets with TFG's sampler.

The base chain is TFG's DDIM update with eta = 1 and clipped x0 (methods/base.py of TFG,
`_predict_x_prev_from_zero`): with x0c = clamp(x0_hat, -1, 1) and eps' = (x - sqrt(a) x0c) / sqrt(1 - a),

    p(x_prev | x) = N(mu(x), sigma^2 I),  mu = sqrt(a_prev) x0c + sqrt(1 - a_prev - sigma^2) eps',
    sigma^2 = (1 - a_prev) / (1 - a) * (1 - a / a_prev),

on TFG's spaced timesteps of the 1000-step linear schedule; the last step (a_prev = 1) has sigma = 0.
The twisted proposal of 大纲 §1 shifts the mean by sigma^2 g. Images live in [-1, 1].
"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

UNET_ARGS = {
    'cifar10': dict(image_size=32, num_channels=128, num_res_blocks=3, num_heads=4, num_heads_upsample=-1,
                    num_head_channels=-1, attention_resolutions='16,8', resblock_updown=False, learn_sigma=False),
    'imagenet256': dict(image_size=256, num_channels=256, num_res_blocks=2, num_heads=4, num_heads_upsample=-1,
                        num_head_channels=64, attention_resolutions='32,16,8', resblock_updown=True, learn_sigma=True),
}
SHAPE = {'cifar10': (3, 32, 32), 'imagenet256': (3, 256, 256)}
NUM_CLASSES = {'cifar10': 10, 'imagenet256': 1000}


def use_tf32():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def tfg_timesteps(train_steps, inference_steps):
    """TFG's space_timesteps(train_steps, inference_steps), descending."""
    stride = (train_steps - 1) / (inference_steps - 1)
    return sorted({round(i * stride) for i in range(inference_steps)}, reverse=True)


class TFGDiffusion:
    """eps-model and sampler; step index i = 0 is the noisiest of the inference steps."""

    def __init__(self, model, ckpt, tfg_root, inference_steps, device='cuda'):
        sys.path.insert(0, str(tfg_root))
        from diffusion.unet.openai import create_model
        unet = create_model(**UNET_ARGS[model])
        unet.load_state_dict(torch.load(ckpt, map_location='cpu'))
        # parameters stay trainable: TFG's attention blocks always checkpoint, and the checkpoint's
        # backward differentiates with respect to them
        self.unet = unet.to(device).eval()
        self.learn_sigma = UNET_ARGS[model]['learn_sigma']
        self.model, self.shape, self.device = model, SHAPE[model], device
        self.ts = tfg_timesteps(1000, inference_steps)
        abar = np.cumprod(1 - np.linspace(1e-4, 0.02, 1000))
        self.abar = [float(abar[t]) for t in self.ts]
        self.abar_prev = self.abar[1:] + [1.0]
        self.n_steps = len(self.ts)

    @property
    def d(self):
        return int(np.prod(self.shape))

    def sigma(self, i):
        a, ap = self.abar[i], self.abar_prev[i]
        return math.sqrt(max((1 - ap) / (1 - a) * (1 - a / ap), 0.0))

    def eps(self, x, i):
        out = self.unet(x, torch.full((x.shape[0],), self.ts[i], device=x.device, dtype=torch.long))
        return out[:, :3] if self.learn_sigma else out

    def x0_hat(self, x, eps, i):
        """Unclipped Tweedie mean (x - sqrt(1 - a) eps) / sqrt(a)."""
        a = self.abar[i]
        return (x - math.sqrt(1 - a) * eps) / math.sqrt(a)

    def mean(self, x, i, eps=None):
        """(mu, eps, x0c) of the base transition at step i."""
        eps = self.eps(x, i) if eps is None else eps
        a, ap, s = self.abar[i], self.abar_prev[i], self.sigma(i)
        x0c = self.x0_hat(x, eps, i).clamp(-1, 1)
        eps_c = (x - math.sqrt(a) * x0c) / math.sqrt(1 - a)
        return math.sqrt(ap) * x0c + math.sqrt(max(1 - ap - s * s, 0.0)) * eps_c, eps, x0c

    def step(self, mu, i, generator, shift=None):
        """x_prev = mu + sigma^2 shift + sigma z."""
        s = self.sigma(i)
        if shift is not None:
            mu = mu + s * s * shift
        if s == 0:
            return mu
        return mu + s * torch.randn(mu.shape, generator=generator, device=mu.device, dtype=mu.dtype)

    def prior(self, n, generator):
        return torch.randn((n, *self.shape), generator=generator, device=self.device)


class Classifier:
    """log p(c | x0) for all classes, x0 in [-1, 1], [B, C]."""

    def __init__(self, model, kind, path=None, tfg_root=None, preprocess='unit', device='cuda'):
        self.device = device
        if kind == 'tfg_resnet':                       # TFG's CIFAR ResNet18, trained on [-1, 1] inputs
            sys.path.insert(0, str(tfg_root))
            spec = importlib.util.spec_from_file_location('tfg_resnet', Path(tfg_root) / 'tasks/networks/resnet.py')
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            net = mod.ResNet18(targets=0, guide_network=str(path))
            self.fn = lambda x: net._forward(x)
            self.net = net
        elif kind == 'edadaltocg':                     # 阶段 A 的 CIFAR ResNet-18
            sys.path.insert(0, str(REPO))
            from src.models.classifier import CIFARResNet18, load_cifar10_classifier
            self.net = load_cifar10_classifier(CIFARResNet18.name, str(path))
            self.fn = self.net
        else:                                          # HuggingFace image classifier (ViT-B/16, DeiT-S, ConvNeXt)
            from transformers import AutoImageProcessor, AutoModelForImageClassification
            proc = AutoImageProcessor.from_pretrained(kind)
            self.net = AutoModelForImageClassification.from_pretrained(kind)
            size = proc.size.get('height', proc.size.get('shortest_edge'))
            mean = torch.tensor(proc.image_mean).view(1, 3, 1, 1)
            std = torch.tensor(proc.image_std).view(1, 3, 1, 1)
            # 'tfg' normalises the [-1, 1] tensor as TFG's HuggingfaceClassifier does; 'unit' maps to [0, 1] first
            shift = (lambda x: x) if preprocess == 'tfg' else (lambda x: (x + 1) / 2)
            self.fn = lambda x: self.net(pixel_values=(F.interpolate(shift(x), size=(size, size), mode='bilinear',
                                                                     align_corners=False, antialias=True)
                                                       - mean.to(x.device)) / std.to(x.device)).logits
        self.net.to(device).eval().requires_grad_(False)

    def logp(self, x0):
        return F.log_softmax(self.fn(x0).float(), -1)
