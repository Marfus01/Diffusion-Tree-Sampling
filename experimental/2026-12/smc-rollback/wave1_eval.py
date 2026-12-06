"""Metrics of a wave-1 evaluation set (实验计划 §4): 1000 equal-weight samples (multinomial draws, duplicates kept).

References, built once per run directory (build_refs) and loaded by every worker:
  real   the 5000 CIFAR-10 training images of the class: Inception-2048 mean and covariance (np.cov) for FID, CLIP
         ViT-L/14-336 embeddings for CMMD (as metrics_real.py);
  pi*_0  5000 draws by v ∝ p(c | x) from the R1 base pool, the same draws as metrics_eval.py (rng [0, c]): Inception
         features for KID, CLIP embeddings for CMMD; E_{pi*_0}[lambda log p] over all 8 shards.
Metrics of a set: FID and CMMD to the real images and the held-out ConvNeXt accuracy (main); KID (unbiased, cubic
kernel, x 10^3) and CMMD (x 10^3) to pi*_0 (method comparison); reward deviation E[lambda log p(c | x_0)] -
E_{pi*_0}[.] from the stored float potentials, guide-classifier accuracy and mean log p on the uint8 images, distinct
samples, CLIP diversity (eval_cifar.clip_diversity).
FID uses tr sqrt(S_r S) = tr sqrt(S_r^{1/2} S S_r^{1/2}) with a float64 symmetric eigendecomposition on the GPU, equal
to pytorch_fid's scipy sqrtm for positive semidefinite covariances.
Feature extractors run with TF32 matmuls off (as metrics_eval.py); the sampler's TF32 setting is restored afterwards.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import rollback_diag  # noqa: F401  (puts d1-soft-value on sys.path)
from image_models import REPO, Classifier
from metrics_eval import N_REF, kid, to_u8

sys.path.insert(0, str(REPO))


def class_images(root, c, train):
    import torchvision
    ds = torchvision.datasets.CIFAR10(root=root, train=train, download=False)
    return torch.from_numpy(ds.data[np.asarray(ds.targets) == c]).permute(0, 3, 1, 2).contiguous()


def psd_sqrt(cov):
    ev, U = torch.linalg.eigh(torch.as_tensor(cov, dtype=torch.float64, device='cuda'))
    return (U * ev.clamp(min=0).sqrt()) @ U.T


def gauss_k(a, b, sigma=10.0):
    """The CMMD kernel of eval_cifar.cmmd."""
    gamma = 1.0 / (2 * sigma ** 2)
    return torch.exp(-gamma * ((a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * a @ b.T))


def cmmd_yy(x, y, kyy_mean, scale=1000.0):
    """eval_cifar.cmmd on y's device, with the reference term mean k(y, y) given: it is fixed per reference set and,
    for 5000 references and 1000 samples, costs four times the two sample terms."""
    x = x.to(y.device)
    return float(scale * (gauss_k(x, x).mean() + kyy_mean - 2 * gauss_k(x, y).mean()))


def fid_eigh(mu_r, sqrt_r, tr_r, f):
    mu = f.mean(0)
    cov = torch.as_tensor(np.cov(f, rowvar=False), dtype=torch.float64, device='cuda')
    ev = torch.linalg.eigvalsh(sqrt_r @ cov @ sqrt_r).clamp(min=0)
    return float(((mu - mu_r) ** 2).sum() + tr_r + torch.trace(cov) - 2 * ev.sqrt().sum())


class Evaluator:
    def __init__(self, args, dev='cuda'):
        from eval.eval_cifar import clip_diversity, clip_embeddings, inception_features, processed_batches
        from pytorch_fid.inception import InceptionV3
        from transformers import CLIPModel, CLIPProcessor, ConvNextForImageClassification, ConvNextImageProcessor
        self.f = dict(clip_diversity=clip_diversity, clip_embeddings=clip_embeddings,
                      inception_features=inception_features, processed_batches=processed_batches)
        self.dev = dev
        self.inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
        self.held_proc = ConvNextImageProcessor.from_pretrained(args.heldout_model)
        self.held = ConvNextForImageClassification.from_pretrained(args.heldout_model).to(dev).eval()
        self.clip = CLIPModel.from_pretrained(args.clip_model).to(dev).eval()
        self.clip_proc = CLIPProcessor.from_pretrained(args.clip_model)
        self.clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)
        self.refs = {}

    def flags(self, matmul):
        old = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = matmul
        return old

    def feats(self, imgs):
        return self.f['inception_features'](imgs, self.inception, self.dev)

    def clip_e(self, imgs):
        return self.f['clip_embeddings'](imgs, self.clip, self.clip_proc, self.dev)

    @torch.no_grad()
    def held_pred(self, imgs):
        return torch.cat([self.held(pixel_values=px.to(self.dev)).logits.argmax(-1).cpu()
                          for px in self.f['processed_batches'](imgs, self.held_proc)])

    @torch.no_grad()
    def guide_logp(self, imgs):
        x = imgs.float() / 127.5 - 1
        return torch.cat([self.clf.logp(x[b:b + 1280].to(self.dev)).cpu() for b in range(0, len(x), 1280)]).double()

    def build_refs(self, run_root, data_path, classes):
        old = self.flags(False)
        r1 = [f'{run_root}/l2/base_s201_shard{q}.pt' for q in range(5)]
        r2 = [f'{run_root}/l2/base_s{101 + q}_shard0.pt' for q in range(3)]
        parts = [torch.load(p, map_location='cpu') for p in r1 + r2]
        z_all = torch.cat([q['z'] for q in parts])
        logp_all = torch.cat([q['logp'] for q in parts]).double()
        n1 = sum(q['z'].shape[0] for q in parts[:5])
        out = {}
        for c in classes:
            lr = logp_all[:, c]
            v_all = torch.softmax(lr, 0).numpy()
            v1 = torch.softmax(lr[:n1], 0).numpy()
            ref_idx = np.random.default_rng([0, c]).choice(n1, N_REF, replace=True, p=v1)
            u, inv = np.unique(ref_idx, return_inverse=True)
            imgs_u = to_u8(z_all[torch.as_tensor(u)])
            train = class_images(data_path, c, True)
            ft = self.feats(train)
            mu_r, cov_r = ft.mean(0), np.cov(ft, rowvar=False)
            out[c] = {'pi_feat': self.feats(imgs_u)[inv], 'pi_clip': self.clip_e(imgs_u)[inv],
                      'pi_log_r': float((v_all * lr.numpy()).sum()),
                      'real_mu': mu_r, 'real_cov': cov_r, 'real_clip': self.clip_e(train), 'n_real': len(train)}
            print(json.dumps({'refs_class': c, 'pi_unique': int(len(u)), 'pi_log_r': out[c]['pi_log_r']}), flush=True)
        self.flags(old)
        return out

    def load_refs(self, refs):
        for c, r in refs.items():
            self.refs[c] = dict(r, real_sqrt=psd_sqrt(r['real_cov']), real_tr=float(np.trace(r['real_cov'])),
                                real_clip_d=r['real_clip'].to(self.dev), pi_clip_d=r['pi_clip'].to(self.dev))
            for k in ('real', 'pi'):
                y = self.refs[c][f'{k}_clip_d']
                self.refs[c][f'{k}_kyy'] = gauss_k(y, y).mean()

    def atom_outputs(self, imgs):
        """Per-atom Inception features, CLIP embeddings, held-out predictions and guide log p(. | x) of uint8 atoms
        [A, 3, 32, 32]; a set's metrics index them by its draws, so several draw vectors over the same atoms share them."""
        old = self.flags(False)
        out = {'f': self.feats(imgs), 'e': self.clip_e(imgs), 'h': self.held_pred(imgs), 'lp': self.guide_logp(imgs)}
        self.flags(old)
        return out

    def set_metrics(self, c, atom, inv, lr_atoms, check_scipy=False):
        """atom: atom_outputs of the atoms; inv [n] the draws as atom indices; lr_atoms [A] float64."""
        old = self.flags(False)
        ref = self.refs[c]
        inv = torch.as_tensor(inv, dtype=torch.long)
        f, e = atom['f'][inv.numpy()], atom['e'][inv]
        h, lp = atom['h'][inv], atom['lp'][inv]
        out = {'fid_real': fid_eigh(ref['real_mu'], ref['real_sqrt'], ref['real_tr'], f),
               'cmmd_real': cmmd_yy(e, ref['real_clip_d'], ref['real_kyy']),
               'held_acc': float((h == c).double().mean()),
               'kid_pi': kid(f, ref['pi_feat']), 'cmmd_pi': cmmd_yy(e, ref['pi_clip_d'], ref['pi_kyy']),
               'log_r_dev': float(torch.as_tensor(lr_atoms)[inv].mean()) - ref['pi_log_r'],
               'guide_acc': float((lp.argmax(-1) == c).double().mean()), 'mean_log_p': float(lp[:, c].mean()),
               'distinct': int(inv.unique().numel()), 'clip_div': self.f['clip_diversity'](e)}
        if check_scipy:
            from pytorch_fid.fid_score import calculate_frechet_distance as fd
            out['fid_real_scipy'] = float(fd(ref['real_mu'], ref['real_cov'], f.mean(0), np.cov(f, rowvar=False)))
        self.flags(old)
        return out

    def __call__(self, c, imgs, inv, lr_atoms, check_scipy=False):
        """imgs: uint8 [A, 3, 32, 32] atoms; inv [1000] the draws as atom indices; lr_atoms [A] float64."""
        return self.set_metrics(c, self.atom_outputs(imgs), inv, lr_atoms, check_scipy)
