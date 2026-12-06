"""Distribution metrics of schedule_diag.py endpoints against pi*_0, with the small-sample floors of each metric.

pi*_0 is represented by the 8 x 10^4 unguided base samples of the S1-run pools with weights v ∝ p(c | x) of the
guide classifier (lambda = 1), split by shard into
  R1  base_s201_shard0-4 (5 x 10^4)  the reference of FID_R1, KID and CMMD;
  R2  base_s101-103_shard0 (3 x 10^4)  independent draws for the floors.
FID_orig is the S1-smcpool reference (all 8 shards, downstream.target_reference), kept to compare with earlier
tables. FID_R1 uses the v-weighted Inception mean and covariance of R1; KID and CMMD use 5000 draws from R1 with
replacement by v (fixed seed), as the CMMD reference of stage A (jobs/stageA/m4_cmmd_pistar.py).
  KID   unbiased MMD^2 with the cubic polynomial kernel (x.y / 2048 + 1)^3 on Inception-2048 features, x 10^3.
  CMMD  eval/eval_cifar.cmmd: biased MMD^2, Gaussian kernel sigma = 10 on L2-normalised CLIP ViT-L/14-336 embeddings,
        x 10^3.
An endpoint set is K atoms with masses m = softmax(log_w), evaluated two ways:
  w  the weighted atoms: FID with the mass-weighted covariance divided by 1 - sum m^2; KID with the weighted
     U-statistic sum_{i != j} m_i m_j k / (1 - sum m^2); CMMD with the weighted V-statistic;
  s  1000 draws with replacement by m (fixed seed per file), then the equal-weight formulas.
Other columns: E_m[lambda log p(c | x)] - E_{pi*_0}[lambda log p(c | x)] (guide classifier, stored log p), the
m-weighted accuracies of the guide classifier and of the held-out ConvNeXt with their pi*_0 values (all 8
shards), the terminal ESS 1 / sum m^2, the distinct atoms among the 1000 draws, N_fam, and the CLIP diversity of
the 1000 draws (eval/eval_cifar.clip_diversity, the DTS definition).
Floors: n in {10, 50, 200, 1000} draws from R2 by v, 5 repetitions, the equal-weight FID_R1, KID and CMMD.
Usage: python metrics_eval.py --ends <dir> [<dir> ...] --run <S1-run root> <L2 classifier args> [--only <names>]
       [--runs-only] --out <json>
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch

import rollback_diag  # noqa: F401  (puts d1-soft-value on sys.path)
from image_models import REPO, Classifier

SIZES = (10, 50, 200, 1000)
N_REF, N_DRAW, REPS = 5000, 1000, 5


def to_u8(z):
    return ((z.float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)


def wstats(f, w, correct_cov):
    mu = (w[:, None] * f).sum(0)
    cov = ((f - mu) * w[:, None]).T @ (f - mu)
    return mu, cov / (1 - (w ** 2).sum()) if correct_cov else cov


def kid(x, y, wx=None):
    """Unbiased MMD^2 x 1e3 (cubic kernel); x optionally weighted by wx (sum 1), y equal weights."""
    x, y = torch.as_tensor(x).cuda(), torch.as_tensor(y).cuda()
    d = x.shape[1]
    k = lambda a, b: (a @ b.T / d + 1) ** 3
    kyy = k(y, y)
    m = y.shape[0]
    yy = (kyy.sum() - kyy.diag().sum()) / (m * (m - 1))
    kxx = k(x, x)
    if wx is None:
        n = x.shape[0]
        xx = (kxx.sum() - kxx.diag().sum()) / (n * (n - 1))
        xy = k(x, y).mean()
    else:
        w = torch.as_tensor(wx).cuda()
        xx = (w @ kxx @ w - (w * w * kxx.diag()).sum()) / (1 - (w * w).sum())
        xy = (w @ k(x, y)).mean()
    return float(1e3 * (xx + yy - 2 * xy))


def cmmd_w(x, y, w, sigma=10.0, scale=1000.0):
    """eval_cifar.cmmd with x weighted by w (V-statistic)."""
    g = 1.0 / (2 * sigma ** 2)
    k = lambda a, b: torch.exp(-g * ((a * a).sum(1)[:, None] + (b * b).sum(1)[None] - 2 * a @ b.T))
    w = torch.as_tensor(w, dtype=x.dtype)
    return float(scale * (w @ k(x, x) @ w + k(y, y).mean() - 2 * (w @ k(x, y)).mean()))


def main():
    sys.path.insert(0, str(REPO))
    from eval.eval_cifar import cmmd, clip_diversity, clip_embeddings, inception_features, processed_batches
    from pytorch_fid.fid_score import calculate_frechet_distance as fd
    from pytorch_fid.inception import InceptionV3
    from transformers import CLIPModel, CLIPProcessor, ConvNextForImageClassification, ConvNextImageProcessor
    ap = argparse.ArgumentParser()
    ap.add_argument('--ends', nargs='+', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--heldout-model', default='ahsanjavid/convnext-tiny-finetuned-cifar10')
    ap.add_argument('--clip-model', default='openai/clip-vit-large-patch14-336')
    ap.add_argument('--only', nargs='*', default=None, help='evaluate only these end_*.pt names')
    ap.add_argument('--runs-only', action='store_true', help='skip the floors and the held-out accuracy of pi*_0')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = 'cuda'
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    held_proc = ConvNextImageProcessor.from_pretrained(args.heldout_model)
    held = ConvNextForImageClassification.from_pretrained(args.heldout_model).to(dev).eval()
    clip = CLIPModel.from_pretrained(args.clip_model).to(dev).eval()
    clip_proc = CLIPProcessor.from_pretrained(args.clip_model)
    clf = Classifier(args.model, args.clf_kind, args.clf_path, args.tfg, args.preprocess, dev)

    @torch.no_grad()
    def held_pred(imgs):
        return torch.cat([held(pixel_values=px.to(dev)).logits.argmax(-1).cpu() for px in processed_batches(imgs, held_proc)])

    @torch.no_grad()
    def guide_logp(imgs):
        x = imgs.float() / 127.5 - 1
        return torch.cat([clf.logp(x[b:b + 1280].to(dev)).cpu() for b in range(0, len(x), 1280)]).double()

    r1 = [f'{args.run}/l2/base_s201_shard{q}.pt' for q in range(5)]
    r2 = [f'{args.run}/l2/base_s{101 + q}_shard0.pt' for q in range(3)]
    parts = [torch.load(p, map_location='cpu') for p in r1 + r2]
    imgs_all = to_u8(torch.cat([q['z'] for q in parts]))
    logp_all = torch.cat([q['logp'] for q in parts]).double()
    n1 = sum(q['z'].shape[0] for q in parts[:5])
    feat_all = inception_features(imgs_all, inception, dev)
    held_all = None if args.runs_only else held_pred(imgs_all)
    ends = sorted(f for d in args.ends for f in Path(d).glob('end_c*.pt') if args.only is None or f.name in args.only)
    out = {'reference': {}, 'floors': [], 'runs': []}
    for c in sorted({torch.load(f, map_location='cpu')['meta']['args']['target'] for f in ends}):
        lr = logp_all[:, c]
        v_all = torch.softmax(lr, 0).numpy()
        mu8, cov8 = wstats(feat_all, v_all, False)
        v1 = torch.softmax(lr[:n1], 0).numpy()
        v2 = torch.softmax(lr[n1:], 0).numpy()
        mu1, cov1 = wstats(feat_all[:n1], v1, False)
        rng = np.random.default_rng([0, c])
        ref_idx = rng.choice(n1, N_REF, replace=True, p=v1)
        ref_feat = feat_all[ref_idx]
        u, inv = np.unique(ref_idx, return_inverse=True)
        ref_clip = clip_embeddings(imgs_all[u], clip, clip_proc, dev)[inv]
        ref = {'class': c, 'ess_all': float(1 / (v_all ** 2).sum()), 'ess_r1': float(1 / (v1 ** 2).sum()),
               'ess_r2': float(1 / (v2 ** 2).sum()), 'log_r': float((v_all * lr.numpy()).sum()),
               'guide_acc': float((v_all * (logp_all.argmax(-1) == c).double().numpy()).sum()),
               'held_acc': None if held_all is None else float((v_all * (held_all == c).double().numpy()).sum()),
               'fid_r1_vs_all': float(fd(mu8, cov8, mu1, cov1))}
        out['reference'][c] = ref
        print(json.dumps(ref), flush=True)
        for n in () if args.runs_only else SIZES:
            for rep in range(REPS):
                idx = n1 + np.random.default_rng([1, c, n, rep]).choice(len(v2), n, replace=True, p=v2)
                f = feat_all[idx]
                e = clip_embeddings(imgs_all[idx], clip, clip_proc, dev)
                row = {'class': c, 'n': n, 'rep': rep, 'distinct': int(len(np.unique(idx))),
                       'fid_r1': float(fd(mu1, cov1, f.mean(0), np.cov(f, rowvar=False))),
                       'kid': kid(f, ref_feat), 'cmmd': cmmd(e, ref_clip)}
                out['floors'].append(row)
                print(json.dumps(row), flush=True)
        for fpath in ends:
            d = torch.load(fpath, map_location='cpu')
            if d['meta']['args']['target'] != c:
                continue
            imgs = to_u8(d['z'])
            m = torch.softmax(d['log_w'].double(), 0).numpy()
            s2 = float((m ** 2).sum())
            f = inception_features(imgs, inception, dev)
            e = clip_embeddings(imgs, clip, clip_proc, dev)
            mu_w, cov_w = wstats(f, m, True)
            seed = d['meta']['args']['seed']
            idx = np.random.default_rng([2, c, seed, zlib.crc32(fpath.name.encode())]).choice(len(m), N_DRAW, replace=True, p=m)
            fs, es = f[idx], e[idx]
            correct_g = (guide_logp(imgs).argmax(-1) == c).double().numpy()
            correct_h = (held_pred(imgs) == c).double().numpy()
            row = {'file': fpath.name, 'class': c, 'seed': seed, 'times': d['meta']['args']['times'],
                   'das_rho': d['meta']['args']['das_rho'], 'ess_final': 1 / s2, 'n_resample': d['n_resample'],
                   'n_fam': d['n_fam'], 'distinct_draws': int(len(np.unique(idx))),
                   'fid_orig': float(fd(mu8, cov8, mu_w, cov_w)), 'fid_r1_w': float(fd(mu1, cov1, mu_w, cov_w)),
                   'fid_r1_s': float(fd(mu1, cov1, fs.mean(0), np.cov(fs, rowvar=False))),
                   'kid_w': kid(f, ref_feat, m), 'kid_s': kid(fs, ref_feat),
                   'cmmd_w': cmmd_w(e, ref_clip, m), 'cmmd_s': cmmd(es, ref_clip),
                   'log_r_dev': float((m * d['lr'].double().numpy()).sum()) - ref['log_r'],
                   'guide_acc': float((m * correct_g).sum()), 'held_acc': float((m * correct_h).sum()),
                   'clip_div_s': clip_diversity(es)}
            out['runs'].append(row)
            print(json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
