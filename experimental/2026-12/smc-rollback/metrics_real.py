"""Endpoints of schedule_diag.py against the real images of the class (the DTS / VASR reference).

Reference: all CIFAR-10 training images of class c (5000). Each endpoint set (K atoms, masses m = softmax(log_w))
becomes 1000 equal-weight samples by multinomial resampling (draws with replacement by m; the generator seed is
the one metrics_eval.py uses, so the draws are the same). On those samples:
  FID   FID-2048 against the Inception statistics of the reference (np.cov, unbiased);
  CMMD  eval/eval_cifar.cmmd (CLIP ViT-L/14-336, Gaussian kernel sigma = 10, x 10^3) against the reference
        embeddings;
  held-out accuracy (ConvNeXt fine-tuned on CIFAR-10), guide-classifier accuracy, mean lambda log p(c | x) of the
  guide classifier, distinct samples, CLIP diversity (eval/eval_cifar.clip_diversity).
Floors, real against real: the 1000 test images of class c, once as they are and in 5 multinomial resamples of
size 1000 (about 632 distinct, as a resampled set of 1000 distinct atoms).
Usage: python metrics_real.py --ends <dir> [<dir> ...] --data-path <torchvision root> <classifier args> --out <json>
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch

import rollback_diag  # noqa: F401  (puts d1-soft-value on sys.path)
from image_models import REPO, Classifier
from metrics_eval import N_DRAW, REPS, to_u8


def class_images(root, c, train):
    import torchvision
    ds = torchvision.datasets.CIFAR10(root=root, train=train, download=False)
    return torch.from_numpy(ds.data[np.asarray(ds.targets) == c]).permute(0, 3, 1, 2).contiguous()


def main():
    sys.path.insert(0, str(REPO))
    from eval.eval_cifar import cmmd, clip_diversity, clip_embeddings, inception_features, processed_batches
    from pytorch_fid.fid_score import calculate_frechet_distance as fd
    from pytorch_fid.inception import InceptionV3
    from transformers import CLIPModel, CLIPProcessor, ConvNextForImageClassification, ConvNextImageProcessor
    ap = argparse.ArgumentParser()
    ap.add_argument('--ends', nargs='+', required=True)
    ap.add_argument('--data-path', required=True)
    ap.add_argument('--model', default='cifar10')
    ap.add_argument('--tfg', required=True)
    ap.add_argument('--clf-kind', required=True)
    ap.add_argument('--clf-path', default=None)
    ap.add_argument('--preprocess', default='unit')
    ap.add_argument('--heldout-model', default='ahsanjavid/convnext-tiny-finetuned-cifar10')
    ap.add_argument('--clip-model', default='openai/clip-vit-large-patch14-336')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True     # as eval/eval_cifar.py (CMMD of stage A)
    torch.backends.cudnn.allow_tf32 = True
    dev = 'cuda'
    t0 = time.time()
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

    def sample_metrics(f, e, pred_h, lp, c, stats, ref_clip):
        return {'fid': float(fd(*stats, f.mean(0), np.cov(f, rowvar=False))), 'cmmd': cmmd(e, ref_clip),
                'held_acc': float((pred_h == c).double().mean()), 'guide_acc': float((lp.argmax(-1) == c).double().mean()),
                'mean_log_p': float(lp[:, c].mean()), 'clip_div': clip_diversity(e)}

    ends = sorted(f for d in args.ends for f in Path(d).glob('end_c*.pt'))
    out = {'floors': [], 'runs': []}
    for c in sorted({torch.load(f, map_location='cpu')['meta']['args']['target'] for f in ends}):
        train, test = class_images(args.data_path, c, True), class_images(args.data_path, c, False)
        ft = inception_features(train, inception, dev)
        stats = (ft.mean(0), np.cov(ft, rowvar=False))
        ref_clip = clip_embeddings(train, clip, clip_proc, dev)
        f_te, e_te = inception_features(test, inception, dev), clip_embeddings(test, clip, clip_proc, dev)
        h_te, lp_te = held_pred(test), guide_logp(test)
        row = {'class': c, 'kind': 'test_all', 'n_ref': len(train), 'n': len(test), 'distinct': len(test),
               **sample_metrics(f_te, e_te, h_te, lp_te, c, stats, ref_clip)}
        out['floors'].append(row)
        print(json.dumps(row), flush=True)
        for rep in range(REPS):
            idx = np.random.default_rng([3, c, rep]).choice(len(test), N_DRAW, replace=True)
            row = {'class': c, 'kind': 'test_resample', 'rep': rep, 'n': N_DRAW, 'distinct': int(len(np.unique(idx))),
                   **sample_metrics(f_te[idx], e_te[idx], h_te[idx], lp_te[idx], c, stats, ref_clip)}
            out['floors'].append(row)
            print(json.dumps(row), flush=True)
        for fpath in ends:
            d = torch.load(fpath, map_location='cpu')
            if d['meta']['args']['target'] != c:
                continue
            imgs = to_u8(d['z'])
            m = torch.softmax(d['log_w'].double(), 0).numpy()
            seed = d['meta']['args']['seed']
            idx = np.random.default_rng([2, c, seed, zlib.crc32(fpath.name.encode())]).choice(len(m), N_DRAW, replace=True, p=m)
            f, e = inception_features(imgs, inception, dev), clip_embeddings(imgs, clip, clip_proc, dev)
            h, lp = held_pred(imgs), guide_logp(imgs)
            row = {'file': fpath.name, 'class': c, 'seed': seed, 'times': d['meta']['args']['times'],
                   'das_rho': d['meta']['args']['das_rho'], 'distinct': int(len(np.unique(idx))), 'ess_final': float(1 / (m ** 2).sum()),
                   **sample_metrics(f[idx], e[idx], h[idx], lp[idx], c, stats, ref_clip)}
            row['elapsed_s'] = time.time() - t0
            out['runs'].append(row)
            print(json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
