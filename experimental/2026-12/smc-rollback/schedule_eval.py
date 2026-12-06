"""Endpoints of schedule_diag.py against pi*_0, as smcpool_pooleval.py evaluates the SMC pools.

Per end_*.pt (K atoms with masses m = softmax(log_w)): FID-2048 between the mass-weighted Inception statistics and
those of pi*_0 (downstream.target_reference on the S1-run base shards; covariance divided by 1 - sum m^2), held-out
ConvNeXt accuracy and sum_i m_i lambda r(x_i) - E_{pi*_0}[lambda r]. With K = 1000 atoms and few distinct
families the FID carries a large small-sample bias, so it only compares schedules with each other.
Usage: python schedule_eval.py --dir <schedule_diag out> --run <S1-run root> --out <json>
"""
import argparse
import json
import sys
from pathlib import Path

import torch

import rollback_diag  # noqa: F401  (puts d1-soft-value on sys.path)
from downstream import target_reference
from e2e_plan import REPS
from image_models import REPO


def main():
    sys.path.insert(0, str(REPO))
    from eval.eval_cifar import inception_features, processed_batches
    from pytorch_fid.fid_score import calculate_frechet_distance
    from pytorch_fid.inception import InceptionV3
    from transformers import ConvNextForImageClassification, ConvNextImageProcessor
    ap = argparse.ArgumentParser()
    ap.add_argument('--dir', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--heldout-model', default='ahsanjavid/convnext-tiny-finetuned-cifar10')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = 'cuda'
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    held_proc = ConvNextImageProcessor.from_pretrained(args.heldout_model)
    held = ConvNextForImageClassification.from_pretrained(args.heldout_model).to(dev).eval()
    ref = [f'{args.run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{args.run}/l2/base_s201_shard{q}.pt' for q in range(5)]
    files = sorted(Path(args.dir).glob('end_c*.pt'))
    tgt, rows = {}, []
    for f in files:
        d = torch.load(f, map_location='cpu')
        c = d['meta']['args']['target']
        if c not in tgt:
            tgt[c] = target_reference(ref, c, 1.0, inception, held, held_proc, processed_batches, inception_features, dev)
        t = tgt[c]
        imgs = ((d['z'].float().clamp(-1, 1) + 1) * 127.5).round().to(torch.uint8)
        w = torch.softmax(d['log_w'].double(), 0).numpy()
        s2 = float((w ** 2).sum())
        feat = inception_features(imgs, inception, dev)
        mu = (w[:, None] * feat).sum(0)
        cov = ((feat - mu) * w[:, None]).T @ (feat - mu) / (1 - s2)
        with torch.no_grad():
            correct = torch.cat([held(pixel_values=px.to(dev)).logits.argmax(-1).cpu() == c
                                 for px in processed_batches(imgs, held_proc)]).double().numpy()
        row = {'file': f.name, 'class': c, 'fid_target': float(calculate_frechet_distance(t['mu'], t['cov'], mu, cov)),
               'heldout_acc': float((w * correct).sum()), 'log_r_dev': float((w * d['lr'].double().numpy()).sum()) - t['log_r'],
               'target_acc': t['acc'], 'ess_final': 1 / s2, 'n_fam': d['n_fam'], 'n_resample': d['n_resample']}
        rows.append(row)
        print(json.dumps(row), flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == '__main__':
    main()
