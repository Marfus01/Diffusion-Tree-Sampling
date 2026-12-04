"""Image features for the seed-proximity diagnostic (zdiag_seed.py), GPU, 0 NFE of the diffusion model.

Images, all through the uint8 round trip of smcpool_pooleval.to_u8:
  lib    the 8 x 10^4 base library of the pi*_0 reference, in the order of downstream.target_reference
         (base_s101..103 shard 0, base_s201 shards 0-4), so row r * 10^4 + i is atom i of base pool r;
  pools  the old (S1-e2e, s = 1) and new (S1-tiltbest, s_A^*) tilt pools, classes 1 and 3, N in {50, 10^3},
         replicates 0-2.
Features:
  inc    Inception-v3 pool3 (2048), eval_cifar.inception_features, the FID and FID->pi* feature;
  cnx    pooled feature (768) of the held-out ConvNeXt-tiny before its classifier head, with the preprocessing of the
         held-out accuracy (eval_cifar.processed_batches);
  logit  classifier(cnx), the held-out logits.
Output <out>/feats.npz (float32): lib_<feat> [80000, .], pool_<pool>_c<c>_r<r>_n<n>_<feat> [N, .]; <out>/feats_check.json:
max |difference| of the head logits against the full forward, and of the features of the first 100 library images
recomputed with another batch size. Matmuls run in full float32 (no TF32), as in smcpool_pooleval.
Usage: python zdiag_seed_feats.py --run <S1-run root> --prev <S1-e2e root> --tiltbest <S1-tiltbest root> --out <dir>
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from e2e_plan import CLASSES, REPS
from image_models import REPO
from smcpool_fit import pool_file
from smcpool_pooleval import to_u8

SIZES = [50, 1000]
POOLS = ('old', 'new')


def library_paths(run):
    return [f'{run}/l2/base_s{101 + q}_shard0.pt' for q in REPS] + [f'{run}/l2/base_s201_shard{q}.pt' for q in range(5)]


def main():
    sys.path.insert(0, str(REPO))
    from eval.eval_cifar import inception_features, processed_batches
    from pytorch_fid.inception import InceptionV3
    from transformers import ConvNextForImageClassification, ConvNextImageProcessor
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--prev', required=True)
    ap.add_argument('--tiltbest', required=True)
    ap.add_argument('--heldout-model', default='ahsanjavid/convnext-tiny-finetuned-cifar10')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = 'cuda'
    t0 = time.time()
    inception = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(dev).eval()
    held_proc = ConvNextImageProcessor.from_pretrained(args.heldout_model)
    held = ConvNextForImageClassification.from_pretrained(args.heldout_model).to(dev).eval()

    @torch.no_grad()
    def convnext(imgs, batch=250):
        f, lg = [], []
        for px in processed_batches(imgs, held_proc, batch=batch):
            pooled = held.convnext(pixel_values=px.to(dev)).pooler_output
            f.append(pooled.float().cpu())
            lg.append(held.classifier(pooled).float().cpu())
        return torch.cat(f).numpy(), torch.cat(lg).numpy()

    def features(imgs):
        cnx, logit = convnext(imgs)
        return {'inc': inception_features(imgs, inception, dev).astype(np.float32), 'cnx': cnx, 'logit': logit}

    out = {}
    lib = torch.cat([to_u8(torch.load(p, map_location='cpu')['z']) for p in library_paths(args.run)])
    for k, v in features(lib).items():
        out[f'lib_{k}'] = v
    print(json.dumps({'lib': lib.shape[0], 'seconds': time.time() - t0}), flush=True)

    with torch.no_grad():
        px = next(iter(processed_batches(lib[:100], held_proc, batch=100))).to(dev)
        full = held(pixel_values=px).logits.float().cpu().numpy()
    inc37 = inception_features(lib[:100], inception, dev, batch=37)
    cnx37, _ = convnext(lib[:100], batch=37)
    check = {'head_vs_full_logits': float(np.abs(full - out['lib_logit'][:100]).max()),
             'inc_batch37': float(np.abs(inc37 - out['lib_inc'][:100]).max()),
             'inc_scale': float(np.abs(out['lib_inc'][:100]).max()),
             'cnx_batch37': float(np.abs(cnx37 - out['lib_cnx'][:100]).max()),
             'cnx_scale': float(np.abs(out['lib_cnx'][:100]).max())}
    print(json.dumps(check), flush=True)

    for c in CLASSES:
        for r in REPS:
            for n in SIZES:
                for pool in POOLS:
                    d = torch.load(pool_file(None, args.prev, args.tiltbest, c, r, n, pool), map_location='cpu')
                    a = d['meta']['args']
                    assert (a['pool_n'], a['pool_seed'], a['target']) == (n, 500 + r, c), a
                    assert a['base_pool'][0].endswith(f'base_s{101 + r}_shard0.pt'), a['base_pool']
                    for k, v in features(to_u8(d['z'])).items():
                        out[f'pool_{pool}_c{c}_r{r}_n{n}_{k}'] = v
    o = Path(args.out)
    o.mkdir(parents=True, exist_ok=True)
    np.savez(o / 'feats.npz', **out)
    check['seconds'] = time.time() - t0
    (o / 'feats_check.json').write_text(json.dumps(check, indent=1))
    print(json.dumps(check), flush=True)


if __name__ == '__main__':
    main()
