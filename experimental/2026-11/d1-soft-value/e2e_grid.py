"""Image grid of end-to-end samples: one row per sample file, the same sample indices (hence the same
initial noise) in every row. Usage: python e2e_grid.py --samples a.pt b.pt ... --k 12 --out grid.png"""
import argparse

import torch
import torchvision


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', nargs='+', required=True)
    ap.add_argument('--k', type=int, default=12)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    rows = [torch.load(p, map_location='cpu', weights_only=False)['images'][:args.k] for p in args.samples]
    grid = torchvision.utils.make_grid(torch.cat(rows).float() / 255, nrow=args.k, padding=1)
    torchvision.utils.save_image(torchvision.transforms.functional.resize(grid, [grid.shape[1] * 3, grid.shape[2] * 3],
                                                                          interpolation=torchvision.transforms.InterpolationMode.NEAREST),
                                 args.out)


if __name__ == '__main__':
    main()
