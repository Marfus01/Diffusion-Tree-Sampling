"""Image grid of end-to-end samples: one row per sample file, the same sample indices (hence the same
initial noise) in every row. Usage: python e2e_grid.py --samples a.pt b.pt ... --k 12 --out grid.png"""
import argparse
from io import BytesIO

import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--samples', nargs='+', required=True)
    ap.add_argument('--k', type=int, default=12)
    ap.add_argument('--out', required=True)
    ap.add_argument('--title', help='Title above the grid')
    ap.add_argument('--labels', nargs='+', help='One label per sample file')
    ap.add_argument('--font', help='TrueType/OpenType font path; use a CJK font for Chinese text')
    args = ap.parse_args()
    if args.labels is not None and len(args.labels) != len(args.samples):
        ap.error('--labels must contain one label per sample file')
    rows = [torch.load(p, map_location='cpu', weights_only=False)['images'][:args.k] for p in args.samples]
    grid = torchvision.utils.make_grid(torch.cat(rows).float() / 255, nrow=args.k, padding=1)
    grid = torchvision.transforms.functional.resize(grid, [grid.shape[1] * 3, grid.shape[2] * 3],
                                                    interpolation=torchvision.transforms.InterpolationMode.NEAREST)
    if not args.title and args.labels is None:
        torchvision.utils.save_image(grid, args.out)
        return

    buffer = BytesIO()
    torchvision.utils.save_image(grid, buffer, format='PNG')
    image = Image.open(buffer).convert('RGB')
    font = ImageFont.truetype(args.font or 'DejaVuSans.ttf', 24)
    margin = 16
    label_boxes = [font.getbbox(label) for label in args.labels] if args.labels else []
    label_width = max((box[2] - box[0] for box in label_boxes), default=0) + 2 * margin if label_boxes else 0
    title_box = font.getbbox(args.title) if args.title else (0, 0, 0, 0)
    title_height = title_box[3] - title_box[1] + 2 * margin if args.title else 0
    width = max(image.width + label_width, title_box[2] - title_box[0] + 2 * margin)
    canvas = Image.new('RGB', (width, image.height + title_height), 'white')
    canvas.paste(image, (label_width, title_height))
    draw = ImageDraw.Draw(canvas)
    if args.title:
        draw.text((margin - title_box[0], margin - title_box[1]), args.title, font=font, fill='black')
    if args.labels:
        cell_height = rows[0].shape[-2] * 3
        for i, (label, box) in enumerate(zip(args.labels, label_boxes)):
            y = title_height + 3 + i * (cell_height + 3) + (cell_height - (box[3] - box[1])) / 2 - box[1]
            draw.text((margin - box[0], y), label, font=font, fill='black')
    canvas.save(args.out)


if __name__ == '__main__':
    main()
