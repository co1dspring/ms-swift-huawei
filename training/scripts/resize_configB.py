#!/usr/bin/env python3
"""Resize DPO training JSONL to Config B without changing samples, order or numbering.

Config B: image long edge 768, video-frame long edge 512, keep all existing frames
(no re-extraction, no reordering, no prompt/chosen/rejected edits). Resized PNG
copies are written under --assets-dir and the output JSONL only replaces image paths.
"""
import argparse
import hashlib
import json
import math
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

from PIL import Image

PI3_PIXEL_LIMIT = 255_000
PI3_PATCH_SIZE = 14


def pi3_training_grid(width: int, height: int, pixel_limit: int = PI3_PIXEL_LIMIT):
    if width <= 0 or height <= 0:
        return 1, 1
    scale = math.sqrt(pixel_limit / (width * height))
    w_t, h_t = width * scale, height * scale
    k = max(1, round(w_t / PI3_PATCH_SIZE))
    m = max(1, round(h_t / PI3_PATCH_SIZE))
    while (k * PI3_PATCH_SIZE) * (m * PI3_PATCH_SIZE) > pixel_limit:
        if k == 1 and m == 1:
            break
        if k / max(m, 1) > w_t / max(h_t, 1e-9):
            k = max(1, k - 1)
        else:
            m = max(1, m - 1)
    return k, m


def crop_to_aspect(img: Image.Image, target_aspect: float) -> Image.Image:
    w, h = img.size
    if h <= 0 or target_aspect <= 0:
        return img
    orig_aspect = w / h
    if abs(orig_aspect - target_aspect) < 1e-6:
        return img
    if orig_aspect > target_aspect:
        new_w = max(1, round(h * target_aspect))
        offset = (w - new_w) // 2
        return img.crop((offset, 0, offset + new_w, h))
    new_h = max(1, round(w / target_aspect))
    offset = (h - new_h) // 2
    return img.crop((0, offset, w, offset + new_h))


def resize_for_input_images(img: Image.Image, max_long_edge: int,
                            pixel_limit: int = PI3_PIXEL_LIMIT) -> Image.Image:
    w, h = img.size
    k, m = pi3_training_grid(w, h, pixel_limit)
    target_aspect = k / m
    cropped = crop_to_aspect(img, target_aspect)
    s = max(1, max_long_edge // max(k, m))
    target_w, target_h = k * s, m * s
    if cropped.size == (target_w, target_h):
        return cropped
    return cropped.resize((target_w, target_h), Image.LANCZOS)


def key_for(path: str, edge: int) -> str:
    return hashlib.sha1(f"{path}:{edge}".encode()).hexdigest()[:16]


def resize_one(task):
    orig, edge, target = task
    with Image.open(orig) as im:
        im = im.convert("RGB")
        im2 = resize_for_input_images(im, edge)
        target.parent.mkdir(parents=True, exist_ok=True)
        im2.save(target, format="PNG", compress_level=3)
        return str(target), im2.size


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", required=True, help="Input DPO JSONL with original image paths")
    ap.add_argument("--output", required=True, help="Output Config B JSONL")
    ap.add_argument("--assets-dir", required=True, help="Directory for resized PNG assets")
    ap.add_argument("--image-edge", type=int, default=768)
    ap.add_argument("--video-edge", type=int, default=512)
    ap.add_argument("--video-min-images", type=int, default=16,
                    help="rows with at least this many images are treated as video (32-frame pairs)")
    ap.add_argument("--workers", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0, help="process only first N rows (for testing)")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", default=None, help="Optional JSON report path")
    args = ap.parse_args()

    t0 = time.time()
    assets_dir = Path(args.assets_dir)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tasks = {}
    n_rows = n_image_refs = video_rows = 0
    missing = []
    with open(args.input, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            if args.limit and n_rows >= args.limit:
                break
            imgs = row.get("images") or []
            is_video = len(imgs) >= args.video_min_images
            edge = args.video_edge if is_video else args.image_edge
            for path in imgs:
                p = str(path)
                if not os.path.isfile(p):
                    missing.append(p)
                    continue
                if p not in tasks:
                    name = f"{key_for(p, edge)}_{Path(p).stem}.png"
                    tasks[p] = (edge, assets_dir / str(edge) / name)
            if is_video:
                video_rows += 1
            n_image_refs += len(imgs)
            n_rows += 1
    if missing:
        print(f"ERROR: {len(missing)} missing input image references, first={missing[:5]}", file=sys.stderr)
        sys.exit(2)
    pending = [(p, edge, target) for p, (edge, target) in tasks.items() if not target.is_file()]
    print(f"rows={n_rows} video_rows={video_rows} image_refs={n_image_refs} "
          f"unique_assets={len(tasks)} pending_resize={len(pending)}", flush=True)
    if args.dry_run:
        print("dry-run: no files written")
        return
    if pending:
        ctx = mp.get_context("fork")
        done = 0
        with ctx.Pool(max(1, args.workers)) as pool:
            for _tp, _size in pool.imap_unordered(resize_one, pending, chunksize=8):
                done += 1
                if done % 5000 == 0 or done == len(pending):
                    print(f"resized {done}/{len(pending)}", flush=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(args.input, encoding="utf-8") as fin, open(tmp, "w", encoding="utf-8") as fout:
        written = 0
        for line in fin:
            if not line.strip():
                continue
            row = json.loads(line)
            if args.limit and written >= args.limit:
                break
            imgs = row.get("images") or []
            row["images"] = [str(tasks[str(path)][1]) for path in imgs]
            fout.write(json.dumps(row, ensure_ascii=False) + "\n")
            written += 1
    os.replace(tmp, out_path)
    report = {
        "input": args.input, "output": args.output, "assets_dir": args.assets_dir,
        "config": {"image_edge": args.image_edge, "video_edge": args.video_edge,
                   "video_min_images": args.video_min_images, "preserve_frames": True,
                   "re_extract": False, "order_and_prompt_unchanged": True},
        "rows": n_rows, "written_rows": written, "video_rows": video_rows,
        "image_refs": n_image_refs, "unique_assets": len(tasks),
        "resized_this_run": len(pending), "elapsed_sec": round(time.time() - t0, 1),
    }
    if args.report:
        Path(args.report).write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
