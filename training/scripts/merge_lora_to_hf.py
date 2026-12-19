#!/usr/bin/env python3
"""Merge a LoRA adapter into the base model and export a standard HF directory."""
import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch
from peft import PeftModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()
    BASE = Path(args.base_model)
    ADAPTER = Path(args.adapter)
    OUT = Path(args.output_dir)
    REPORT = Path(args.report) if args.report else OUT.parent / (OUT.name + "_merge_report.json")

    t0 = time.time()
    if OUT.exists() and any(OUT.iterdir()):
        raise SystemExit(f"output dir already non-empty: {OUT}")
    OUT.mkdir(parents=True, exist_ok=True)
    from swift import get_model_processor
    model, processor = get_model_processor(
        str(BASE), torch_dtype=torch.bfloat16, device_map="cuda:0", attn_impl="flash_attn")
    model.eval()
    pm = PeftModel.from_pretrained(model, str(ADAPTER), is_trainable=False)
    pm.eval()
    merged = pm.merge_and_unload()
    merged.eval()
    for f in BASE.iterdir():
        if f.name.endswith(".safetensors") or f.name == "model.safetensors.index.json" or f.name == "README.md":
            continue
        if f.is_file():
            shutil.copy2(f, OUT / f.name)
    merged.save_pretrained(str(OUT), safe_serialization=True)
    try:
        processor.save_pretrained(str(OUT))
    except Exception as exc:
        print("processor.save_pretrained warning (aux files already copied):", exc)
    files = {f.name: f.stat().st_size for f in OUT.iterdir() if f.is_file()}
    rep = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "base_model": str(BASE), "adapter": str(ADAPTER), "output_dir": str(OUT),
        "adapter_sha256": hashlib.sha256((ADAPTER / "adapter_model.safetensors").read_bytes()).hexdigest(),
        "dtype": "bfloat16", "format": "HuggingFace transformers safetensors directory",
        "elapsed_sec": round(time.time() - t0, 1), "files": files,
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    print(json.dumps(rep, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
