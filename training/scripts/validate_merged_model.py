#!/usr/bin/env python3
"""Standalone load + consistency validation of merged HF model vs original base + LoRA adapter."""
import argparse
import torch
import gc, json, math, os, time
from pathlib import Path
from statistics import mean
from peft import PeftModel
from swift import get_model_processor, get_template

BASE = MERGED = ADAPTER = VAL = OUT = None


def allowed_feed(batch):
    allowed = {'input_ids', 'attention_mask', 'position_ids', 'pixel_values', 'pixel_values_videos',
               'image_grid_thw', 'video_grid_thw', 'mm_token_type_ids'}
    feed = {}
    for k, v in batch.items():
        if k in allowed and v is not None:
            feed[k] = v.to('cuda:0') if torch.is_tensor(v) else v
    return feed


def seq_stats(model, template, row, text):
    enc = template.encode({'messages': [row['messages'][0], {'role': 'assistant', 'content': text}], 'images': row['images']})
    batch = template.data_collator([enc])
    labels = batch.pop('labels').to('cuda:0')
    feed = allowed_feed(batch)
    with torch.inference_mode():
        out = model(**feed, use_cache=False)
        logits = out.logits
        rolled = torch.roll(labels, shifts=-1, dims=1)
        lps = []; tlogits = []; top1s = []; targets = []
        L = logits.shape[1]
        for start in range(0, L, 256):
            end = min(L, start + 256)
            lc = logits[:, start:end, :].float()
            lse = torch.logsumexp(lc, dim=-1)
            lab = rolled[:, start:end]
            m = lab != -100
            if m.any():
                safe = lab.masked_fill(~m, 0)
                tgt = lc.gather(-1, safe.unsqueeze(-1)).squeeze(-1)
                lp = tgt - lse
                top1 = lc.argmax(-1)
                lps.append(lp[m].cpu()); tlogits.append(tgt[m].cpu())
                top1s.append(top1[m].cpu()); targets.append(safe[m].cpu())
            del lc, lse
    lp = torch.cat(lps).double(); tl = torch.cat(tlogits).double(); t1 = torch.cat(top1s); tg = torch.cat(targets)
    return {'seq_logp': float(lp.sum().item()), 'n_tokens': int(lp.numel()),
            'logprob': lp.tolist(), 'target_logit': tl.tolist(), 'top1': t1.tolist(), 'target': tg.tolist()}


def main():
    global BASE, MERGED, ADAPTER, VAL, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", required=True)
    parser.add_argument("--merged-model", required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--val-data", required=True, help="Config B preference validation JSONL")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    BASE = Path(args.base_model)
    MERGED = Path(args.merged_model)
    ADAPTER = Path(args.adapter)
    VAL = Path(args.val_data)
    OUT = Path(args.output) if args.output else MERGED.parent / "merged_model_validation.json"
    t0 = time.time()
    val_rows = [json.loads(l) for l in open(VAL, encoding='utf-8') if l.strip()]
    sel_idx = [int(i * len(val_rows) / 20) for i in range(20)]
    rows = [val_rows[i] for i in sel_idx]
    # template from base processor via swift
    _, base_proc = get_model_processor(str(BASE), load_model=False)
    template = get_template(base_proc, max_length=32768); template.set_mode('train')
    # 1) Standard HF standalone load check using AutoProcessor + Qwen3_5ForConditionalGeneration
    from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
    std = {'step': 'standard_hf_load'}
    try:
        proc_hf = AutoProcessor.from_pretrained(str(MERGED), trust_remote_code=True)
        model_hf, info = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(MERGED), torch_dtype=torch.bfloat16, device_map='cuda:0', output_loading_info=True)
        model_hf.eval()
        std['processor_class'] = type(proc_hf).__name__
        std['model_class'] = type(model_hf).__name__
        std['missing_keys'] = len(info.get('missing_keys') or [])
        std['unexpected_keys'] = len(info.get('unexpected_keys') or [])
        std['mismatched_keys'] = len(info.get('mismatched_keys') or [])
        # tokenizer equivalence with base
        s = 'Image 1<image>\nWhich is taller, A or B? A. door B. pillow'
        std['tokenizer_vocab_base'] = len(base_proc.tokenizer)
        std['tokenizer_vocab_merged'] = len(proc_hf.tokenizer)
        std['tokenizer_encode_equal'] = base_proc.tokenizer.encode(s) == proc_hf.tokenizer.encode(s)
        # standalone forward sanity using standard HF processor + chat template (no swift/base)
        r0 = rows[0]
        msgs = [{'role': 'user', 'content': [{'type': 'image', 'image': r0['images'][0]},
                                             {'type': 'text', 'text': r0['messages'][0]['content'].split('\n')[-1] if r0['messages'][0]['content'] else 'Describe the image.'}]}]
        std_inputs = proc_hf.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors='pt')
        std_feed = {}
        for k, v in std_inputs.items():
            if torch.is_tensor(v):
                if v.is_floating_point(): v = v.to(torch.bfloat16)
                std_feed[k] = v.to('cuda:0')
            else:
                std_feed[k] = torch.tensor(v).to('cuda:0')
        with torch.inference_mode():
            out = model_hf(**std_feed, use_cache=False)
            std['forward_logits_shape'] = list(out.logits.shape)
            std['forward_finite'] = bool(torch.isfinite(out.logits).all().item())
            std['forward_top1_token_id'] = int(out.logits[0, -1].argmax().item())
            std['standard_chat_template_input_keys'] = list(std_inputs.keys())
        std['pass'] = (std['missing_keys'] == 0 and std['unexpected_keys'] == 0 and std['mismatched_keys'] == 0
                       and std['tokenizer_encode_equal'] and std['forward_finite'])
    except Exception as e:
        import traceback; traceback.print_exc(); std['error'] = f'{type(e).__name__}: {e}'; std['pass'] = False
    finally:
        try: del model_hf
        except Exception: pass
        gc.collect(); torch.cuda.empty_cache()

    # 2) Base + LoRA adapter on 20 val pairs
    def run_side(load_fn):
        model = load_fn()
        model.eval()
        out = {}
        for i, r in enumerate(rows):
            out[i] = {'chosen': seq_stats(model, template, r, r['messages'][1]['content']),
                      'rejected': seq_stats(model, template, r, r['rejected_response'])}
        return model, out
    model_a, side_a = run_side(lambda: (lambda m: PeftModel.from_pretrained(m, str(ADAPTER), is_trainable=False))(
        get_model_processor(str(BASE), torch_dtype=torch.bfloat16, device_map='cuda:0', attn_impl='flash_attn')[0]))
    del model_a; gc.collect(); torch.cuda.empty_cache()
    model_b, side_b = run_side(lambda: get_model_processor(str(MERGED), torch_dtype=torch.bfloat16, device_map='cuda:0',
                                                          attn_impl='flash_attn', model_type='qwen3_5')[0])
    del model_b; gc.collect(); torch.cuda.empty_cache()
    # compare per sequence
    def cmp_arrays(a, b):
        assert a['n_tokens'] == b['n_tokens'], (a['n_tokens'], b['n_tokens'])
        assert a['target'] == b['target']
        lpd = [abs(x - y) for x, y in zip(a['logprob'], b['logprob'])]
        tld = [abs(x - y) for x, y in zip(a['target_logit'], b['target_logit'])]
        top_match = sum(1 for x, y in zip(a['top1'], b['top1']) if x == y)
        return {'n_tokens': a['n_tokens'], 'seq_logp_diff': abs(a['seq_logp'] - b['seq_logp']),
                'max_abs_logprob_diff': max(lpd) if lpd else 0.0, 'mean_abs_logprob_diff': mean(lpd) if lpd else 0.0,
                'max_abs_target_logit_diff': max(tld) if tld else 0.0, 'mean_abs_target_logit_diff': mean(tld) if tld else 0.0,
                'top1_match': top_match, 'top1_total': len(a['top1'])}
    comp = {'pairs': [], 'total_tokens': 0, 'total_top1_match': 0,
            'max_seq_logp_diff': 0.0, 'max_abs_logprob_diff': 0.0, 'max_abs_target_logit_diff': 0.0,
            'sum_abs_logprob_diff': 0.0, 'sum_abs_logit_diff': 0.0}
    for i in range(len(rows)):
        pc = cmp_arrays(side_a[i]['chosen'], side_b[i]['chosen'])
        pr = cmp_arrays(side_a[i]['rejected'], side_b[i]['rejected'])
        ca = side_a[i]['chosen']['seq_logp'] - side_a[i]['rejected']['seq_logp']
        cb = side_b[i]['chosen']['seq_logp'] - side_b[i]['rejected']['seq_logp']
        rec = {'i': i, 'val_uid': rows[i]['val_uid'], 'chosen': pc, 'rejected': pr,
               'margin_a': ca, 'margin_b': cb, 'margin_diff': abs(ca - cb)}
        comp['pairs'].append(rec)
        for x in (pc, pr):
            comp['total_tokens'] += x['n_tokens']; comp['total_top1_match'] += x['top1_match']
            comp['max_seq_logp_diff'] = max(comp['max_seq_logp_diff'], x['seq_logp_diff'])
            comp['max_abs_logprob_diff'] = max(comp['max_abs_logprob_diff'], x['max_abs_logprob_diff'])
            comp['max_abs_target_logit_diff'] = max(comp['max_abs_target_logit_diff'], x['max_abs_target_logit_diff'])
            comp['sum_abs_logprob_diff'] += x['mean_abs_logprob_diff'] * x['n_tokens']
            comp['sum_abs_logit_diff'] += x['mean_abs_target_logit_diff'] * x['n_tokens']
    comp['mean_abs_logprob_diff'] = comp['sum_abs_logprob_diff'] / max(comp['total_tokens'], 1)
    comp['mean_abs_target_logit_diff'] = comp['sum_abs_logit_diff'] / max(comp['total_tokens'], 1)
    comp['top1_agreement_pct'] = round(100.0 * comp['total_top1_match'] / max(comp['total_tokens'], 1), 4)
    comp['max_margin_diff'] = max(x['margin_diff'] for x in comp['pairs'])
    comp['preference_sign_agreement'] = sum(1 for x in comp['pairs'] if (x['margin_a'] > 0) == (x['margin_b'] > 0))
    comp['pass'] = (comp['top1_agreement_pct'] >= 98.0 and comp['mean_abs_logprob_diff'] <= 0.05
                    and comp['max_seq_logp_diff'] <= 2.0 and comp['mean_abs_target_logit_diff'] <= 0.1
                    and comp['preference_sign_agreement'] == len(comp['pairs']))
    report = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'merged_model': str(MERGED), 'base_model': str(BASE), 'adapter': str(ADAPTER),
        'val_samples': len(rows), 'val_uids': [r['val_uid'] for r in rows],
        'standard_hf_standalone_load': std,
        'consistency_base_lora_vs_merged': comp,
        'thresholds': {'top1_agreement_pct_ge': 98.0, 'mean_abs_logprob_diff_le': 0.05, 'max_seq_logp_diff_le': 2.0, 'mean_abs_target_logit_diff_le': 0.1, 'preference_sign_agreement_required': '20/20'},
        'overall_pass': bool(std.get('pass') and comp['pass']),
        'elapsed_sec': round(time.time() - t0, 1),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps({k: report[k] for k in ['val_samples', 'standard_hf_standalone_load', 'thresholds', 'overall_pass', 'elapsed_sec']}, indent=2, ensure_ascii=False))
    print(json.dumps({k: comp[k] for k in comp if k != 'pairs'}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
