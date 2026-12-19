#!/usr/bin/env python3
"""Build enriched metadata + Qwen tokenizer length diagnostics for all 100,554 unified pairs."""
import json, glob, os, re, sys, time, math, hashlib
from pathlib import Path
from collections import Counter, defaultdict
from tokenizers import Tokenizer

ROOT = Path('__PROJECT_ROOT__')
UNI = ROOT / 'work_dirs/unified_train_data_20261217'
STAGE = ROOT / 'work_dirs/formal_stage2_20261217'
SD = ROOT / 'work_dirs/seed_direct_prod_C_20261215'
COGS = ROOT / 'work_dirs/dpo_prod_6944_sonnet55_20261212'

def log(m): print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

def qstem(q):
    q = re.sub(r'^(?:Image \d+<image>\n)+', '', str(q or ''))
    q = re.sub(r'^\s*These are frames of a video\.?\s*', '', q, flags=re.I)
    markers = [r'\n\s*Options?\s*:', r'\n\s*A[\.\)]\s', r'\n\s*A:\s', r'\n\s*Answer\s',
               r'\n\s*Solve the spatial question', r'\n\s*Write one to three', r'\n\s*Please answer',
               r'\n\s*Respond with', r'\n\s*Give ']
    cut = len(q)
    for pat in markers:
        m = re.search(pat, q, re.I)
        if m and m.start() < cut: cut = m.start()
    return ' '.join(q[:cut].lower().split())

def classify_path(p):
    p = str(p or '')
    if '/holi_spatial/' in p or 'HoliSpatial' in p: return 'holispatial'
    if 'MV-STRIDE' in p or '/mv_stride/' in p: return 'mv_stride'
    if '/vdrop/' in p: return 'vdrop'
    if '/images/vsi/' in p or '/vsi_train_' in p or '/vsi_extra_' in p: return 'vsi_590k'
    return 'other'

def raw_scene_tokens(paths):
    toks = set()
    for p in paths:
        p = str(p or '')
        for seg in Path(p).parts:
            if re.fullmatch(r'scene\d{4}_\d{2}', seg): toks.add(seg)
        for pat in [r'/images/vsi/([^/]+)/', r'/HoliSpatial[^/]*/images/([^/]+)/', r'/holi_spatial/.*?/images/([^/]+)/',
                    r'/vdrop/([^/]+)/', r'/MV-STRIDE/images/(?:infinigen|scannetpp)/([^/]+)/',
                    r'/mv_stride/images/(?:infinigen|scannetpp)/([^/]+)/', r'/vsi_train_\d+/images/([^/]+)/', r'/vsi_extra_\d+/images/([^/]+)/']:
            m = re.search(pat, p)
            if m: toks.add(m.group(1))
    return toks

def scene_key(family, paths, fallback):
    toks = raw_scene_tokens(paths)
    if toks:
        return family + ':' + sorted(toks)[0]
    # targeted patterns by family
    return None

def load_cases_map(case_paths):
    mp = {}
    for p in case_paths:
        p = Path(p)
        if not p.is_file(): continue
        with p.open(errors='ignore') as f:
            for line in f:
                if '"pair":' not in line or 'direct:' not in line: continue
                try: x = json.loads(line)
                except Exception: continue
                pr = x.get('pair')
                if not isinstance(pr, dict): continue
                pid = str(pr.get('id') or '')
                if not pid: continue
                mp[pid] = {
                    'combination': x.get('combination'), 'edited': x.get('edited'), 'edit_role': x.get('edit_role'),
                    'case_status': x.get('status'), 'mechanism': x.get('mechanism'),
                    'review_edited': x.get('review_edited'), 'audit_flags': x.get('audit_flags'),
                    'same_answer': x.get('same_answer'), 'same_text': x.get('same_text'),
                    'label_issue': x.get('label_issue'), 'initial_gap': x.get('initial_gap'),
                    'gt': x.get('gt'), 'options': x.get('options'), 'question': x.get('question'), 'source': x.get('source'),
                }
    return mp

def load_provenance_map(p):
    mp = {}
    p = Path(p)
    if not p.is_file(): return mp
    for line in p.read_text(encoding='utf-8', errors='ignore').splitlines():
        if not line.strip(): continue
        try: x = json.loads(line)
        except Exception: continue
        pid = str(x.get('pair_id') or '')
        if not pid: continue
        mp[pid] = {'combination': x.get('combination'), 'edited': x.get('edited'), 'edit_role': x.get('edit_role'),
                   'case_status': x.get('status'), 'mechanism': x.get('mechanism'), 'review_edited': False,
                   'audit_flags': x.get('audit_flags'), 'same_answer': None, 'same_text': None,
                   'label_issue': None, 'initial_gap': None, 'gt': None, 'options': None, 'question': x.get('question'),
                   'source': x.get('source')}
    return mp

def pct(vals, p):
    if not vals: return None
    s = sorted(vals); k = (len(s)-1)*p/100; f = math.floor(k); c = min(f+1, len(s)-1)
    return round(s[f] + (s[c]-s[f])*(k-f), 2)

def summarize_rows(rows):
    def col(it, k): return it[k]
    n = len(rows)
    if not n: return {'n': 0}
    ch = [it['len_chosen'] for it in rows]; rj = [it['len_rejected'] for it in rows]
    diff = [it['diff'] for it in rows]; ratio = [it['ratio'] for it in rows]
    return {
        'n': n,
        'chosen': {'mean': round(sum(ch)/n, 1), 'p50': pct(ch, 50), 'p95': pct(ch, 95), 'max': max(ch)},
        'rejected': {'mean': round(sum(rj)/n, 1), 'p50': pct(rj, 50), 'p95': pct(rj, 95), 'max': max(rj)},
        'diff_chosen_minus_rejected': {'mean': round(sum(diff)/n, 1), 'p50': pct(diff, 50), 'p95': pct(diff, 95), 'min': min(diff), 'max': max(diff)},
        'ratio_chosen_over_rejected': {'mean': round(sum(ratio)/n, 3), 'p50': pct(ratio, 50), 'p95': pct(ratio, 95)},
        'chosen_longer_pct': round(100*sum(1 for x in diff if x > 0)/n, 2),
        'equal_pct': round(100*sum(1 for x in diff if x == 0)/n, 2),
        'chosen_shorter_pct': round(100*sum(1 for x in diff if x < 0)/n, 2),
    }

def main():
    t0 = time.time()
    tok = Tokenizer.from_file('__MODELS_DIR__/Qwen3.5-4B/tokenizer.json')
    # benchmark leak sets
    leak_sets = json.load(open(STAGE / 'data/bench_leak_sets.json'))
    q_stems = set(leak_sets['q_stems']); eval_scenes = set(leak_sets['eval_scenes'])
    bench_img_paths = set(leak_sets['bench_img_paths']); bench_img_names = set(leak_sets['bench_img_names'])
    log(f"benchmarks stems={len(q_stems)} scenes={len(eval_scenes)} img_paths={len(bench_img_paths)}")

    manifest = [json.loads(l) for l in open(UNI / 'train_unified_manifest.jsonl') if l.strip()]
    log(f"unified manifest rows={len(manifest)}")

    # seed-direct case metadata maps: bulk chunks + existing
    bulk_case_map = {}
    for p in sorted(SD.glob('runs/bulk_chunk*/cases.jsonl')):
        chunk = p.parent.name
        # map filtered to selected chunk ids later; just merge all chunks (keys direct:hash unique)
        mp = load_cases_map([p])
        for k, v in mp.items():
            v['chunk'] = chunk
            bulk_case_map[k] = v
    log(f"bulk cases mapped={len(bulk_case_map)}")
    existing_specs = [
        ('existing_school', ROOT/'work_dirs/seed_direct_school_production_20261215/dpo_training.jsonl', ROOT/'work_dirs/seed_direct_school_production_20261215/provenance.jsonl', 'provenance'),
        ('existing_C25', ROOT/'work_dirs/seed_direct_C25_final_20261215/dpo_training.jsonl', ROOT/'work_dirs/seed_direct_C25_final_20261215/cases.jsonl', 'cases'),
        ('existing_C100', ROOT/'work_dirs/seed_direct_C100_final_20261215/dpo_training.jsonl', ROOT/'work_dirs/seed_direct_C100_final_20261215/cases.jsonl', 'cases'),
    ]
    for nm in ['c32', 'c48', 'c64', 'c96', 'c128']:
        existing_specs.append((f'existing_sweep_{nm}', SD/f'runs/{nm}/dpo_training.jsonl', SD/f'runs/{nm}/cases.jsonl', 'cases'))
    existing_maps = {}
    for comp, dp, mp_path, kind in existing_specs:
        if not dp.is_file(): continue
        ids = {str(json.loads(l).get('id')) for l in dp.read_text().splitlines() if l.strip()}
        mp = load_provenance_map(mp_path) if kind == 'provenance' else load_cases_map([mp_path])
        mp = {k: v for k, v in mp.items() if k in ids}
        # fill missing from provenance if needed
        existing_maps[comp] = mp
        log(f"  {comp} ids={len(ids)} meta={len(mp)}")

    # synth manifest metadata (session sources + sample metadata)
    sess_sources = {}; cogs_sample_meta = {}
    for p in glob.glob(str(COGS / 'synth/*/manifest.json')):
        try: b = json.load(open(p))
        except Exception: continue
        sid = b.get('session_id'); srcs = []
        for m in (b.get('media') or {}).values():
            if isinstance(m, dict) and m.get('source'): srcs.append(str(m['source']))
        sess_sources[sid] = srcs
        audit_outcomes = (b.get('audit') or {}).get('outcomes') or {}
        for s in b.get('samples') or []:
            if s.get('id') is None: continue
            sid_sample = str(s['id'])
            cogs_sample_meta[f"{sid}:{sid_sample}"] = {
                'preference_strategy': s.get('preference_strategy'), 'error_type': s.get('error_type'),
                'sample_status': s.get('status'), 'negative_edit': s.get('negative_edit') is not None,
                'pair_validation': s.get('pair_validation'), 'audit_outcome': audit_outcomes.get(sid_sample),
                'manifest_question': b.get('question'), 'manifest_gt': b.get('ground_truth'),
                'trajectory_answer': s.get('trajectory_answer'), 'label': s.get('label'),
            }
    log(f"synth manifests sessions={len(sess_sources)} sample_meta={len(cogs_sample_meta)}")

    # first10K membership
    f10 = set()
    p10 = ROOT / 'work_dirs/qwen35_formal_10k_B_20261217/data/selection_manifest.jsonl'
    if p10.is_file():
        for l in p10.read_text().splitlines():
            if l.strip(): f10.add(str(json.loads(l).get('source_id')))

    # iterate unified rows + manifest, enrich, tokenize
    enriched = []; lengths_ch = []; lengths_rj = []
    n_total = n_video = 0; missing_scene = 0; image_paths_all = set(); image_refs = 0
    q_keys = Counter(); scene_keys = Counter(); image_paths_counter = Counter()
    contam = Counter(); contam_examples = []
    rows_f10 = []
    out_path = STAGE / 'data' / 'enriched_manifest.jsonl'
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # batch tokenizer? tokenizing per row is fine
    with open(UNI / 'train_unified_swift.jsonl', encoding='utf-8') as frow, out_path.open('w', encoding='utf-8') as fout:
        for idx, (m, line) in enumerate(zip(manifest, frow), 1):
            row = json.loads(line)
            content = row['messages'][0]['content']; chosen = row['messages'][1]['content']; rejected = row['rejected_response']
            imgs = row['images']; nimg = len(imgs); is_video = nimg >= 16
            lc = len(tok.encode(chosen, add_special_tokens=False).ids)
            lr = len(tok.encode(rejected, add_special_tokens=False).ids)
            diff = lc - lr; ratio = (lc / lr) if lr > 0 else (float(lc) if lc > 0 else 0.0)
            origin = m['origin']; comp = m['component']; sid = str(m['source_id'])
            srcfam = m['source_family']; session = str(m.get('session_id') or '')
            # case / cogs metadata
            meta = {}
            media_paths = []
            if origin == 'seed_direct_bulk':
                meta = bulk_case_map.get(sid, {})
            elif origin == 'seed_direct_existing':
                meta = existing_maps.get(comp, {}).get(sid, {})
            elif origin == 'cogs_trajectory':
                meta = cogs_sample_meta.get(sid, {})
                media_paths = sess_sources.get(session, [])
                srcfam = (Counter(classify_path(p) for p in media_paths).most_common(1)[0][0] if media_paths else 'unknown')
            elif origin == 'cogs_seed_pairs':
                meta = {'preference_strategy': 'original_seed'}
                media_paths = sess_sources.get(session, [])
                srcfam = (Counter(classify_path(p) for p in media_paths).most_common(1)[0][0] if media_paths else 'unknown')
            paths_for_scene = list(imgs) + list(media_paths)
            sc_toks = raw_scene_tokens(paths_for_scene)
            sk = (srcfam + ':' + sorted(sc_toks)[0]) if sc_toks else None
            if sk is None:
                missing_scene += 1
                sk = f'unknown:{origin}:{sid}'
            # benchmark leak flags
            st = qstem(content)
            q_leak = st in q_stems
            scene_leak = bool(sc_toks & eval_scenes)
            img_path_leak = any(os.path.abspath(p) in bench_img_paths for p in imgs)
            img_name_leak = any(os.path.basename(p) in bench_img_names for p in imgs)
            if q_leak or scene_leak or img_path_leak:
                contam[f'{origin}:{comp}:{srcfam}:q={int(q_leak)},s={int(scene_leak)},i={int(img_path_leak)}'] += 1
                if len(contam_examples) < 20 and (q_leak or scene_leak):
                    contam_examples.append({'line_index': idx, 'source_id': sid, 'origin': origin, 'component': comp,
                                            'q_leak': q_leak, 'scene_leak': scene_leak, 'scene': sk})
            # combo / edit fields
            if origin in ('seed_direct_bulk', 'seed_direct_existing'):
                combo = meta.get('combination'); edited = meta.get('edited'); edit_role = meta.get('edit_role')
                case_status = meta.get('case_status'); mechanism = meta.get('mechanism'); review_edited = meta.get('review_edited')
                audit_flags = meta.get('audit_flags'); same_answer = meta.get('same_answer'); label_issue = meta.get('label_issue')
                gt = meta.get('gt'); options = meta.get('options')
            elif origin == 'cogs_trajectory':
                combo = meta.get('preference_strategy') or 'unknown'; edited = (meta.get('preference_strategy') == 'controlled_edit'); edit_role = None
                case_status = meta.get('sample_status'); mechanism = meta.get('error_type'); review_edited = None
                audit_flags = None; same_answer = None; label_issue = None; gt = meta.get('manifest_gt'); options = None
            else:
                combo = 'original_seed'; edited = False; edit_role = None; case_status = 'original'; mechanism = None
                review_edited = None; audit_flags = None; same_answer = None; label_issue = None; gt = None; options = None
            rec = {
                'line_index': idx, 'uid': m['uid'], 'origin': origin, 'component': comp, 'source_family': srcfam,
                'source_id': sid, 'session_id': session, 'chunk': m.get('chunk'), 'pair_type': m.get('pair_type'),
                'n_images': nimg, 'is_video': is_video, 'scene_key': sk, 'has_scene': bool(sc_toks),
                'orig_combination': combo, 'edited': edited, 'edit_role': edit_role, 'edit_direction': (edit_role if edit_role else ('none' if edited is False else None)),
                'case_status': case_status, 'mechanism': mechanism, 'review_edited': review_edited,
                'audit_flags': audit_flags, 'same_answer': same_answer, 'label_issue': label_issue,
                'error_type': m.get('error_type'), 'gt': gt, 'options': options,
                'len_chosen': lc, 'len_rejected': lr, 'diff': diff, 'ratio': round(ratio, 4),
                'chosen_longer': bool(diff > 0), 'is_first10k': sid in f10,
                'q_leak': q_leak, 'scene_leak': scene_leak, 'image_path_leak': img_path_leak, 'image_name_leak': img_name_leak,
            }
            enriched.append(rec)
            fout.write(json.dumps(rec, ensure_ascii=False) + '\n')
            lengths_ch.append(lc); lengths_rj.append(lr)
            n_total += 1
            if is_video: n_video += 1
            image_refs += nimg
            for p in imgs:
                ap = os.path.abspath(str(p)); image_paths_all.add(ap); image_paths_counter[ap] += 1
            q_keys[st] += 1; scene_keys[sk] += 1
            if idx % 20000 == 0: log(f"processed {idx}")
    log(f"enriched rows={len(enriched)} in {time.time()-t0:.1f}s")

    # diagnostics summaries
    def summarize_group(rows, keyfn):
        groups = defaultdict(list)
        for r in rows: groups[keyfn(r)].append(r)
        return {str(k): summarize_rows(v) for k, v in sorted(groups.items(), key=lambda kv: str(kv[0]))}
    summ = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'tokenizer': '__MODELS_DIR__/Qwen3.5-4B/tokenizer.json (Qwen3.5 tokenizer, add_special_tokens=False)',
        'overall': summarize_rows(enriched),
        'by_origin': summarize_group(enriched, lambda r: r['origin']),
        'by_origin_component': summarize_group(enriched, lambda r: f"{r['origin']}:{r['component']}"),
        'by_source_family': summarize_group(enriched, lambda r: f"{r['origin']}:{r['source_family']}"),
        'by_original_combination': summarize_group(enriched, lambda r: f"{r['origin']}:{r['orig_combination']}"),
        'by_edited': summarize_group(enriched, lambda r: f"{r['origin']}:edited={r['edited']}"),
        'by_edit_direction': summarize_group(enriched, lambda r: f"{r['origin']}:{r['edit_direction']}"),
        'by_origin_combination_edited_role': summarize_group(enriched, lambda r: f"{r['origin']}:{r['orig_combination']}:edited={r['edited']}:role={r['edit_role']}"),
        'first10k': summarize_rows([r for r in enriched if r['is_first10k']]),
        'first10k_by_origin': summarize_group([r for r in enriched if r['is_first10k']], lambda r: f"{r['origin']}:{r['orig_combination']}:edited={r['edited']}:role={r['edit_role']}"),
        'data_uniqueness_and_contamination': {
            'rows': n_total,
            'unique_question_stems': len(q_keys),
            'unique_source_ids': len({r['source_id'] for r in enriched}),
            'unique_scenes': len(scene_keys),
            'rows_with_scene': n_total - missing_scene,
            'rows_without_scene': missing_scene,
            'unique_image_paths': len(image_paths_all),
            'image_refs_total': image_refs,
            'video_rows': n_video,
            'benchmark_question_leak_rows': sum(1 for r in enriched if r['q_leak']),
            'benchmark_scene_leak_rows': sum(1 for r in enriched if r['scene_leak']),
            'benchmark_image_path_leak_rows': sum(1 for r in enriched if r['image_path_leak']),
            'benchmark_image_name_leak_rows': sum(1 for r in enriched if r['image_name_leak']),
            'contamination_breakdown': dict(contam),
            'contamination_examples': contam_examples,
            'first10k_rows': sum(1 for r in enriched if r['is_first10k']),
            'first10k_contamination_rows': sum(1 for r in enriched if r['is_first10k'] and (r['q_leak'] or r['scene_leak'] or r['image_path_leak'])),
        },
    }
    (STAGE / 'results' / 'data_diagnostics_length.json').write_text(json.dumps(summ, indent=2, ensure_ascii=False))
    log('DONE diagnostics; overall ' + json.dumps(summ['overall'], ensure_ascii=False))
    log('contam ' + json.dumps(summ['data_uniqueness_and_contamination'], ensure_ascii=False)[:1200])
    log(f'elapsed {time.time()-t0:.1f}s')

if __name__ == '__main__':
    main()
