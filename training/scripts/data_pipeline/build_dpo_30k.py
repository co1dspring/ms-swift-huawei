#!/usr/bin/env python3
"""Build frozen 30K DPO dataset for stage-2 formal experiment.

Sources: 10K audited CoGS trajectory steps + 2K CoGS seed pairs + 18K seed-direct
(9000 natural AD kept unedited, 5400 AA negative-edit corruption, 2700 DD positive repair,
900 other high-quality preference pairs). Clean-train only (benchmark-leak & fixed-val-scene
excluded), no reuse of the 5K SFT rows, no exact-question duplication across the 30K,
global scene concentration cap, extreme length-difference pairs separately audited and
excluded (non-extreme inventory is sufficient for every quota).
"""
import collections
import glob
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path('__PROJECT_ROOT__')
STAGE = ROOT / 'work_dirs/formal_stage2_20261217'
UNI = ROOT / 'work_dirs/unified_train_data_20261217/train_unified_swift.jsonl'
SEED = 20261217
EXTREME_DIFF = 100
EXTREME_RATIO_HI = 4.0
EXTREME_RATIO_LO = 0.25
GLOBAL_SCENE_CAPS = [20, 25, 30, 40, 60]
SESSION_CAP_COGS_TRAJ = 4

TARGETS = {
    'nat_ad': 9000,
    'cogs_traj': 10000,
    'other_direct': 900,
    'cogs_seed': 2000,
    'dd_pos': 2700,
    'aa_neg': 5400,
}
GROUP_LABEL = {
    'nat_ad': 'seed_direct_natural_AD_kept_unedited',
    'cogs_traj': 'cogs_trajectory_audited',
    'other_direct': 'seed_direct_other_high_quality',
    'cogs_seed': 'cogs_seed_pairs_original',
    'dd_pos': 'seed_direct_DD_positive_repair',
    'aa_neg': 'seed_direct_AA_negative_corruption',
}
# process tight pools first for global scene-cap feasibility; direct-group qkey overlaps favor nat_ad first
GROUP_ORDER = ['nat_ad', 'cogs_traj', 'other_direct', 'cogs_seed', 'dd_pos', 'aa_neg']


def sha1(s):
    return hashlib.sha1(str(s).encode('utf-8')).hexdigest()


def combo_sig(r):
    if r['edited'] is False and r['edit_role'] in (None, 'negative'):
        return f"{r['orig_combination']}:kept"
    if r['edit_role'] is None:
        return f"{r['orig_combination']}:unedited"
    return f"{r['orig_combination']}:{r['edit_role']}"


def stratum_key(g, r):
    if g == 'cogs_traj':
        return (r['source_family'], r['mechanism'] or 'none', r['pair_type'] or 'none')
    if g == 'cogs_seed':
        return (r['source_family'], bool(r['is_video']))
    if g == 'other_direct':
        return (r['source_family'], bool(r['is_video']), combo_sig(r), r['mechanism'] or 'none')
    return (r['source_family'], bool(r['is_video']), r['mechanism'] or 'none')


def balance_score(r):
    lc = max(int(r['len_chosen']), 1)
    lr = max(int(r['len_rejected']), 1)
    return abs(int(r['diff'])) + 4.0 * abs(math.log(lc / lr))


def is_extreme(r):
    return (abs(int(r['diff'])) >= EXTREME_DIFF or float(r['ratio']) >= EXTREME_RATIO_HI
            or float(r['ratio']) <= EXTREME_RATIO_LO)


def load_audit():
    audit = {}
    for p in glob.glob(str(ROOT / 'work_dirs/dpo_prod_6944_sonnet55_20261212/synth/*/manifest.json')):
        try:
            b = json.load(open(p))
        except Exception:
            continue
        sid = b.get('session_id')
        ao = (b.get('audit') or {}).get('outcomes') or {}
        for smp in b.get('samples') or []:
            if smp.get('id') is not None:
                audit[f"{sid}:{smp.get('id')}"] = ao.get(str(smp.get('id')))
    return audit


def allocate_quotas(counts, target):
    """Largest-remainder proportional allocation, min 1 per non-empty stratum."""
    strata = sorted(counts)
    total_n = sum(counts.values())
    if target >= total_n:
        return {s: counts[s] for s in strata}
    raw = {s: target * counts[s] / total_n for s in strata}
    q = {s: max(1, int(math.floor(raw[s]))) for s in strata}
    # adjust down if min-1 pushed over target
    while sum(q.values()) > target:
        cand = [s for s in strata if q[s] > 1]
        if not cand:
            break
        s = max(cand, key=lambda x: (q[x] - raw[x], q[x], x))
        q[s] -= 1
    # distribute remainder by largest fractional part, bounded by available count
    while sum(q.values()) < target:
        cand = [s for s in strata if q[s] < counts[s]]
        if not cand:
            break
        s = max(cand, key=lambda x: (raw[x] - q[x], counts[x] - q[x], x))
        q[s] += 1
    return q


def select_with_cap(cap, data):
    """Deterministic selection of all groups under one global scene cap. Returns (selected, info)."""
    selected = []
    used_qkeys = set()
    scene_counts = Counter()
    session_counts = Counter()
    info = {}
    for g in GROUP_ORDER:
        target = TARGETS[g]
        cand_ids = data['eligible'][g]
        by = data['by_idx']
        qkey = data['qkey']
        strata = defaultdict(list)
        for i in cand_ids:
            strata[stratum_key(g, by[i])].append(i)
        counts = {s: len(v) for s, v in strata.items()}
        quotas = allocate_quotas(counts, target)
        g_selected = []
        stratum_filled = Counter()
        # sort each stratum by balance score, deterministic tie
        for s, ids in strata.items():
            ids_sorted = sorted(ids, key=lambda i: (balance_score(by[i]), sha1(f'{SEED}:{by[i]["uid"]}'), i))
            strata[s] = ids_sorted
            need = quotas[s]
            for i in ids_sorted:
                if need <= 0:
                    break
                r = by[i]
                qk = qkey[i]
                if qk in used_qkeys:
                    continue
                sk = r['scene_key']
                if scene_counts[sk] >= cap:
                    continue
                if g == 'cogs_traj' and session_counts[r.get('session_id') or r['source_id']] >= SESSION_CAP_COGS_TRAJ:
                    continue
                g_selected.append((i, 'stratum_quota', s))
                used_qkeys.add(qk)
                scene_counts[sk] += 1
                if g == 'cogs_traj':
                    session_counts[r.get('session_id') or r['source_id']] += 1
                stratum_filled[s] += 1
                need -= 1
        # fill any shortfall from all remaining candidates of this group
        sel_ids = {i for i, _, _ in g_selected}
        if len(g_selected) < target:
            remaining = [i for i in cand_ids if i not in sel_ids]
            remaining.sort(key=lambda i: (balance_score(by[i]), sha1(f'{SEED}:{by[i]["uid"]}'), i))
            for i in remaining:
                if len(g_selected) >= target:
                    break
                r = by[i]
                qk = qkey[i]
                if qk in used_qkeys:
                    continue
                sk = r['scene_key']
                if scene_counts[sk] >= cap:
                    continue
                if g == 'cogs_traj' and session_counts[r.get('session_id') or r['source_id']] >= SESSION_CAP_COGS_TRAJ:
                    continue
                g_selected.append((i, 'fill', stratum_key(g, r)))
                used_qkeys.add(qk)
                scene_counts[sk] += 1
                if g == 'cogs_traj':
                    session_counts[r.get('session_id') or r['source_id']] += 1
        selected.extend((g, i, p, s) for i, p, s in g_selected)
        info[g] = {
            'target': target, 'eligible': len(cand_ids), 'strata': len(strata),
            'selected': len(g_selected), 'shortfall': target - len(g_selected),
            'stratum_fill_pass': sum(1 for _, p, _ in g_selected if p == 'stratum_quota'),
            'fill_pass': sum(1 for _, p, _ in g_selected if p == 'fill'),
            'strata_covered': len({s for _, _, s in g_selected}),
        }
    return selected, info


def main():
    t0 = time.time()
    rows = [json.loads(l) for l in open(STAGE / 'data/enriched_manifest.jsonl', encoding='utf-8')]
    by_idx = {r['line_index']: r for r in rows}
    split = json.load(open(STAGE / 'splits/scene_split.json'))
    val_scenes = set(split['val_scenes'])
    sft_ids = set(json.loads(l)['line_index'] for l in open(STAGE / 'data/sft_5k_manifest.jsonl', encoding='utf-8'))
    audit = load_audit()

    pools = {}
    for g in TARGETS:
        ids = json.load(open(STAGE / f'results/dpo_pool_{g}_pass_ids.json'))
        pools[g] = set(ids)

    eligible = {}
    extreme = {}
    filter_stats = {}
    filter_extra = {}
    for g in TARGETS:
        ext = []
        ok = []
        stats = Counter({'pool_pass': len(pools[g])})
        for i in sorted(pools[g]):
            r = by_idx[i]
            # safety assertions: clean train, not val, not SFT
            if r['q_leak'] or r['scene_leak'] or r['image_path_leak'] or r['scene_key'] in val_scenes:
                stats['contaminated_or_val'] += 1
                continue
            if i in sft_ids:
                stats['sft_overlap_removed'] += 1
                continue
            if int(r['n_images']) < 1:
                stats['no_images'] += 1
                continue
            if g == 'nat_ad' and r.get('edit_role') is not None:
                stats['nat_ad_edit_role_nonnull'] += 1
                continue
            if g == 'other_direct' and r.get('label_issue'):
                stats['other_label_issue'] += 1
                continue
            if g == 'cogs_traj' and audit.get(str(r['source_id'])) != 'agrees':
                stats['audit_not_agrees'] += 1
                continue
            if is_extreme(r):
                ext.append(i)
                stats['extreme_length_excluded'] += 1
                continue
            ok.append(i)
        eligible[g] = ok
        extreme[g] = ext
        stats['eligible_non_extreme'] = len(ok)
        filter_stats[g] = dict(stats)
        print(g, dict(stats), flush=True)

    # select top extreme examples for separate audit report
    extreme_example_ids = set()
    extreme_examples = {}
    for g, ext in extreme.items():
        ext_sorted = sorted(ext, key=lambda i: (abs(by_idx[i]['diff']), float(by_idx[i]['ratio']), i), reverse=True)
        pick = ext_sorted[:12]
        # also include highest ratio and lowest ratio examples
        pick += sorted(ext, key=lambda i: (float(by_idx[i]['ratio']), i), reverse=True)[:4]
        pick += sorted(ext, key=lambda i: (float(by_idx[i]['ratio']), i))[:4]
        for i in dict.fromkeys(pick):
            extreme_example_ids.add(i)
            extreme_examples[i] = g

    need_ids = set()
    for g in TARGETS:
        need_ids.update(eligible[g])

    # pass 1: compute qkeys and capture extreme example previews
    qkey = {}
    ex_preview = {}
    print(f'pass1 scanning {len(need_ids)} candidate rows', flush=True)
    with open(UNI, encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            if i not in need_ids and i not in extreme_example_ids:
                continue
            row = json.loads(line)
            if i in need_ids:
                text = row['messages'][0]['content']
                rawq = re.sub(r'^(?:Image \d+<image>\n)+', '', text)
                qkey[i] = sha1(rawq[:1200])
            if i in extreme_example_ids:
                row_preview = {
                    'line_index': i, 'group': extreme_examples[i],
                    'source_id': by_idx[i]['source_id'], 'origin': by_idx[i]['origin'],
                    'source_family': by_idx[i]['source_family'], 'n_images': by_idx[i]['n_images'],
                    'is_video': by_idx[i]['is_video'],
                    'orig_combination': by_idx[i]['orig_combination'], 'edited': by_idx[i]['edited'],
                    'edit_role': by_idx[i]['edit_role'], 'pair_type': by_idx[i]['pair_type'],
                    'mechanism': by_idx[i]['mechanism'],
                    'len_chosen': by_idx[i]['len_chosen'], 'len_rejected': by_idx[i]['len_rejected'],
                    'diff': by_idx[i]['diff'], 'ratio': by_idx[i]['ratio'],
                    'prompt_preview': re.sub(r'\s+', ' ', row['messages'][0]['content'])[:400],
                    'chosen_preview': re.sub(r'\s+', ' ', row['messages'][1]['content'])[:300],
                    'rejected_preview': re.sub(r'\s+', ' ', str(row.get('rejected_response')))[:300],
                }
                ex_preview[i] = row_preview
    print(f'pass1 done qkeys={len(qkey)} extreme_examples={len(ex_preview)} elapsed={time.time()-t0:.1f}s', flush=True)
    if len(qkey) != len(need_ids):
        missing = list(need_ids - set(qkey))[:5]
        raise RuntimeError(f'missing qkeys {len(need_ids)-len(qkey)} examples={missing}')

    data = {'eligible': eligible, 'by_idx': by_idx, 'qkey': qkey}
    chosen_cap = None
    selected = None
    info = None
    for cap in GLOBAL_SCENE_CAPS:
        selected, info = select_with_cap(cap, data)
        total_short = sum(v['shortfall'] for v in info.values())
        group_summary = ", ".join(f"{g}:{info[g]['selected']}" for g in GROUP_ORDER)
        print(f'selection cap={cap} total_selected={len(selected)} shortfall={total_short} per_group={{{group_summary}}}', flush=True)
        if total_short == 0 and len(selected) == sum(TARGETS.values()):
            chosen_cap = cap
            break
    if chosen_cap is None:
        raise RuntimeError(f'selection failed to fill all targets; last info={info}')

    # global invariants on selected
    sel_ids = [i for _, i, _, _ in selected]
    assert len(sel_ids) == len(set(sel_ids)) == sum(TARGETS.values())
    assert len({qkey[i] for i in sel_ids}) == len(sel_ids), 'duplicate exact question prompt in 30K selection'
    assert len({by_idx[i]['source_id'] for i in sel_ids}) == len(sel_ids), 'duplicate source_id'
    assert max(Counter(by_idx[i]['scene_key'] for i in sel_ids).values()) <= chosen_cap

    # shuffle final order deterministic
    rng = random.Random(SEED + 1)
    rng.shuffle(selected)

    # pass 2: write raw swift JSONL + manifest in final order
    out_dir = STAGE / 'data'
    raw_path = out_dir / 'dpo_30k.jsonl'
    man_path = out_dir / 'dpo_30k_manifest.jsonl'
    order_info = {}
    with open(UNI, encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            if i in sel_ids:
                order_info[i] = json.loads(line)
    assert len(order_info) == len(sel_ids)
    manifest = []
    with open(raw_path, 'w', encoding='utf-8') as fr, open(man_path, 'w', encoding='utf-8') as fm:
        for n, (g, i, pass_label, stratum) in enumerate(selected, 1):
            r = by_idx[i]
            row = order_info[i]
            srow = {'messages': row['messages'], 'images': row['images'], 'rejected_response': row['rejected_response']}
            fr.write(json.dumps(srow, ensure_ascii=False) + '\n')
            m = {
                'uid': f'dpo30k:{n:05d}', 'line_index': i, 'group': g, 'category': GROUP_LABEL[g],
                'origin': r['origin'], 'component': r['component'], 'source_family': r['source_family'],
                'source_id': r['source_id'], 'session_id': r.get('session_id'), 'scene_key': r['scene_key'],
                'orig_combination': r['orig_combination'], 'edited': r['edited'], 'edit_role': r['edit_role'],
                'pair_type': r['pair_type'], 'mechanism': r['mechanism'], 'case_status': r['case_status'],
                'n_images': r['n_images'], 'is_video': r['is_video'],
                'len_chosen': r['len_chosen'], 'len_rejected': r['len_rejected'],
                'diff': r['diff'], 'ratio': r['ratio'], 'chosen_longer': r['chosen_longer'],
                'qkey_sha1': qkey[i], 'audit_outcome': audit.get(str(r['source_id'])) if g == 'cogs_traj' else None,
                'selection_pass': pass_label, 'balance_score': round(balance_score(r), 4),
            }
            fm.write(json.dumps(m, ensure_ascii=False) + '\n')
            manifest.append(m)

    # report statistics
    def stats_for(sub):
        if not sub:
            return {}
        dif = [x['diff'] for x in sub]
        rat = [x['ratio'] for x in sub]
        lc = [x['len_chosen'] for x in sub]
        lr = [x['len_rejected'] for x in sub]
        def q(v, p):
            s = sorted(v)
            return s[min(len(s) - 1, int(p * len(s)))]
        return {
            'n': len(sub),
            'len_chosen': {'mean': round(sum(lc) / len(lc), 2), 'p50': q(lc, .5), 'p95': q(lc, .95), 'max': max(lc)},
            'len_rejected': {'mean': round(sum(lr) / len(lr), 2), 'p50': q(lr, .5), 'p95': q(lr, .95), 'max': max(lr)},
            'diff': {'mean': round(sum(dif) / len(dif), 2), 'p50': q(dif, .5), 'p95': q(dif, .95), 'min': min(dif), 'max': max(dif)},
            'ratio': {'mean': round(sum(rat) / len(rat), 3), 'p50': round(q(rat, .5), 3), 'p95': round(q(rat, .95), 3), 'max': round(max(rat), 3)},
            'chosen_longer_pct': round(100.0 * sum(1 for x in sub if x['chosen_longer']) / len(sub), 2),
            'equal_pct': round(100.0 * sum(1 for x in sub if x['diff'] == 0) / len(sub), 2),
            'n_images_mean': round(sum(x['n_images'] for x in sub) / len(sub), 2),
            'video_rows': sum(1 for x in sub if x['is_video']),
        }

    scene_counter = Counter(m['scene_key'] for m in manifest)
    sess_counter = Counter(m['session_id'] for m in manifest if m['group'] == 'cogs_traj')
    report = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'seed': SEED,
        'total_rows': len(manifest),
        'targets': TARGETS,
        'achieved': dict(Counter(m['group'] for m in manifest)),
        'selection': {
            'global_scene_cap_used': chosen_cap,
            'global_scene_cap_capacity_attempts': GLOBAL_SCENE_CAPS,
            'session_cap_cogs_traj': SESSION_CAP_COGS_TRAJ,
            'exact_question_qkey_max_occurrences': 1,
            'balance_score': 'abs(diff) + 4*abs(log((len_chosen+1)/(len_rejected+1))) lower is better; deterministic sha1 tie-break',
            'strata': {
                'nat_ad/aa_neg/dd_pos': '(source_family, is_video, mechanism)',
                'other_direct': '(source_family, is_video, combo_sig, mechanism)',
                'cogs_traj': '(source_family, mechanism, pair_type)',
                'cogs_seed': '(source_family, is_video)',
                'allocation': 'largest remainder proportional quotas with min 1 per non-empty stratum; pass2 fills any residual shortfall',
            },
            'selection_order': GROUP_ORDER,
            'group_info': info,
        },
        'filters_before_selection': filter_stats,
        'extreme_length_rule': {
            'abs_diff_tokens_ge': EXTREME_DIFF,
            'ratio_ge': EXTREME_RATIO_HI,
            'ratio_le': EXTREME_RATIO_LO,
            'excluded_all_from_training': True,
            'audit_file': str(STAGE / 'results/dpo_extreme_length_audit.json'),
        },
        'hygiene': {
            'clean_train_only': True,
            'val_scenes_excluded': True,
            'sft_5k_overlap_excluded': True,
            'source_id_unique': len({m['source_id'] for m in manifest}),
            'line_index_unique': len({m['line_index'] for m in manifest}),
            'qkey_unique': len({m['qkey_sha1'] for m in manifest}),
            'scene_unique': len(scene_counter),
            'scene_max_rows': max(scene_counter.values()),
            'scene_top10': scene_counter.most_common(10),
            'cogs_traj_sessions_unique': len(sess_counter),
            'cogs_traj_session_max_rows': max(sess_counter.values()) if sess_counter else 0,
            'cogs_traj_session_top10': sess_counter.most_common(10),
        },
        'stats_overall': stats_for(manifest),
        'stats_by_group': {g: stats_for([m for m in manifest if m['group'] == g]) for g in GROUP_ORDER},
        'coverage': {
            'by_origin': dict(Counter(m['origin'] for m in manifest)),
            'by_source_family': dict(Counter(m['source_family'] for m in manifest)),
            'by_group_source_family': {g: dict(Counter(m['source_family'] for m in manifest if m['group'] == g)) for g in GROUP_ORDER},
            'by_pair_type': dict(Counter(str(m['pair_type']) for m in manifest)),
            'by_mechanism': dict(Counter(str(m['mechanism']) for m in manifest)),
            'by_case_status': dict(Counter(str(m['case_status']) for m in manifest)),
            'other_direct_combo_edit': dict(Counter(
                f"{m['orig_combination']}:{'edited_' + str(m['edited'])}:{m['edit_role']}" for m in manifest if m['group'] == 'other_direct')),
            'audit_outcomes_cogs_traj': dict(Counter(str(m['audit_outcome']) for m in manifest if m['group'] == 'cogs_traj')),
        },
        'files': {'raw_jsonl': str(raw_path), 'manifest': str(man_path)},
        'notes': [
            'Stage-2 30K DPO dataset. All rows are clean-train (no benchmark question/scene/image-path leak, no fixed val scene).',
            'SFT-5K selected rows are excluded from DPO pools to avoid cross-stage reuse; inventory remained sufficient for every quota.',
            'Natural AD strictly requires combo AD, kept, edited=False, edit_role=None, not review-edited, not label-issue, chosen GT-correct and rejected GT-wrong.',
            'AA negative-edit and DD positive-repair require repaired non-review-edited pairs with chosen GT-correct and rejected GT-wrong.',
            'Other high-quality direct pairs exclude label_issue-flagged rows, require chosen GT-correct & rejected GT-wrong; review-edited pairs not flagged are allowed here (unlike SFT).',
            'CoGS trajectory steps require audit outcome agrees and complete visual evidence/valid refs; CoGS seed pairs are original seed preference pairs.',
            'Extreme length-difference pairs (|diff|>=100 tokens or ratio>=4 or <=0.25) were audited separately and excluded because non-extreme inventory met all quotas.',
            'First-round 10K DPO empirically used lr=1e-4 (not 5e-6), so the conditional 3e-6 rule does not trigger; stage-2 DPO keeps lr=1e-4 and beta=0.1, LoRA rank8/alpha32/dropout0.05 all-linear.',
        ],
    }
    (STAGE / 'results/dpo_30k_selection_report.json').write_text(json.dumps(report, indent=2, ensure_ascii=False))

    # extreme length audit json
    ext_report = {
        'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
        'rule': {'abs_diff_tokens_ge': EXTREME_DIFF, 'chosen_over_rejected_ratio_ge': EXTREME_RATIO_HI,
                 'chosen_over_rejected_ratio_le': EXTREME_RATIO_LO},
        'note': 'Extreme length-difference candidates after SFT-overlap / label / cleanliness filters, audited separately from training selection; all were excluded from the 30K DPO set because non-extreme inventory was sufficient for every quota. Examples below are for audit traceability.',
        'counts_by_group': {},
        'examples': [],
    }
    for g in GROUP_ORDER:
        ext = extreme[g]
        sub = [by_idx[i] for i in ext]
        flags = Counter()
        for r in sub:
            if abs(int(r['diff'])) >= EXTREME_DIFF: flags['abs_diff_ge_100'] += 1
            if float(r['ratio']) >= EXTREME_RATIO_HI: flags['ratio_ge_4'] += 1
            if float(r['ratio']) <= EXTREME_RATIO_LO: flags['ratio_le_0.25'] += 1
        ext_report['counts_by_group'][g] = {
            'n_extreme': len(sub),
            'flag_counts': dict(flags),
            'selected_into_training': 0,
            'source_family': dict(Counter(r['source_family'] for r in sub)),
            'pair_or_combo': dict(Counter(
                str(r['pair_type']) if g == 'cogs_traj' else combo_sig(r) for r in sub).most_common(15)),
            'chosen_longer_pct': round(100.0 * sum(1 for r in sub if r['chosen_longer']) / len(sub), 2) if sub else None,
            'len_chosen_mean': round(sum(r['len_chosen'] for r in sub) / len(sub), 1) if sub else None,
            'len_rejected_mean': round(sum(r['len_rejected'] for r in sub) / len(sub), 1) if sub else None,
            'max_abs_diff': max((abs(r['diff']) for r in sub), default=None),
            'max_ratio': max((r['ratio'] for r in sub), default=None),
            'min_ratio': min((r['ratio'] for r in sub), default=None),
        }
    for i, g in sorted(extreme_examples.items(), key=lambda x: (x[1], x[0])):
        if i in ex_preview:
            ext_report['examples'].append(ex_preview[i])
    (STAGE / 'results/dpo_extreme_length_audit.json').write_text(json.dumps(ext_report, indent=2, ensure_ascii=False))
    print('written', raw_path, man_path)
    print(json.dumps({k: report[k] for k in ['total_rows', 'achieved', 'hygiene', 'stats_overall']}, ensure_ascii=False)[:2200])
    print(f'done elapsed={time.time()-t0:.1f}s cap={chosen_cap}')


if __name__ == '__main__':
    main()
