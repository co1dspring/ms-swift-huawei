#!/usr/bin/env python3
import json, hashlib, random, math, time
from pathlib import Path
from collections import Counter, defaultdict
STAGE = Path('__PROJECT_ROOT__/work_dirs/formal_stage2_20261217')
SEED = 42
rows = [json.loads(l) for l in open(STAGE / 'data/enriched_manifest.jsonl')]
clean = [r for r in rows if not (r['q_leak'] or r['scene_leak'] or r['image_path_leak'])]

def stratum(r):
    o = r['origin']
    if o == 'cogs_trajectory': return 'cogs_trajectory'
    if o == 'cogs_seed_pairs': return 'cogs_seed_pairs'
    sd = o in ('seed_direct_bulk', 'seed_direct_existing')
    if sd:
        combo = r['orig_combination']
        if combo == 'AD' and r['edited'] is False and r['case_status'] in ('kept', None): return 'seed_direct_natural_AD'
        if combo == 'AA' and r['edited'] is True and r['edit_role'] == 'negative' and not r['review_edited']: return 'seed_direct_AA_negative'
        if combo == 'DD' and r['edited'] is True and r['edit_role'] == 'positive' and not r['review_edited']: return 'seed_direct_DD_positive'
        return 'seed_direct_other'
    return 'other'

for r in clean: r['_stratum'] = stratum(r)
counts = Counter(r['_stratum'] for r in clean)
print('clean', len(clean), 'strata', dict(counts))
def largest_remainder(total, cnt):
    den = sum(cnt.values()); raw = {k: total * v / den for k, v in cnt.items()}
    base = {k: int(raw[k]) for k in cnt}; rem = total - sum(base.values())
    for k in sorted(cnt, key=lambda x: (-(raw[x] - base[x]), x))[:rem]: base[k] += 1
    return base
quota = largest_remainder(500, counts)
print('val quotas', quota, 'sum', sum(quota.values()))

# deterministic scene ordering
scenes = defaultdict(list)
for r in clean: scenes[r['scene_key']].append(r)
def sh(s): return hashlib.sha1(f"formal_stage2_scene_split:{SEED}:{s}".encode()).hexdigest()
ordered_scenes = sorted(scenes.keys(), key=lambda s: (sh(s), s))
val_scenes = set(); val_counts = Counter(); val_rows = 0
for s in ordered_scenes:
    if all(val_counts[k] >= quota[k] for k in quota): break
    # add scene if it contributes to any still-needed stratum; adding all scenes in order is fine
    val_scenes.add(s)
    for r in scenes[s]:
        val_counts[r['_stratum']] += 1
    val_rows += len(scenes[s])
print('val_scenes', len(val_scenes), 'val_rows', val_rows, 'val_counts', dict(val_counts))
missing = {k: quota[k] - val_counts[k] for k in quota if val_counts[k] < quota[k]}
assert not missing, missing

# sample fixed 500 stratified by strata from val scenes
rng = random.Random(SEED)
val_pairs = []
for k in sorted(quota):
    cands = sorted([r for s in val_scenes for r in scenes[s] if r['_stratum'] == k], key=lambda x: (x['source_id'], x['line_index']))
    take = rng.sample(cands, quota[k])
    val_pairs.extend(take)
assert len(val_pairs) == 500 and len({r['source_id'] for r in val_pairs}) == 500
val_pairs.sort(key=lambda r: (r['_stratum'], r['source_id']))
(STAGE / 'splits').mkdir(exist_ok=True)
with open(STAGE / 'splits/val_pref_500.jsonl', 'w', encoding='utf-8') as f:
    for i, r in enumerate(val_pairs, 1):
        out = {'val_uid': f'valpref:{i:04d}', 'line_index': r['line_index'], 'uid': r['uid'], 'origin': r['origin'],
               'component': r['component'], 'source_family': r['source_family'], 'source_id': r['source_id'],
               'scene_key': r['scene_key'], 'stratum': r['_stratum'], 'orig_combination': r['orig_combination'],
               'edited': r['edited'], 'edit_role': r['edit_role'], 'len_chosen': r['len_chosen'], 'len_rejected': r['len_rejected'],
               'diff': r['diff'], 'ratio': r['ratio']}
        f.write(json.dumps(out, ensure_ascii=False) + '\n')
train_rows = [r for r in clean if r['scene_key'] not in val_scenes]
train_counts = Counter(r['_stratum'] for r in train_rows)
split = {
    'created_at': time.strftime('%Y-%m-%dT%H:%M:%S'), 'seed': SEED,
    'split_level': 'scene_key (whole scenes held out together; fixed for all later experiments)',
    'clean_rows': len(clean), 'contaminated_rows_excluded': len(rows) - len(clean),
    'strata_counts_clean': dict(counts), 'val_quota': quota,
    'val_scenes_count': len(val_scenes), 'val_scenes_total_rows': val_rows,
    'val_pref_rows': 500, 'val_pref_file': 'splits/val_pref_500.jsonl',
    'val_scenes': sorted(val_scenes),
    'train_rows': len(train_rows), 'train_strata_counts': dict(train_counts),
    'note': 'All training/validation splits for 5K SFT and 30K DPO must exclude rows with scene_key in val_scenes and exclude benchmark-contaminated rows.',
}
(STAGE / 'splits/scene_split.json').write_text(json.dumps(split, indent=2, ensure_ascii=False))
print('train rows', len(train_rows), 'train strata', dict(train_counts))
print('val pref strata', Counter(r['_stratum'] for r in val_pairs))
