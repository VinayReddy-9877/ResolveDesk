"""Sample real training messages for targeted annotation. No automatic labels."""
import csv
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

SEED = 42
# These patterns select candidates for review. They do not assign intent labels.
PATTERNS = {
    'payment': r'\b(?:charged|charge|payment|card|debited|transaction|billing|paid)\b',
    'missing_order': r"\b(?:not (?:yet )?received|haven.t received|never received|didn.t (?:get|receive)|not arrived|still waiting|missing (?:order|parcel|package)|where is my)\b",
    'delivered_missing': r'\b(?:delivered|signed for|left at|wrong address)\b',
    'address': r'\b(?:address|postcode|postal code|zip code|shipping details)\b',
    'other_rare': r'\b(?:refund|exchange|replace|cancel|password|return)\b',
}
QUOTAS = [('address', 20), ('delivered_missing', 25), ('multi_candidate', 35),
          ('payment', 35), ('missing_order', 35), ('other_rare', 20),
          ('random_unlabelled', 30)]


def normalize(text):
    return ' '.join(re.sub(r'[^\w\s]', ' ', text.casefold()).split())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jsonl(path):
    with path.open(encoding='utf-8-sig') as f:
        return [json.loads(line) for line in f if line.strip()]


def prepare(data=Path('data')):
    data = Path(data)
    output = data / 'targeted_training_review.csv'
    if output.exists():
        raise FileExistsError(f'{output} already exists; refusing to overwrite')
    source = data / 'real_candidates.csv'
    manifest = json.loads((data / 'reliability_manifest.json').read_text(encoding='utf-8'))
    # Manifest paths were saved using the operating system's separators.
    exclusion_files = {}
    for name, entry in manifest['exclusion_files'].items():
        key = name.replace('\\', '/')
        if key in exclusion_files:
            raise ValueError(f'Duplicate manifest path: {key}')
        exclusion_files[key] = entry
    if sha(source) != manifest['source_sha256']:
        raise ValueError('Candidate source changed since reliability split creation')
    with source.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    groups_by_text = defaultdict(set)
    forbidden_groups, forbidden_texts = set(), set()
    partitions = defaultdict(set)
    for row in rows:
        group, text = row['group_id'], normalize(row['text'])
        if not group or not text or row['split'] not in {'train', 'test', 'validation', 'val'}:
            raise ValueError('Invalid source row')
        groups_by_text[text].add(group)
        partitions[group].add('validation' if row['split'] == 'val' else row['split'])
        if row['split'] != 'train':
            forbidden_groups.add(group)
            forbidden_texts.add(text)
    if any(len(splits) != 1 for splits in partitions.values()):
        raise ValueError('Customer group crosses partitions')
    # Exclude evaluation identities without loading the blind final test file.
    for split in ('dev', 'test'):
        forbidden_groups.update(str(r['group_id']) for r in manifest['splits'][split]['identities'])
    # Earlier validation sets may have been selected from the training partition.
    for name in ('real/validation.jsonl', 'real_expanded/validation.jsonl'):
        path = data / name
        if sha(path) != exclusion_files[name]['sha256']:
            raise ValueError(f'Validation file changed: {name}')
        for row in jsonl(path):
            key = normalize(row['text'])
            if not key:
                raise ValueError('Empty validation text')
            group = row.get('group_id')
            if group is not None:
                forbidden_groups.add(str(group))
            elif key not in groups_by_text:
                raise ValueError('Cannot recover validation group')
            forbidden_groups.update(groups_by_text.get(key, ()))
            forbidden_texts.add(key)
    # Also exclude previous held-out and annotation-review records, including their groups.
    for name in ('independent_test.csv', 'independent_test_ai_assisted.csv', 'annotation_pilot.csv', 'label_review.csv'):
        path = data / name
        if sha(path) != exclusion_files[name]['sha256']:
            raise ValueError(f'Exclusion file changed: {name}')
        with path.open(encoding='utf-8-sig', newline='') as f:
            for row in csv.DictReader(f):
                key = normalize(row['text'])
                group = row.get('group_id')
                if group:
                    forbidden_groups.add(str(group))
                elif key not in groups_by_text:
                    raise ValueError(f'Cannot recover group in {name}')
                forbidden_groups.update(groups_by_text.get(key, ()))
                forbidden_texts.add(key)
    known = {normalize(r['text']) for r in jsonl(data / 'real_expanded/train.jsonl')}
    pools = defaultdict(list)
    for row in rows:
        key = normalize(row['text'])
        if row['split'] != 'train' or row['group_id'] in forbidden_groups or key in forbidden_texts:
            continue
        matches = [name for name, pattern in PATTERNS.items() if re.search(pattern, row['text'], re.I)]
        for name in matches:
            pools[name].append(row)
        if len(matches) >= 2:
            pools['multi_candidate'].append(row)
        if key not in known:
            pools['random_unlabelled'].append(row)
    rng = random.Random(SEED)
    selected, used_groups, used_texts, used_ids = [], set(), set(), set()
    counts = Counter()
    for name, quota in QUOTAS:
        pool = sorted(pools[name], key=lambda r: r['tweet_id'])
        rng.shuffle(pool)
        for row in pool:
            key = normalize(row['text'])
            group, tid = row['group_id'], row['tweet_id']
            if not tid or group in used_groups or key in used_texts or tid in used_ids:
                continue
            selected.append({'tweet_id': tid, 'group_id': group, 'text': row['text'],
                             'review_bucket': name, 'existing_sft_text': str(key in known).lower(),
                             'suggested_intents': '', 'review_status': 'pending'})
            used_groups.add(group)
            used_texts.add(key)
            used_ids.add(tid)
            counts[name] += 1
            if counts[name] == quota:
                break
    if len(selected) != sum(n for _, n in QUOTAS):
        raise ValueError(f'Insufficient eligible samples: {dict(counts)}')
    assert not used_groups & forbidden_groups and not used_texts & forbidden_texts
    rng.shuffle(selected)
    with output.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(selected[0]))
        writer.writeheader()
        writer.writerows(selected)
    print(f'Training review messages: {len(selected)}')
    for name, _ in QUOTAS:
        print(f'{name}: {counts[name]}')
    print('Already present in SFT:', sum(r['existing_sft_text'] == 'true' for r in selected))
    print('Customer-group and normalized-text overlap with excluded data: 0')
    print('No new labels assigned. Final test not loaded or modified.')
    print(f'Saved: {output}')


if __name__ == '__main__':
    prepare()
