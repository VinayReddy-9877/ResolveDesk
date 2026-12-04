"""Merge reviewed training labels and build a small continuation-training split."""
import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from support.prepare_targeted_review import normalize, sha, jsonl


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def write_dataset(path, train, validation_path, metadata):
    path.mkdir(exist_ok=False)
    with (path / 'train.jsonl').open('w', encoding='utf-8', newline='\n') as file:
        for row in train:
            file.write(json.dumps(row, ensure_ascii=False) + '\n')
    (path / 'validation.jsonl').write_bytes(validation_path.read_bytes())
    splits = {}
    for name in ('train', 'validation'):
        file = path / f'{name}.jsonl'
        rows = jsonl(file)
        splits[name] = {
            'rows': len(rows), 'customer_groups': len({str(r['group_id']) for r in rows}),
            'intents': dict(Counter(label for r in rows for label in r['intents'])),
            'multi_intent_rows': sum(len(r['intents']) > 1 for r in rows),
            'unsupported_rows': sum(not r['intents'] for r in rows), 'sha256': sha(file),
        }
    manifest = {**metadata, 'splits': splits}
    (path / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    return manifest


def merge(data=Path('data')):
    data = Path(data)
    full_dir, replay_dir = data / 'real_targeted', data / 'real_targeted_replay'
    require(not full_dir.exists() and not replay_dir.exists(), 'Output exists; refusing to overwrite')
    original_dir = data / 'real_expanded'
    train_path, val_path = original_dir / 'train.jsonl', original_dir / 'validation.jsonl'
    original_manifest = json.loads((original_dir / 'manifest.json').read_text(encoding='utf-8'))
    reliability = json.loads((data / 'reliability_manifest.json').read_text(encoding='utf-8'))
    labels = sorted(original_manifest['labels'])
    require(labels == sorted(reliability['labels']) and len(labels) == 14, 'Unexpected label schema')
    exclusions = {name.replace('\\', '/'): info for name, info in reliability['exclusion_files'].items()}
    for split, path in [('train', train_path), ('validation', val_path)]:
        require(sha(path) == original_manifest['splits'][split]['sha256'] == exclusions[f'real_expanded/{split}.jsonl']['sha256'], f'Original {split} changed')
    source = data / 'real_candidates.csv'
    require(sha(source) == reliability['source_sha256'], 'Candidate source changed')
    candidates = read_csv(source)
    by_id, by_text = {}, defaultdict(set)
    forbidden_groups, forbidden_texts = set(), set()
    for row in candidates:
        tid, group, key = row['tweet_id'], row['group_id'], normalize(row['text'])
        require(tid and group and key and tid not in by_id, 'Invalid or duplicate candidate identity')
        require(row['split'] in {'train', 'test', 'validation', 'val'}, 'Unexpected partition')
        by_id[tid] = row
        by_text[key].add(group)
        if row['split'] != 'train':
            forbidden_groups.add(group)
            forbidden_texts.add(key)
    # Recover evaluation identities from the manifest and original source, not the blind test file.
    final_groups, final_texts = set(), set()
    for split in ('dev', 'test'):
        for record in reliability['splits'][split]['identities']:
            row = by_id[str(record['tweet_id'])]
            require(row['group_id'] == str(record['group_id']) and hashlib.sha256(row['text'].encode()).hexdigest() == record['text_sha256'], 'Evaluation identity mismatch')
            final_groups.add(row['group_id'])
            final_texts.add(normalize(row['text']))
    forbidden_groups.update(final_groups)
    forbidden_texts.update(final_texts)
    for name in ('real/validation.jsonl', 'real_expanded/validation.jsonl', 'independent_test.csv', 'independent_test_ai_assisted.csv', 'annotation_pilot.csv', 'label_review.csv'):
        path = data / name
        require(sha(path) == exclusions[name]['sha256'], f'Exclusion changed: {name}')
        for row in (jsonl(path) if path.suffix == '.jsonl' else read_csv(path)):
            key = normalize(row['text'])
            groups = by_text.get(key, set())
            group = row.get('group_id')
            require(key and (groups or group), f'Cannot recover exclusion identity: {name}')
            forbidden_groups.update(groups)
            if group:
                forbidden_groups.add(str(group))
            forbidden_texts.add(key)
    original = jsonl(train_path)
    validation = jsonl(val_path)
    merged = {}
    for row in original:
        key = normalize(row['text'])
        require(key and key not in merged and set(row['intents']) <= set(labels), 'Invalid or duplicate original training row')
        merged[key] = row.copy()
    raw_path = data / 'targeted_training_review.csv'
    reviewed_path = data / 'targeted_training_review_ai_assisted.csv'
    raw, reviewed = read_csv(raw_path), read_csv(reviewed_path)
    raw_by_id = {r['tweet_id']: r for r in raw}
    require(len(raw) == len(raw_by_id) == len(reviewed) == 200, 'Expected 200 unique review records')
    require({r['tweet_id'] for r in reviewed} == set(raw_by_id), 'Review identities changed')
    stats = Counter()
    reviewed_keys, review_groups, seen_texts = set(), set(), set()
    for row in reviewed:
        tid, group, text = row['tweet_id'], row['group_id'], row['text']
        key = normalize(text)
        old = raw_by_id[tid]
        require(all(row[k] == old[k] for k in ('group_id', 'text', 'review_bucket', 'existing_sft_text')), 'Original review record changed')
        candidate = by_id[tid]
        require(candidate['split'] == 'train' and candidate['group_id'] == group and candidate['text'] == text, 'Review row is not an original training candidate')
        require(group not in forbidden_groups and key not in forbidden_texts, 'Review overlaps excluded data')
        require(group not in review_groups and key not in seen_texts, 'Duplicate reviewed group or text')
        review_groups.add(group)
        seen_texts.add(key)
        existing = key in merged
        require(row['existing_sft_text'] == str(existing).lower(), 'Existing-training flag mismatch')
        require(row['label_source'] == 'ai_assisted', 'Unexpected review provenance')
        status = row['review_status']
        if status == 'ambiguous':
            require(not row['suggested_intents'].strip(), 'Ambiguous row contains labels')
            stats['ambiguous_skipped'] += 1
            continue
        if status == 'unknown':
            require(row['suggested_intents'].strip() == 'unknown', 'Invalid unsupported annotation')
            intents = []
        else:
            require(status == 'supported', 'Unexpected annotation status')
            intents = sorted(set(x.strip() for x in row['suggested_intents'].split(',') if x.strip()))
            require(intents and set(intents) <= set(labels), 'Invalid supported labels')
        if existing:
            require(str(merged[key]['group_id']) == group, 'Original SFT group differs from review')
            stats['existing_reviewed'] += 1
            stats['existing_labels_changed'] += int(set(merged[key]['intents']) != set(intents))
            record = merged[key].copy()
        else:
            stats['new_rows'] += 1
            record = {'id': hashlib.sha256(key.encode()).hexdigest()[:20], 'group_id': group, 'text': text}
        record.update(intents=intents, label_source='ai_assisted_targeted_review')
        merged[key] = record
        reviewed_keys.add(key)
        stats['reviewed_unsupported'] += int(not intents)
        stats['reviewed_multi_intent'] += int(len(intents) > 1)
    full = list(merged.values())
    val_groups = {str(r['group_id']) for r in validation}
    val_texts = {normalize(r['text']) for r in validation}
    require(not ({str(r['group_id']) for r in full} & (val_groups | final_groups)), 'Training group overlaps evaluation')
    require(not (set(merged) & (val_texts | final_texts)), 'Training text overlaps evaluation')
    require({label for r in full for label in r['intents']} == set(labels), 'Missing training intent')
    # Replay existing examples so a short continuation run does not train solely on the corrections.
    rng = random.Random(42)
    pools = {label: [] for label in labels}
    for key, row in merged.items():
        if key not in reviewed_keys and str(row['group_id']) not in review_groups:
            for label in row['intents']:
                pools[label].append(key)
    for pool in pools.values():
        rng.shuffle(pool)
    replay_keys = set()
    while len(replay_keys) < 384:
        before = len(replay_keys)
        for label in labels:
            pool = pools[label]
            while pool and pool[-1] in replay_keys:
                pool.pop()
            if pool:
                replay_keys.add(pool.pop())
            if len(replay_keys) == 384:
                break
        if len(replay_keys) == before:
            break
    require(len(replay_keys) == 384, 'Not enough distinct replay rows')
    replay = [merged[k] for k in sorted(reviewed_keys | replay_keys)]
    rng.shuffle(replay)
    require({label for r in replay for label in r['intents']} == set(labels), 'Replay lacks a supported label')
    metadata = {**original_manifest, 'label_source': 'original_weak_labels_plus_ai_assisted_review', 'human_verified': False,
                'validation_type': 'unchanged_weak_labels_from_training_partition', 'original_train_sha256': sha(train_path),
                'review_sha256': sha(reviewed_path), 'review_counts': dict(stats), 'seed': 42, 'labels': labels}
    full_manifest = write_dataset(full_dir, full, val_path, {**metadata, 'training_subset': 'full_merged'})
    replay_manifest = write_dataset(replay_dir, replay, val_path, {**metadata, 'training_subset': 'reviewed_plus_class_balanced_replay', 'replay_original_rows': len(replay_keys)})
    print(json.dumps({'review': dict(stats), 'full_training': full_manifest['splits']['train'], 'continuation_training': replay_manifest['splits']['train'], 'validation_rows': len(validation), 'evaluation_group_and_text_overlap': 0}, indent=2))
    print('Final test file was not opened or modified.')
    print(f'Saved: {full_dir} and {replay_dir}')


if __name__ == '__main__':
    merge()
