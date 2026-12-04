"""Evaluate the selected adapter once on the reserved, manually labelled test."""
import hashlib
import json
import os
import time
from collections import Counter

from support.evaluate_reliability import ROOT, TOOL_INTENTS, read_csv, score, sha
from support.evaluate_targeted import prediction


def load_test(root, labels):
    data = root / 'data'
    source = data / 'reliability_test.csv'
    annotated = data / 'reliability_test_human.csv'
    manifest = json.loads((data / 'reliability_manifest.json').read_text(encoding='utf-8'))
    split = manifest['splits']['test']
    original, rows = read_csv(source), read_csv(annotated)

    def identities(items):
        return [{'tweet_id': r['tweet_id'], 'group_id': r['group_id'],
                 'text_sha256': hashlib.sha256(r['text'].encode()).hexdigest()} for r in items]

    if (sha(source) != split['initial_sha256'] or len(rows) != 150
            or identities(original) != split['identities'] or identities(rows) != split['identities']
            or sorted(manifest['labels']) != labels or len({r['group_id'] for r in rows}) != 150):
        raise ValueError('Reserved test data or intent schema changed')
    for r in rows:
        status, value = r['review_status'], r['human_intents']
        if status == 'ambiguous' and not value:
            r['gold'] = None
        elif status == 'reviewed' and value == 'unknown':
            r['gold'] = []
        elif status == 'reviewed' and value and set(value.split(',')) <= set(labels):
            r['gold'] = sorted(set(value.split(',')))
        else:
            raise ValueError(f'Invalid or unfinished annotation: {r["tweet_id"]}')
        r['language'] = None  # No verified language annotations for this test.
    return rows, annotated


def main():
    os.environ['SUPPORT_DEVICE'] = 'cpu'
    from support.models import ROUTING_RULES, load_model, route_prediction
    from support.settings import DOMAIN_REVISION, MODEL, REAL_INTENTS
    from support.train import real_messages
    import torch

    torch.set_num_threads(8)
    labels = sorted(REAL_INTENTS)
    artifacts = ROOT / 'artifacts'
    output = artifacts / 'reliability_final_results.json'
    if output.exists():
        raise FileExistsError('Final report already exists; do not overwrite it')
    adapter = artifacts / 'targeted_sft_adapter'
    development = artifacts / 'reliability_targeted_results.json'
    dev = json.loads(development.read_text(encoding='utf-8'))
    metadata = json.loads((adapter / 'training.json').read_text(encoding='utf-8'))
    adapter_hash = sha(adapter / 'adapter_model.safetensors')
    models_hash = sha(ROOT / 'support/models.py')
    train_hash = sha(ROOT / 'support/train.py')
    if (adapter_hash != dev['candidate_adapter_sha256'] or adapter_hash != metadata['adapter_sha256']
            or models_hash != dev['models_py_sha256'] or train_hash != dev['train_py_sha256']
            or dev['model_revision'] != DOMAIN_REVISION or metadata['resolved_model_revision'] != DOMAIN_REVISION
            or metadata['model'] != MODEL or metadata['stage'] != 'targeted_continuation'
            or metadata['train_rows'] != 576 or set(ROUTING_RULES) != TOOL_INTENTS):
        raise ValueError('Selected adapter, prompt or routing differs from development evaluation')
    rows, path = load_test(ROOT, labels)
    annotation_hash = sha(path)
    usable = [r for r in rows if r['gold'] is not None]
    if not usable:
        raise ValueError('No scorable human annotations')
    counts = {'total': len(rows), 'reviewed': len(usable), 'ambiguous': len(rows)-len(usable),
              'supported': sum(bool(r['gold']) for r in usable),
              'unsupported': sum(not r['gold'] for r in usable)}
    print(json.dumps(counts, indent=2), flush=True)
    model = load_model('domain-lora', adapter=adapter)
    if model.model.device.type != 'cpu' or model.labels != labels:
        raise ValueError('Unexpected model device or labels')
    results = []
    start = time.perf_counter()
    for i, row in enumerate(usable, 1):
        raw = model.generate(real_messages(row['text'], labels), max_new_tokens=96)
        results.append(prediction(row, raw, labels, route_prediction))
        if i % 10 == 0 or i == len(usable):
            print(f'Evaluated {i}/{len(usable)}', flush=True)
    elapsed = time.perf_counter() - start
    if sha(path) != annotation_hash:
        raise ValueError('Annotations changed during evaluation')
    metrics = score(results, labels)
    report = {'evaluation_type': 'heldout_single_human_annotator', 'model': MODEL,
              'model_revision': DOMAIN_REVISION, 'adapter': str(adapter.relative_to(ROOT)),
              'adapter_sha256': adapter_hash, 'models_py_sha256': models_hash,
              'train_py_sha256': train_hash, 'development_report_sha256': sha(development),
              'annotation_sha256': annotation_hash, 'manifest_sha256': sha(ROOT / 'data/reliability_manifest.json'),
              'device': 'cpu', 'torch_version': str(torch.__version__), 'counts': counts,
              'rows_scored': len(results), 'annotation_coverage': len(results)/len(rows),
              'inference_seconds': elapsed, 'metrics': metrics,
              'gold_intent_counts': dict(Counter(label for r in usable for label in r['gold'])),
              'limitations': ['Single human annotator; no independent second review or inter-rater agreement.',
                              'Ambiguous annotations excluded; results apply only to reviewed messages.',
                              'No database actions executed; tool proposal coverage is not end-to-end task success.',
                              'Single-intent tool eligibility is a proxy, not an order policy check.'],
              'predictions': results}
    with output.open('x', encoding='utf-8') as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    brief = {k: {a: b for a, b in v.items() if a != 'per_intent'} if v is not None else None
             for k, v in metrics.items()}
    print(json.dumps(brief, indent=2))
    print(f'Saved: {output.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
