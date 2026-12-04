"""Compare the continuation adapter against the saved development baseline."""
import json
import os
import time
from pathlib import Path

from support.evaluate_reliability import (
    ROOT, TOOL_INTENTS, load_development, raw_prediction, score, sha,
)


def prediction(row, raw, labels, route_prediction):
    intents, valid = raw_prediction(raw, labels)
    routed, route_valid, candidates, reason = route_prediction(raw, row['text'])
    if valid != route_valid or intents != candidates:
        raise ValueError('Raw parser and routing disagree')
    proposal = routed if route_valid and routed in TOOL_INTENTS and reason == 'explicit_routing_evidence' else None
    return {
        'tweet_id': row['tweet_id'], 'group_id': row['group_id'],
        'language': row['language'], 'gold': row['gold'],
        'raw_intents': intents, 'raw_valid': valid, 'routed_intent': routed,
        'routing_reason': reason, 'proposed_tool_intent': proposal,
        'missing_intents': sorted(set(row['gold']) - set(intents)),
        'extra_intents': sorted(set(intents) - set(row['gold'])),
    }


def brief(metrics):
    supported, all_rows = metrics['supported_raw'], metrics['all_raw']
    unknown, routing = metrics['unsupported'], metrics['routing']
    return {
        'supported_exact_match': supported['exact_match'],
        'supported_micro_f1': supported['micro_f1'],
        'supported_macro_f1_present': supported['macro_f1_present'],
        'all_exact_match': all_rows['exact_match'],
        'all_micro_f1': all_rows['micro_f1'],
        'valid_output_rate': all_rows['valid_output_rate'],
        'unsupported_rejection': unknown['raw_valid_empty_rate'],
        'unsupported_no_tool': unknown['no_tool_proposal_rate'],
        'incorrect_tool_proposals': routing['incorrect_or_multi_intent_proposals'],
        'correct_proposal_coverage': routing['correct_proposal_coverage'],
    }


def main():
    os.environ['SUPPORT_DEVICE'] = 'cpu'
    from support.models import ROUTING_RULES, load_model, route_prediction
    from support.settings import DOMAIN_REVISION, REAL_INTENTS, MODEL
    from support.train import real_messages
    import torch

    torch.set_num_threads(8)
    labels = sorted(REAL_INTENTS)
    if set(ROUTING_RULES) != TOOL_INTENTS:
        raise ValueError('Unexpected routing allowlist')
    rows, dev_path = load_development(ROOT, labels)
    usable = [r for r in rows if r['gold'] is not None]
    artifacts = ROOT / 'artifacts'
    original = artifacts / 'domain_sft_adapter'
    candidate = artifacts / 'targeted_sft_adapter'
    baseline_path = artifacts / 'reliability_dev_results.json'
    baseline = json.loads(baseline_path.read_text(encoding='utf-8'))
    metadata = json.loads((candidate / 'training.json').read_text(encoding='utf-8'))
    parent_hash = sha(original / 'adapter_model.safetensors')
    candidate_hash = sha(candidate / 'adapter_model.safetensors')
    if (baseline['dataset_sha256'] != sha(dev_path) or baseline['adapter_sha256'] != parent_hash
            or baseline['model_revision'] != DOMAIN_REVISION or baseline['device'] != 'cpu'
            or metadata['initial_adapter_sha256'] != parent_hash
            or metadata['adapter_sha256'] != candidate_hash or metadata['model'] != MODEL
            or metadata['resolved_model_revision'] != DOMAIN_REVISION
            or metadata['stage'] != 'targeted_continuation' or metadata['train_rows'] != 576):
        raise ValueError('Baseline, candidate, or dataset integrity mismatch')
    old_rows = baseline['predictions']
    keys = lambda items: [(r['tweet_id'], r['group_id'], r['gold']) for r in items]
    if keys(usable) != keys(old_rows) or not all(r['raw_valid'] for r in old_rows):
        raise ValueError('Saved baseline predictions do not match the development set')
    # Reapply current safeguards to the original valid predictions without another inference run.
    replay = [prediction(row, json.dumps({'intents': old['raw_intents']}), labels, route_prediction)
              for row, old in zip(usable, old_rows)]
    old_metrics = score(replay, labels)
    model = load_model('domain-lora', adapter=candidate)
    if model.model.device.type != 'cpu' or model.labels != labels:
        raise ValueError('Unexpected model device or labels')
    start = time.perf_counter()
    results = []
    for i, row in enumerate(usable, 1):
        raw = model.generate(real_messages(row['text'], labels), max_new_tokens=96)
        results.append(prediction(row, raw, labels, route_prediction))
        if i % 10 == 0 or i == len(usable):
            print(f'Evaluated {i}/{len(usable)}', flush=True)
    new_metrics = score(results, labels)
    comparison = {'original_same_guards': brief(old_metrics), 'targeted': brief(new_metrics)}
    by_language = {name: {'original': score(a, labels), 'targeted': score(b, labels)}
                   for name, a, b in (
                       ('english', [r for r in replay if r['language'] == 'en'], [r for r in results if r['language'] == 'en']),
                       ('non_english', [r for r in replay if r['language'] != 'en'], [r for r in results if r['language'] != 'en'])) if a}
    report = {'evaluation_type': 'ai_assisted_development_adapter_comparison',
              'model_revision': DOMAIN_REVISION, 'device': 'cpu', 'torch_version': str(torch.__version__),
              'dataset_sha256': sha(dev_path), 'baseline_report_sha256': sha(baseline_path),
              'original_adapter_sha256': parent_hash, 'candidate_adapter_sha256': candidate_hash,
              'models_py_sha256': sha(ROOT / 'support/models.py'), 'train_py_sha256': sha(ROOT / 'support/train.py'),
              'rows_scored': len(results), 'ambiguous_excluded': len(rows)-len(results),
              'candidate_inference_seconds': time.perf_counter()-start, 'comparison': comparison,
              'original_metrics': old_metrics, 'targeted_metrics': new_metrics, 'by_language': by_language,
              'original_predictions_same_guards': replay, 'targeted_predictions': results,
              'limitations': ['AI-assisted development labels, not independent ground truth.',
                              'Original predictions replayed under current safeguards; no baseline regeneration.',
                              'Tool proposals are not executed actions. Final test not accessed.']}
    output = artifacts / 'reliability_targeted_results.json'
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding='utf-8')
    print(json.dumps(comparison, indent=2))
    print(f'Saved: {output.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
