"""Continue the existing domain-SFT LoRA adapter on reviewed training data."""
import hashlib
import json
import time
from pathlib import Path

from support.settings import DOMAIN_REVISION, MODEL, REAL_INTENTS
from support.data import read_split
from support.train import encode_example

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 'real_targeted_replay'
PARENT = ROOT / 'artifacts' / 'domain_sft_adapter'
OUTPUT = ROOT / 'artifacts' / 'targeted_sft_adapter'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    import torch
    from datasets import Dataset
    from peft import PeftModel
    from transformers import (
        AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq,
        Trainer, TrainingArguments, set_seed,
    )

    if OUTPUT.exists():
        raise FileExistsError(f'Refusing to overwrite {OUTPUT}')
    parent = json.loads((PARENT / 'training.json').read_text(encoding='utf-8'))
    manifest = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))
    labels = sorted(REAL_INTENTS)
    if (parent['model'] != MODEL or parent['resolved_model_revision'] != DOMAIN_REVISION
            or parent['training_method'] != 'domain_adapted_sft'
            or parent['dataset']['labels'] != labels or manifest['labels'] != labels):
        raise ValueError('Model revision or intent schema mismatch')
    parent_hash = sha(PARENT / 'adapter_model.safetensors')
    baseline = json.loads((ROOT / 'artifacts' / 'reliability_dev_results.json').read_text(encoding='utf-8'))
    if parent_hash != baseline['adapter_sha256']:
        raise ValueError('Parent adapter differs from the development baseline')
    train_rows = read_split('train', DATA)
    if (len(train_rows) != 576 or sum(not r['intents'] for r in train_rows) != 43
            or sum(len(r['intents']) > 1 for r in train_rows) != 120
            or any(not isinstance(r['intents'], list) or not set(r['intents']) <= set(labels) for r in train_rows)):
        raise ValueError('Unexpected continuation training dataset')
    if sha(DATA / 'train.jsonl') != '179bedb529f1999fdb88ca0e57f283d9d12173fc492697a0fc418be1cc681c29':
        raise ValueError('Training data differs from the verified merge')
    set_seed(42)
    torch.set_num_threads(8)
    tokenizer = AutoTokenizer.from_pretrained(str(PARENT))
    tokenizer.padding_side = 'right'
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, revision=DOMAIN_REVISION, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, str(PARENT), is_trainable=True)
    model.config.use_cache = False
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to('cpu')
    trainable, total = model.get_nb_trainable_parameters()
    if trainable <= 0 or trainable >= total:
        raise ValueError('Expected trainable LoRA parameters and frozen base weights')
    model.print_trainable_parameters()
    dataset = Dataset.from_list([encode_example(row, tokenizer, labels) for row in train_rows])
    args = TrainingArguments(
        output_dir=str(ROOT / 'artifacts' / 'checkpoints' / 'targeted_sft'),
        use_cpu=True, num_train_epochs=1, per_device_train_batch_size=2,
        gradient_accumulation_steps=4, learning_rate=1e-4,
        logging_steps=5, logging_first_step=True, save_strategy='no',
        report_to=[], seed=42, dataloader_pin_memory=False,
        label_names=['labels'], optim='adamw_torch',
    )
    trainer = Trainer(model=model, args=args, train_dataset=dataset,
                      data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, label_pad_token_id=-100))
    print('Starting continuation: 576 rows, 1 epoch, CPU, original adapter preserved.', flush=True)
    start = time.perf_counter()
    result = trainer.train()
    OUTPUT.mkdir(exist_ok=False)
    trainer.save_model(str(OUTPUT))
    tokenizer.save_pretrained(str(OUTPUT))
    metadata = {
        'model': MODEL, 'revision': DOMAIN_REVISION, 'resolved_model_revision': DOMAIN_REVISION,
        'training_method': 'domain_adapted_sft', 'stage': 'targeted_continuation',
        'initial_adapter': str(PARENT.relative_to(ROOT)), 'initial_adapter_sha256': parent_hash,
        'dataset': manifest, 'train_rows': len(dataset), 'epochs': 1, 'batch_size': 2,
        'gradient_accumulation_steps': 4, 'learning_rate': 1e-4, 'seed': 42,
        'trainable_parameters': trainable, 'total_parameters': total,
        'device': 'cpu', 'torch_version': str(torch.__version__), 'qlora': False,
        'metrics': result.metrics, 'elapsed_seconds': time.perf_counter() - start,
        'validation_note': 'Evaluate separately on the fixed development set; no final test access.',
        'adapter_sha256': sha(OUTPUT / 'adapter_model.safetensors'),
    }
    (OUTPUT / 'training.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    print(json.dumps({'train_rows': len(dataset), 'metrics': result.metrics, 'adapter': str(OUTPUT.relative_to(ROOT))}, indent=2))


if __name__ == '__main__':
    main()
