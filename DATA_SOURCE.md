# Data and model sources

## 1. Main dataset: Customer Support on Twitter

- Publisher: Thought Vector and collaborators.
- Source: [Customer Support on Twitter](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter).
- Publisher-listed license: [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The dataset page also asks users to contact the publisher for commercial applications and use of the full dataset.
- Local source file: `data/twcs.csv`.
- Purpose: noncommercial research and portfolio experiments on customer support intent classification. The project is not affiliated with Amazon or the original dataset publisher.

The main experiments use inbound customer messages directed to AmazonHelp. These are historical real customer messages, not generated order records. Customer identifiers, URLs and other detected sensitive strings were masked during preprocessing. Automated masking does not guarantee full anonymization.

### Dataset preparation and counts

| Stage | Rows or groups |
| --- | ---: |
| Original dataset messages | 2,811,774 |
| Inbound messages | 1,537,843 |
| AmazonHelp inbound messages | 76,799 |
| Unique cleaned messages | 76,383 |
| Cleaned message groups | 65,383 |
| Eligible candidate rows | 76,240 |
| Candidate training partition | 53,397 |
| Candidate validation partition | 11,369 |
| Candidate test partition | 11,474 |
| Domain-adaptive pretraining messages | 39,410 |
| DAPT message groups | 33,456 |
| DAPT corpus tokens including EOS | 1,285,120 |
| Initial real SFT training rows | 2,299 |
| Expanded SFT training rows | 4,694 |
| SFT validation rows | 405 |
| Corrected full SFT pool | 4,840 |
| Targeted continuation rows | 576 |

Counts describe the recorded local experiments rather than all available source messages. The original DAPT and expanded SFT sets overlap by 4,678 messages, resulting in 39,426 distinct messages across those two stages. The corrected pool was not retrained in full. The targeted continuation used 192 reviewed examples and 384 replay examples.

Normalized text and group identities were used to reduce leakage across partitions. Manifests record dataset and split hashes. The reserved development and final evaluation selections were checked for known group and normalized text overlap. These controls do not establish the absence of all semantic near-duplicates.

### Labels and evaluation

The original supervised datasets use automatically generated labels, including a DeBERTa-based weak-labelling step. They are not fully human-verified. The intent schema contains 14 categories and permits multiple labels or an empty intent array for unsupported requests.

| Evaluation set | Annotation method | Sample count |
| --- | --- | ---: |
| Original SFT validation | Weak labels | 405 |
| Initial held-out comparison | AI-assisted | 150 (132 scored) |
| Reliability development | AI-assisted | 100 (85 scored) |
| Reserved final test | Single human annotator | 150 (68 scored) |

Ambiguous messages are excluded from exact-match calculations. The final test has 55 supported and 13 unsupported scorable messages; 82 were flagged ambiguous. The final test was not used for adapter selection or training. No second-annotator agreement was measured. See [EVALUATION.md](EVALUATION.md) for the actual measured scores and limitations.

### Local data files

| Path under `data/` | Purpose |
| --- | --- |
| `twcs.csv` | Original dataset download |
| `amazon_customers.csv` | Cleaned customer messages |
| `real_candidates.csv` | Grouped candidate messages and partition assignments |
| `domain_pretraining/train.jsonl` | Original DAPT corpus |
| `real/` | Initial real-message SFT data |
| `real_expanded/` | Expanded original SFT data |
| `real_targeted/` | Corrected full SFT pool |
| `real_targeted_replay/` | Targeted continuation data |
| `independent_test*.csv` | Initial reserved sample and AI-assisted labels |
| `reliability_dev*.csv` | Development sample and AI-assisted labels |
| `reliability_test.csv` | Reserved final sample |
| `reliability_test_human.csv` | Single-annotator reference labels |
| `reliability_manifest.json` | Reserved split identities and hashes |
| `targeted_training_review*.csv` | Training-only review sample and AI-assisted labels |

Retain the annotation audits, teacher scores, training metadata and manifests locally. Do not modify original reference labels after seeing predictions. Raw messages, derived per-message annotations and evaluation predictions are not included in the public repository.

## 2. Earlier Bitext experiments

- Source: [Bitext Customer Service Tagged Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset).
- Publisher: Bitext Innovations.
- License recorded in the initial project documentation: CDLA-Sharing-1.0. Review the [original license](https://cdla.dev/sharing-1-0/) before redistribution.

Bitext contains generated or templated customer requests and was used in the initial prototype. It is distinct from the main Twitter experiments. Its rows are not included in the 39,410 DAPT messages or the expanded real-message SFT counts. Older dataset preparation and baseline utilities remain in the repository for experiment history.

## 3. Base language model

- Model: [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct).
- Model identifier: `Qwen/Qwen2.5-0.5B-Instruct`.
- Revision used in the recorded main experiments: `7ae557604adf67be50417f59c2c2f167def9a775`.
- Upstream license: [Apache-2.0](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/LICENSE).

The pretrained base model was adapted using LoRA for continued causal language modelling and supervised intent prediction. Direct LoRA, domain-adapted LoRA and QLoRA variants were compared. The selected targeted adapter continues training from the domain-adapted model. The base model was not trained from scratch. Its license does not remove the need to review the separate training dataset license and privacy risks before sharing trained adapters.

## 4. Fictional business records

The support application uses fictional orders, payment states, customers and review decisions stored in PostgreSQL. Prices are represented in integer paise. The refund and cancellation rules are project-defined policies, not the policies of the dataset publisher or Amazon. No real payments, refunds or cancellations occur.

## 5. Publication and reproducibility

The public repository is intended to contain implementation code, documentation, a synthetic demonstration screenshot and aggregate metrics. Keep the source data, prepared datasets, per-example predictions, model adapters and private credentials outside Git. Review attribution, noncommercial restrictions, share-alike obligations and any additional publisher requirements before sharing derivatives or using the dataset commercially. Do not treat automated text masking as a privacy guarantee.

The local artifacts contain the completed model weights, training metadata, split manifests, hashes and benchmark reports. Some original notebook-based training steps are not yet reproduced by a verified standalone public script. Retain the original notebooks if available and do not claim a complete from-scratch reproduction until those steps are tested. See [RUN_GUIDE.md](RUN_GUIDE.md) for local execution and [EVALUATION.md](EVALUATION.md) for results.
