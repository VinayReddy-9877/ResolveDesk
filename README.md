# ResolveDesk – LLM Fine-Tuning & Agentic AI for Customer Support Automation

**Author:** K VINAY REDDY

ResolveDesk is a customer support prototype that classifies incoming messages and routes them to order, payment, refund or cancellation workflows. It combines a fine-tuned Qwen language model with a LangGraph workflow, a PostgreSQL database and a Streamlit support desk.

The model predicts customer intents. The application checks the predicted intents against routing rules, customer ownership and order policies before proposing an action. Refunds and cancellations require reviewer approval. All business records and transactions are simulated.

## Application interface

![ResolveDesk customer support desk](interface.png)

Streamlit support desk with ticket submission, approval queue, model evaluation and monitoring. All customer records and transactions are simulated.

## Project highlights

| Metric | Result |
| --- | ---: |
| Real customer messages used for domain-adaptive pretraining | 39,410 |
| Pretraining corpus tokens, including EOS | 1,285,120 |
| Original supervised training examples | 4,694 |
| Supported intent categories | 14 |
| Trainable LoRA parameters | 1,081,344 (0.2184%) |
| Domain-adapted LoRA exact match on weak-labelled validation (405 examples) | 93.33% |
| Domain-adapted LoRA micro F1 on the same validation set | 94.94% |
| QLoRA reduction in peak allocated GPU memory on the AI-assisted held-out benchmark | 50.3% |
| QLoRA increase in inference throughput on the same benchmark | 37.1% |
| Automated application tests | 40 passed |
| Scripted demo workflow cases | 9/9 passed |

The validation score is measured against automatically generated labels. The 93.33% score belongs to the original domain-adapted LoRA adapter, not the final selected continuation adapter. Human-labelled held-out performance is substantially lower. See the [full evaluation report](EVALUATION.md) for results, routing coverage and limitations.

## Business problem

Support agents receive requests about late deliveries, missing orders, payments and refunds. Each request needs to be understood, checked against business records and routed to an appropriate action. An incorrect refund or cancellation can affect the customer and the business.

ResolveDesk separates intent prediction from action authorization. The system reads order and payment records, checks eligibility, proposes permitted actions and sends uncertain requests or changes requiring approval to a human reviewer.

## Architecture

```mermaid
flowchart TD
    A[Customer support messages] --> B[Cleaning, grouping and data splits]
    B --> C[Domain-adaptive pretraining]
    B --> D[Weak-labelled supervised training]
    E[Qwen2.5-0.5B-Instruct] --> C
    E --> F[Direct LoRA and QLoRA experiments]
    D --> F
    C --> G[Domain-adapted LoRA SFT]
    D --> G
    G --> H[Targeted continuation fine-tuning]
    F --> I[Model evaluation]
    G --> I
    H --> I
    I --> J[Selected adapter]
    K[Streamlit support desk] --> L[FastAPI]
    L --> M[LangGraph workflow]
    J --> N[Multi-intent prediction]
    M --> N
    N --> O[JSON validation and routing rules]
    O --> P{Permitted action?}
    P -->|Uncertain or unsupported| Q[Manual review]
    P -->|Read-only lookup| R[Order and payment tools]
    P -->|Refund or cancellation| S[Ownership and policy checks]
    S -->|Eligible| T[Reviewer approval]
    S -->|Not eligible| Q
    T -->|Approved and revalidated| U[Simulated transaction]
    T -->|Rejected| V[Case closed]
    R --> W[(PostgreSQL)]
    U --> W
    Q --> W
    V --> W
```

## Technology stack

| Layer | Technology | Purpose |
| --- | --- | --- |
| Data preparation | Python | Clean messages, group duplicates and create reproducible splits |
| Baseline | Scikit-learn, TF-IDF, logistic regression | Compare against a traditional classifier |
| Language model | Qwen2.5-0.5B-Instruct | Predict one or more customer support intents |
| Training | PyTorch, Hugging Face Transformers, PEFT | Domain adaptation and supervised fine-tuning |
| Parameter-efficient training | LoRA, QLoRA | Train adapters while keeping base weights frozen |
| Quantization | bitsandbytes | Run 4-bit QLoRA experiments on CUDA |
| Evaluation | Scikit-learn, MLflow | Measure classification performance and record experiments |
| Workflow | LangGraph | Orchestrate classification, routing and permitted tool execution |
| Data storage | PostgreSQL, Psycopg | Store orders, payments, tickets, cases and review decisions |
| API | FastAPI, Uvicorn | Expose ticket, review and monitoring endpoints |
| Interface | Streamlit, HTTPX, Pandas | Support chat, approval queue, model comparison and monitoring |
| Testing and packaging | Pytest, Docker, GitHub Actions | Regression tests, container configuration and CI workflow |

## Data preparation

The main experiments use real customer messages from the [Customer Support on Twitter dataset](https://www.kaggle.com/datasets/thoughtvector/customer-support-on-twitter), focusing on inbound messages directed to AmazonHelp. The initial Bitext experiments are separate and are not counted as real customer messages.

| Preparation stage | Count |
| --- | ---: |
| Original Twitter dataset | 2,811,774 messages |
| Inbound messages | 1,537,843 |
| AmazonHelp inbound messages | 76,799 |
| Unique cleaned AmazonHelp messages | 76,383 |
| Cleaned message groups | 65,383 |
| Eligible candidate messages | 76,240 |
| Candidate training partition | 53,397 |
| Candidate validation partition | 11,369 |
| Candidate test partition | 11,474 |
| DAPT messages | 39,410 |
| Original expanded SFT training split | 4,694 |
| Original SFT validation split | 405 |

Messages were normalized, grouped to reduce duplicate leakage, and split before selecting training and evaluation subsets. URLs and user handles were masked along with other detected identifiers. The masking process does not guarantee complete anonymization. The original SFT labels were generated automatically, including a DeBERTa-based weak-labelling stage; they were not all checked by a human.

DAPT and SFT overlap by design: 4,678 messages occur in both original training stages, giving 39,426 distinct messages across those stages rather than their sum. The corrected SFT pool contains 4,840 rows; the continuation run used 576 of these and replay examples, not a complete retraining on all 4,840 rows.

### Intent schema

The model generates a JSON object with an `intents` array. A message can contain multiple intents. An empty array represents a request outside the supported categories.

| Intent | Meaning |
| --- | --- |
| `cancel_order` | Cancel an order |
| `change_shipping_address` | Change a delivery address |
| `delivered_but_not_received` | Order marked delivered but missing |
| `delivery_delay` | Late delivery |
| `exchange_item` | Exchange a product |
| `get_refund` | Request a refund |
| `order_not_received` | Expected order has not arrived |
| `payment_issue` | Payment or charge problem |
| `product_condition_issue` | Damaged, defective or incorrect product |
| `recover_password` | Recover a password |
| `return_item` | Return a product |
| `subscription_billing` | Subscription billing problem |
| `track_order` | Check order status |
| `track_refund` | Check an existing refund |

Example model output:

```json
{"intents": ["delivery_delay", "order_not_received"]}
```

The application preserves the predicted intents for review. It does not execute several tools simply because the model returns multiple labels.

## Model training

Base model: `Qwen/Qwen2.5-0.5B-Instruct` (pinned revision `7ae557604adf67be50417f59c2c2f167def9a775`). The base model was not trained from scratch.

### Domain-adaptive pretraining (DAPT)

Continued causal language modelling on unlabelled support messages to expose Qwen to domain vocabulary and customer writing patterns. LoRA updated 1,081,344 of 495,114,112 parameters (0.2184%).

| Setting | Value |
| --- | ---: |
| Customer messages | 39,410 |
| Message groups | 33,456 |
| Corpus tokens including EOS | 1,285,120 |
| Training sequences | 5,020 |
| Sequence length | 256 |
| LoRA rank / alpha | 8 / 16 |
| LoRA dropout | 0.05 |
| Epochs | 1 |
| Training steps | 157 |
| Final training loss | 3.9112 |
| Training runtime | 1,737.3 s |
| Peak allocated GPU memory | 3.953 GiB |

### Supervised fine-tuning (SFT)

Compared direct LoRA, domain-adapted LoRA and QLoRA on 4,694 weak-labelled training examples and 405 weak-labelled validation examples. Training used two epochs, batch size 4, gradient accumulation 4, learning rate 0.0002 and seed 42. The supervised objective masks the prompt tokens and trains the adapter to generate the target JSON response.

| Method | Training loss | Validation loss | Training time (s) |
| --- | ---: | ---: | ---: |
| Direct LoRA | 0.07862 | 0.03055 | 481.37 |
| Domain-adapted LoRA | 0.07828 | 0.02738 | 480.45 |
| QLoRA | 0.08142 | 0.02979 | 801.88 |

QLoRA used 4-bit NF4 quantization with double quantization in the experiment. The base weights were frozen while adapters were trained.

### Targeted continuation

The first held-out evaluation identified missed intents, weak multi-intent recognition and poor rejection of unsupported requests. A training-only sample was reviewed with AI assistance, and corrected examples were combined with replay data.

| Setting | Value |
| --- | ---: |
| Reviewed examples retained | 192 |
| Earlier training examples replayed | 384 |
| Continuation training rows | 576 |
| Unsupported examples (empty intent array) | 43 |
| Multi-intent examples | 120 |
| Epochs | 1 |
| Batch size / gradient accumulation | 2 / 4 |
| Learning rate | 0.0001 |
| Training steps | 72 |
| Training loss | 0.13778 |
| CPU training runtime | 1,211.09 s |

The original adapter was preserved. The continuation adapter was selected after comparing both models on the same development messages with identical routing guards. The reserved final test was not used for training or model selection.

## Evaluation and inference benchmarking

Exact match requires the entire predicted intent set to match the reference labels. The following validation comparison uses automatically generated labels, not independently human-verified labels.

### Weak-labelled validation (405 samples)

| Model | Exact match | Micro F1 | Macro F1 |
| --- | ---: | ---: | ---: |
| Qwen zero-shot | 0.00% | 0.00% | 0.00% |
| Direct LoRA | 91.60% | 93.37% | 88.57% |
| Domain-adapted LoRA | **93.33%** | **94.94%** | **91.34%** |
| QLoRA | 91.60% | 93.14% | 86.80% |

Domain-adapted LoRA matched 378 of 405 automatically generated validation labels exactly. This was the highest exact-match result among the tested variants on this split. It should not be interpreted as accuracy on independently annotated customer requests.

### Quantized inference benchmark

Measured on the same 132 non-ambiguous AI-assisted held-out messages. GPU memory refers to peak allocated memory, not the total GPU capacity or whole-system memory.

| Metric | Domain-adapted LoRA | QLoRA |
| --- | ---: | ---: |
| Peak allocated GPU memory | 0.997 GiB | 0.496 GiB |
| Inference throughput | 4.732 messages/s | 6.490 messages/s |
| Total inference time | 27.89 s | 20.34 s |

QLoRA used **50.3% less allocated GPU memory** and achieved **37.1% higher throughput** in this benchmark. These are measured differences between the two experimental variants, not guaranteed improvements for all workloads or the selected continuation adapter.

### Held-out evaluation and model selection

The targeted continuation improved exact-match accuracy on supported AI-assisted development messages by 18.75 percentage points (60% relative) and micro F1 by 13.26 percentage points. The final human-labelled evaluation nevertheless showed substantially weaker generalization than the weak-labelled validation experiment. The selected model does not reliably reject unsupported intents; conservative routing sends most requests for manual handling. The final test included 68 scorable messages out of 150 reviewed.

See the [full evaluation report](EVALUATION.md) for all measured results, sample counts, model comparisons and routing coverage. This is a local research and portfolio prototype, not a production-ready autonomous support system. A future training target is 90%+ exact-match accuracy on a new human-labelled test set.

## Agentic workflow and business rules

LangGraph runs a bounded, stateful workflow. The fine-tuned LLM predicts intents; deterministic code chooses permitted tools and checks the action. The project does not claim autonomous LLM planning or unrestricted tool execution.

- Validate the model's JSON format and allowed intent names.
- Preserve multiple intents for manual handling instead of executing conflicting actions.
- Require explicit routing evidence for supported tools and reject negated or uncertain requests.
- Restrict order and payment lookups to the authenticated customer.
- Check refund and cancellation eligibility using database records.
- Require reviewer approval for simulated writes; recheck policy inside a database transaction before committing.
- Record ticket state, case events and review decisions for inspection.

Example policy: a refund requires an eligible paid, delivered order within 14 days of delivery. An order must meet the configured cancellation policy before a cancellation can be approved. The demonstration policy and customer identities are fictional. No real refunds or cancellations are performed.

## API and support desk

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | API and model status |
| POST | `/tickets` | Submit a customer message and optional order ID |
| GET | `/tickets/{case_id}` | Read a ticket's state |
| GET | `/reviews` | Read the approval queue as a reviewer |
| POST | `/reviews/{case_id}` | Approve or reject a proposed action |
| GET | `/metrics` | Inspect recorded application metrics |

Protected requests use an `X-API-Key` header. Demo identities distinguish customer and reviewer access.

Streamlit provides four pages: Support chat, Approval queue, Model evaluation and Monitoring. The chat interface keeps session histories, but each submitted ticket is classified independently; it is not a multi-turn LLM memory system. Monitoring shows recorded application metrics, not continuously measured real-world classification accuracy.

## Run locally

Use Python 3.10 or 3.11, PostgreSQL and the saved adapters. The following PowerShell commands assume the existing local PostgreSQL setup, including the `support_user` role, `support_ticket_ai` application database, `support_ticket_ai_test` test database and password file. A fresh environment needs those databases and appropriate schema permissions before running the app or integration tests. Do not commit database passwords or API keys.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-ml.txt

$env:PGHOST = "localhost"
$env:PGPORT = "5432"
$env:PGUSER = "support_user"
$env:PGDATABASE = "support_ticket_ai"
$env:PGPASSFILE = "$env:APPDATA\postgresql\pgpass.conf"
```

For trained-model inference, the selected adapter directory must contain its weights, tokenizer and training metadata. The pinned base model is loaded from the Hugging Face cache or downloaded if it is not already present.

```powershell
$env:SUPPORT_MODEL = "domain-lora"
$env:SUPPORT_ADAPTER = "artifacts/targeted_sft_adapter"
$env:SUPPORT_DEVICE = "cpu"
$env:SUPPORT_GRAPH = "1"
python -m uvicorn support.api:app --host 127.0.0.1 --port 8000
```

In a second activated terminal:

```powershell
$env:SUPPORT_API_URL = "http://127.0.0.1:8000"
python -m streamlit run app.py --server.address 127.0.0.1
```

Open `http://127.0.0.1:8501` for the support desk or `http://127.0.0.1:8000/docs` for the API documentation. Use the configured local demo credentials. Keep the service bound to localhost; the current authentication scheme is not intended for public use.

For a deterministic workflow demonstration without downloading Qwen, use `$env:SUPPORT_MODEL = "demo"` before starting the API. Demo results do not measure trained-model performance.

## Testing and experiment tracking

Run the application tests against the configured PostgreSQL test database:

```powershell
python -m pytest -q
python -m support.check_workflow --method demo --graph
```

The latest local regression run completed with `40 passed in 24.83s`. Tests cover data splits, model output parsing, routing safeguards, API validation, customer isolation, review permissions, refund and cancellation policy checks, and competing proposals. The scripted rule-based demo passed 9/9 cases with no unauthorized simulated writes. These are application regression results, not classification accuracy.

To inspect recorded experiments:

```powershell
python -m support.track_experiments
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --host 127.0.0.1 --port 5000
```

The existing MLflow import records 12 completed runs from saved training and evaluation reports. It does not retrain models. The targeted continuation and final human evaluation are stored separately in their JSON reports; they are not included in the 12 imported runs.

### Reproduce evaluation stages

With the corresponding local data, reports and adapters available:

```powershell
python -m support.evaluate_heldout
python -m support.evaluate_reliability
python -m support.evaluate_targeted
```

The targeted training command is `python -m support.train_targeted`. It requires the original domain adapter, development report and exact prepared continuation dataset. It refuses to overwrite the existing continuation adapter. The final-test script (`python -m support.evaluate_final_test`) also refuses to overwrite its existing report. Keep the original held-out results; do not repeatedly tune against the final test.

## Repository structure

```text
support-ticket-ai/
├── app.py                     # Streamlit support desk
├── support/
│   ├── api.py                 # FastAPI service
│   ├── workflow.py            # LangGraph, tools, policy and PostgreSQL
│   ├── models.py              # Model loading, predictions and routing guards
│   ├── settings.py            # Model, paths and intent configuration
│   ├── data.py                # Data preparation and splits
│   ├── train.py               # Baseline and adapter training
│   ├── train_targeted.py      # Targeted continuation
│   ├── evaluate*.py          # Model and reliability evaluation scripts
│   ├── annotate*.py          # Annotation utilities
│   ├── prepare*.py           # Development and training review preparation
│   ├── merge_targeted_training.py
│   ├── check_workflow.py      # Scripted workflow checks
│   └── track_experiments.py   # MLflow import
├── tests/                     # Automated regression tests
├── data/                      # Local datasets and split manifests
├── artifacts/                 # Local adapters, metrics and MLflow records
├── .github/workflows/         # CI configuration
├── Dockerfile                 # Demo container configuration
├── requirements.txt
├── requirements-ml.txt
├── DATA_SOURCE.md
├── RUN_GUIDE.md
├── EVALUATION.md
├── interface.png
└── README.md
```

Additional labelling and data-audit scripts are retained for reproducibility.

### Local experiment records

| File or directory under `artifacts/` | Contents |
| --- | --- |
| `qwen_domain_adapter/` | DAPT adapter and training metadata |
| `direct_sft_adapter/` | Direct LoRA SFT adapter |
| `domain_sft_adapter/` | Domain-adapted LoRA SFT adapter |
| `qlora_sft_adapter/` | QLoRA experiment adapter |
| `targeted_sft_adapter/` | Selected continuation adapter |
| `llm_validation.json` | Weak-labelled validation comparison |
| `llm_heldout_ai_assisted.json` | Initial held-out comparison and GPU benchmark |
| `reliability_dev_results.json` | Original development evaluation |
| `reliability_dev_improved.json` | Alternate prompt experiment (not selected) |
| `reliability_targeted_results.json` | Continuation comparison |
| `reliability_final_results.json` | Human-labelled held-out evaluation |
| `workflow-demo-direct.json`, `workflow-demo-graph.json` | Scripted workflow reports |
| `mlflow.db`, `mlflow_artifacts/` | Local experiment tracking |

Raw customer messages, annotations, per-example prediction reports, model weights, credentials, virtual environments and local databases should remain outside the public repository. Publish only reviewed aggregate metrics and synthetic demonstrations. The Twitter dataset's stated CC BY-NC-SA 4.0 terms and the upstream model license need to be reviewed before distributing derived data or adapters.

## Current status and limitations

- Local model training, comparative benchmarks, PostgreSQL integration and application tests are complete.
- The selected model requires further training to improve held-out intent classification and unsupported-intent rejection. Conservative routing currently sends most tickets to manual review.
- Original training and validation labels were weak labels; the later AI-assisted review is not equivalent to independent human annotation.
- Final test results use a single annotator and exclude 82 ambiguous examples. A larger, consistently labelled test set with a second reviewer would improve evaluation quality.
- GPU training and inference benchmarks were completed, but some later local CUDA inference runs were unstable. CPU was used for the final evaluation.
- Docker and GitHub Actions configuration are present. Hosted deployment and successful remote CI execution have not been verified. The existing demo container is not a verified trained-model deployment.
- Order records and approvals are simulated. There is no external payment gateway, real customer authentication or production SLA.

Future work: improve label quality and coverage, train a better adapter using the existing stack, and evaluate it on a new reserved human-labelled test. The target is 90%+ exact-match accuracy, with separate checks for unsupported requests and safe tool coverage. This is a target, not a measured result.
