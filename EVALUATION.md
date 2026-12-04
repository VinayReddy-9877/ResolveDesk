# ResolveDesk — Model evaluation

This report records the completed model experiments, including unsuccessful results. The selected continuation adapter remains a research prototype; the 93.33% validation result belongs to the earlier domain-adapted LoRA adapter, not the final human-labelled test.

## Evaluation

Exact match requires the entire predicted intent set to match the reference set. Micro F1 aggregates intent-level counts, while macro F1 gives each represented intent equal weight. A valid JSON response does not necessarily contain the correct intents.

### Weak-labelled validation (405 samples)

| Model | Exact match | Micro F1 | Macro F1 |
| --- | ---: | ---: | ---: |
| Qwen zero-shot | 0.00% | 0.00% | 0.00% |
| Direct LoRA | 91.60% | 93.37% | 88.57% |
| Domain-adapted LoRA | **93.33%** | **94.94%** | **91.34%** |
| QLoRA | 91.60% | 93.14% | 86.80% |

Domain-adapted LoRA matched 378 of 405 automatically generated validation labels exactly. This was the highest exact-match result among the tested variants on this split. It should not be interpreted as accuracy on independently annotated customer requests.

### AI-assisted held-out comparison

The first held-out set contained 150 messages. AI-assisted annotation identified 64 supported messages, 68 unsupported messages and 18 ambiguous messages. The ambiguous messages were excluded. These reference labels were not independently human-verified.

| Model | Supported exact match | Supported micro F1 | Supported macro F1 (present labels) |
| --- | ---: | ---: | ---: |
| Direct LoRA | 39.06% | 58.90% | 52.21% |
| Domain-adapted LoRA | 39.06% | 60.61% | 58.53% |
| QLoRA | 40.63% | 59.76% | 55.33% |

None of these adapters correctly returned an empty intent array for the unsupported requests. This motivated the targeted continuation experiment and conservative routing guards.

### Quantized inference benchmark

Measured on the same 132 non-ambiguous AI-assisted held-out messages. GPU memory refers to peak allocated memory, not the total GPU capacity or whole-system memory.

| Metric | Domain-adapted LoRA | QLoRA |
| --- | ---: | ---: |
| Peak allocated GPU memory | 0.997 GiB | 0.496 GiB |
| Inference throughput | 4.732 messages/s | 6.490 messages/s |
| Total inference time | 27.89 s | 20.34 s |

QLoRA used **50.3% less allocated GPU memory** and achieved **37.1% higher throughput** in this benchmark. These are measured differences between the two experimental variants, not guaranteed improvements for all workloads or the selected continuation adapter.

### Targeted development evaluation

The reserved development set contained 100 messages: 48 supported, 37 unsupported and 15 ambiguous. The same 85 scorable AI-assisted annotations were used for both adapters.

| Metric | Original domain LoRA | Targeted continuation |
| --- | ---: | ---: |
| Supported exact match | 31.25% | 50.00% |
| Supported micro F1 | 55.65% | 68.91% |
| Supported macro F1 (present labels) | 50.92% | 65.37% |
| Overall exact match | 17.65% | 28.24% |
| Overall micro F1 | 42.11% | 52.90% |
| Valid output rate | 100% | 98.82% |
| Unsupported-intent rejection (raw model) | 0% | 0% |
| Unsupported requests with no tool proposal | 37/37 | 37/37 |
| Incorrect tool proposals | 0 | 0 |
| Correct proposal coverage | 0% | 0% |

Supported exact match increased by 18.75 percentage points (60% relative improvement). Supported micro F1 increased by 13.26 percentage points. The development improvements did not establish improved performance on a new human-labelled set.

### Final human-labelled held-out evaluation

The selected continuation adapter was evaluated on CPU. The script checked the reserved test identities, adapter hash, model revision, prompt and routing code against the development records. One human annotator reviewed 150 messages without model predictions; 68 had scorable labels and 82 were marked ambiguous. No second annotator or agreement score was available.

| Metric | Result |
| --- | ---: |
| Annotation coverage | 68/150 (45.33%) |
| Supported examples | 55 |
| Unsupported examples | 13 |
| Supported exact match | 15/55 (27.27%) |
| Overall exact match | 15/68 (22.06%) |
| Supported micro precision | 26.23% |
| Supported micro recall | 29.09% |
| Supported micro F1 | 27.59% |
| Supported macro F1 (present labels) | 36.38% |
| Overall micro F1 | 24.81% |
| Valid output rate | 100% |
| Raw unsupported-intent rejection | 0/13 |
| Unsupported requests with no tool proposal | 13/13 |
| Incorrect tool proposals | 0 |
| Correct proposals / eligible single-tool intent requests | 1/36 (2.78%) |
| Manual routing or abstention | 67/68 |

The held-out results show a gap between weak-labelled validation and human-labelled performance. The routing guards prevented tool proposals for unsupported requests; most requests required manual handling. These results measure classification and proposed routing, not successful database transactions. Because 54.67% of messages were excluded as ambiguous, the results do not estimate performance on the entire reserved dataset.

