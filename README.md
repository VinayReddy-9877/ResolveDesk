# AI Data Analyst Copilot

An AI-assisted analytics application that combines **generative AI, large language models (LLMs), prompt engineering, workflow automation, SQL and Excel data processing** in a Streamlit workspace.

The application uses the Gemini API to translate natural-language business questions into structured SQL and generate summaries from executed query results. It accepts CSV, Excel and Parquet files, prepares them as DuckDB tables, retrieves relevant schema and business metric definitions, and validates generated SQL using SQLGlot before execution.

The goal is to reduce the manual steps between loading business data, asking a question, running an analysis and reviewing the result. Numerical calculations, statistical tests and forecasts are performed by Python and SQL rather than by the LLM. Generated SQL and query results remain visible for review.

## AI and Automation Skills

| Skill | Implementation |
|---|---|
| Generative AI and LLM integration | Gemini API for SQL generation and result summarization |
| Prompt engineering | Task-specific system instructions, schema context, metric definitions, output constraints and insufficient-data handling |
| Context retrieval | Lexical schema retrieval with a default limit of 14 schema entries |
| Structured output | Two Pydantic response schemas with JSON validation |
| AI-assisted workflow automation | Question routing, schema retrieval, SQL generation, validation, execution and reporting |
| Business process understanding | Translate questions about orders, delivery, value and customer reviews into SQL and predefined metrics |
| Excel and data processing | Multi-sheet workbook ingestion, header detection, identifier cleanup and profiling across four file formats |
| AI output validation | Read-only SQL checks, registered-table restrictions and visible query results |
| Traceability | Session audit trail with SQL, execution status, row counts and query hashes |
| Evaluation and testing | Deterministic routing benchmark, prompt construction tests and structured output validation |

---

## Application Preview

![ AI Data Analyst Copilot](docs/screenshots/copilot_home.png)

### SQL Lab

![SQL Lab](docs/screenshots/SQL%20Lab.png)

### Forecasting

![Forecasting](docs/screenshots/ForeCasting.png)

---

## Project Highlights

- Upload and analyze **CSV, XLSX, XLS, and Parquet** files.
- Load **multi-sheet Excel workbooks** as separate queryable tables.
- Handle common spreadsheet issues such as blank rows, blank columns, report-title rows, messy headers, and special characters.
- Profile datasets for **missing values, duplicates, cardinality, data types, completeness, and numeric outliers**.
- Use **DuckDB** for fast in-process SQL analysis.
- Use **SQLGlot AST parsing** to validate SQL before execution.
- Block unsafe **DDL/DML**, multi-statement SQL, external file scans, and unregistered table references.
- Use the **Gemini API** for natural-language-to-SQL generation and grounded result summaries.
- Build task-specific prompts with system instructions, schema context and business metric definitions.
- Validate two structured JSON response types using Pydantic.
- Classify questions into five analytical routes and direct non-SQL questions to the relevant workspace.
- Show generated SQL alongside results for auditability.
- Use lexical schema retrieval and reusable metric definitions to reduce schema ambiguity.
- Run deterministic **correlation analysis, Welch's t-test, two-proportion z-test, and time-series forecasting**.
- Visualize analytical results in Streamlit.
- Track query activity through a session audit trail.
- Export analytical results for further analysis.
- Include Pytest coverage, GitHub Actions CI, and Docker packaging.
- Include a reproducible **Olist e-commerce case study** with real business findings.

---

## Tech Stack

| Layer | Technology |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| File Handling | openpyxl, xlrd, PyArrow |
| SQL Engine | DuckDB |
| SQL Validation | SQLGlot |
| Generative AI / LLM | Gemini API, Google Gen AI SDK |
| Prompt Engineering | System instructions, context injection, task-specific constraints |
| Structured LLM Output | Pydantic, JSON Schema |
| Context Retrieval | Lexical schema retrieval, YAML metric definitions |
| Workflow Automation | Python orchestration, rule-based routing |
| Statistics | SciPy |
| Forecasting | Statsmodels |
| Visualization | Streamlit, Plotly |
| Testing | Pytest |
| CI | GitHub Actions |
| Deployment | Docker, Docker Compose |

---

## How the Application Works

The application uses two task-specific LLM prompts, structured responses, schema and metric retrieval, rule-based routing, and independent SQL validation to turn business questions into reviewable analytical results. Excel processing, SQL execution, statistical tests and forecasting are handled by deterministic Python and SQL components.

### Current AI and Automation Architecture

```text
CSV / Excel / Parquet
        |
        v
Automated Data Loader
    - File detection and multi-sheet Excel ingestion
    - Header detection and identifier cleanup
        |
        v
Pandas DataFrames
        |
        +----------------------------+
        |                            |
        v                            v
Data Profiling / Quality       DuckDB Registered Tables
        |                            |
        v                            |
Schema Catalog                       |
        |                            |
        |   Natural-Language Business Question
        |                    |
        |                    v
        |         Question Router (rule-based)
        |                    |
        |                    +-- Forecasting
        |                    +-- Statistical analysis
        |                    +-- A/B testing
        |                    +-- Visualization
        |                    |   (dedicated Python workspaces)
        |                    v
        +----------> SQL Analysis Route
                             |
                             v
                    Context Retrieval
                    - Lexical schema retrieval (top 14)
                    - Relevant table and column metadata
                    - 4 predefined business metrics
                             |
                             v
                    Prompt Engineering
                    - System instructions and business question
                    - Retrieved schema and metric definitions
                    - Read-only SQL and output constraints
                    - Insufficient-context handling
                             |
                             v
                    Generative AI / Gemini API
                    - Natural-language-to-SQL generation
                    - Structured JSON SQL plan
                             |
                             v
                    Pydantic Response Validation
                             |
                   Can the question be answered?
                     |                     |
                    No                    Yes
                     |                     |
                     v                     v
              Explain limitation      SQLGlot Validator
                                      - Read-only SQL
                                      - Registered tables only
                                      - Block unsafe operations
                                      - Block external file reads
                                             |
                                      Valid query?
                                      |          |
                                     No         Yes
                                      |          |
                                      v          v
                               Block / report   DuckDB Execution
                               validation error  |
                                                 v
                                         Query Results
                                            /       \
                                           v         v
                                    Visualization   Result Prompt
                                                     - Question and SQL
                                                     - Result preview
                                                     - Evidence constraints
                                                            |
                                                            v
                                                     Gemini API
                                                     Grounded Summary
                                                            |
                                                            v
                                                     Pydantic Validation
                                                            |
                                                            v
                                          Streamlit Results and Reporting
                                          - Visible SQL and result tables
                                          - AI-generated business insights
                                          - Charts and result exports
                                          - Session audit trail
```

The non-SQL routes use dedicated workspaces for deterministic analytics, including Pearson, Spearman and Kendall correlation, Welch's t-test, the two-proportion z-test and exponential-smoothing forecasting. They are routed by rules rather than autonomously executed by an LLM.

### Planned AI Workflow (Next Version)

The following diagram describes the intended rebuild. These components are not part of the current implementation and will require implementation and testing before they can be reported as completed features.

```text
Business / Financial Question + Approved Data Sources
        |
        v
Automated Data Extraction (Excel / CSV / APIs / Documents)
        |
        v
Data Validation, Sensitive-Field Masking and Metric Checks
        |
        v
Context Retrieval
    - Business schemas and metric definitions
    - Document retrieval (RAG)
        |
        v
Prompt Engineering
    - System instructions and few-shot examples
    - Versioned prompts and structured output schemas
        |
        v
LLM Planning / Agentic Workflow
    - Break a request into analytical steps
    - Select registered tools through function calling
    - Validate tool arguments and permissions
        |
        v
Controlled Tool Execution
    - SQL / Python / Excel analysis
    - Financial calculations and valuation models
    - Research and report preparation
        |
        v
Output Verification
    - Reconcile numerical results with source data
    - Bounded SQL correction and retry
    - Evidence checks and human approval where required
        |
        v
Grounded Business / Financial Report
        |
        v
Evaluation and Monitoring
    - SQL execution accuracy and factual consistency
    - Tool-call success and workflow completion
    - Prompt comparisons, latency, token usage and cost
    - Audit records and data-access controls
```

The current application is a working prototype for AI-assisted tabular analysis. The proposed architecture extends it toward multi-step business and financial workflows while keeping numerical calculations outside the LLM. Financial valuation methods, document retrieval, tool calling and autonomous planning are development targets, not verified current capabilities.

---

# Application Workspaces

## 1. Ask Copilot

The main workspace lets users ask business questions in plain English.

Example questions:

```text
Which state has the highest late-delivery rate?
Which product category generated the highest order value?
How do review scores differ between late and on-time deliveries?
Show the monthly order trend.
```

Typical flow:

```text
Business Question
      |
      v
Question Router
      |
      v
Relevant Schema Retrieval
      |
      v
Semantic Metric Context
      |
      v
Gemini SQL Generation
      |
      v
SQLGlot Safety Validation
      |
      v
DuckDB Execution
      |
      v
Result + Chart + Narrative
```

Generated SQL remains visible so the analysis can be reviewed, explained, and reproduced. SQL questions follow the automated generation and execution workflow. Forecasting, statistics, A/B testing and visualization questions are classified by the router and directed to the corresponding deterministic workspace; those routes do not automatically invoke an autonomous LLM agent.

---

## 2. Executive Dashboard

The dashboard provides a quick analytical overview of the active dataset.

Depending on the available fields, it can surface:

- total rows or orders
- number of columns
- data quality score
- average review score
- late-delivery rate
- monthly order trends
- state-level delivery risk
- business value metrics

Dashboard calculations are derived directly from the loaded data.

---

## 3. Data Quality

The Data Quality workspace profiles each uploaded table.

Checks include:

- row and column counts
- missing values
- duplicate rows
- data types
- cardinality
- completeness
- constant columns
- numeric outliers
- sample values
- schema catalog

The application also reports a transparent project-specific data-health score:

```text
0.60 × completeness
+ 0.25 × (100 - duplicate-row %)
+ 0.15 × (100 - constant-column %)
```

This score is used as an internal prioritization metric and is not presented as an external industry standard.

Boolean columns are profiled as categorical/binary fields and are not subjected to IQR arithmetic.

---

## 4. SQL Lab

The SQL Lab allows users to write manual DuckDB queries against uploaded tables.

Example:

```sql
SELECT
    customer_state,
    COUNT(DISTINCT order_id) AS total_orders
FROM olist_orders
GROUP BY customer_state
ORDER BY total_orders DESC;
```

Manual SQL uses the same safety layer as AI-generated SQL.

### Allowed

```sql
SELECT *
FROM orders
LIMIT 20;
```

### Blocked

```sql
DROP TABLE orders;

DELETE FROM orders;

UPDATE orders
SET review_score = 5;

SELECT *
FROM read_csv_auto('/tmp/private.csv');

SELECT 1;
SELECT 2;
```

---

# SQL Safety

The application uses **SQLGlot** to parse SQL into an Abstract Syntax Tree before DuckDB execution.

The validator checks for:

- multiple statements
- DDL operations
- DML operations
- unsafe commands
- external file-access functions
- references to tables that were not registered from uploaded data

This provides a structural safety gate rather than relying only on text matching.

---

# Gemini-Powered Natural Language to SQL

Gemini is used for two AI-assisted steps:

1. Generate a structured DuckDB SQL plan from a business question.
2. Produce a plain-English narrative from the executed SQL result.

## Prompt Engineering

The application separates SQL generation and result summarization into two prompts. Each task has its own system instructions and expected JSON output.

The SQL generation prompt combines:

- The user's natural-language business question.
- Relevant table and column names, data types, missing-value percentages, cardinality and sample values.
- Matching business metric definitions from `config/metrics.yml`.

The SQL system instruction contains eight explicit rules. It restricts the model to the supplied schema, requires a single read-only SELECT or CTE query, prohibits unsafe commands and external reads, and instructs the model not to invent fields, joins, dates, units or business definitions. It also handles division by zero, insufficient schema information and readable SQL aliases.

If the available schema cannot answer a question, the model is instructed to return `can_answer=false` with an empty SQL string. These instructions guide generation; the independent SQLGlot validator checks the resulting query before execution.

The result summarization prompt receives the question, executed SQL and a JSON representation of the query result. It asks the model to use only visible evidence, avoid invented causes or numerical claims, disclose limitations and separate observations from suggested next steps.

## Context Retrieval and Business Metrics

`src/schema_retrieval.py` ranks schema entries using lexical overlap between the question and table names, column names and sample values. The default retrieval limit is 14 entries. This keeps the prompt focused on the relevant schema without sending the entire dataset.

`config/metrics.yml` defines four reusable business metrics:

| Metric | Definition |
|---|---|
| Order count | Count of distinct order IDs |
| Total item value | Sum of item price and freight value |
| Average review score | Average customer review score |
| Late-delivery rate | Share of delivered orders arriving after the estimated delivery date |

These definitions supply consistent context for SQL generation. The metric implementation and its assumptions still require review when applied to a different dataset.

## Structured LLM Responses

The Gemini API is configured to return JSON matching two Pydantic schemas in `src/llm_agent.py`.

| Schema | Fields |
|---|---|
| `SQLGeneration` | `can_answer`, `sql`, `explanation`, `assumptions` |
| `ResultNarrative` | `answer`, `evidence`, `caveat`, `next_step` |

Both responses are parsed and validated before the application uses them. The result payload includes column names, the total row count and a preview of up to 50 result rows. Missing values in the preview are converted to JSON-compatible nulls.

Schema validation checks response structure, not factual correctness. SQL safety validation and review of the returned data remain separate steps.

## AI-Assisted Workflow Automation

```text
Business question
    -> Rule-based question routing
    -> Relevant schema and metric retrieval
    -> Task-specific prompt construction
    -> Gemini structured SQL generation
    -> Pydantic response validation
    -> SQLGlot safety validation
    -> DuckDB execution
    -> Result table and visualization
    -> Gemini evidence-based narrative
```

The router classifies requests into five categories: SQL, forecasting, statistical analysis, A/B testing and visualization. Non-SQL routes direct users to the matching workspace. The architecture combines LLM-assisted generation with deterministic workflow orchestration; it does not implement autonomous multi-agent execution or vector-based RAG.

## Data Accuracy, Traceability and Confidentiality

- SQL is checked independently of the LLM prompt, with restrictions on write operations, multiple statements, external reads and unregistered tables.
- Business metrics and statistical calculations are computed using SQL or Python, rather than estimated by the language model.
- Generated SQL and result tables can be inspected alongside AI summaries.
- Session audit events record the question, route, SQL, row count, status, timestamp and query hash.
- API credentials are configured through environment variables and must not be committed to Git.
- Schema context includes sample values, and result summaries send a preview of query results to the Gemini API. Use public, synthetic or approved data only. Sensitive financial or customer information must be removed or masked before using external LLM services. Automated redaction and production access controls are not currently implemented.

---

# Statistical Analysis

## Correlation

The Statistics workspace supports:

- Pearson correlation
- Spearman correlation
- Kendall correlation

---

## Welch's Two-Sample t-Test

Used for comparing a numeric outcome across two groups without assuming equal variances or equal sample sizes.

The implementation returns:

- group sample sizes
- group means
- mean difference
- t-statistic
- p-value
- degrees of freedom
- confidence interval
- Cohen's d

---

## Two-Proportion z-Test

Used for comparing rates such as:

- conversion rate
- click-through rate
- success rate
- experiment response rate

The hypothesis test uses a pooled standard error under the null hypothesis:

```text
p_pool = (xA + xB) / (nA + nB)

SE_test =
sqrt(
    p_pool × (1 - p_pool) ×
    (1/nA + 1/nB)
)

z = (pB - pA) / SE_test
```

The confidence interval uses the unpooled standard error:

```text
SE_CI =
sqrt(
    pA × (1 - pA) / nA
    +
    pB × (1 - pB) / nB
)
```

---

# Forecasting

The forecasting workspace builds an exponential-smoothing baseline from a validated time series.

Workflow:

```text
Time-Series Data
      |
      v
Date / Frequency Validation
      |
      v
Complete-Series Preparation
      |
      v
Trend / Seasonal Configuration
      |
      v
Forecast
      |
      v
Approximate Residual Band
```

The displayed interval is based on:

```text
forecast ± z × residual standard deviation
```

It is presented as an approximate residual-based band rather than a calibrated probabilistic interval.

---

# Real-Data Case Study — Olist E-commerce

The project includes a reproducible case study using the public Brazilian Olist e-commerce dataset.

## Dataset Scale

```text
Total orders:      99,441
Delivered orders:  96,470
Late orders:        7,826
```

---

## Key Findings

### Late Delivery

```text
Late-delivery rate: 8.11%
```

7,826 of 96,470 delivered orders arrived after the estimated delivery date.

---

### Review Score Difference

Average review score:

```text
Late deliveries:     2.57 / 5
On-time deliveries:  4.29 / 5
```

Difference:

```text
1.73 review-score points lower for late deliveries
```

Welch's t-test:

```text
t-statistic = -89.38
p-value < 0.001
95% CI = [-1.767, -1.691]
Cohen's d = -1.45
```

The result shows a strong association between late delivery and lower customer review scores.

---

### State-Level Delivery Risk

Among states with at least 500 delivered orders:

```text
Maranhão (MA)
Late-delivery rate: 19.67%
Delivered orders:   717
```

This is more than twice the overall platform late-delivery rate.

---

### Seller-Level Delivery Risk

Among sellers with at least 100 delivered orders, the highest observed late-delivery rate was:

```text
Late-delivery rate:      23.14%
Delivered seller-orders: 389
```

This identifies a clear seller-level operational hotspot for further investigation.

---

### Product Category Value

Highest category by item price plus freight value:

```text
health_beauty
Value: 1,441,248.07 dataset currency units
```

---

### Peak Order Month

```text
November 2017
Orders: 7,544
```

---

## Six-Period Order Forecast

The monthly forecasting series uses complete observations through August 2018.

Sparse collection-boundary months are excluded from the training input so they do not dominate the estimated trend.

Training window:

```text
2016-10 to 2018-08
22 monthly observations
```

Forecast:

| Month | Forecast Orders |
|---|---:|
| 2018-09 | 6,087 |
| 2018-10 | 5,915 |
| 2018-11 | 5,743 |
| 2018-12 | 5,571 |
| 2019-01 | 5,400 |
| 2019-02 | 5,228 |

Because the training window contains fewer than 24 complete monthly observations, annual seasonality is not forced into the baseline model.

---

## Business Recommendation

The analysis suggests prioritizing operational investigation in the highest-risk states and sellers before applying platform-wide delivery changes.

Recommended next steps:

- review seller fulfillment performance
- investigate carrier and route-level delays
- compare delay patterns by geography
- monitor sellers with consistently high late-delivery rates
- track review-score changes after logistics interventions
- test more realistic delivery-date estimates where appropriate

The late-delivery and review-score relationship is described as an **association**, not proof of causality.

---

# Run the Olist Case Study

Download the public dataset:

```powershell
python scripts\download_olist.py
```

Prepare the order-level Streamlit demo:

```powershell
python scripts\prepare_olist_demo.py
```

Run the case study:

```powershell
python scripts\run_olist_case_study.py
```

Generated analytical outputs are written to:

```text
artifacts/
```

Typical outputs include:

```text
olist_findings.json
olist_order_forecast.csv
olist_state_delivery.csv
olist_seller_delivery.csv
olist_category_value.csv
```

---

# Project Structure

```text
ai-data-analyst-copilot/
│
├── .github/
│   └── workflows/
│       └── tests.yml
│
├── app/
│   └── streamlit_app.py
│
├── artifacts/
│
├── config/
│   └── metrics.yml
│
├── data/
│
├── docs/
│   └── screenshots/
│       ├── copilot_home.png
│       ├── SQL Lab.png
│       └── ForeCasting.png
│
├── evaluation/
│   └── questions.yml
│
├── sample_data/
│
├── scripts/
│   ├── download_olist.py
│   ├── prepare_olist_demo.py
│   ├── run_evaluation.py
│   └── run_olist_case_study.py
│
├── src/
│   ├── __init__.py
│   ├── audit.py
│   ├── data_loader.py
│   ├── data_quality.py
│   ├── experiment_analysis.py
│   ├── forecasting.py
│   ├── llm_agent.py
│   ├── orchestrator.py
│   ├── profiler.py
│   ├── router.py
│   ├── schema_retrieval.py
│   ├── semantic_layer.py
│   ├── sql_engine.py
│   ├── statistics.py
│   └── visualization.py
│
├── tests/
│
├── .env.example
├── .gitignore
├── case_study.md
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
├── README.md
└── requirements.txt
```

Local runtime folders such as `.venv/`, `.pytest_cache/`, and `__pycache__/` should remain outside Git version control.

---

# Setup

## Windows PowerShell

Open the folder that directly contains:

```text
app/
src/
scripts/
requirements.txt
```

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate it:

```powershell
.\.venv\Scripts\Activate.ps1
```

Upgrade pip:

```powershell
python -m pip install --upgrade pip
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt --index-url https://pypi.org/simple
```

---

## Gemini API Configuration

Set the Gemini API key in the same PowerShell session:

```powershell
$env:GEMINI_API_KEY="your_api_key_here"
```

Optional model override:

```powershell
$env:GEMINI_MODEL="your_gemini_model"
```

Verify that the key is available:

```powershell
python -c "import os; print('Gemini configured:', bool(os.getenv('GEMINI_API_KEY')))"
```

Expected output:

```text
Gemini configured: True
```

Never commit a real API key to GitHub.

---

# Run the Streamlit App

From the project folder containing the `app` directory:

```powershell
python -m streamlit run app\streamlit_app.py
```

or:

```powershell
streamlit run app\streamlit_app.py
```

The application will normally be available at:

```text
http://localhost:8501
```

Stop it with:

```text
Ctrl + C
```

---

# Run Tests

```powershell
pytest -q
```

The test suite covers core project components including:

- SQL validation
- registered-table controls
- data ingestion
- Excel handling
- profiling
- data quality
- statistical functions
- forecasting
- experiment calculations
- schema retrieval
- routing
- visualization
- audit behavior

---

# AI Evaluation and Testing

## Router Evaluation

Run:

```powershell
python scripts\run_evaluation.py
```

The evaluation question set is stored in `evaluation/questions.yml`. It contains 10 questions across five routing categories, with two questions per category. It is a regression test for the deterministic router, not a measurement of Gemini accuracy.

## Recorded Local Results

| Measurement | Result |
|---|---:|
| Automated tests passed | 57 |
| Skipped test modules | 1 |
| LLM component tests passed | 5 |
| Routing benchmark | 10/10 (100%) |
| Routing categories | 5 |
| Supported file formats | 4 |
| Predefined business metrics | 4 |
| Structured LLM response schemas | 2 |

The local run skipped the SQL test module because DuckDB was unavailable in the test environment. The five LLM component tests cover response parsing, required fields, prompt construction, null handling in result payloads and model configuration. They do not call Gemini or measure generated SQL accuracy.

Live LLM evaluation, including SQL execution accuracy and the factual consistency of generated summaries, has not been measured. The reported routing score applies only to the small, predefined benchmark.

---

# GitHub Actions

The repository includes a GitHub Actions workflow under:

```text
.github/workflows/
```

The workflow can run automated checks when code is pushed or a pull request is opened.

After publishing the repository, a CI badge can be added using the actual GitHub repository path:

```markdown
![tests](https://github.com/<username>/<repo>/actions/workflows/tests.yml/badge.svg)
```

---

# Docker

Run the application with Docker Compose:

```bash
docker compose up --build
```

Streamlit is exposed on:

```text
8501
```

---

# Why This Project Is Relevant to AI and Business Analytics

The application demonstrates how generative AI can be integrated into a business data workflow without replacing deterministic calculations. It combines LLM API integration, prompt engineering, structured response validation, Excel processing, SQL automation, data quality checks, statistical analysis and reporting.

A business user can ask a question in plain English, inspect the generated query, review the underlying results and read a summary of the available evidence. The same workflow design can be adapted to other tabular business datasets, including financial data, subject to correct metric definitions and data controls.

# Interview Summary

**Problem:** Business analysts often move between Excel, SQL, Python scripts and reporting tools. LLM-generated analysis also needs checks to ensure that queries and conclusions are based on the available data.

**Approach:** Build a Streamlit application that loads and profiles tabular data, retrieves relevant schema and business metric context, constructs constrained prompts, generates structured SQL through Gemini, validates queries before DuckDB execution and summarizes query results using the LLM. Statistical tests and forecasting remain deterministic.

**Result:** The local evaluation recorded 57 passing tests, including five LLM component tests, and correctly classified 10 of 10 benchmark questions across five routes. The Olist case study provides a separate demonstration using 99,441 real e-commerce orders. Live Gemini accuracy has not been measured.

---

# Resume Summary

**AI Data Analyst Copilot** | Python, Generative AI, LLMs, Gemini API, Prompt Engineering, Pydantic, SQL, DuckDB, SQLGlot, Pandas, Excel, Streamlit

- Developed a generative AI copilot using the Gemini API, task-specific prompts, lexical schema retrieval and four predefined business metrics to generate SQL and evidence-based summaries through two structured LLM response schemas.
- Implemented rule-based routing across five analytical workflows, correctly classifying 10 of 10 benchmark business questions, and automated the SQL workflow from prompt construction through query execution and result summarization.
- Integrated data processing for four file formats, including multi-sheet Excel workbooks, with SQL safety checks, structured response validation and audit logging; recorded 57 passing local tests, including five LLM component tests.

---

# Planned AI and Automation Improvements

The following items are planned extensions, not features of the current implementation:

- Expand prompt evaluation with business questions, expected SQL results and tests for insufficient context, ambiguous requests and unsupported metrics.
- Measure live LLM SQL execution accuracy, numerical consistency of summaries, latency and API token usage.
- Extend the workflow orchestrator to execute supported analytical steps automatically, with explicit parameter validation and human review where needed.
- Add automated financial spreadsheet validation, reconciliation and reporting using public or synthetic data and documented business definitions.
- Add sensitive-field masking before external LLM calls and stronger controls for data access and audit retention.
- Add few-shot examples, versioned prompt templates and comparative prompt testing.
- Implement LLM function calling with registered analytical tools, validated arguments and explicit execution permissions.
- Add bounded multi-step agentic workflows, SQL correction and retries, with human approval for sensitive operations.
- Add document retrieval (RAG) for approved business and financial documents, with source citations.
- Extend extraction to approved financial data APIs and research documents, and test financial models against documented assumptions and reference calculations.
- Test prompt injection, unsupported claims and sensitive-data handling; track tool-call success, workflow completion and API cost.

These extensions would support further work in AI-assisted business and financial analysis. Financial valuation models, autonomous agents and production-grade confidentiality controls are outside the current scope.

---

# Analytical Boundaries

The project keeps its claims narrow and explainable:

- lexical schema retrieval is not presented as vector RAG
- the deterministic router is not presented as a multi-agent system
- structured LLM responses and prompt constraints do not guarantee factual accuracy
- the routing benchmark is not a live LLM accuracy measurement
- financial analysis extensions and automated redaction are planned, not implemented
- the custom data-health score is not presented as an industry standard
- late delivery and review score are described as associated, not proven causal
- forecast residual bands are not presented as calibrated probabilistic intervals

---

## Author

**Vinay Reddy**  
Data Analyst | SQL | Python | Excel | Power BI | Tableau | Generative AI | Prompt Engineering | AI-Assisted Analytics
