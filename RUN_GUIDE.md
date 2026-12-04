# Run guide

ResolveDesk supports a deterministic demo and local inference with a trained Qwen adapter. Both use PostgreSQL. The public repository contains source code and aggregate results; customer messages, trained adapters and local experiment databases are kept separately.

## 1. Python environment

Run from the project root in Windows PowerShell. Use Python 3.10 or 3.11. The existing local environment used Python 3.10.8 and PostgreSQL 18.4.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

For local LLM inference, training, evaluation and MLflow, install the additional dependencies:

```powershell
python -m pip install -r requirements-ml.txt
```

Skip environment creation if `.venv` already exists. Install PyTorch for the appropriate device before CUDA experiments. QLoRA also requires a compatible bitsandbytes installation. No paid LLM API is required. The first Qwen download requires internet access and sufficient storage.

## 2. PostgreSQL setup

The application uses `support_ticket_ai`; integration tests use `support_ticket_ai_test`. Keep them separate. Skip database creation on an existing working installation.

On a new PostgreSQL installation, connect using the local database administrator:

```powershell
$env:Path += ";C:\Program Files\PostgreSQL\18\bin"
psql -U postgres -d postgres
```

At the psql prompt, run the following once. Set a unique password when prompted by `\password`.

```sql
CREATE ROLE support_user LOGIN;
\password support_user
CREATE DATABASE support_ticket_ai OWNER support_user;
CREATE DATABASE support_ticket_ai_test OWNER support_user;
\q
```

The role needs permission to create application tables and temporary test schemas in its databases. It does not need superuser access.

Configure the local connection in each new API or testing terminal:

```powershell
$env:PGHOST = "localhost"
$env:PGPORT = "5432"
$env:PGUSER = "support_user"
$env:PGDATABASE = "support_ticket_ai"
$env:SUPPORT_DB = "support_ticket_ai"
$env:SUPPORT_TEST_DB = "support_ticket_ai_test"
$env:PGPASSFILE = "$env:APPDATA\postgresql\pgpass.conf"
```

Use the existing PostgreSQL password file or create it outside the repository. Its two entries follow the PostgreSQL password file format (replace the illustrative password with your own locally):

```text
localhost:5432:support_ticket_ai:support_user:YOUR_LOCAL_PASSWORD
localhost:5432:support_ticket_ai_test:support_user:YOUR_LOCAL_PASSWORD
```

Never commit the password file or actual credentials. Verify both database connections before starting the API or tests:

```powershell
psql -d support_ticket_ai -c "SELECT current_user, current_database();"
psql -d support_ticket_ai_test -c "SELECT current_user, current_database();"
```

If `psql` is not recognized, add the installed PostgreSQL `bin` directory to PATH. If authentication fails with `no password supplied`, check `PGUSER`, `PGPASSFILE` and the matching password file entry. Do not change the application code to bypass authentication.

## 3. Run the demo

Terminal 1, with the database settings above:

```powershell
$env:SUPPORT_MODEL = "demo"
$env:SUPPORT_GRAPH = "1"
python -m uvicorn support.api:app --host 127.0.0.1 --port 8000
```

Terminal 2, with the Python environment activated:

```powershell
$env:SUPPORT_API_URL = "http://127.0.0.1:8000"
python -m streamlit run app.py --server.address 127.0.0.1
```

Open http://127.0.0.1:8501 for the support desk and http://127.0.0.1:8000/docs for API documentation. The demo uses fictional order records and rule-based classification; it does not require Qwen or a trained adapter. Its results must not be reported as trained-model accuracy.

Local demonstration identities use the configured API keys. The original local keys are `alice-local`, `bob-local` and `reviewer-local`. To replace them, set `SUPPORT_ALICE_KEY`, `SUPPORT_BOB_KEY` and `SUPPORT_REVIEWER_KEY` in the API terminal and use the corresponding keys in the interface. Keep the API on localhost. Do not expose these defaults publicly.

## 4. Run the trained model

Stop the demo API. Ensure the local `artifacts/targeted_sft_adapter/` directory contains `adapter_model.safetensors`, `adapter_config.json`, tokenizer files and `training.json`. The model revision must match the saved metadata. The original domain-adapted adapter is retained in `artifacts/domain_sft_adapter/`.

```powershell
$env:SUPPORT_MODEL = "domain-lora"
$env:SUPPORT_ADAPTER = "artifacts/targeted_sft_adapter"
$env:SUPPORT_DEVICE = "cpu"
$env:SUPPORT_GRAPH = "1"
python -m uvicorn support.api:app --host 127.0.0.1 --port 8000
```

Restart the Streamlit interface if necessary. CPU is the verified device for the final evaluation. GPU benchmarks were recorded earlier, but subsequent local CUDA runs encountered errors. Do not assume that GPU inference is stable on every machine.

The LLM predicts a JSON intent array. Deterministic routing checks the predicted intent and message evidence before choosing a tool. Unsupported, multiple or uncertain intents can be sent for manual handling. Refund and cancellation actions require approval and database policy revalidation. The model is not an unrestricted autonomous tool caller.

For a local API smoke test, using the configured Alice key:

```powershell
$headers = @{ 'X-API-Key' = 'alice-local' }
$body = @{ text = 'Where is my order ORD-1002?' } | ConvertTo-Json
Invoke-RestMethod -Uri http://127.0.0.1:8000/tickets -Method Post -Headers $headers -ContentType 'application/json' -Body $body
```

A trained-model request may be escalated rather than automatically resolved. Use the deterministic demo to demonstrate the known policy paths. All writes are simulated. The review queue is available through `/reviews`; reviewer decisions use `POST /reviews/{case_id}` with an `approve` boolean. Never delete a local SQLite file to reset PostgreSQL. Use a separate disposable database for a clean demonstration instead of deleting existing case history.

## 5. Application verification

With PostgreSQL configured and the separate test database available:

```powershell
python -m pytest -q
python -m support.check_workflow --method demo --graph
```

The latest local test run completed with 40 passing tests in 24.83 seconds. The recorded rule-based graph benchmark passed nine scripted cases. These checks cover application behavior and routing safeguards, not model generalization. Remote GitHub Actions execution is not yet verified.

## 6. Training and evaluation records

The real-message experiments use the prepared local datasets and the five saved adapter directories described in [DATA_SOURCE.md](DATA_SOURCE.md) and [EVALUATION.md](EVALUATION.md). Preserve these files and their hashes. The original Bitext commands are not the reproduction procedure for the real-message results.

The completed training stages are domain-adaptive pretraining, direct LoRA SFT, domain-adapted LoRA SFT, QLoRA SFT and targeted continuation. The original DAPT notebook and complete original validation notebook must be retained separately if available; their full execution workflow has not been verified in the public repository.

Existing evaluation commands, requiring the corresponding local inputs:

```powershell
python -m support.evaluate_heldout
python -m support.evaluate_reliability
python -m support.evaluate_targeted
```

These commands are for reproducing previous experiments, not required for starting the app. Preserve the existing reports before any rerun.

The continuation script is `python -m support.train_targeted`. It uses the original domain-adapted adapter and the verified 576-row `data/real_targeted_replay` split. It refuses to overwrite the existing continuation adapter and validates the expected training data hash. It is not a general-purpose retraining command for a new dataset.

The final evaluation script is `python -m support.evaluate_final_test`. It checks the reserved test identities, model, training code and routing hashes. It refuses to overwrite `artifacts/reliability_final_results.json`. The existing report is the completed final human-labelled evaluation. Do not reuse that test to tune the model or report a new result as independent. For future training, version new datasets and adapters and reserve a fresh human-labelled test set. A 90%+ exact-match score is a future target, not a completed result.

## 7. MLflow

The local experiment database contains imported training and comparison runs. To view it:

```powershell
mlflow ui --backend-store-uri sqlite:///artifacts/mlflow.db --host 127.0.0.1 --port 5000
```

Open http://127.0.0.1:5000. The import utility `python -m support.track_experiments` reads the original saved reports; it does not train a model. The targeted continuation and final human-labelled evaluation are recorded separately in JSON. The SQLite MLflow database is for experiment tracking only; application storage is PostgreSQL.

## 8. Docker and GitHub Actions

The included Dockerfile packages the CPU demo API, not the trained model or Streamlit server. Build it with:

```powershell
docker build -t support-ticket-ai .
```

Running the container requires a PostgreSQL database reachable from the container and appropriate `PGHOST`, `PGPORT`, `PGUSER`, `PGDATABASE`, `SUPPORT_DB` and password configuration. `localhost` inside the container refers to the container itself. On Docker Desktop, a host database can be reached through `host.docker.internal` if the host database is configured to permit that connection. Use a private network or local-only port binding; do not expose PostgreSQL publicly. A working container run has not yet been verified, so no deployment result is claimed.

The GitHub Actions workflow provisions an isolated PostgreSQL 18 service and executes Pytest with Python 3.11. Its `test_password` is a disposable CI service password, not a local or production credential. The workflow does not deploy the application or train Qwen.

## 9. Before publishing

Keep raw customer data, per-message predictions, model weights, training checkpoints, MLflow databases, password files and `.venv` outside Git tracking. Review the interface screenshot for private information. Publish source code and reviewed aggregate metrics only. See [DATA_SOURCE.md](DATA_SOURCE.md) for source licenses and [EVALUATION.md](EVALUATION.md) for actual model and workflow performance. A public demonstration should use fictional records, separate credentials and the deterministic demo until the trained model's reliability and redistribution terms have been addressed.
