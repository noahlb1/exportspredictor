# Develop and rebuild

For someone changing the code or retraining the model. Running the app needs none of this: the [README](../README.md#run-the-app) fetches the trained artefact.

## Development setup

Python is managed with [uv](https://docs.astral.sh/uv/).

```powershell
uv sync                                # install dependencies, including dev tools
uv run pytest                          # run the tests (includes a fixture-mode notebook run)
uv run uvicorn api.main:app --reload   # API on http://localhost:8000
uv run streamlit run app/Home.py       # app on http://localhost:8501
```

While the API runs, <http://localhost:8000/docs> lists every endpoint and lets you call each one from the browser.

Settings are environment variables:

| Variable | Default | Used by |
| --- | --- | --- |
| `EXPORTSPREDICTOR_DATA_DIR` | `<repo>/data` | data download and build steps, notebook |
| `EXPORTSPREDICTOR_ARTEFACTS_DIR` | `<repo>/artefacts` | pipeline (writes), API (reads), notebook (reads; writes only its fixture artefacts) |
| `EXPORTSPREDICTOR_API_URL` | `http://localhost:8000` | app |

- **Once per clone**, enable the pre-push hook: `git config core.hooksPath .githooks`. It runs ruff, pyright and the full suite before every push (6 to 10 minutes).
- **On Windows**, set `PYTHONUTF8=1` before running Python. The default cp1252 encoding crashes on printing an accented Market name and garbles UTF-8 files. Subprocesses such as the notebook kernel inherit the variable, which `-X utf8` does not reach.
- **Before a release**, run the [manual UI checklist](ui-checklist.md): it says what to click on every page of the app.
- `scripts/wt.ps1` runs a command in a git worktree against the main checkout's environment, and `scripts/gpu_check.py` measured the GPU row budget (ADR 0004).

## Rebuild the data and artefacts

The rebuild needs an NVIDIA GPU, about 31 GB of data and hours of compute.

```powershell
uv run python scripts/rebuild.py --list            # show the steps
uv run python scripts/rebuild.py                   # run them all, in order
uv run python scripts/rebuild.py --only notebook   # refresh the committed notebook's outputs only
```

The script runs the steps below in order and stops at the first that fails. Long steps cache their results under `data/derived/`, so a re-run resumes. Times are from the machine in [the hardware budget](../CODING_STANDARDS.md#hardware-budget).

Every step runs as `python -m exportspredictor.<command>`. The steps are the list `STEPS` in [scripts/rebuild.py](../scripts/rebuild.py).

**1. Download the sources and build the features**

| Step | Command | Notes |
| --- | --- | --- |
| BACI Flows and lookups (download, convert to Parquet) | `baci` | Idempotent. 1.3 GB download, 30 s convert, 2.5 GB peak memory. |
| Gravity and WDI features (download CEPII Gravity, WDI, IMF WEO; build Parquet) | `gravity` | Needs BACI's country codes. 210 MB download, 40 s build. |
| Trade Agreement and Trading Bloc features (WTO RTA-IS download, build) | `policy` | Skips the download if `raw/wto/AllRTAs.xlsx` exists. 2 s build. |
| Applied Tariffs (TRAINS download via WITS, HS17/HS07 -> HS12, EU schedule, gap fill) | `tariffs` | UNCTAD TRAINS for 2012–2021 (about 1,300 files, 62 MB, resumable); writes `derived/tariffs/` (ADR 0006). |
| Feature table (training rows with sampled zeros, UK grid; per year) | `features` | Needs the four steps above. Writes `derived/features_V202601/` (5.7 GB): top-100 Exporter scope, every UK Zero Cell, 5% of other Zero Cells. 15 minutes, 14 GB peak memory. |
| HMRC OTS 2023 exports for the BACI cross-check (download, HS 2022 -> 2012) | `hmrc` | 36 MB download. Used only by the notebook's cross-check, never by the model. |

**2. Make every modelling choice on 2022**

| Step | Command | Notes |
| --- | --- | --- |
| Experiment rows (Sector subset, 2012–2022) | `experiments build` | The rows the ablation and the learning curve share. |
| Feature ablation on 2022 (GPU) | `experiments ablation` | 2–4 minutes a model. Results in `derived/experiments_V202601/results.json`. |
| Learning curve on 2022 (GPU) | `experiments curve` | Nine models, about half an hour. |
| Hyperparameter search on 2022 (GPU, resumable, about 3 h) | `search` | Optuna TPE. The study is in `derived/search_V202601/study.sqlite3`. |
| Experiment loop on 2022: noise (GPU, resumable) | `loop noise` | The starting configuration with three seeds on fold 0: the Noise Floor and the Win Threshold every later Arm must beat. |
| Experiment loop on 2022: naive (GPU, resumable) | `loop naive` | The blend with the Naive Baseline (weight chosen from 0.1 to 0.9) and the starting-point model. |
| Experiment loop on 2022: select (GPU, resumable) | `loop select` | Five configurations, from the saved search and the project's first model, each with its own blend weight. |
| Experiment loop on 2022: two-part (GPU, resumable) | `loop two-part` | A binary model of any Flow times a size model on non-zero Flows. |
| Experiment loop on 2022: scope (GPU, resumable) | `loop scope` | UK Zero Cells sampled like other Exporters', then a 2% zero rate. |
| Experiment loop on 2022: product-detail (GPU, resumable) | `loop product-detail` | Three Product-level features, each added on its own. |
| Experiment loop on 2022: constraints (GPU, resumable) | `loop constraints` | The best Arm without the monotone constraints. |
| Five-fold confirmation of the loop's best form on 2022 (GPU, resumable, about 1 h) | `loop confirm` | The best Arm beside the model alone, on every held-out UK pair of five folds. |

Every Arm of the loop is judged on the Selection Measure. Its results are in `derived/loop_V202601/results.json` and its models are cached beside them in `models` (about 9.5 GB). Keep `results.json` and `confirmation/`: the notebook and the pipeline read them. The loop's package docstring says how to add an Arm.

**3. Train, evaluate on 2023 and write up**

| Step | Command | Notes |
| --- | --- | --- |
| Train the fold and test-year models, evaluate and save the artefacts (GPU, about 2.5 h) | `pipeline` | Trains the five fold models and the 2023 test-year models (about 75 minutes each), serves the Model Form the loop chose, and saves a new artefact version (format 4) with its `model_card.md`. |
| The Model History (reads the saved artefact, the Test-year Ledger and the loop's results) | | Runs `notebooks/model_history.ipynb`, the record of how the model was reached, on the real data and saves its outputs into the committed file. It trains nothing and reads no older artefact folder; under a minute on the CPU. |
| The notebook (reads the saved artefact) | | Runs `notebooks/exports_predictor.ipynb` on the real data and saves its outputs into the committed file. It reads saved results only and trains nothing; about 2 minutes on the CPU. |

### The pipeline step

- **It reads 2023.** Before evaluating, it records the read in the Test-year Ledger, which may refuse it (the test-year rule in the [modelling guardrails](../CODING_STANDARDS.md#modelling-guardrails)). Commit the ledger with the run.
- **Three parts run only when asked for**: `--event-backtests` (Lift included), `--constraint-comparison` and `--ppml-benchmark`. The Model Evaluation page and the model card show a skipped part as not run.
- **History-only commands** are in the Model History's [Reproduce this record](../notebooks/model_history.ipynb).

### Outside the script

- **The notebooks' outputs**: `uv run python scripts/rebuild.py --only notebook` (or `--only history` for the Model History) is the one way to refresh them. Rerun it after any edit to the notebook.
- **The PPML gravity benchmark**: `python -m exportspredictor.ppml` derives a new version from the newest one, with the benchmark saved beside it and the model card rewritten (about 25 minutes on the CPU; no training, and the 2023 Flows are not read).

### Change an artefact without retraining

Each command copies the newest version into a new one, from its saved fold models. An artefact missing a table that `artefacts.load` expects fails to load, so derive a new version after adding a table.

| Command | What changes | Cost |
| --- | --- | --- |
| `python -m exportspredictor.pipeline refresh` | Fresh metadata. | Seconds |
| `python -m exportspredictor.pipeline rerange` | The Potential Range, recomputed from the Baseline year's feature file. | A few minutes, CPU |
| `python -m exportspredictor.pipeline recaveat` | The Caveat Tiers on the Baseline. Run it after adding a tier or changing a tier's table. | Seconds |
| `python -m exportspredictor.pipeline rereach` | Format 3 becomes format 4, with Market Reach. | |

### Serve a new version

The API serves the lexically newest folder in `./artefacts`, and only artefact format 4. Its container mounts `./artefacts` read-only, so a new version needs only `podman compose restart api`. The API refuses a format-3 artefact: `python -m exportspredictor.pipeline rereach` upgrades it. After a code change, `podman compose up --build` rebuilds the image.

On two cores of a Ryzen 5800X the API loads the artefact in 3.5 s, a Trading Bloc preset takes 2.4–3.6 s and a custom Scenario about 1 s.
