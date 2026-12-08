# UK Exports Predictor

Finds where the UK exports less of a product to a country than that country's size, distance, tariffs and existing trade would suggest, and estimates how that changes under a trade agreement. It ranks about 1.2 million product–country pairs so that government export advisors know where to look first. A final project for an ML/AI course.

![The Leaderboard: Markets ranked by total Export Gap, with one Market's Products beside them](docs/images/leaderboard.png)

The app's words, defined in full in [GLOSSARY.md](GLOSSARY.md):

- A **Product** is one of about 5,000 goods categories (an HS6 customs code); a **Market** is a country the UK could sell it to.
- **Export Potential** is what the model expects the UK to sell of a Product to a Market in a year. The **Export Gap** is Export Potential minus what the UK actually sold.
- An **Opportunity** is a pair with a positive Export Gap.
- A **Scenario** is a hypothetical change in trade policy, such as a new Trade Agreement. A **Blocked Opportunity** is a pair with no Trade Agreement where the model associates adding one with a large rise in Export Potential.

## Run the app

To try it without installing anything, open the [online demo](https://huggingface.co/spaces/noahlb1/uk-exports-predictor). It may take a few minutes to wake up. To run it yourself:

No GPU and no Python needed. You need [podman](https://podman.io/) with `podman compose`, or Docker; about 5 GB of free RAM; and 2.5 GB of disk for the trained model (a 0.9 GB download).

```powershell
git clone https://github.com/noahlb1/exportspredictor.git
cd exportspredictor
podman compose run --rm fetch   # or: docker compose run --rm fetch
podman compose up               # or: docker compose up
```

Then open <http://localhost:8501>. Stop with `Ctrl+C` or `podman compose down`.

The fetch downloads the trained model from the [`v1.1` release](https://github.com/noahlb1/exportspredictor/releases/tag/v1.1), checks its SHA-256 and unpacks it into `./artefacts`.

**If something fails**

- **The fetch fails**: download `20261126T232453Z.zip` and `20261126T232453Z.zip.sha256` from the release page by hand, check them with `sha256sum -c 20261126T232453Z.zip.sha256` (in PowerShell, compare `Get-FileHash 20261126T232453Z.zip` with the hash in the file), then unzip into `artefacts/`, which gives `artefacts/20261126T232453Z/`.
- **The app says the API is unavailable**: <http://localhost:8000/health> gives the reason, and `podman compose logs api` the detail.
- **`podman compose` cannot connect** on Windows after a reboot: run `podman machine start`.

## What to try

1. **Leaderboard.** The app opens on every Opportunity, largest Export Gap first. Type `220830` (whisky) in the Product search to rank its Markets.
2. **Open a pair.** Click a row: the panel under the tables shows which factors raised or lowered its Export Potential, beside the UK's Actual Exports year by year.
3. **Blocked Opportunities.** The pairs held back by having no Trade Agreement, with the rise the model associates with adding one.
4. **Scenario Builder.** Choose the CPTPP preset, or add a Trade Agreement with a Market of your own, and see which Products and Markets move.

**Model Evaluation** shows how well the model does and where it fails. **How the Model Works** explains how it is built, for a reader new to ML.

## How well it works, and its limits

The test is ranking: for one Product, does the model put the Markets in the order the UK's exports really fall? On 2023, a year held back until every choice was fixed, its rank correlation with UK Actual Exports is **0.603 against the Naive Baseline's 0.514** (1 is a perfect ranking, 0 is chance). The Naive Baseline is a market-share rule with no model: the UK's share of a Product's world exports times what each Market imports.

Three limits change how to read the app:

- **Trust the order more than the dollars.** The model ranks Markets better than the Naive Baseline, but it sizes UK Flows less well.
- **Scenario figures are Illustrative upper ends, not forecasts.** For the EU–Japan agreement the model associated +33% with EU exports to Japan (about +22% as the app would show it); the change observed was +2%.
- **Goods only, and associations only.** Services, about half of UK exports, are not in the data. Every figure is an association the model has learned from past trade, not a cause, and an Opportunity is a lead to check, not a prediction.

The full list is on the app's Model Evaluation page and in section 10 of [the notebook](notebooks/exports_predictor.ipynb).

## How it is built

```mermaid
flowchart LR
    S[Public trade data] --> P[exportspredictor package:<br>features, training, evaluation]
    P --> A[Trained artefact<br>GitHub Release]
    A --> API[FastAPI service]
    API --> APP[Streamlit app]
    A --> N[Notebook]
```

- **Data**: every country's goods trade at HS6 level, 2012–2024, from CEPII's BACI (about 142 million Flows). Economy size and distance come from CEPII Gravity, the World Bank and the IMF; Trade Agreements from the WTO; tariffs from UNCTAD TRAINS.
- **Model**: gradient-boosted trees (XGBoost, trained on one GPU) learn from the exports of the 100 largest economies what a country with given fundamentals tends to sell where. Export Potential blends that model with the Naive Baseline, then scales it by how widely the UK already sells in each Market.
- **Scenarios** change only the policy inputs and predict again. The model is constrained so that a Trade Agreement or a lower tariff can never lower Export Potential.

What keeps the result honest:

- **Every UK pair is scored by a model that never saw it.** Five models each hold out a fifth of the UK's pairs, across all their years.
- **No feature contains the answer.** Anything built from UK trade leaves out the pair's own Market.
- **2023 was read once.** Every choice was made on 2022, on the ranking measure above, and kept only if it beat the noise between random seeds. A [ledger](docs/test-year-ledger.csv) records each read of 2023 and refuses a second unless it is overridden on the record.

## Go deeper

1. [The notebook](notebooks/exports_predictor.ipynb) argues the project from the data to the results, naming the course concept behind each choice.
2. [`src/exportspredictor/`](src/exportspredictor/) holds the logic the notebook, the API and the app all call.
3. [The decision records](docs/adr/) explain the choices that look odd, and [the research notes](docs/research/README.md) hold the evidence behind them.
4. [The Model History](notebooks/model_history.ipynb) records every configuration tried on the way to the model served.

### Repo map

| Path | What it holds |
| --- | --- |
| `notebooks/` | The write-up, and the Model History. |
| `src/` | The package, `exportspredictor`: data loading, features, training, evaluation, Scenarios and prediction. |
| `api/` | The FastAPI service over the trained artefact. |
| `app/` | The Streamlit app. |
| `tests/` | The pytest suite, on a small synthetic world. |
| `scripts/` | `rebuild.py` rebuilds every derived file and artefact; `research/` holds the scripts behind the research notes. |
| `docs/` | Decision records, research notes, the Test-year Ledger and the [rebuild guide](docs/rebuild.md). |
| `artefacts/` | Empty until the fetch or a rebuild fills it. `data/` is not tracked. |
| `deploy/` | The online demo: a Hugging Face Space that runs the API and the app in one container. |
| `.githooks/` | The pre-push hook: ruff, pyright and the suite. |
| [CODING_STANDARDS.md](CODING_STANDARDS.md) | The modelling guardrails, the rules for each folder and the hardware budget. |

## Develop and reproduce

Python is managed with [uv](https://docs.astral.sh/uv/).

```powershell
uv sync                                # install dependencies
uv run pytest                          # run the tests
uv run uvicorn api.main:app --reload   # API on http://localhost:8000
uv run streamlit run app/Home.py       # app on http://localhost:8501
```

Retraining is not needed to run the app. It needs an NVIDIA GPU, about 31 GB of data and hours of compute:

```powershell
uv run python scripts/rebuild.py --list            # show the steps
uv run python scripts/rebuild.py                   # run them all, in order
uv run python scripts/rebuild.py --only notebook   # refresh the notebook's outputs only
```

[docs/rebuild.md](docs/rebuild.md) describes every step, the settings, and how to change or serve an artefact without retraining.
