# Data Warehouse Movie Ranker

This repository contains a hybrid movie ranking project based on the pipeline described in `DTWH.pdf`, plus a Streamlit app for exploring trained artifacts and scoring movie pairs.

## Main files

- `streamlit_app.py`: Streamlit interface for leaderboard, charts, and pair ranking
- `ranker_app_core.py`: artifact loading, feature engineering, model inference, Gemini integration
- `results/model_comparison_artifacts/`: saved models, tables, and generated plots
- `notebooks/`: notebook workflow for data exploration, retrieval, labeling, and training
- `requirements.txt`: Python dependencies

## Notebook workflow

1. `notebooks/00_visualize_imdb_dataset.ipynb`
2. `notebooks/01_semantic_cosine_retrieval.ipynb`
3. `notebooks/02_llama3_label_generation.ipynb`
4. `notebooks/03_train_ranker.ipynb`

## Expected data

The notebooks are built around an IMDb-style movie dataset with fields such as:

- `Series_Title`
- `Released_Year`
- `Genre`
- `Overview`
- `Director`
- `IMDB_Rating`
- `No_of_Votes`

Accepted dataset locations:

- `data/raw/imdb_top_1000.csv`
- `data/processed/movies_master.parquet`
- `data/processed/movies_master.csv`

The Streamlit app also looks for a scored pair dataset matching `llama3_scored_pairs_training*.csv` in the project root.

## Run locally

```powershell
venv\Scripts\activate
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Gemini setup

Create `.streamlit/secrets.toml` from `.streamlit/secrets.toml.example` or use environment variables:

```powershell
$env:GEMINI_API_KEY="your-gemini-api-key"
$env:GEMINI_MODEL="gemini-2.5-flash"
```

The app defaults to `gemini-2.5-flash`. Legacy inputs such as `gemini_flash 1.5` are normalized to the current supported Flash model.

## Optional Ollama setup

If you want to run local labeling in notebook `02`:

```powershell
ollama pull llama3:8b-instruct
ollama serve
```

Then enable labeling inside the notebook.
