# Project 1: Production-Grade ML Pipeline for Review Prediction

![CI](https://github.com/likaserije/ml-ai-engineering-portfolio/actions/workflows/ci.yml/badge.svg)

> **TODO (you):** rewrite each section below in your own words. The structure is
> ready; the numbers and the explanations should be yours.

## The problem
**TODO:** 2-3 sentences. What business problem does this solve? (Hint: flag orders
likely to get a 1-2 star review early enough for customer service to step in.)

## What this project demonstrates
- Reproducible training pipeline with **experiment tracking** (MLflow)
- **Preprocessing packaged inside the model**, so training and serving cannot disagree
- Model comparison, with a **decision threshold chosen for a business goal** (catch more bad reviews)
- Automated **tests** and **CI** (GitHub Actions) on every push
- A **REST API**, containerised with **Docker**
- **Drift monitoring** (PSI) to know when the model needs retraining

## Architecture
```mermaid
flowchart LR
    A[Order data] --> B[train.py<br/>3 candidate models]
    B --> C[(MLflow<br/>experiment log)]
    B --> D[artifacts/<br/>model + metadata + reference stats]
    D --> E[api.py<br/>FastAPI /predict]
    D --> F[predict.py<br/>batch scoring]
    D --> G[monitor.py<br/>drift check]
    E --> H[Docker image]
```

## Results
**TODO:** fill in from your own run (`artifacts/metadata.json`).

| Model | Validation PR-AUC |
|---|---|
| Logistic regression | |
| Random forest | |
| Gradient boosting | |

Champion model on the **untouched test set**: precision `__`, recall `__`,
versus a random-guess baseline PR-AUC of `__`.

**What this means in plain words:** TODO

## How to run
```powershell
python -m venv venv
venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m src.train --synthetic        # demo data, no downloads needed
python -m src.train                    # real data in data/modeling_dataset.parquet
mlflow ui --backend-store-uri sqlite:///mlflow.db
pytest
uvicorn src.api:app --reload           # http://127.0.0.1:8000/docs
```

Docker:
```powershell
docker build -t review-api .
docker run -p 8000:8000 review-api
```

## Design decisions
See [docs/decisions.md](docs/decisions.md).

## Monitoring and retraining
**TODO:** describe in 3-4 sentences when you would retrain (use the PSI thresholds)
and what you would check first.

## Limitations (be honest, it builds trust)
**TODO:** at least three. Ideas: only a handful of features; the data is one
Brazilian marketplace from 2016-2018; reviews are subjective; the threshold
reflects one assumption about the cost of a missed bad review.
