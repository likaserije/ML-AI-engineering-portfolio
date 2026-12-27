# Project 1: Production-Grade ML Pipeline for Review Prediction

![CI](https://github.com/likaserije/ml-ai-engineering-portfolio/actions/workflows/ci.yml/badge.svg)

## The problem
This project predicts which e-commerce orders are at high risk of receiving a 1- or 2-star review before the customer leaves feedback. By flagging these at-risk orders early, customer service teams can proactively step in to resolve shipping delays or product issues—turning potential negative public ratings into recovered customer trust and retention.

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

Model	Validation PR-AUC
Logistic regression	0.343
Random forest (tuned)	0.314
Gradient boosting	0.285
Extra trees	0.273
Random forest	0.266

Champion model (logistic_regression, threshold 0.41) on the untouched test set: precision 0.18, recall 0.73 (test PR-AUC 0.358), versus a random-guess baseline PR-AUC of 0.111.
Raising MIN_CATEGORY_COUNT to 1000 shifted the optimal F₂ threshold from 0.48 down to 0.41, boosting the test set recall from 65% to 73% of all bad reviews while keeping test PR-AUC strong at 0.358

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
Retraining should be triggered when Population Stability Index (PSI) monitoring shows significant data drift—specifically when PSI exceeds 0.25 (critical drift) across key features or predicted probabilities, or if moderate drift (0.10–0.25) persists alongside a drop in live PR-AUC or recall. Before kicking off a new training run, I would first check for upstream data pipeline bugs (such as schema changes, unit mismatches, or sudden spikes in missing values) to ensure the drift isn't caused by broken ingestion. Next, I would verify whether the shift reflects a temporary seasonal event (like holiday shipping delays) versus a lasting change in customer or carrier behavior, and confirm that enough recent, labeled review data has arrived to support retraining.

## Limitations 
• Narrow feature set: The model relies on only 7 structured order features (delivery_days, days_vs_estimate, total_price, total_freight, num_items, payment_installments, and product_category_name_english), omitting key drivers of customer dissatisfaction such as product quality defects, seller historical ratings, return history, and customer support interactions.
• Historical single-marketplace bias: The training dataset comes from a single Brazilian e-commerce marketplace (Olist) between 2016 and 2018, meaning shipping norms, inflation, payment habits (payment_installments), and consumer expectations will not generalize directly to other regions, industries, or modern logistics without retraining.
• Noisy and subjective target labels: Star ratings are inherently subjective—two customers experiencing the exact same delivery delay may leave a 1-star or a 4-star review, creating an irreducible noise floor that limits maximum achievable precision and PR-AUC.
• Fixed cost-ratio assumption in the threshold: Optimizing the probability cutoff (0.41) using \(F_{2}\) assumes that missing a bad review is always twice as costly as a false alarm, whereas real-world intervention capacity and the true cost of outreach (such as support agent time or discount coupons) vary over time and should be calibrated with business stakeholders.
