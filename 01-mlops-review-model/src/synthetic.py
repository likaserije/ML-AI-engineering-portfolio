"""Fake-but-realistic order data.

Why this exists: (1) automated tests and CI must not depend on your private
Olist files, and (2) anyone who clones the repo can run the whole project
without downloading anything.
"""

import numpy as np
import pandas as pd

CATEGORIES = [
    "bed_bath_table", "health_beauty", "sports_leisure", "furniture_decor",
    "computers_accessories", "housewares", "watches_gifts", "auto",
]


def make_synthetic(n: int = 5000, seed: int = 0, delivery_shift: float = 0.0) -> pd.DataFrame:
    """Create n synthetic orders. `delivery_shift` adds extra days to every
    delivery, which lets us simulate 'drift' for the monitoring demo."""
    rng = np.random.default_rng(seed)

    delivery_days = np.clip(rng.gamma(3.0, 4.0, n) + delivery_shift, 1, 90).round()
    days_vs_estimate = (rng.normal(-8, 7, n) + 0.4 * (delivery_days - 12)).round()
    total_price = np.round(rng.lognormal(4.5, 0.8, n), 2)
    total_freight = np.round(0.08 * total_price + rng.gamma(2.0, 6.0, n), 2)
    num_items = rng.poisson(0.4, n) + 1
    payment_installments = rng.choice([1, 2, 3, 4, 6, 10], n, p=[0.5, 0.12, 0.12, 0.08, 0.1, 0.08])
    category = rng.choice(CATEGORIES, n)

    # The hidden "truth": late deliveries and broken promises raise the chance of a bad review.
    logit = -2.6 + 0.06 * delivery_days + 0.09 * days_vs_estimate + 0.004 * total_freight
    logit += np.where(category == "furniture_decor", 0.5, 0.0)
    probability = 1 / (1 + np.exp(-logit))
    bad_review = (rng.random(n) < probability).astype(int)

    return pd.DataFrame({
        "order_id": [f"order_{seed}_{i}" for i in range(n)],
        "delivery_days": delivery_days,
        "days_vs_estimate": days_vs_estimate,
        "total_price": total_price,
        "total_freight": total_freight,
        "num_items": num_items,
        "payment_installments": payment_installments.astype(float),
        "product_category_name_english": category,
        "bad_review": bad_review,
    })
