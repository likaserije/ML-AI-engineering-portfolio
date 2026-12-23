# Design decisions

Short notes on *why* the project is built this way. **Rewrite each one in your own
words after you understand it.** Being able to explain these is the point.

## 1. Preprocessing lives inside the model (scikit-learn Pipeline)
**Context:** In the first version of this model, the API rebuilt the one-hot columns by
hand. If that code drifted from training, predictions would silently be wrong.
**Decision:** Put imputation, scaling and encoding in a single `Pipeline` that is saved as
one file.
**Trade-off:** The saved file is tied to a scikit-learn version, so the API environment must
match training (the API warns if it does not).

## 2. The decision threshold is chosen on validation data, using F2
**Context:** Only about 1 in 8 reviews is bad, and missing one costs more than a false alarm.
**Decision:** Pick the probability cut-off that maximises F-beta with beta=2 (recall counts double).
**Trade-off:** More false alarms. The right beta is a business decision, not a statistical one.

## 3. PR-AUC (not accuracy) picks the champion model
**Context:** Predicting "good review" for everyone is ~87% accurate and useless.
**Decision:** Compare models on precision-recall AUC, which only rewards finding the rare class.

## 4. Three data splits: train / validation / test
**Decision:** Models and the threshold are tuned on validation. The test set is scored once,
at the end, so the final numbers are honest.

## 5. MLflow with a local SQLite file
**Decision:** No server and no cost. The tracking location is one setting
(`MLFLOW_TRACKING_URI`), so it can point to a shared server later without code changes.

## 6. Tests and CI use synthetic data
**Decision:** The real dataset is private and large. Generated data keeps tests fast,
repeatable and runnable by anyone who clones the repo.

## 7. Separate runtime requirements and a non-root Docker user
**Decision:** The image installs only what the API needs and runs as a normal user.
Smaller image, smaller attack surface.
