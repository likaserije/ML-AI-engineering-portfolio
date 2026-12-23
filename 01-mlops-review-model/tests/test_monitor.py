from src.monitor import build_reference, psi_report
from src.synthetic import make_synthetic


def test_same_distribution_is_stable():
    ref = build_reference(make_synthetic(5000, seed=0))
    report = psi_report(ref, make_synthetic(5000, seed=1))
    assert (report["psi"] < 0.10).all()


def test_shifted_deliveries_are_detected():
    ref = build_reference(make_synthetic(5000, seed=0))
    report = psi_report(ref, make_synthetic(5000, seed=2, delivery_shift=15))
    row = report[report["feature"] == "delivery_days"].iloc[0]
    assert row["psi"] > 0.25
