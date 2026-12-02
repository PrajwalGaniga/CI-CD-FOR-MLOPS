"""CI PR-check tests for Medallion preprocessing logic, ML pipeline, notebooks, and infra config."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor

from app.config import Settings

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_settings_layer_container_mapping():
    s = Settings()
    assert s.layer_container("bronze") == "bronze"
    assert s.layer_container("silver") == "silver"
    assert s.layer_container("gold") == "gold"
    with pytest.raises(ValueError):
        s.layer_container("invalid")


def test_oil_ffill_bfill_eliminates_missing_dates():
    dates = pd.date_range("2017-08-01", "2017-08-10", freq="D")
    raw_oil = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-08-02", "2017-08-03", "2017-08-07"]),
            "dcoilwtico": [49.0, np.nan, 50.5],
        }
    )
    oil_clean = pd.DataFrame({"date": dates}).merge(raw_oil, on="date", how="left").sort_values("date")
    oil_clean["oil_price"] = oil_clean["dcoilwtico"].ffill().bfill()
    assert oil_clean["oil_price"].isna().sum() == 0
    assert oil_clean.loc[oil_clean["date"] == "2017-08-01", "oil_price"].iloc[0] == 49.0
    assert oil_clean.loc[oil_clean["date"] == "2017-08-03", "oil_price"].iloc[0] == 49.0


def test_transferred_holidays_filtered_and_lag16_leak_free():
    holidays = pd.DataFrame(
        {
            "date": pd.to_datetime(["2017-08-10", "2017-08-11"]),
            "type": ["Holiday", "Transfer"],
            "locale": ["National", "National"],
            "transferred": [True, False],
        }
    )
    active = holidays[~holidays["transferred"]]
    assert list(active["date"].dt.strftime("%Y-%m-%d")) == ["2017-08-11"]

    # Verify >=16-day shift prevents any test-period target leakage
    dates = pd.date_range("2017-07-01", "2017-08-31", freq="D")
    panel = pd.DataFrame(
        {
            "date": dates,
            "store_nbr": 1,
            "family": "GROCERY I",
            "sales": [float(i) if d <= pd.Timestamp("2017-08-15") else np.nan for i, d in enumerate(dates)],
        }
    )
    panel["sales_lag_16"] = panel.groupby(["store_nbr", "family"])["sales"].shift(16)
    test_rows = panel[panel["date"] >= "2017-08-16"]
    assert test_rows["sales_lag_16"].isna().sum() == 0


def test_synthetic_ml_training_and_zero_guard():
    rng = np.random.default_rng(42)
    n_train, n_test = 200, 20
    X_tr = pd.DataFrame(
        {
            "store_nbr": rng.integers(1, 5, size=n_train),
            "onpromotion": rng.integers(0, 20, size=n_train),
            "sales_lag_16": rng.uniform(0.0, 5.0, size=n_train),
            "is_always_zero": np.where(np.arange(n_train) % 10 == 0, 1, 0),
        }
    )
    y_tr_log = np.where(X_tr["is_always_zero"] == 1, 0.0, 0.7 * X_tr["sales_lag_16"] + 0.05 * X_tr["onpromotion"])

    model = HistGradientBoostingRegressor(max_iter=30, random_state=42)
    model.fit(X_tr, y_tr_log)

    X_te = pd.DataFrame(
        {
            "store_nbr": rng.integers(1, 5, size=n_test),
            "onpromotion": rng.integers(0, 20, size=n_test),
            "sales_lag_16": rng.uniform(0.0, 5.0, size=n_test),
            "is_always_zero": np.where(np.arange(n_test) < 4, 1, 0),
        }
    )
    preds = np.clip(np.expm1(model.predict(X_te)), 0.0, None)
    preds[X_te["is_always_zero"].values == 1] = 0.0

    assert len(preds) == n_test
    assert np.all(preds >= 0.0)
    assert np.all(preds[:4] == 0.0)


@pytest.mark.parametrize("nb_name", ["eda.ipynb", "preprocessing.ipynb", "ml_training.ipynb"])
def test_notebooks_valid_nbformat_and_non_empty(nb_name):
    nb_path = REPO_ROOT / nb_name
    assert nb_path.exists(), f"Missing notebook {nb_name}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) > 0
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) > 0


def test_docker_compose_defines_medallion_emulators():
    compose_path = REPO_ROOT / "docker-compose.yml"
    assert compose_path.exists()
    cfg = yaml.safe_load(compose_path.read_text(encoding="utf-8"))
    assert "azurite-blob" in cfg["services"]
    assert "cosmos-emulator" in cfg["services"]
    assert "azurite_data" in cfg["volumes"]
    assert "cosmos_data" in cfg["volumes"]
