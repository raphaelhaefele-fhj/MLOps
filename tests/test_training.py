import json

import joblib

from tests.conftest import run


def test_generate_data_structure(generate_data):
    df = generate_data.make_data(100, 1, "train_A")
    assert list(df.columns) == ["x1", "x2", "label"]
    assert len(df) == 100
    assert set(df["label"].unique()) <= {0, 1}
    assert not df.isnull().values.any()


def test_training_creates_model(trained):
    model_file = trained / "model.joblib"
    assert model_file.exists()
    model = joblib.load(model_file)
    assert hasattr(model, "predict")

    metrics = json.loads((trained / "train_metrics.json").read_text())
    assert metrics["model_version"] == "test"
    assert metrics["accuracy"] > 0.8


def test_evaluation_creates_metrics(trained):
    metrics_file = trained / "eval_metrics.json"
    run("app.predict", "--model", str(trained / "model.joblib"),
        "--data", str(trained / "test.csv"), "--metrics", str(metrics_file))
    metrics = json.loads(metrics_file.read_text())
    assert {"accuracy", "f1"} <= metrics.keys()
    assert 0.8 < metrics["accuracy"] <= 1.0
    assert 0.0 <= metrics["f1"] <= 1.0
