import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def run(*args):
    """Run a module of the project as the CI pipeline would."""
    subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True)


@pytest.fixture(scope="session")
def generate_data():
    spec = importlib.util.spec_from_file_location("generate_data", ROOT / "data" / "generate_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def trained(tmp_path_factory, generate_data):
    """Generate data and train a model in a temporary folder."""
    tmp = tmp_path_factory.mktemp("run")
    generate_data.make_data(800, 1, "train_A").to_csv(tmp / "train.csv", index=False)
    generate_data.make_data(400, 2, "test_A").to_csv(tmp / "test.csv", index=False)
    run("app.train", "--train", str(tmp / "train.csv"), "--model", str(tmp / "model.joblib"),
        "--metrics", str(tmp / "train_metrics.json"), "--version", "test")
    return tmp
