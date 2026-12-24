import sys
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=FutureWarning)

from factcheck.checker import FactChecker  # noqa: E402
from factcheck.corpus import write_dataset, load_claims, load_corpus  # noqa: E402


@pytest.fixture(scope="session")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    write_dataset(d)
    return d


@pytest.fixture(scope="session")
def docs(data_dir):
    return load_corpus(data_dir / "corpus.json")


@pytest.fixture(scope="session")
def claims(data_dir):
    return load_claims(data_dir / "claims.csv")


@pytest.fixture(scope="session")
def checker(data_dir):
    return FactChecker.from_data_dir(data_dir)


@pytest.fixture(scope="session")
def by_product(docs):
    return {d["product"]: d for d in docs}
