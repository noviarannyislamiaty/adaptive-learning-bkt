import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from adaptive_bkt.bkt import BKTParams  # noqa: E402
from adaptive_bkt.datagen import generate_dataset  # noqa: E402
from adaptive_bkt.items import build_item_bank, index_items  # noqa: E402
from adaptive_bkt.simulate import default_true_params  # noqa: E402
from adaptive_bkt.skills import default_skill_graph  # noqa: E402


@pytest.fixture(scope="session")
def graph():
    return default_skill_graph()


@pytest.fixture(scope="session")
def bank(graph):
    return build_item_bank(graph, items_per_skill=12, seed=1)


@pytest.fixture(scope="session")
def ibs(bank):
    return index_items(bank)


@pytest.fixture(scope="session")
def true_params(graph):
    return default_true_params(graph, seed=3)


@pytest.fixture(scope="session")
def small_ds(tmp_path_factory):
    d = tmp_path_factory.mktemp("ds")
    return d, generate_dataset(d, n_train=120, n_test=60, seed=5)


@pytest.fixture
def params():
    return BKTParams(0.2, 0.15, 0.2, 0.1)
