import os
import sys

import pytest

HERE = os.path.dirname(__file__)
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "fixtures"))

from make_fixture_db import make_fixture_db  # noqa: E402


@pytest.fixture(scope="session")
def fixture_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("spider")
    make_fixture_db(str(root))
    return str(root)


@pytest.fixture(scope="session")
def db_path(fixture_root):
    return os.path.join(fixture_root, "database", "shop", "shop.sqlite")
