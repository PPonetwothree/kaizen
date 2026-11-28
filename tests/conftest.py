import sys
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from kaizen.config import Settings  # noqa: E402
from kaizen.demo import init_demo  # noqa: E402

END = date(2026, 11, 3)


@pytest.fixture(scope="session")
def settings(tmp_path_factory) -> Settings:
    d = tmp_path_factory.mktemp("bp")
    return Settings(llm_mode="offline", data_dir=d)


@pytest.fixture(scope="session")
def wh(settings):
    w = init_demo(settings, end_date=END, log=lambda *a: None)
    yield w
    w.close()
