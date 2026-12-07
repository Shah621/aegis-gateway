import pytest

from aegis.observability.logging import setup_logging


@pytest.fixture(autouse=True, scope="session")
def _quiet_logs() -> None:
    setup_logging("WARNING", json_logs=False)
