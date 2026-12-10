import pandas as pd
import pytest

from ecg.config import load_config, resolve_data_dir


@pytest.fixture(scope="session")
def raw_dir():
    path = resolve_data_dir(load_config()) / "raw"
    if not (path / "mitdb").exists():
        pytest.skip("mitdb not downloaded (run: python -m ecg download mitdb)")
    return path


@pytest.fixture(scope="session")
def incart_dir():
    path = resolve_data_dir(load_config()) / "raw" / "incartdb"
    if not path.exists():
        pytest.skip("incartdb not downloaded (run: python -m ecg download incartdb)")
    return path


@pytest.fixture(scope="session")
def beats():
    path = resolve_data_dir(load_config()) / "processed" / "beats.parquet"
    if not path.exists():
        pytest.skip("beat table not built (run: python -m ecg build-beats)")
    return pd.read_parquet(path)
