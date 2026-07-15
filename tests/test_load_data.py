import numpy as np
import pandas as pd
import pytest
from io import BytesIO
from photometry_pipeline.data_loader import load_time, load_and_flatten_data, load_data


@pytest.fixture
def mock_excel():
    t = np.linspace(-1, 1, 5)
    positive = pd.DataFrame(
        {
            "Time (sec)": t,
            "MouseA": [1, 2, 3, 4, 5],
            "MouseB": [5, 4, 3, 2, 1],
        }
    )
    negative = pd.DataFrame(
        {
            "Time (sec)": t,
            "MouseC": [0, 0, 1, 1, 2],
        }
    )
    bio = BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as w:
        positive.to_excel(w, sheet_name="Positive", index=False)
        negative.to_excel(w, sheet_name="Negative", index=False)
    bio.seek(0)
    return bio


def test_load_time_finds_time(mock_excel):
    xls = pd.ExcelFile(mock_excel)
    time = load_time(xls)
    assert time.shape == (5,)
    assert np.allclose(time, np.linspace(-1, 1, 5))


def test_load_and_flatten_positive(mock_excel):
    xls = pd.ExcelFile(mock_excel)
    seq, y = load_and_flatten_data(xls, "Positive", 1)
    assert seq.shape == (2, 5)
    assert np.all(y == 1)


def test_load_and_flatten_negative(mock_excel):
    xls = pd.ExcelFile(mock_excel)
    seq, y = load_and_flatten_data(xls, "Negative", 0)
    assert seq.shape == (1, 5)
    assert np.all(y == 0)


def test_load_data_end_to_end(mock_excel):
    seq, y, time = load_data(mock_excel)
    assert seq.shape == (3, 5)
    assert y.shape == (3,)
    assert time.shape == (5,)
    assert np.sum(y == 1) == 2
    assert np.sum(y == 0) == 1


def test_error_when_no_signal_columns():
    t = np.arange(3)
    df = pd.DataFrame({"Time (s)": t})
    bio = BytesIO()
    with pd.ExcelWriter(bio, engine="openpyxl") as w:
        df.to_excel(w, sheet_name="OnlyTime", index=False)
    bio.seek(0)

    xls = pd.ExcelFile(bio)
    with pytest.raises(ValueError):
        load_and_flatten_data(xls, "OnlyTime", 0)
