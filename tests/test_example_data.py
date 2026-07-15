import numpy as np

from photometry_pipeline.data_loader import load_data
from scripts.generate_example_data import TIME_VECTOR, generate_workbook


def test_generated_workbook_matches_pipeline_contract(tmp_path):
    workbook = generate_workbook(tmp_path / "synthetic.xlsx")
    sequences, labels, time_vector = load_data(workbook)

    assert sequences.shape == (30, TIME_VECTOR.size)
    assert np.array_equal(labels, np.array([1] * 12 + [0] * 18))
    assert np.allclose(time_vector, TIME_VECTOR)
    assert np.isfinite(sequences).all()


def test_generated_signal_values_are_reproducible(tmp_path):
    first = generate_workbook(tmp_path / "first.xlsx", seed=123)
    second = generate_workbook(tmp_path / "second.xlsx", seed=123)

    first_sequences, first_labels, first_time = load_data(first)
    second_sequences, second_labels, second_time = load_data(second)

    assert np.array_equal(first_labels, second_labels)
    assert np.array_equal(first_time, second_time)
    assert np.array_equal(first_sequences, second_sequences)
