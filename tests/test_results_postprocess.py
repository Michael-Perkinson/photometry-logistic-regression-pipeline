from photometry_pipeline.results_postprocess import postprocess_ml_results


def test_permutation_summary_exports_corrected_p_value():
    processed = postprocess_ml_results(
        {
            "permuted_accuracies": [0.2, 0.6],
            "mean_balanced_accuracy": 0.5,
            "permutation_p_value": 2 / 3,
        }
    )

    summary = processed["permutation_summary_df"]
    assert summary is not None
    assert summary.to_dict(orient="records") == [
        {
            "Observed Balanced Accuracy": 0.5,
            "Permutation P-Value": 2 / 3,
            "Number of Permutations": 2,
            "Exceedances": 1,
        }
    ]
