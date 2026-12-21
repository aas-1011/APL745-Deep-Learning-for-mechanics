"""APL745 Practical 1, Question 1 - starter utilities.

You are given three things and nothing else: a data loader, a submission writer,
and a finite-difference gradient checker. There is no model, no layer, and no
training loop here, because building those is the question.

RULES FOR QUESTION 1
  - You may use NumPy and the Python standard library.
  - You may NOT use torch.autograd, tf.GradientTape, jax.grad, or any other
    automatic-differentiation facility, directly or indirectly. Every gradient in
    your solution must be one you derived by hand.
  - You may not use a pre-built neural network library (torch.nn, keras,
    sklearn.neural_network) or any gradient-boosting library.
  - Your submitted code must reproduce your submitted predictions.

Violating any of these scores zero for this question.
"""

import numpy as np
import pandas as pd

FAILURE_MODE_NAMES = [
    "fibre_tension",
    "fibre_compression",
    "matrix_cracking",
    "delamination",
    "buckling",
]


def load_data(data_dir="."):
    """Read train.csv and test.csv.

    Returns a dict with:
        "X_train"        (N_train, F) float array of features
        "y_train"        (N_train,)   integer labels, indices into FAILURE_MODE_NAMES
        "X_test"         (N_test, F)  float array of features
        "test_ids"       (N_test,)    integer ids to submit against
        "feature_names"  list of F column names, in the order of the arrays
    """
    train_table = pd.read_csv(f"{data_dir}/train.csv")
    test_table = pd.read_csv(f"{data_dir}/test.csv")

    feature_names = [name for name in train_table.columns if name not in ("id", "failure_mode")]
    label_lookup = {name: index for index, name in enumerate(FAILURE_MODE_NAMES)}

    return {
        "X_train": train_table[feature_names].to_numpy(dtype=np.float64),
        "y_train": train_table["failure_mode"].map(label_lookup).to_numpy(),
        "X_test": test_table[feature_names].to_numpy(dtype=np.float64),
        "test_ids": test_table["id"].to_numpy(),
        "feature_names": feature_names,
    }


def write_submission(test_ids, predicted_labels, path="submission.csv"):
    """Write a Kaggle-ready submission.

    test_ids is (N_test,). predicted_labels is (N_test,) of integer class indices
    OR of mode-name strings; both are accepted.
    """
    predicted_labels = np.asarray(predicted_labels)
    if predicted_labels.dtype.kind in "iu":
        predicted_names = [FAILURE_MODE_NAMES[index] for index in predicted_labels]
    else:
        predicted_names = list(predicted_labels)

    unknown_names = set(predicted_names) - set(FAILURE_MODE_NAMES)
    if unknown_names:
        raise ValueError(f"not valid failure modes: {sorted(unknown_names)}")

    submission = pd.DataFrame({"id": test_ids, "failure_mode": predicted_names})
    submission.to_csv(path, index=False)
    print(f"wrote {len(submission)} rows to {path}")


def check_gradient(loss_function, parameters, analytic_gradients, n_probes=20, step=1.0e-6, seed=0):
    """Compare hand-derived gradients against central finite differences.

    loss_function      maps a parameter dict to a scalar loss
    parameters         dict of name -> NumPy array
    analytic_gradients dict of the same shape, from your backward pass
    n_probes           how many randomly chosen scalar entries to test per array

    Returns the largest relative error seen. Below about 1e-6 means your backward
    pass agrees with the forward pass. Above 1e-3 means you have a bug, and the
    printed table tells you which array it is in.

    Note this checks consistency, not correctness of your architecture: it will
    happily confirm the exact gradient of a model that is wrong for the task.
    """
    rng = np.random.default_rng(seed)
    worst_relative_error = 0.0

    print(f"{'parameter':<18} {'max rel. error':>16}")
    for name, value in parameters.items():
        array_worst = _check_one_array(
            loss_function, parameters, name, value, analytic_gradients[name], n_probes, step, rng
        )
        print(f"{name:<18} {array_worst:>16.3e}")
        worst_relative_error = max(worst_relative_error, array_worst)

    print(f"{'OVERALL':<18} {worst_relative_error:>16.3e}")
    return worst_relative_error


def _check_one_array(loss_function, parameters, name, value, analytic, n_probes, step, rng):
    """Probe random entries of one parameter array. Returns its worst relative error."""
    # value.flat writes through to the original array; reshape(-1) would silently
    # return a copy for a non-contiguous array and the perturbation would be lost.
    flat_analytic = np.asarray(analytic).reshape(-1)
    probe_indices = rng.choice(value.size, size=min(n_probes, value.size), replace=False)

    worst = 0.0
    for flat_index in probe_indices:
        original = value.flat[flat_index]

        value.flat[flat_index] = original + step
        loss_plus = loss_function(parameters)
        value.flat[flat_index] = original - step
        loss_minus = loss_function(parameters)
        value.flat[flat_index] = original

        numerical = (loss_plus - loss_minus) / (2.0 * step)
        scale = max(abs(numerical), abs(flat_analytic[flat_index]), 1.0e-12)
        worst = max(worst, abs(numerical - flat_analytic[flat_index]) / scale)
    return worst
