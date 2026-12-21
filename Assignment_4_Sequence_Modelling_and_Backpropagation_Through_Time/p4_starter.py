"""APL745 Practical 4 - starter utilities.

You are given three things and nothing else: a data loader, a submission
writer, and a finite-difference gradient checker. There is no model, no cell,
and no training loop here, because building those is the question.

RULES FOR PRACTICAL 4
  - You may use NumPy, pandas for file I/O, matplotlib, and the Python
    standard library.
  - You may NOT use torch.autograd, tf.GradientTape, jax.grad, or any other
    automatic-differentiation facility, directly or indirectly. Every gradient
    in your solution must be one you derived by hand.
  - The predictor must be a recurrent neural network (RNN, LSTM, GRU, or a
    recurrent variant of your own design) trained by backpropagation through
    time that you derive and implement yourself. Attention/transformer blocks
    and non-recurrent predictors (windowed MLPs, temporal convolutions) are
    not permitted. Features you compute from the inputs and feed to the
    recurrent network are fully admissible.
  - Your submitted code must reproduce your submitted predictions.

Violating any of these scores zero for this practical.
"""

import numpy as np
import pandas as pd


def load_data(data_dir="."):
    """Read train.csv and test.csv into per-record arrays.

    Returns a dict with:
        "train"     dict: seq_id -> {"t": (T,), "ag": (T,), "x": (T,)}
        "test"      dict: seq_id -> {"t": (T,), "ag": (T,)}
    Records differ in length. Rows are consecutive and in time order, spaced
    by dt = 0.02 s. ag is in m/s^2; x is in cm.
    """
    out = {}
    for split, has_x in (("train", True), ("test", False)):
        table = pd.read_csv(f"{data_dir}/{split}.csv.gz")
        records = {}
        for seq_id, group in table.groupby("seq_id", sort=True):
            record = {
                "t": group["t"].to_numpy(dtype=np.float64),
                "ag": group["ag"].to_numpy(dtype=np.float64),
            }
            if has_x:
                record["x"] = group["x"].to_numpy(dtype=np.float64)
            records[seq_id] = record
        out[split] = records
    return out


def write_submission(predictions, path="submission.csv"):
    """Write a Kaggle-ready submission.

    predictions is a dict: seq_id -> (T,) array of predicted displacement in
    cm, covering every test record at its full length. The row id is the
    seq_id and the five-digit timestep index joined by an underscore.
    """
    frames = []
    for seq_id in sorted(predictions):
        x = np.asarray(predictions[seq_id], dtype=np.float64)
        ids = [f"{seq_id}_{k:05d}" for k in range(x.size)]
        frames.append(pd.DataFrame({"id": ids, "x": np.round(x, 3)}))
    submission = pd.concat(frames, ignore_index=True)
    submission.to_csv(path, index=False)
    print(f"wrote {len(submission)} rows to {path}")


def check_gradient(loss_function, parameters, analytic_gradients, n_probes=20, step=1.0e-6, seed=0):
    """Compare hand-derived gradients against central finite differences.

    loss_function      maps a parameter dict to a scalar loss. For a recurrent
                       model, make it run the full forward pass -- through
                       every timestep of a (short) input sequence -- so that
                       the through-time recursion of your backward pass is
                       what is being checked.
    parameters         dict of name -> NumPy array (use float64 here; float32
                       drowns the finite differences in rounding noise)
    analytic_gradients dict of the same shapes, from your backward pass
    n_probes           how many randomly chosen scalar entries to test per array

    Returns the largest relative error seen. Below about 1e-6 means your
    backward pass agrees with the forward pass. Above 1e-3 means you have a
    bug, and the printed table tells you which array it is in.

    Note this checks consistency, not correctness of your architecture: it
    will happily confirm the exact gradient of a model that is wrong for the
    task.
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
