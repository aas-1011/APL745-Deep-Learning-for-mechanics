import argparse
import itertools
import sys
import numpy as np


DATA_DIR = "/kaggle/input/competitions/apl745-p1-laminate"

if DATA_DIR not in sys.path:
    sys.path.insert(0, DATA_DIR)

from q1_starter import load_data, write_submission, check_gradient, FAILURE_MODE_NAMES

RNG_SEED = 0
FEATURE_GROUPS = ("angle", "summary", "mechanism", "per_ply")


def relu(z):
    return np.maximum(0.0, z)


def relu_grad(z):
    return (z > 0.0).astype(z.dtype)


def softmax(z):
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


def init_params(layer_sizes, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    params = {}
    for i in range(len(layer_sizes) - 1):
        fan_in, fan_out = layer_sizes[i], layer_sizes[i + 1]
        params[f"W{i + 1}"] = rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)
        params[f"b{i + 1}"] = np.zeros(fan_out)
    return params


def forward(params, X):
    n_layers = len(params) // 2
    cache = {"A0": X}
    A = X
    for i in range(1, n_layers + 1):
        Z = A @ params[f"W{i}"] + params[f"b{i}"]
        A = relu(Z) if i < n_layers else softmax(Z)
        cache[f"Z{i}"] = Z
        cache[f"A{i}"] = A
    return A, cache


def cross_entropy_loss(params, X, y, l2=0.0):
    probs, _ = forward(params, X)
    n = X.shape[0]
    log_likelihood = -np.log(np.clip(probs[np.arange(n), y], 1e-12, 1.0))
    loss = np.mean(log_likelihood)
    if l2 > 0.0:
        n_layers = len(params) // 2
        penalty = sum(np.sum(params[f"W{i}"] ** 2) for i in range(1, n_layers + 1))
        loss = loss + 0.5 * l2 * penalty / n
    return loss


def backward(params, X, y, l2=0.0):
    n_layers = len(params) // 2
    probs, cache = forward(params, X)
    n = X.shape[0]
    grads = {}
    dZ = probs.copy()
    dZ[np.arange(n), y] -= 1.0
    dZ /= n
    for i in range(n_layers, 0, -1):
        A_prev = cache[f"A{i - 1}"]
        grads[f"W{i}"] = A_prev.T @ dZ + l2 * params[f"W{i}"] / n
        grads[f"b{i}"] = np.sum(dZ, axis=0)
        if i > 1:
            dA_prev = dZ @ params[f"W{i}"].T
            dZ = dA_prev * relu_grad(cache[f"Z{i - 1}"])
    return grads, probs


def init_adam_state(params):
    return {name: {"m": np.zeros_like(value), "v": np.zeros_like(value)} for name, value in params.items()}


def adam_step(params, grads, state, t, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
    for name in params:
        state[name]["m"] = beta1 * state[name]["m"] + (1 - beta1) * grads[name]
        state[name]["v"] = beta2 * state[name]["v"] + (1 - beta2) * grads[name] ** 2
        m_hat = state[name]["m"] / (1 - beta1 ** t)
        v_hat = state[name]["v"] / (1 - beta2 ** t)
        params[name] -= lr * m_hat / (np.sqrt(v_hat) + eps)


def get_qbar(E1, E2, G12, nu12, theta):
    nu21 = nu12 * E2 / E1
    denom = 1.0 - nu12 * nu21
    Q11 = E1 / denom
    Q22 = E2 / denom
    Q12 = nu12 * E2 / denom
    Q66 = G12
    m = np.cos(theta)
    n = np.sin(theta)
    m2 = m * m
    n2 = n * n
    m3 = m2 * m
    n3 = n2 * n
    m4 = m2 * m2
    n4 = n2 * n2
    Qbar11 = Q11 * m4 + 2.0 * (Q12 + 2.0 * Q66) * m2 * n2 + Q22 * n4
    Qbar22 = Q11 * n4 + 2.0 * (Q12 + 2.0 * Q66) * m2 * n2 + Q22 * m4
    Qbar12 = (Q11 + Q22 - 4.0 * Q66) * m2 * n2 + Q12 * (m4 + n4)
    Qbar16 = (Q11 - Q12 - 2.0 * Q66) * m3 * n - (Q22 - Q12 - 2.0 * Q66) * m * n3
    Qbar26 = (Q11 - Q12 - 2.0 * Q66) * m * n3 - (Q22 - Q12 - 2.0 * Q66) * m3 * n
    Qbar66 = (Q11 + Q22 - 2.0 * Q12 - 2.0 * Q66) * m2 * n2 + Q66 * (m4 + n4)
    Qbar = np.zeros(E1.shape + (3, 3))
    Qbar[..., 0, 0] = Qbar11
    Qbar[..., 0, 1] = Qbar12
    Qbar[..., 0, 2] = Qbar16
    Qbar[..., 1, 0] = Qbar12
    Qbar[..., 1, 1] = Qbar22
    Qbar[..., 1, 2] = Qbar26
    Qbar[..., 2, 0] = Qbar16
    Qbar[..., 2, 1] = Qbar26
    Qbar[..., 2, 2] = Qbar66
    return Qbar


def local_stress(global_stress, theta):
    m = np.cos(theta)
    n = np.sin(theta)
    sx = global_stress[:, 0]
    sy = global_stress[:, 1]
    txy = global_stress[:, 2]
    s1 = m * m * sx + n * n * sy + 2.0 * m * n * txy
    s2 = n * n * sx + m * m * sy - 2.0 * m * n * txy
    t12 = -m * n * sx + m * n * sy + (m * m - n * n) * txy
    return np.column_stack([s1, s2, t12])


def compute_mechanics_fields(X, feature_names):
    idx = {name: i for i, name in enumerate(feature_names)}
    n_samples = X.shape[0]

    angles = np.deg2rad(X[:, [idx["ply_angle_1"], idx["ply_angle_2"], idx["ply_angle_3"], idx["ply_angle_4"]]])
    thicknesses = X[:, [idx["ply_thickness_1"], idx["ply_thickness_2"], idx["ply_thickness_3"], idx["ply_thickness_4"]]]

    E1 = X[:, idx["E1"]]
    E2 = X[:, idx["E2"]]
    G12 = X[:, idx["G12"]]
    nu12 = X[:, idx["nu12"]]

    Nx = X[:, idx["load_Nx"]]
    Ny = X[:, idx["load_Ny"]]
    Nxy = X[:, idx["load_Nxy"]]
    load = np.column_stack([Nx, Ny, Nxy])
    load_mag = np.linalg.norm(load, axis=1)
    load_scale = np.maximum(load_mag, 1e-8)

    plate_length = X[:, idx["plate_length"]]
    plate_width = X[:, idx["plate_width"]]

    all_angles = np.column_stack([angles, angles[:, 3], angles[:, 2], angles[:, 1], angles[:, 0]])
    all_thicknesses = np.column_stack([thicknesses, thicknesses[:, 3], thicknesses[:, 2], thicknesses[:, 1], thicknesses[:, 0]])

    n_plies = 8
    total_thickness = np.sum(all_thicknesses, axis=1)

    z = np.zeros((n_samples, n_plies + 1))
    z[:, 0] = -0.5 * total_thickness
    for k in range(n_plies):
        z[:, k + 1] = z[:, k] + all_thicknesses[:, k]

    A_matrices = np.zeros((n_samples, 3, 3))
    D_matrices = np.zeros((n_samples, 3, 3))
    local_stresses = np.zeros((n_samples, n_plies, 3))
    global_stresses = np.zeros((n_samples, n_plies, 3))
    qbar_store = np.zeros((n_samples, n_plies, 3, 3))

    for k in range(n_plies):
        qbars = get_qbar(E1, E2, G12, nu12, all_angles[:, k])
        qbar_store[:, k] = qbars
        t_k = all_thicknesses[:, k]
        A_matrices += qbars * t_k[:, None, None]
        D_matrices += qbars * (z[:, k + 1] ** 3 - z[:, k] ** 3)[:, None, None] / 3.0

    regularizer = 1e-9 * np.eye(3)[None, :, :]
    midplane_strains = np.linalg.solve(A_matrices + regularizer, load[:, :, None])[:, :, 0]

    for k in range(n_plies):
        global_stresses[:, k, :] = np.einsum("nij,nj->ni", qbar_store[:, k], midplane_strains)
        local_stresses[:, k, :] = local_stress(global_stresses[:, k, :], all_angles[:, k])

    sigma1 = local_stresses[:, :, 0]
    sigma2 = local_stresses[:, :, 1]
    tau12 = local_stresses[:, :, 2]

    max_sigma1 = np.max(sigma1, axis=1)
    min_sigma1 = np.min(sigma1, axis=1)
    max_sigma2 = np.max(sigma2, axis=1)
    min_sigma2 = np.min(sigma2, axis=1)
    max_tau12 = np.max(np.abs(tau12), axis=1)

    max_fibre_tension = np.max(np.maximum(sigma1, 0.0), axis=1)
    max_fibre_compression = np.max(np.maximum(-sigma1, 0.0), axis=1)
    max_matrix_tension = np.max(np.maximum(sigma2, 0.0), axis=1)
    max_matrix_shear = np.max(np.abs(tau12), axis=1)

    fibre_tension_proxy = max_fibre_tension / load_scale
    fibre_compression_proxy = max_fibre_compression / load_scale
    matrix_tension_proxy = max_matrix_tension / load_scale
    matrix_shear_proxy = max_matrix_shear / load_scale
    matrix_proxy = np.maximum(matrix_tension_proxy, matrix_shear_proxy)

    adjacent_angle_diffs = np.abs(all_angles[:, 1:] - all_angles[:, :-1])
    adjacent_angle_diffs = np.minimum(adjacent_angle_diffs, np.pi - adjacent_angle_diffs)
    max_angle_jump = np.max(adjacent_angle_diffs, axis=1)

    global_stress_jumps = np.linalg.norm(global_stresses[:, 1:, :] - global_stresses[:, :-1, :], axis=2)
    local_stress_jumps = np.linalg.norm(local_stresses[:, 1:, :] - local_stresses[:, :-1, :], axis=2)
    max_global_stress_jump = np.max(global_stress_jumps, axis=1)
    max_local_stress_jump = np.max(local_stress_jumps, axis=1)

    delamination_stress_proxy = max_global_stress_jump / load_scale
    delamination_local_proxy = max_local_stress_jump / load_scale
    delamination_angle_proxy = max_angle_jump / np.pi

    D11 = D_matrices[:, 0, 0]
    D22 = D_matrices[:, 1, 1]
    D12 = D_matrices[:, 0, 1]
    D66 = D_matrices[:, 2, 2]

    a = np.maximum(plate_length, 1e-6)
    b = np.maximum(plate_width, 1e-6)
    alpha = np.pi / a
    beta = np.pi / b

    buckling_numerator = D11 * alpha ** 4 + 2.0 * (D12 + 2.0 * D66) * alpha ** 2 * beta ** 2 + D22 * beta ** 4
    ncr_x = buckling_numerator / np.maximum(alpha ** 2, 1e-12)
    ncr_y = buckling_numerator / np.maximum(beta ** 2, 1e-12)

    compression_x = np.maximum(-Nx, 0.0)
    compression_y = np.maximum(-Ny, 0.0)
    buckling_x_proxy = compression_x / np.maximum(ncr_x, 1e-12)
    buckling_y_proxy = compression_y / np.maximum(ncr_y, 1e-12)
    buckling_proxy = buckling_x_proxy + buckling_y_proxy

    compression_fraction = (compression_x + compression_y) / (np.abs(Nx) + np.abs(Ny) + np.abs(Nxy) + 1e-8)
    aspect_ratio = plate_length / np.maximum(plate_width, 1e-8)

    fibre_tension_score = 1.0 / np.maximum(fibre_tension_proxy, 1e-10)
    fibre_compression_score = 1.0 / np.maximum(fibre_compression_proxy, 1e-10)
    matrix_score = 1.0 / np.maximum(matrix_proxy, 1e-10)
    delamination_score = 1.0 / np.maximum(delamination_stress_proxy + delamination_local_proxy + 0.1 * delamination_angle_proxy, 1e-10)
    buckling_score = 1.0 / np.maximum(buckling_proxy, 1e-10)

    base_feature_names = [name for name in feature_names if not name.startswith("ply_angle_")]
    base = X[:, [idx[name] for name in base_feature_names]]

    angle_features = np.concatenate([np.sin(2.0 * angles), np.cos(2.0 * angles), np.sin(4.0 * angles), np.cos(4.0 * angles)], axis=1)

    summary_features = np.column_stack([
        max_sigma1 / load_scale, min_sigma1 / load_scale, max_sigma2 / load_scale, min_sigma2 / load_scale,
        max_tau12 / load_scale, max_fibre_tension / load_scale, max_fibre_compression / load_scale,
        max_matrix_tension / load_scale, max_matrix_shear / load_scale, fibre_tension_proxy, fibre_compression_proxy,
        matrix_tension_proxy, matrix_shear_proxy, matrix_proxy, max_global_stress_jump / load_scale,
        max_local_stress_jump / load_scale, max_angle_jump, delamination_stress_proxy, delamination_local_proxy,
        delamination_angle_proxy, D11 / np.maximum(total_thickness ** 3, 1e-10), D22 / np.maximum(total_thickness ** 3, 1e-10),
        D12 / np.maximum(total_thickness ** 3, 1e-10), D66 / np.maximum(total_thickness ** 3, 1e-10),
        ncr_x / np.maximum(load_scale, 1e-10), ncr_y / np.maximum(load_scale, 1e-10), buckling_x_proxy, buckling_y_proxy,
        buckling_proxy, compression_fraction, aspect_ratio, fibre_tension_score, fibre_compression_score,
        matrix_score, delamination_score, buckling_score,
    ])

    mechanism_features = np.column_stack([
        fibre_tension_proxy, fibre_compression_proxy, matrix_proxy, delamination_stress_proxy, buckling_proxy,
        fibre_tension_score, fibre_compression_score, matrix_score, delamination_score, buckling_score,
    ])

    per_ply_features = np.concatenate([sigma1 / load_scale[:, None], sigma2 / load_scale[:, None], tau12 / load_scale[:, None]], axis=1)

    return {
        "base": base,
        "angle": angle_features,
        "summary": summary_features,
        "mechanism": mechanism_features,
        "per_ply": per_ply_features,
    }


def assemble_features(fields, use_angle=True, use_summary=True, use_mechanism=True, use_per_ply=True):
    flags = {"angle": use_angle, "summary": use_summary, "mechanism": use_mechanism, "per_ply": use_per_ply}
    parts = [fields["base"]]
    for name in FEATURE_GROUPS:
        if flags[name]:
            parts.append(fields[name])
    return np.hstack(parts)


def transform_mirror(X, feature_names):
    idx = {name: i for i, name in enumerate(feature_names)}
    result = X.copy()
    for k in range(1, 5):
        result[:, idx[f"ply_angle_{k}"]] *= -1.0
    result[:, idx["load_Nxy"]] *= -1.0
    return result


def transform_reverse(X, feature_names):
    idx = {name: i for i, name in enumerate(feature_names)}
    result = X.copy()
    for k in range(1, 5):
        source_angle = idx[f"ply_angle_{5 - k}"]
        target_angle = idx[f"ply_angle_{k}"]
        source_thickness = idx[f"ply_thickness_{5 - k}"]
        target_thickness = idx[f"ply_thickness_{k}"]
        result[:, target_angle] = X[:, source_angle]
        result[:, target_thickness] = X[:, source_thickness]
    return result


def transform_rotate90(X, feature_names):
    idx = {name: i for i, name in enumerate(feature_names)}
    result = X.copy()
    for k in range(1, 5):
        result[:, idx[f"ply_angle_{k}"]] += 90.0
    nx = X[:, idx["load_Nx"]].copy()
    ny = X[:, idx["load_Ny"]].copy()
    nxy = X[:, idx["load_Nxy"]].copy()
    result[:, idx["load_Nx"]] = ny
    result[:, idx["load_Ny"]] = nx
    result[:, idx["load_Nxy"]] = -nxy
    length = X[:, idx["plate_length"]].copy()
    width = X[:, idx["plate_width"]].copy()
    result[:, idx["plate_length"]] = width
    result[:, idx["plate_width"]] = length
    return result


def augment_invariances(X, y, feature_names):
    X_mirror = transform_mirror(X, feature_names)
    X_reverse = transform_reverse(X, feature_names)
    X_rotate = transform_rotate90(X, feature_names)

    transformations = [
        X,
        X_mirror,
        X_reverse,
        transform_mirror(X_reverse, feature_names),
        X_rotate,
        transform_mirror(X_rotate, feature_names),
        transform_reverse(X_rotate, feature_names),
        transform_mirror(transform_reverse(X_rotate, feature_names), feature_names),
    ]

    X_aug = np.vstack(transformations)
    y_aug = np.tile(y, len(transformations))
    return X_aug, y_aug


def material_group_ids(X, feature_names):
    idx = {name: i for i, name in enumerate(feature_names)}
    group_cols = [
        "E1", "E2", "G12", "nu12", "density_kg_m3",
        "thermal_expansion_1", "thermal_expansion_2",
        "moisture_coeff_1", "moisture_coeff_2",
        "cure_temperature_c", "fibre_volume_fraction",
        "void_content_pct", "batch_sensor_reading",
    ]
    cols = [idx[name] for name in group_cols if name in idx]
    rounded = np.round(X[:, cols], 6)
    _, group_ids = np.unique(rounded, axis=0, return_inverse=True)
    return group_ids


def group_train_val_split(group_ids, val_fraction=0.2, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    unique_groups = np.unique(group_ids)
    rng.shuffle(unique_groups)
    n_val_groups = max(1, int(len(unique_groups) * val_fraction))
    val_groups = set(unique_groups[:n_val_groups].tolist())
    val_mask = np.array([g in val_groups for g in group_ids])
    return ~val_mask, val_mask


def standardize(X_train, X_val, X_test):
    mean = X_train.mean(axis=0, keepdims=True)
    std = X_train.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (X_train - mean) / std, (X_val - mean) / std, (X_test - mean) / std, mean, std


def standardize_full(X):
    mean = X.mean(axis=0, keepdims=True)
    std = X.std(axis=0, keepdims=True)
    std[std < 1e-8] = 1.0
    return (X - mean) / std, mean, std


def count_parameters(params):
    return sum(value.size for value in params.values())


def iterate_minibatches(X, y, batch_size, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        batch_idx = order[start:start + batch_size]
        yield X[batch_idx], y[batch_idx]


def accuracy(params, X, y):
    probs, _ = forward(params, X)
    preds = np.argmax(probs, axis=1)
    return np.mean(preds == y)


def run_gradient_check(params, X, y):
    small_X = X[:8]
    small_y = y[:8]
    grads, _ = backward(params, small_X, small_y)
    loss_fn = lambda p: cross_entropy_loss(p, small_X, small_y)
    return check_gradient(loss_fn, params, grads, n_probes=10, step=1e-6)


def train(params, X_train, y_train, X_val, y_val, epochs, batch_size, lr, l2, seed=RNG_SEED, verbose=True):
    rng = np.random.default_rng(seed)
    adam_state = init_adam_state(params)
    t = 0
    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    for epoch in range(1, epochs + 1):
        for X_batch, y_batch in iterate_minibatches(X_train, y_train, batch_size, rng):
            grads, _ = backward(params, X_batch, y_batch, l2=l2)
            t += 1
            adam_step(params, grads, adam_state, t, lr=lr)

        train_loss = cross_entropy_loss(params, X_train, y_train, l2=l2)
        val_loss = cross_entropy_loss(params, X_val, y_val, l2=l2)
        train_acc = accuracy(params, X_train, y_train)
        val_acc = accuracy(params, X_val, y_val)

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        if verbose:
            print(f"epoch {epoch:3d}  train_loss {train_loss:.4f}  val_loss {val_loss:.4f}  train_acc {train_acc:.4f}  val_acc {val_acc:.4f}")

    best_epoch = int(np.argmax(history["val_acc"])) + 1
    best_val_acc = history["val_acc"][best_epoch - 1]
    best_val_loss = history["val_loss"][best_epoch - 1]

    if verbose:
        print(f"Best epoch: {best_epoch}")
        print(f"Best validation accuracy: {best_val_acc:.4f}")
        print(f"Validation loss at best epoch: {best_val_loss:.4f}")

    return history, best_epoch


def train_final(params, X_train, y_train, epochs, batch_size, lr, l2, seed=RNG_SEED):
    rng = np.random.default_rng(seed)
    adam_state = init_adam_state(params)
    t = 0

    for epoch in range(1, epochs + 1):
        for X_batch, y_batch in iterate_minibatches(X_train, y_train, batch_size, rng):
            grads, _ = backward(params, X_batch, y_batch, l2=l2)
            t += 1
            adam_step(params, grads, adam_state, t, lr=lr)

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            loss = cross_entropy_loss(params, X_train, y_train, l2=l2)
            acc = accuracy(params, X_train, y_train)
            print(f"final epoch {epoch:3d}  loss {loss:.4f}  train_acc {acc:.4f}")

    return params


def plot_history(history, path="training_curve.png"):
    import matplotlib.pyplot as plt

    epochs = np.arange(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train loss")
    axes[0].plot(epochs, history["val_loss"], label="Validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss vs Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, history["train_acc"], label="Train accuracy")
    axes[1].plot(epochs, history["val_acc"], label="Validation accuracy")
    best_epoch = int(np.argmax(history["val_acc"])) + 1
    best_acc = history["val_acc"][best_epoch - 1]
    axes[1].axvline(best_epoch, linestyle="--", label=f"Best epoch = {best_epoch}")
    axes[1].scatter([best_epoch], [best_acc])
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy vs Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.suptitle("Training and Validation Performance")
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.show()
    plt.close(fig)


def run_feature_grid_search(X_train_raw, y_train, X_val_raw, y_val, feature_names, hidden_sizes, lr, l2, batch_size, search_epochs, seed):
    train_fields = compute_mechanics_fields(X_train_raw, feature_names)
    val_fields = compute_mechanics_fields(X_val_raw, feature_names)

    combos = list(itertools.product([False, True], repeat=4))
    results = []

    for use_angle, use_summary, use_mechanism, use_per_ply in combos:
        X_tr = assemble_features(train_fields, use_angle, use_summary, use_mechanism, use_per_ply)
        X_va = assemble_features(val_fields, use_angle, use_summary, use_mechanism, use_per_ply)
        X_tr_std, X_va_std, _, _, _ = standardize(X_tr, X_va, X_va)

        layer_sizes = [X_tr_std.shape[1]] + list(hidden_sizes) + [len(FAILURE_MODE_NAMES)]
        params = init_params(layer_sizes, seed=seed)

        history, best_epoch = train(
            params, X_tr_std, y_train, X_va_std, y_val,
            epochs=search_epochs, batch_size=batch_size, lr=lr, l2=l2, seed=seed, verbose=False,
        )

        best_val_acc = history["val_acc"][best_epoch - 1]
        results.append({
            "use_angle": use_angle,
            "use_summary": use_summary,
            "use_mechanism": use_mechanism,
            "use_per_ply": use_per_ply,
            "n_features": X_tr_std.shape[1],
            "best_epoch": best_epoch,
            "best_val_acc": best_val_acc,
        })

        print(
            f"angle={int(use_angle)} summary={int(use_summary)} mechanism={int(use_mechanism)} "
            f"per_ply={int(use_per_ply)}  n_features={X_tr_std.shape[1]:3d}  "
            f"best_val_acc={best_val_acc:.4f} (epoch {best_epoch})"
        )

    results.sort(key=lambda r: r["best_val_acc"], reverse=True)
    return results


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default=DATA_DIR)
    parser.add_argument("--submission_path", type=str, default="submission.csv")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--search_epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--val_fraction", type=float, default=0.2)
    parser.add_argument("--use_augmentation", type=int, default=1)
    parser.add_argument("--hidden_sizes", type=int, nargs="+", default=[64, 32])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--plot_path", type=str, default="training_curve.png")
    args, _ = parser.parse_known_args()
    return args


def main():
    args = parse_args()
    data = load_data(args.data_dir)
    feature_names = data["feature_names"]
    X_raw = data["X_train"]
    y_raw = data["y_train"]
    X_test_raw = data["X_test"]
    test_ids = data["test_ids"]

    print(f"Training rows: {len(X_raw)}")
    print(f"Test rows: {len(X_test_raw)}")

    group_ids = material_group_ids(X_raw, feature_names)
    train_mask, val_mask = group_train_val_split(group_ids, val_fraction=args.val_fraction, seed=args.seed)

    X_train_raw = X_raw[train_mask]
    y_train = y_raw[train_mask]
    X_val_raw = X_raw[val_mask]
    y_val = y_raw[val_mask]

    print(f"Split training rows: {len(X_train_raw)}")
    print(f"Validation rows: {len(X_val_raw)}")

    if args.use_augmentation:
        X_train_raw, y_train = augment_invariances(X_train_raw, y_train, feature_names)
        print(f"Training rows after invariance augmentation: {len(X_train_raw)}")

    print("Running feature-engineering grid search...")
    grid_results = run_feature_grid_search(
        X_train_raw, y_train, X_val_raw, y_val, feature_names,
        hidden_sizes=args.hidden_sizes, lr=args.lr, l2=args.l2,
        batch_size=args.batch_size, search_epochs=args.search_epochs, seed=args.seed,
    )

    best = grid_results[0]
    print("Best feature configuration:")
    print(best)

    use_angle = best["use_angle"]
    use_summary = best["use_summary"]
    use_mechanism = best["use_mechanism"]
    use_per_ply = best["use_per_ply"]

    train_fields = compute_mechanics_fields(X_train_raw, feature_names)
    val_fields = compute_mechanics_fields(X_val_raw, feature_names)
    test_fields = compute_mechanics_fields(X_test_raw, feature_names)

    X_train = assemble_features(train_fields, use_angle, use_summary, use_mechanism, use_per_ply)
    X_val = assemble_features(val_fields, use_angle, use_summary, use_mechanism, use_per_ply)
    X_test = assemble_features(test_fields, use_angle, use_summary, use_mechanism, use_per_ply)

    X_train, X_val, X_test, mean, std = standardize(X_train, X_val, X_test)

    print(f"Input dimension: {X_train.shape[1]}")

    layer_sizes = [X_train.shape[1]] + list(args.hidden_sizes) + [len(FAILURE_MODE_NAMES)]
    params = init_params(layer_sizes, seed=args.seed)

    print(f"Architecture: {layer_sizes}")
    print(f"Trainable parameters: {count_parameters(params)}")

    worst_error = run_gradient_check(params, X_train, y_train)
    print(f"Gradient check worst relative error: {worst_error:.3e}")
    if worst_error > 1e-3:
        raise RuntimeError(f"gradient check failed, worst relative error {worst_error:.3e}")

    history, best_epoch = train(
        params, X_train, y_train, X_val, y_val,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, l2=args.l2, seed=args.seed, verbose=True,
    )

    plot_history(history, path=args.plot_path)

    X_final_raw = X_raw.copy()
    y_final = y_raw.copy()

    if args.use_augmentation:
        X_final_raw, y_final = augment_invariances(X_final_raw, y_final, feature_names)
        print(f"Final training rows after invariance augmentation: {len(X_final_raw)}")

    final_fields = compute_mechanics_fields(X_final_raw, feature_names)
    X_final = assemble_features(final_fields, use_angle, use_summary, use_mechanism, use_per_ply)

    test_fields_final = compute_mechanics_fields(X_test_raw, feature_names)
    X_test = assemble_features(test_fields_final, use_angle, use_summary, use_mechanism, use_per_ply)

    X_final, final_mean, final_std = standardize_full(X_final)
    X_test = (X_test - final_mean) / final_std

    final_params = init_params(layer_sizes, seed=args.seed)
    final_params = train_final(
        final_params, X_final, y_final,
        epochs=best_epoch, batch_size=args.batch_size, lr=args.lr, l2=args.l2, seed=args.seed,
    )

    final_train_acc = accuracy(final_params, X_final, y_final)
    print(f"Final training accuracy: {final_train_acc:.4f}")

    test_probs, _ = forward(final_params, X_test)
    test_preds = np.argmax(test_probs, axis=1)

    write_submission(test_ids, test_preds, path=args.submission_path)
    print(f"Submission written to: {args.submission_path}")


if __name__ == "__main__":
    main()