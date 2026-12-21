import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = "/kaggle/input/datasets/kangaroo102/apl745-p4-isolator/apl745-p4-isolator"
OUT_PATH = "/kaggle/working/submission.csv"
OUT_DIR = "/kaggle/working"
DT = 0.02
HIDDEN = 128
CHUNK = 1500
BATCH = 16
EPOCHS = 25
LR = 3e-3
CLIP = 1.0
EMA_DECAY = 0.995
WEIGHT_DECAY = 1e-4
INPUT_NOISE = 0.05
FORGET_BIAS = 2.0
RUN_VALIDATION = True
RUN_RANDOM_HOLDOUT = False
USE_HYST_FEATURES = True
USE_PERSIST_FEATURES = True
FORCE_FINAL = False
FINAL_SEEDS = [0, 1]
VAL_FRACTION = 0.25
SDOF_PERIODS = [0.5, 1.0, 2.0, 3.0, 4.0, 6.0]
SDOF_ZETA = 0.05
LIGHT_PERIODS = [2.0, 4.0]
LIGHT_ZETA = 0.02
LEAKS = [0.98, 0.995, 0.999]
ACTIVE_THRESHOLD = 0.05
SMOOTH_WINDOWS = [1, 3, 5, 7, 9]
GAP_WINDOWS = [1, 31, 51, 101]
HYST_PERIODS = [2.0, 2.5, 3.0, 3.5]
HYST_YIELDS = [3.0, 5.0, 7.0, 10.0]
HYST_ALPHAS = [0.2, 0.3, 0.5]
HYST_ZETAS = [0.02, 0.05]
HYST_ZETA = 0.05
HYST_BANK_SIZE = 8
GRID_RECORDS = 30
ENV_TAUS = [0.5, 3.0]
PERSIST_TAUS_AVG = [3.0, 10.0]
HELD_TAUS = [5.0, 20.0]
PERSIST_CELLS_AVG = 3
PERSIST_CELLS_HELD = 2
PREV_TOTAL = 1.3570
PREV_GAP = 0.877
PREV_MAIN = 1.644


def load_data(data_dir="."):
    out = {}
    for split, has_x in (("train", True), ("test", False)):
        table = pd.read_csv(f"{data_dir}/{split}.csv")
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
    frames = []
    for seq_id in sorted(predictions):
        x = np.asarray(predictions[seq_id], dtype=np.float64)
        ids = [f"{seq_id}_{k:05d}" for k in range(x.size)]
        frames.append(pd.DataFrame({"id": ids, "x": np.round(x, 3)}))
    submission = pd.concat(frames, ignore_index=True)
    submission.to_csv(path, index=False)
    print(f"wrote {len(submission)} rows to {path}")


def check_gradient(loss_function, parameters, analytic_gradients, n_probes=20, step=1.0e-6, seed=0):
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


def sdof_response(ag, period, zeta):
    w = 2.0 * np.pi / period
    k = w * w
    c = 2.0 * zeta * w
    kh = k + 2.0 * c / DT + 4.0 / (DT * DT)
    T = ag.size
    out = np.zeros(T)
    x = 0.0
    v = 0.0
    a = -ag[0]
    for i in range(1, T):
        dp = -(ag[i] - ag[i - 1])
        dph = dp + (4.0 / DT + 2.0 * c) * v + 2.0 * a
        dx = dph / kh
        dv = 2.0 * dx / DT - 2.0 * v
        da = 4.0 * dx / (DT * DT) - 4.0 * v / DT - 2.0 * a
        x += dx
        v += dv
        a += da
        out[i] = x
    return out * 100.0


def hysteretic_response(ag, period, yield_disp, alpha, zeta=HYST_ZETA):
    w = 2.0 * np.pi / period
    w2 = w * w
    c = 2.0 * zeta * w
    one_minus = 1.0 - alpha
    ag_cm = (ag * 100.0).tolist()
    n = len(ag_cm)
    xo = [0.0] * n
    fo = [0.0] * n
    po = [0.0] * n
    eo = [0.0] * n
    x = 0.0
    v = 0.0
    z = 0.0
    xp = 0.0
    en = 0.0
    f = 0.0
    for i in range(n):
        v += (-ag_cm[i] - c * v - f) * DT
        xn = x + v * DT
        dx = xn - x
        zn = z + dx
        if zn > yield_disp:
            zn = yield_disp
        elif zn < -yield_disp:
            zn = -yield_disp
        dxp = dx - (zn - z)
        xp += dxp
        en += one_minus * w2 * zn * dxp
        x = xn
        z = zn
        f = w2 * (alpha * x + one_minus * z)
        xo[i] = x
        fo[i] = f
        po[i] = xp
        eo[i] = en
    energy = np.log1p(np.maximum(np.array(eo), 0.0))
    return np.array(xo), np.array(fo), np.array(po), energy


def select_bank(recs, grid_ids, rng):
    pick = rng.choice(len(grid_ids), size=min(GRID_RECORDS, len(grid_ids)), replace=False)
    cands = [(P, yd, al, ze) for P in HYST_PERIODS for yd in HYST_YIELDS
             for al in HYST_ALPHAS for ze in HYST_ZETAS]
    print(f"hysteresis grid search: {len(cands)} candidates on {len(pick)} records")
    data = []
    zero_all = 0.0
    zero_gap = 0.0
    n_all = 0
    n_gap = 0
    for j in pick:
        r = recs[grid_ids[j]]
        quiet = region_masks(r["ag"])[4]
        data.append((r["ag"], r["x"], quiet))
        zero_all += float(np.sum(r["x"] ** 2))
        zero_gap += float(np.sum(r["x"][quiet] ** 2))
        n_all += r["x"].size
        n_gap += int(quiet.sum())
    print(f"reference: zero prediction RMSE all {np.sqrt(zero_all / n_all):.3f} cm, gaps {np.sqrt(zero_gap / max(n_gap, 1)):.3f} cm")
    t0 = time.time()
    scores = []
    for cand in cands:
        sse_all = 0.0
        sse_gap = 0.0
        for ag, x, quiet in data:
            sim = hysteretic_response(ag, cand[0], cand[1], cand[2], cand[3])[0]
            s = float(sim @ x) / (float(sim @ sim) + 1e-12)
            res = x - s * sim
            sse_all += float(np.sum(res ** 2))
            sse_gap += float(np.sum(res[quiet] ** 2))
        fit_all = float(np.sqrt(sse_all / n_all))
        fit_gap = float(np.sqrt(sse_gap / max(n_gap, 1)))
        scores.append((fit_all + fit_gap, fit_all, fit_gap))
    print(f"grid search time {time.time() - t0:.1f}s")
    cells = {}
    for cand, sc in zip(cands, scores):
        key = (cand[0], cand[1])
        if key not in cells or sc[0] < cells[key][0][0]:
            cells[key] = (sc, cand)
    ranked = sorted(cells.values(), key=lambda t: t[0][0])
    print("best (alpha, zeta) per (period, yield) cell, ranked by fit RMSE all + gaps (cm):")
    for sc, cand in ranked:
        print(f"  period {cand[0]:.1f}  yield {cand[1]:5.1f}  alpha {cand[2]:.2f}  zeta {cand[3]:.2f}  fit all {sc[1]:.3f}  fit gaps {sc[2]:.3f}  sum {sc[0]:.3f}")
    bank = [cand for _, cand in ranked[:HYST_BANK_SIZE]]
    print("selected bank:", bank)
    return bank


def leaky_integral(ag, decay):
    out = np.empty(ag.size)
    acc = 0.0
    for k in range(ag.size):
        acc = decay * acc + ag[k] * DT
        out[k] = acc
    return out


def ema_filter(sig, tau):
    a = float(np.exp(-DT / tau))
    vals = np.asarray(sig).tolist()
    out = np.empty(len(vals))
    acc = 0.0
    for k in range(len(vals)):
        acc = a * acc + (1.0 - a) * vals[k]
        out[k] = acc
    return out


def activity(ag):
    a = np.abs(ag).tolist()
    n = len(a)
    env = np.empty(n)
    e = 0.0
    for k in range(n):
        e = 0.99 * e + 0.01 * a[k]
        env[k] = e
    return env > ACTIVE_THRESHOLD


def burst_features(ag):
    T = ag.size
    a = np.abs(ag)
    since_arr = np.empty(T)
    count_arr = np.empty(T)
    env = 0.0
    since = 0
    count = 0
    seen = False
    for k in range(T):
        env = 0.99 * env + 0.01 * a[k]
        if env > ACTIVE_THRESHOLD:
            if (not seen) or since > 100:
                count += 1
            seen = True
            since = 0
        else:
            since += 1
        since_arr[k] = np.log1p(since * DT)
        count_arr[k] = count
    return since_arr, count_arr


def persistence_features(ag, sims):
    T = ag.size
    a = np.abs(ag)
    cols = []
    for tau in ENV_TAUS:
        cols.append(np.log(ema_filter(a, tau) + 1e-3))
    act = activity(ag).tolist()
    until = np.empty(T)
    u = 5000
    for k in range(T - 1, -1, -1):
        if act[k]:
            u = 0
        else:
            u = min(u + 1, 5000)
        until[k] = u
    cols.append(np.log1p(until * DT))
    for sim in sims[:PERSIST_CELLS_AVG]:
        for sig in (sim[0], sim[2]):
            for tau in PERSIST_TAUS_AVG:
                cols.append(ema_filter(sig, tau))
    for sim in sims[:PERSIST_CELLS_HELD]:
        pol = sim[2].tolist()
        held = np.empty(T)
        since = np.empty(T)
        h = 0.0
        s = 100000
        for k in range(T):
            if act[k]:
                h = pol[k]
                s = 0
            else:
                s += 1
            held[k] = h
            since[k] = s
        cols.append(held)
        for tau in HELD_TAUS:
            cols.append(held * np.exp(-since * DT / tau))
    return cols


def make_features(ag, bank):
    T = ag.size
    d = np.zeros(T)
    d[1:] = np.diff(ag)
    a = np.abs(ag)
    cols = [ag, d, a]
    for decay in LEAKS:
        cols.append(leaky_integral(ag, decay))
    cols.append(np.log1p(np.sqrt(np.cumsum(ag ** 2) * DT)))
    cols.append(np.log1p(np.maximum.accumulate(a)))
    cols.append(np.arange(T) * DT / 100.0)
    since_arr, count_arr = burst_features(ag)
    cols.append(since_arr)
    cols.append(count_arr)
    for period in SDOF_PERIODS:
        cols.append(sdof_response(ag, period, SDOF_ZETA))
    for period in LIGHT_PERIODS:
        cols.append(sdof_response(ag, period, LIGHT_ZETA))
    sims = [hysteretic_response(ag, P, yd, al, ze) for (P, yd, al, ze) in bank]
    for xo, fo, po, eo in sims:
        cols.extend([xo, fo, po, eo])
    if USE_PERSIST_FEATURES:
        cols.extend(persistence_features(ag, sims))
    return np.stack(cols, axis=1)


def build_batch(items):
    B = len(items)
    T = max(it["F"].shape[0] for it in items)
    D = items[0]["F"].shape[1]
    X = np.zeros((B, T, D))
    Y = np.zeros((B, T))
    M = np.zeros((B, T))
    for i, it in enumerate(items):
        n = it["F"].shape[0]
        X[i, :n] = it["F"]
        if "y" in it:
            Y[i, :n] = it["y"]
        M[i, :n] = 1.0
    return X, Y, M


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def orthogonal(H, rng):
    q, _ = np.linalg.qr(rng.standard_normal((H, H)))
    return q


def init_params(D, H, rng):
    Wx = rng.standard_normal((D, 4 * H)) / np.sqrt(D) * 0.5
    Wh = np.concatenate([orthogonal(H, rng) for _ in range(4)], axis=1)
    b = np.zeros(4 * H)
    b[H:2 * H] = FORGET_BIAS
    Wy = rng.standard_normal((H, 1)) * 0.1
    Wu = np.zeros((D, 1))
    by = np.zeros(1)
    return {"Wx": Wx, "Wh": Wh, "b": b, "Wy": Wy, "Wu": Wu, "by": by}


def forward(p, X, h0, c0):
    B, T, D = X.shape
    H = h0.shape[1]
    Wx, Wh, b, Wy, Wu, by = p["Wx"], p["Wh"], p["b"], p["Wy"], p["Wu"], p["by"]
    xw = (X.reshape(B * T, D) @ Wx).reshape(B, T, 4 * H) + b
    Hp = np.empty((B, T, H))
    Cp = np.empty((B, T, H))
    I = np.empty((B, T, H))
    F = np.empty((B, T, H))
    G = np.empty((B, T, H))
    O = np.empty((B, T, H))
    TC = np.empty((B, T, H))
    hs = np.empty((B, T, H))
    h = h0
    c = c0
    for t in range(T):
        Hp[:, t] = h
        Cp[:, t] = c
        z = xw[:, t] + h @ Wh
        i = sigmoid(z[:, :H])
        f = sigmoid(z[:, H:2 * H])
        g = np.tanh(z[:, 2 * H:3 * H])
        o = sigmoid(z[:, 3 * H:])
        c = f * c + i * g
        tc = np.tanh(c)
        h = o * tc
        I[:, t] = i
        F[:, t] = f
        G[:, t] = g
        O[:, t] = o
        TC[:, t] = tc
        hs[:, t] = h
    ys = (hs @ Wy)[:, :, 0] + (X.reshape(B * T, D) @ Wu).reshape(B, T) + by[0]
    return ys, hs, (Hp, Cp, I, F, G, O, TC), h, c


def backward(p, X, hs, cache, dys):
    B, T, D = X.shape
    H = hs.shape[2]
    Hp, Cp, I, F, G, O, TC = cache
    Wh, Wy = p["Wh"], p["Wy"]
    gWy = hs.reshape(-1, H).T @ dys.reshape(-1, 1)
    gWu = X.reshape(B * T, D).T @ dys.reshape(-1, 1)
    gby = np.array([dys.sum()])
    dz_all = np.empty((B, T, 4 * H))
    dh_rec = np.zeros((B, H))
    dc = np.zeros((B, H))
    for t in range(T - 1, -1, -1):
        i = I[:, t]
        f = F[:, t]
        g = G[:, t]
        o = O[:, t]
        tc = TC[:, t]
        dh = dys[:, t:t + 1] * Wy.T + dh_rec
        do = dh * tc
        dc = dc + dh * o * (1.0 - tc * tc)
        di = dc * g
        dg = dc * i
        df = dc * Cp[:, t]
        dz = np.concatenate(
            [di * i * (1.0 - i), df * f * (1.0 - f), dg * (1.0 - g * g), do * o * (1.0 - o)],
            axis=1,
        )
        dz_all[:, t] = dz
        dh_rec = dz @ Wh.T
        dc = dc * f
    dz2 = dz_all.reshape(B * T, 4 * H)
    gWx = X.reshape(B * T, D).T @ dz2
    gWh = Hp.reshape(B * T, H).T @ dz2
    gb = dz2.sum(axis=0)
    return {"Wx": gWx, "Wh": gWh, "b": gb, "Wy": gWy, "Wu": gWu, "by": gby}


def loss_only(p, X, Y, M, h0, c0, norm):
    ys, _, _, _, _ = forward(p, X, h0, c0)
    return float(np.sum(M * (ys - Y) ** 2) / norm)


def loss_and_grads(p, X, Y, M, h0, c0, norm):
    ys, hs, cache, hT, cT = forward(p, X, h0, c0)
    err = ys - Y
    loss = float(np.sum(M * err ** 2) / norm)
    dys = 2.0 * M * err / norm
    grads = backward(p, X, hs, cache, dys)
    return loss, grads, hT, cT


def run_gradient_check():
    rng = np.random.default_rng(1)
    D, H, B, T = 6, 5, 3, 9
    p = init_params(D, H, rng)
    for k in p:
        p[k] = p[k] + 0.3 * rng.standard_normal(p[k].shape)
    X = rng.standard_normal((B, T, D))
    Y = rng.standard_normal((B, T))
    M = np.ones((B, T))
    M[1, 6:] = 0.0
    M[2, 4:] = 0.0
    h0 = 0.1 * rng.standard_normal((B, H))
    c0 = 0.1 * rng.standard_normal((B, H))
    norm = M.sum()
    _, grads, _, _ = loss_and_grads(p, X, Y, M, h0, c0, norm)
    return check_gradient(lambda q: loss_only(q, X, Y, M, h0, c0, norm), p, grads, n_probes=30)


def global_clip(grads, max_norm):
    total = np.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
    if total > max_norm:
        s = max_norm / (total + 1e-12)
        for k in grads:
            grads[k] = grads[k] * s
    return total


def predict_scaled(p, F):
    H = p["Wh"].shape[0]
    ys, _, _, _, _ = forward(p, F[None, :, :], np.zeros((1, H)), np.zeros((1, H)))
    return ys[0]


def smooth(y, w):
    if w <= 1:
        return y
    pad = w // 2
    yp = np.pad(y, (pad, pad), mode="edge")
    return np.convolve(yp, np.ones(w) / w, mode="valid")


def gap_smooth(pred, quiet, w):
    if w <= 1:
        return pred
    s = smooth(pred, w)
    out = pred.copy()
    out[quiet] = s[quiet]
    return out


def evaluate(p, items, xs, window=1):
    sse = 0.0
    n = 0
    for it in items:
        pred = smooth(predict_scaled(p, it["F"]), window)
        sse += float(np.sum((pred - it["y"]) ** 2))
        n += pred.size
    return float(np.sqrt(sse / n) * xs)


def evaluate_windows(p, items, xs, windows):
    sse = {w: 0.0 for w in windows}
    n = 0
    for it in items:
        raw = predict_scaled(p, it["F"])
        for w in windows:
            sse[w] += float(np.sum((smooth(raw, w) - it["y"]) ** 2))
        n += raw.size
    return {w: float(np.sqrt(sse[w] / n) * xs) for w in windows}


def evaluate_gap_windows(p, items, ids, recs, xs, base_window, windows):
    sse = {w: 0.0 for w in windows}
    n = 0
    for rid, it in zip(ids, items):
        raw = predict_scaled(p, it["F"])
        base = smooth(raw, base_window)
        quiet = region_masks(recs[rid]["ag"])[4]
        for w in windows:
            sse[w] += float(np.sum((gap_smooth(base, quiet, w) - it["y"]) ** 2))
        n += raw.size
    return {w: float(np.sqrt(sse[w] / n) * xs) for w in windows}


def chunk_edges(T, rng):
    off = int(rng.integers(0, CHUNK))
    edges = [0]
    while edges[-1] < T:
        step = off if (edges[-1] == 0 and off > 0) else CHUNK
        edges.append(min(edges[-1] + step, T))
    return edges


def train(train_items, val_items, epochs, seed, xs):
    rng = np.random.default_rng(seed)
    D = train_items[0]["F"].shape[1]
    H = HIDDEN
    p = init_params(D, H, rng)
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v2 = {k: np.zeros_like(v) for k, v in p.items()}
    ema = {k: v.copy() for k, v in p.items()}
    step = 0
    n = len(train_items)
    curve = []
    for ep in range(epochs):
        t0 = time.time()
        lr = LR * (0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * ep / epochs)))
        order = rng.permutation(n)
        tot = 0.0
        cnt = 0.0
        for bi in range(0, n, BATCH):
            items = [train_items[j] for j in order[bi:bi + BATCH]]
            X, Y, M = build_batch(items)
            B, T, _ = X.shape
            h = np.zeros((B, H))
            c = np.zeros((B, H))
            edges = chunk_edges(T, rng)
            for s, e in zip(edges[:-1], edges[1:]):
                Xc = X[:, s:e]
                Yc = Y[:, s:e]
                Mc = M[:, s:e]
                nrm = Mc.sum()
                if nrm < 1.0:
                    break
                Xn = Xc + INPUT_NOISE * rng.standard_normal(Xc.shape) * Mc[:, :, None]
                loss, grads, h, c = loss_and_grads(p, Xn, Yc, Mc, h, c, nrm)
                global_clip(grads, CLIP)
                for k in ("Wx", "Wh", "Wy", "Wu"):
                    grads[k] = grads[k] + WEIGHT_DECAY * p[k]
                step += 1
                dec = min(EMA_DECAY, (1.0 + step) / (10.0 + step))
                for k in p:
                    m[k] = 0.9 * m[k] + 0.1 * grads[k]
                    v2[k] = 0.999 * v2[k] + 0.001 * grads[k] ** 2
                    mh = m[k] / (1.0 - 0.9 ** step)
                    vh = v2[k] / (1.0 - 0.999 ** step)
                    p[k] = p[k] - lr * mh / (np.sqrt(vh) + 1e-8)
                    ema[k] = dec * ema[k] + (1.0 - dec) * p[k]
                tot += loss * nrm
                cnt += nrm
        tr_rmse = float(np.sqrt(tot / cnt) * xs)
        if val_items:
            va_rmse = evaluate(ema, val_items, xs)
            print(f"epoch {ep + 1:3d}  lr {lr:.5f}  train RMSE {tr_rmse:.4f}  val RMSE (EMA) {va_rmse:.4f}  time {time.time() - t0:.1f}s")
            curve.append((ep + 1, tr_rmse, va_rmse))
        else:
            print(f"epoch {ep + 1:3d}  lr {lr:.5f}  train RMSE {tr_rmse:.4f}  time {time.time() - t0:.1f}s")
            curve.append((ep + 1, tr_rmse, None))
    return ema, curve


def count_parameters(p):
    return int(sum(v.size for v in p.values()))


def find_bursts(ag, thr=0.05, min_gap=150, margin=100):
    a = np.abs(ag)
    env = np.zeros(a.size)
    e = 0.0
    for k in range(a.size):
        e = 0.99 * e + 0.01 * a[k]
        env[k] = e
    active = env > thr
    bursts = []
    start = None
    last = None
    for k in range(a.size):
        if active[k]:
            if start is None:
                start = k
            elif k - last > min_gap:
                bursts.append((start, min(last + margin, a.size)))
                start = k
            last = k
    if start is not None:
        bursts.append((start, min(last + margin, a.size)))
    return bursts, env


def region_masks(ag):
    bursts, env = find_bursts(ag)
    n = ag.size
    main = np.zeros(n, dtype=bool)
    other = np.zeros(n, dtype=bool)
    main_k = -1
    if bursts:
        main_k = int(np.argmax([np.abs(ag[s:e]).max() for s, e in bursts]))
        for bi, (s, e) in enumerate(bursts):
            if bi == main_k:
                main[s:e] = True
            else:
                other[s:e] = True
    quiet = ~(main | other)
    return bursts, main_k, main, other, quiet


def plot_curve(curve, tag):
    ep = [c[0] for c in curve]
    plt.figure(figsize=(6, 4))
    plt.plot(ep, [c[1] for c in curve], label="train RMSE")
    if curve[0][2] is not None:
        plt.plot(ep, [c[2] for c in curve], label="validation RMSE (EMA)")
    plt.xlabel("epoch")
    plt.ylabel("RMSE (cm)")
    plt.title(f"training curve ({tag})")
    plt.legend()
    plt.savefig(f"{OUT_DIR}/curve_{tag}.png", dpi=120)
    plt.show()


def safe_corr(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.std(a[ok]) < 1e-12 or np.std(b[ok]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[ok], b[ok])[0, 1])


def diagnostics(p, rec_ids, items, recs, xs, tag, show_worst=True):
    rec_rows = []
    burst_rows = []
    ratio_rows = []
    quiet_rows = []
    noise_vals = []
    store = {}
    sse = {"main": 0.0, "other": 0.0, "quiet": 0.0}
    cnt = {"main": 0, "other": 0, "quiet": 0}
    for rid, it in zip(rec_ids, items):
        ag = recs[rid]["ag"]
        y = it["y"] * xs
        pred = predict_scaled(p, it["F"]) * xs
        res = pred - y
        bursts, main_k, main, other, quiet = region_masks(ag)
        for name, mask in (("main", main), ("other", other), ("quiet", quiet)):
            sse[name] += float(np.sum(res[mask] ** 2))
            cnt[name] += int(mask.sum())
        rec_rows.append((rid, float(np.abs(ag).max()), float(np.sqrt(np.mean(res ** 2)))))
        peak_true = float(np.abs(y).max())
        peak_pred = float(np.abs(pred).max())
        ratio_rows.append((peak_true, peak_pred / peak_true))
        for bi, (s, e) in enumerate(bursts):
            role = "before main" if bi < main_k else ("main" if bi == main_k else "after main")
            burst_rows.append((bi + 1, role, float(np.mean(res[s:e] ** 2))))
        if quiet.sum() > 0:
            quiet_rows.append((float(np.abs(y[quiet]).mean()),
                               float(np.sqrt(np.mean(res[quiet] ** 2))),
                               float(res[quiet].mean())))
        pair = quiet[:-1] & quiet[1:]
        if pair.sum() > 20:
            noise_vals.append(float(np.std(np.diff(y)[pair]) / np.sqrt(2.0)))
        store[rid] = (ag, y, pred, bursts)

    total_sse = sum(sse.values())
    total_n = sum(cnt.values())
    print(f"----- diagnostics: {tag} -----")
    print(f"overall RMSE (cm): {np.sqrt(total_sse / total_n):.4f}")
    print(f"{'region':<14}{'samples %':>12}{'sq. error %':>14}{'RMSE (cm)':>12}")
    region_rmse = {}
    for name, label in (("main", "main burst"), ("other", "other bursts"), ("quiet", "quiet gaps")):
        if cnt[name] > 0:
            region_rmse[name] = float(np.sqrt(sse[name] / cnt[name]))
            print(f"{label:<14}{100.0 * cnt[name] / total_n:>12.1f}{100.0 * sse[name] / total_sse:>14.1f}{region_rmse[name]:>12.3f}")
        else:
            region_rmse[name] = float("nan")

    peaks = np.array([r[1] for r in rec_rows])
    rm = np.array([r[2] for r in rec_rows])
    plt.figure(figsize=(6, 4))
    plt.scatter(peaks, rm)
    plt.xlabel("record peak |ag| (m/s^2)")
    plt.ylabel("record RMSE (cm)")
    plt.title(f"RMSE vs intensity ({tag})")
    plt.savefig(f"{OUT_DIR}/diag1_{tag}.png", dpi=120)
    plt.show()
    print("correlation of RMSE with peak ag:", safe_corr(peaks, rm))

    by_order = {}
    by_role = {}
    for order_k, role, msq in burst_rows:
        by_order.setdefault(min(order_k, 5), []).append(msq)
        by_role.setdefault(role, []).append(msq)
    print("burst order   n   RMSE")
    for key in sorted(by_order):
        print(f"{key if key < 5 else '5+':>11} {len(by_order[key]):3d}   {np.sqrt(np.mean(by_order[key])):.3f}")
    for role in ("before main", "main", "after main"):
        if role in by_role:
            print(f"{role:>12} n={len(by_role[role]):3d}  RMSE {np.sqrt(np.mean(by_role[role])):.3f}")

    pt = np.array([r[0] for r in ratio_rows])
    pr = np.array([r[1] for r in ratio_rows])
    plt.figure(figsize=(6, 4))
    plt.scatter(pt, pr)
    plt.axhline(1.0, color="k", linestyle="--", linewidth=1)
    if pt.size > 2:
        slope, icpt = np.polyfit(pt, pr, 1)
        xx = np.linspace(pt.min(), pt.max(), 50)
        plt.plot(xx, slope * xx + icpt)
        print(f"peak ratio (pred/true): mean {pr.mean():.3f}, slope vs true peak {slope:.4f} per cm, correlation {safe_corr(pt, pr):.3f}")
    plt.xlabel("true peak |x| (cm)")
    plt.ylabel("predicted peak / true peak")
    plt.title(f"peak ratio vs true peak ({tag})")
    plt.savefig(f"{OUT_DIR}/diag2_ratio_{tag}.png", dpi=120)
    plt.show()

    if show_worst:
        worst = [rec_rows[i][0] for i in np.argsort(rm)[-3:][::-1]]
        fig, axes = plt.subplots(3, 2, figsize=(14, 9), sharex="col")
        for j, rid in enumerate(worst):
            ag, y, pred, bursts = store[rid]
            t = np.arange(ag.size) * DT
            axes[j, 0].plot(t, y, label="true x")
            axes[j, 0].plot(t, pred, label="pred x")
            axes[j, 0].set_ylabel(f"{rid} x (cm)")
            axes[j, 0].legend()
            axes[j, 1].plot(t, ag)
            axes[j, 1].set_ylabel("ag")
            for s, e in bursts:
                axes[j, 1].axvspan(s * DT, e * DT, alpha=0.15)
        axes[2, 0].set_xlabel("t (s)")
        axes[2, 1].set_xlabel("t (s)")
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/diag3_{tag}.png", dpi=120)
        plt.show()
        print("worst records:", worst)

    if quiet_rows:
        qy = np.array([r[0] for r in quiet_rows])
        qr = np.array([r[1] for r in quiet_rows])
        qm = np.array([r[2] for r in quiet_rows])
        print(f"quiet gaps: mean residual {qm.mean():.3f} cm, residual RMSE {np.sqrt(np.mean(qr ** 2)):.3f} cm, mean |true x| {qy.mean():.3f} cm")
        plt.figure(figsize=(6, 4))
        plt.scatter(qy, qr)
        plt.xlabel("mean |true x| in quiet intervals (cm)")
        plt.ylabel("residual RMSE in quiet intervals (cm)")
        plt.title(f"quiet gaps ({tag})")
        plt.savefig(f"{OUT_DIR}/diag4_{tag}.png", dpi=120)
        plt.show()

    if noise_vals:
        nv = np.array(noise_vals)
        print(f"noise floor estimate (std of consecutive differences / sqrt2, quiet gaps): median {np.median(nv):.3f} cm, mean {nv.mean():.3f} cm, range {nv.min():.3f} to {nv.max():.3f} cm")
    return {"overall": float(np.sqrt(total_sse / total_n)), "main": region_rmse["main"],
            "other": region_rmse["other"], "quiet": region_rmse["quiet"]}


def gap_analysis(p, rec_ids, items, recs, xs, bank, tag):
    rows = []
    gap_rows = []
    store = {}
    e_low = 0.0
    e_all = 0.0
    e_dc = 0.0
    r_low = 0.0
    r_all = 0.0
    for rid, it in zip(rec_ids, items):
        ag = recs[rid]["ag"]
        y = it["y"] * xs
        pred = predict_scaled(p, it["F"]) * xs
        res = pred - y
        bursts, main_k, main, other, quiet = region_masks(ag)
        qr = float(np.sqrt(np.mean(res[quiet] ** 2))) if quiet.sum() > 0 else 0.0
        rows.append((rid, qr))
        store[rid] = (y, pred, quiet)
        po = hysteretic_response(ag, *bank[0])[2] if bank else None
        T = ag.size
        for i, (s, e) in enumerate(bursts):
            g0 = e
            g1 = bursts[i + 1][0] if i + 1 < len(bursts) else T
            if g1 - g0 < 100:
                continue
            sy = y[g0:g1]
            sp = pred[g0:g1]
            sr = res[g0:g1]
            f = np.fft.rfftfreq(sy.size, DT)
            w = np.full(f.size, 2.0)
            w[0] = 1.0
            if sy.size % 2 == 0:
                w[-1] = 1.0
            Py = np.abs(np.fft.rfft(sy)) ** 2 * w
            Pr = np.abs(np.fft.rfft(sr)) ** 2 * w
            e_all += float(Py.sum())
            e_low += float(Py[f < 0.3].sum())
            e_dc += float(Py[0])
            r_all += float(Pr.sum())
            r_low += float(Pr[f < 0.3].sum())
            gap_rows.append((float(sy.mean()), float(sp.mean()),
                             float(po[g0 - 1]) if po is not None else float("nan"), g1 - g0))

    print(f"----- gap analysis: {tag} -----")
    print(f"gaps analysed (between bursts and after the last burst, at least 2 s long): {len(gap_rows)}")
    if e_all > 0:
        print(f"true x in gaps: energy share below 0.3 Hz {100.0 * e_low / e_all:.1f}%, of which constant offset (0 Hz) {100.0 * e_dc / e_all:.1f}%")
    if r_all > 0:
        print(f"residual in gaps: energy share below 0.3 Hz {100.0 * r_low / r_all:.1f}%")
    if gap_rows:
        gm_true = np.array([g[0] for g in gap_rows])
        gm_pred = np.array([g[1] for g in gap_rows])
        gm_po = np.array([g[2] for g in gap_rows])
        print(f"correlation: true gap mean x vs simulated plastic offset at end of preceding burst: {safe_corr(gm_true, gm_po):.3f}")
        print(f"correlation: true gap mean x vs predicted gap mean x: {safe_corr(gm_true, gm_pred):.3f}")
        print(f"mean |true gap mean x|: {np.mean(np.abs(gm_true)):.3f} cm, mean |pred gap mean x|: {np.mean(np.abs(gm_pred)):.3f} cm")
        fig, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].scatter(gm_po, gm_true)
        axes[0].set_xlabel("simulated plastic offset at end of preceding burst (cm)")
        axes[0].set_ylabel("true mean x in gap (cm)")
        axes[1].scatter(gm_true, gm_pred)
        lim = [min(gm_true.min(), gm_pred.min()), max(gm_true.max(), gm_pred.max())]
        axes[1].plot(lim, lim, "k--", linewidth=1)
        axes[1].set_xlabel("true mean x in gap (cm)")
        axes[1].set_ylabel("predicted mean x in gap (cm)")
        plt.tight_layout()
        plt.savefig(f"{OUT_DIR}/gap_offsets_{tag}.png", dpi=120)
        plt.show()

    worst = [r[0] for r in sorted(rows, key=lambda r: r[1], reverse=True)[:6]]
    fig, axes = plt.subplots(3, 2, figsize=(14, 9))
    for j, rid in enumerate(worst):
        y, pred, quiet = store[rid]
        t = np.arange(y.size) * DT
        ax = axes[j // 2, j % 2]
        ax.plot(t, y, color="lightgrey", linewidth=0.8)
        yt = np.where(quiet, y, np.nan)
        yp = np.where(quiet, pred, np.nan)
        ax.plot(t, yt, label="true x (gaps)")
        ax.plot(t, yp, label="pred x (gaps)")
        qr = [r[1] for r in rows if r[0] == rid][0]
        ax.set_title(f"{rid}  gap residual RMSE {qr:.2f} cm")
        ax.set_xlabel("t (s)")
        ax.set_ylabel("x (cm)")
        if j == 0:
            ax.legend()
    plt.tight_layout()
    plt.savefig(f"{OUT_DIR}/gap_worst6_{tag}.png", dpi=120)
    plt.show()
    print("records with the largest gap residual:", worst)


def main():
    print("gradient check")
    run_gradient_check()

    data = load_data(DATA_DIR)
    train_recs = data["train"]
    test_recs = data["test"]
    ids = sorted(train_recs)
    test_ids = sorted(test_recs)

    peaks = np.array([np.abs(train_recs[k]["ag"]).max() for k in ids])
    n_val = int(round(VAL_FRACTION * len(ids)))
    order = np.argsort(peaks)
    shifted_val_idx = set(order[-n_val:].tolist())
    split_rng = np.random.default_rng(123)
    random_val_idx = set(split_rng.choice(len(ids), size=n_val, replace=False).tolist())

    bank = []
    if USE_HYST_FEATURES:
        grid_ids = [ids[i] for i in range(len(ids)) if i not in shifted_val_idx]
        bank = select_bank(train_recs, grid_ids, np.random.default_rng(7))

    print("building features")
    t0 = time.time()
    feats = {k: make_features(train_recs[k]["ag"], bank) for k in ids}
    test_feats = {k: make_features(test_recs[k]["ag"], bank) for k in test_ids}
    print(f"features built in {time.time() - t0:.1f}s")
    allF = np.concatenate([feats[k] for k in ids], axis=0)
    mu = allF.mean(axis=0)
    sd = allF.std(axis=0) + 1e-8
    allx = np.concatenate([train_recs[k]["x"] for k in ids])
    xs = float(allx.std())
    print(f"input width {allF.shape[1]}")
    np.savez(f"{OUT_DIR}/meta.npz", mu=mu, sd=sd, xs=xs, bank=np.array(bank))

    train_items_all = []
    for k in ids:
        train_items_all.append({"F": (feats[k] - mu) / sd, "y": train_recs[k]["x"] / xs})
    test_items = [{"F": (test_feats[k] - mu) / sd} for k in test_ids]

    best_window = 1
    best_gap_window = 1
    improved = True
    results = {}

    if RUN_VALIDATION:
        tr_i = [i for i in range(len(ids)) if i not in shifted_val_idx]
        va_i = [i for i in range(len(ids)) if i in shifted_val_idx]
        tr_items = [train_items_all[i] for i in tr_i]
        va_items = [train_items_all[i] for i in va_i]
        tr_ids = [ids[i] for i in tr_i]
        va_ids = [ids[i] for i in va_i]
        print(f"shifted validation run: train {len(tr_items)} records, validation {len(va_items)} strongest records")
        p_val, curve = train(tr_items, va_items, EPOCHS, 0, xs)
        np.savez(f"{OUT_DIR}/p_val.npz", **p_val)
        print(f"saved validation model to {OUT_DIR}/p_val.npz")
        print(f"parameters: {count_parameters(p_val)}")
        print(f"final train RMSE (cm): {curve[-1][1]:.4f}")
        print(f"final shifted-validation RMSE (cm): {curve[-1][2]:.4f}   (previous version: {PREV_TOTAL})")
        results["shifted_val"] = curve[-1][2]
        plot_curve(curve, "shifted_val")

        win_scores = evaluate_windows(p_val, va_items, xs, SMOOTH_WINDOWS)
        for w in SMOOTH_WINDOWS:
            print(f"smoothing window {w}: val RMSE {win_scores[w]:.4f}")
        best_window = min(win_scores, key=win_scores.get)
        print(f"chosen smoothing window: {best_window}")
        gap_scores = evaluate_gap_windows(p_val, va_items, va_ids, train_recs, xs, best_window, GAP_WINDOWS)
        for w in GAP_WINDOWS:
            print(f"gap-only smoothing window {w}: val RMSE {gap_scores[w]:.4f}")
        best_gap_window = min(gap_scores, key=gap_scores.get)
        print(f"chosen gap smoothing window: {best_gap_window}")

        new = diagnostics(p_val, va_ids, va_items, train_recs, xs, "shifted_val", show_worst=True)
        gap_analysis(p_val, va_ids, va_items, train_recs, xs, bank, "shifted_val")
        diagnostics(p_val, tr_ids[:40], tr_items[:40], train_recs, xs, "train_subset", show_worst=False)

        new_total = curve[-1][2]
        checks = [("total RMSE", PREV_TOTAL, new_total),
                  ("quiet-gap RMSE", PREV_GAP, new["quiet"]),
                  ("main-burst RMSE", PREV_MAIN, new["main"])]
        print("comparison with the previous version (shifted validation, seed 0):")
        print(f"{'metric':<18}{'previous':>10}{'new':>10}{'change':>10}{'better':>9}")
        improved = True
        for name, prev, cur in checks:
            ok = cur < prev
            improved = improved and ok
            print(f"{name:<18}{prev:>10.3f}{cur:>10.3f}{cur - prev:>10.3f}{'yes' if ok else 'no':>9}")
        if improved:
            print("verdict: improved on all three, so the final ensemble will be trained")
        elif FORCE_FINAL:
            print("verdict: not improved on all three, but FORCE_FINAL is set, so the final ensemble will be trained")
        else:
            print("verdict: not improved on all three, so no final training and no new submission file; keep the previous submission")

    if RUN_RANDOM_HOLDOUT:
        tr_i = [i for i in range(len(ids)) if i not in random_val_idx]
        va_i = [i for i in range(len(ids)) if i in random_val_idx]
        tr_items = [train_items_all[i] for i in tr_i]
        va_items = [train_items_all[i] for i in va_i]
        va_ids = [ids[i] for i in va_i]
        print(f"random holdout run: train {len(tr_items)} records, validation {len(va_items)} random records")
        p_rand, curve_r = train(tr_items, va_items, EPOCHS, 0, xs)
        print(f"final train RMSE (cm): {curve_r[-1][1]:.4f}")
        print(f"final random-holdout RMSE (cm): {curve_r[-1][2]:.4f}")
        results["random_val"] = curve_r[-1][2]
        plot_curve(curve_r, "random_val")
        diagnostics(p_rand, va_ids, va_items, train_recs, xs, "random_val", show_worst=False)

    if results:
        print("validation summary:")
        for key, val in results.items():
            print(f"  {key}: {val:.4f} cm")

    if not (improved or FORCE_FINAL):
        return

    preds_sum = {k: 0.0 for k in test_ids}
    for seed in FINAL_SEEDS:
        print(f"final training on all {len(train_items_all)} records, seed {seed}")
        p_fin, _ = train(train_items_all, [], EPOCHS, seed, xs)
        for k, it in zip(test_ids, test_items):
            preds_sum[k] = preds_sum[k] + predict_scaled(p_fin, it["F"]) * xs
    predictions = {}
    for k in test_ids:
        avg = preds_sum[k] / len(FINAL_SEEDS)
        quiet = region_masks(test_recs[k]["ag"])[4]
        predictions[k] = gap_smooth(smooth(avg, best_window), quiet, best_gap_window)
    write_submission(predictions, OUT_PATH)


if __name__ == "__main__":
    main()