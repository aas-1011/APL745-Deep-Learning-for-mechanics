import os
import time
import csv
import platform
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from numpy.lib.stride_tricks import sliding_window_view

SEED = 745
QUICK = False
RUN_GRADCHECK = True
RUN_LOSO = True
RUN_ABLATIONS = True
RUN_FINAL = True

EPOCHS_MAIN = 40
EPOCHS_ABL = 12
N_FINAL_MODELS = 5
BATCH = 64
USE_TTA = True

if QUICK:
    EPOCHS_MAIN = 3
    EPOCHS_ABL = 2
    N_FINAL_MODELS = 2

CLASSES = ["no_defect", "porosity", "crack", "inclusion", "lack_of_fusion"]
OUT = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
T0 = time.time()

print("python", platform.python_version(), "| numpy", np.__version__, "| pandas", pd.__version__, "| matplotlib", matplotlib.__version__)
print("output dir:", os.path.abspath(OUT))


def find_file(name):
    roots = ["/kaggle/input", "/mnt/user-data/uploads", "."]
    for root in roots:
        if not os.path.isdir(root):
            continue
        hits = []
        for dp, dn, fn in os.walk(root):
            if name in fn:
                hits.append(os.path.join(dp, name))
        if hits:
            hits = sorted(hits, key=len)
            if len(hits) > 1:
                print("  note: several copies of", name, "found, using", hits[0])
            return hits[0]
    raise FileNotFoundError("could not find " + name + " under /kaggle/input or the working directory")


def load_all():
    p_train = find_file("train.npz")
    p_a = find_file("test_images_a.npz")
    p_b = find_file("test_images_b.npz")
    p_s = find_file("sample_submission.csv")
    print("train file     :", p_train)
    print("test part a    :", p_a)
    print("test part b    :", p_b)
    print("sample sub     :", p_s)
    tr = np.load(p_train, allow_pickle=True)
    labels = [str(s) for s in tr["labels"]]
    bad = sorted(set(labels) - set(CLASSES))
    assert not bad, "unknown labels in train: " + str(bad)
    y = np.array([CLASSES.index(s) for s in labels], dtype=np.int64)
    X = tr["images"].astype(np.float32) / 255.0
    parts, ids = [], []
    for p in (p_a, p_b):
        t = np.load(p)
        parts.append(t["images"].astype(np.float32) / 255.0)
        ids.append(t["ids"].astype(np.int64))
    Xt = np.concatenate(parts, 0)
    tid = np.concatenate(ids, 0)
    assert len(np.unique(tid)) == len(tid), "duplicate test ids"
    order = np.argsort(tid)
    Xt, tid = Xt[order], tid[order]
    sample = pd.read_csv(p_s)
    assert list(sample.columns) == ["id", "defect_class"], "unexpected sample_submission columns: " + str(list(sample.columns))
    assert len(sample) == len(tid) and set(sample["id"].astype(np.int64)) == set(tid.tolist()), "sample_submission ids do not match test ids"
    return X, y, Xt, tid, sample["id"].astype(np.int64).values


X_tr, y_tr, X_te, te_ids, sample_ids = load_all()
print("\ntrain images:", X_tr.shape, X_tr.dtype, "range", float(X_tr.min()), float(X_tr.max()))
print("test images :", X_te.shape, "ids", int(te_ids.min()), "to", int(te_ids.max()))
print("class counts:", {c: int((y_tr == i).sum()) for i, c in enumerate(CLASSES)})
print("exact duplicate train images:", len(X_tr) - len(np.unique(X_tr.reshape(len(X_tr), -1), axis=0)))


def gauss_kernel(sig):
    r = max(1, int(np.ceil(3 * sig)))
    t = np.arange(-r, r + 1)
    k = np.exp(-t.astype(np.float64) ** 2 / (2 * sig ** 2))
    return (k / k.sum()).astype(np.float32), r


def blur(x, sig):
    k, r = gauss_kernel(sig)
    H, W = x.shape[1], x.shape[2]
    p = np.pad(x, ((0, 0), (r, r), (0, 0)), mode="reflect")
    out = k[0] * p[:, 0:H, :]
    for i in range(1, len(k)):
        out = out + k[i] * p[:, i:i + H, :]
    p = np.pad(out, ((0, 0), (0, 0), (r, r)), mode="reflect")
    out2 = k[0] * p[:, :, 0:W]
    for i in range(1, len(k)):
        out2 = out2 + k[i] * p[:, :, i:i + W]
    return out2.astype(np.float32)


def rscale(a):
    med = np.median(a, axis=(1, 2), keepdims=True)
    mad = np.median(np.abs(a - med), axis=(1, 2), keepdims=True)
    return med, 1.4826 * mad + 1e-3


ALL_CHANNELS = ["raw", "res", "snr", "dog", "prof", "xc"]


def make_channels(x, chans):
    N, H, W = x.shape
    out = []
    prof = np.median(x, axis=1)
    res = x - prof[:, None, :]
    rmed, rsc = rscale(res)
    resz = np.clip((res - rmed) / rsc, -8, 8)
    for c in chans:
        if c == "raw":
            m, s = rscale(x)
            out.append(np.clip((x - m) / s, -8, 8))
        elif c == "res":
            out.append(resz)
        elif c == "snr":
            g = blur(resz, 1.5)
            m, s = rscale(g)
            out.append(np.clip((g - m) / s, -10, 10))
        elif c == "dog":
            d = blur(x, 1.0) - blur(x, 3.0)
            m, s = rscale(d)
            out.append(np.clip((d - m) / s, -8, 8))
        elif c == "prof":
            pc = prof - np.median(prof, axis=1, keepdims=True)
            pc = pc / (np.abs(pc).max(axis=1, keepdims=True) + 1e-3)
            out.append(np.broadcast_to(pc[:, None, :], (N, H, W)))
        elif c == "xc":
            xc = (np.arange(W, dtype=np.float32) - (W - 1) / 2) / (W / 2)
            out.append(np.broadcast_to(xc[None, None, :], (N, H, W)))
        else:
            raise ValueError(c)
    return np.stack(out, axis=-1).astype(np.float32)


def augment(x, rng, a):
    N, H, W = x.shape
    x = x.copy()
    if a.get("gamma", False):
        g = np.exp(rng.uniform(-0.3, 0.3, N)).astype(np.float32)
        x = np.clip(x, 0, 1) ** g[:, None, None]
    if a.get("affine", False):
        c = rng.uniform(0.7, 1.3, N).astype(np.float32)
        b = rng.uniform(-0.08, 0.08, N).astype(np.float32)
        x = np.clip((x - 0.5) * c[:, None, None] + 0.5 + b[:, None, None], 0, 1)
    if a.get("blur", False):
        sel = rng.random(N) < 0.3
        sg = rng.choice([0.6, 0.9, 1.2], N)
        for s in (0.6, 0.9, 1.2):
            m = sel & (sg == s)
            if m.any():
                x[m] = blur(x[m], s)
    if a.get("noise", False):
        sd = (rng.uniform(0, 0.04, N) * (rng.random(N) < 0.5)).astype(np.float32)
        x = x + rng.standard_normal(x.shape).astype(np.float32) * sd[:, None, None]
        x = np.clip(x, 0, 1)
    if a.get("flip", False):
        f1 = rng.random(N) < 0.5
        x[f1] = x[f1][:, :, ::-1]
        f2 = rng.random(N) < 0.5
        x[f2] = x[f2][:, ::-1, :]
    S = a.get("shift", 0)
    if S:
        xp = np.pad(x, ((0, 0), (S, S), (S, S)), mode="reflect")
        dy = rng.integers(0, 2 * S + 1, N)
        dx = rng.integers(0, 2 * S + 1, N)
        o = np.empty_like(x)
        for i in range(N):
            o[i] = xp[i, dy[i]:dy[i] + H, dx[i]:dx[i] + W]
        x = o
    return x.astype(np.float32)


def stress_transform(x, seed=123):
    rng = np.random.default_rng(seed)
    z = blur(x, 0.8)
    z = np.clip((z - 0.5) * 0.8 + 0.5 + 0.04, 0, 1)
    z = z + rng.standard_normal(z.shape).astype(np.float32) * 0.02
    return np.clip(z, 0, 1).astype(np.float32)


class Conv2D:
    def __init__(self, cin, cout, k, rng, dtype=np.float32):
        self.k = k
        self.p = k // 2
        self.W = (rng.standard_normal((cout, cin * k * k)) * np.sqrt(2.0 / (cin * k * k))).astype(dtype)
        self.b = np.zeros(cout, dtype=dtype)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self.need_dx = True

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]

    def forward(self, x, train=True):
        N, H, W, C = x.shape
        k, p = self.k, self.p
        xp = np.pad(x, ((0, 0), (p, p), (p, p), (0, 0)))
        win = sliding_window_view(xp, (k, k), axis=(1, 2))
        self.cols = win.reshape(N * H * W, C * k * k)
        self.shape = (N, H, W, C)
        out = self.cols @ self.W.T + self.b
        return out.reshape(N, H, W, -1)

    def backward(self, dout):
        N, H, W, C = self.shape
        k, p = self.k, self.p
        dm = np.ascontiguousarray(dout.reshape(N * H * W, -1))
        self.dW[...] = dm.T @ self.cols
        self.db[...] = dm.sum(0)
        if not self.need_dx:
            return None
        dcols = (dm @ self.W).reshape(N, H, W, C, k, k)
        dxp = np.zeros((N, H + 2 * p, W + 2 * p, C), dtype=dm.dtype)
        for i in range(k):
            for j in range(k):
                dxp[:, i:i + H, j:j + W, :] += dcols[:, :, :, :, i, j]
        return dxp[:, p:p + H, p:p + W, :]


class ReLU:
    def forward(self, x, train=True):
        self.mask = x > 0
        return x * self.mask

    def backward(self, d):
        return d * self.mask


class MaxPool2:
    def forward(self, x, train=True):
        N, H, W, C = x.shape
        self.shape = x.shape
        xr = x.reshape(N, H // 2, 2, W // 2, 2, C).transpose(0, 1, 3, 5, 2, 4).reshape(N, H // 2, W // 2, C, 4)
        self.idx = xr.argmax(-1)
        return np.take_along_axis(xr, self.idx[..., None], -1)[..., 0]

    def backward(self, d):
        N, H, W, C = self.shape
        dxr = np.zeros((N, H // 2, W // 2, C, 4), dtype=d.dtype)
        np.put_along_axis(dxr, self.idx[..., None], d[..., None], -1)
        dxr = dxr.reshape(N, H // 2, W // 2, C, 2, 2).transpose(0, 1, 4, 2, 5, 3)
        return dxr.reshape(N, H, W, C)


class GlobalPool:
    def forward(self, x, train=True):
        N, H, W, C = x.shape
        self.shape = x.shape
        f = x.reshape(N, H * W, C)
        self.idx = f.argmax(1)
        mx = np.take_along_axis(f, self.idx[:, None, :], 1)[:, 0, :]
        return np.concatenate([f.mean(1), mx], axis=1)

    def backward(self, d):
        N, H, W, C = self.shape
        HW = H * W
        df = np.broadcast_to((d[:, :C] / HW)[:, None, :], (N, HW, C)).copy()
        tmp = np.zeros((N, HW, C), dtype=d.dtype)
        np.put_along_axis(tmp, self.idx[:, None, :], d[:, C:][:, None, :], 1)
        return (df + tmp).reshape(N, H, W, C)


class Dropout:
    def __init__(self, p, rng):
        self.p = p
        self.rng = rng
        self.mask = None
        self.fixed = False

    def forward(self, x, train=True):
        if (not train) or self.p <= 0:
            self.mask = None
            return x
        if (not self.fixed) or self.mask is None or self.mask.shape != x.shape:
            self.mask = ((self.rng.random(x.shape) >= self.p) / (1.0 - self.p)).astype(x.dtype)
        return x * self.mask

    def backward(self, d):
        return d if self.mask is None else d * self.mask


class Dense:
    def __init__(self, cin, cout, rng, dtype=np.float32, gain=1.0):
        self.W = (rng.standard_normal((cin, cout)) * np.sqrt(2.0 / cin) * gain).astype(dtype)
        self.b = np.zeros(cout, dtype=dtype)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)

    def params(self):
        return [self.W, self.b]

    def grads(self):
        return [self.dW, self.db]

    def forward(self, x, train=True):
        self.x = x
        return x @ self.W + self.b

    def backward(self, d):
        self.dW[...] = self.x.T @ d
        self.db[...] = d.sum(0)
        return d @ self.W.T


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ce_loss_grad(logits, y, smooth=0.0):
    N, K = logits.shape
    p = softmax(logits)
    t = np.full((N, K), smooth / K, dtype=p.dtype)
    t[np.arange(N), y] += 1.0 - smooth
    loss = -(t * np.log(p + 1e-12)).sum() / N
    return float(loss), (p - t) / N


class Net:
    def __init__(self, cin, widths=(24, 48, 64), pools=(True, True, False), hidden=64, p_conv=0.1, p_dense=0.4, rng=None, dtype=np.float32, k=3):
        rng = rng if rng is not None else np.random.default_rng(0)
        self.layers = []
        c = cin
        first = True
        for w, pl in zip(widths, pools):
            conv = Conv2D(c, w, k, rng, dtype)
            if first:
                conv.need_dx = False
                first = False
            self.layers += [conv, ReLU()]
            if pl:
                self.layers.append(MaxPool2())
            if p_conv > 0:
                self.layers.append(Dropout(p_conv, rng))
            c = w
        self.layers += [GlobalPool(), Dropout(p_dense, rng), Dense(2 * c, hidden, rng, dtype), ReLU(), Dropout(p_dense * 0.5, rng), Dense(hidden, len(CLASSES), rng, dtype, 0.1)]
        self.cin = cin

    def forward(self, x, train=True):
        for l in self.layers:
            x = l.forward(x, train)
        return x

    def backward(self, d):
        for l in reversed(self.layers):
            d = l.backward(d)
        return d

    def params(self):
        return [p for l in self.layers if hasattr(l, "params") for p in l.params()]

    def grads(self):
        return [g for l in self.layers if hasattr(l, "grads") for g in l.grads()]

    def n_params(self):
        return int(sum(p.size for p in self.params()))

    def describe(self):
        rows = []
        for l in self.layers:
            n = sum(p.size for p in l.params()) if hasattr(l, "params") else 0
            extra = ""
            if isinstance(l, Dropout):
                extra = "p=%.2f" % l.p
            if isinstance(l, Conv2D):
                extra = "%dx%d, %d->%d" % (l.k, l.k, l.W.shape[1] // (l.k * l.k), l.W.shape[0])
            if isinstance(l, Dense):
                extra = "%d->%d" % l.W.shape
            rows.append((type(l).__name__, extra, n))
        return rows


class AdamW:
    def __init__(self, params, wd=0.02, b1=0.9, b2=0.999, eps=1e-8):
        self.params = params
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0
        self.wd, self.b1, self.b2, self.eps = wd, b1, b2, eps

    def step(self, grads, lr):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for p, g, m, v in zip(self.params, grads, self.m, self.v):
            m *= self.b1
            m += (1 - self.b1) * g
            v *= self.b2
            v += (1 - self.b2) * g * g
            if self.wd > 0 and p.ndim >= 2:
                p -= lr * self.wd * p
            p -= lr * (m / c1) / (np.sqrt(v / c2) + self.eps)


def check_gradient(f, params, analytic_grads, eps=1e-5, n_checks=25, seed=0):
    rng = np.random.default_rng(seed)
    worst = 0.0
    for p, g in zip(params, analytic_grads):
        flat_p = p.flat
        flat_g = np.asarray(g).reshape(-1)
        n = p.size
        for _ in range(min(n_checks, n)):
            k = int(rng.integers(0, n))
            old = flat_p[k]
            flat_p[k] = old + eps
            lp = f()
            flat_p[k] = old - eps
            lm = f()
            flat_p[k] = old
            num = (lp - lm) / (2 * eps)
            ana = flat_g[k]
            rel = abs(num - ana) / max(abs(num) + abs(ana), 1e-12)
            worst = max(worst, rel)
    return worst


def run_gradient_checks():
    rng = np.random.default_rng(1)
    rows = []

    def layer_check(name, layer, x, has_params):
        out = layer.forward(x, True)
        R = rng.standard_normal(out.shape)
        f = lambda: float(np.sum(layer.forward(x, True) * R))
        layer.forward(x, True)
        dx = layer.backward(R)
        ps, gs = [x], [dx]
        if has_params:
            ps = layer.params() + ps
            gs = layer.grads() + gs
        rows.append((name, check_gradient(f, ps, gs)))

    xc = rng.standard_normal((3, 8, 8, 3))
    layer_check("Conv2D 3x3 (W, b, input)", Conv2D(3, 5, 3, rng, np.float64), xc, True)
    layer_check("Conv2D 5x5 (W, b, input)", Conv2D(3, 4, 5, rng, np.float64), xc, True)
    layer_check("ReLU (input)", ReLU(), rng.standard_normal((3, 6, 6, 4)), False)
    layer_check("MaxPool 2x2 (input)", MaxPool2(), rng.standard_normal((3, 8, 8, 4)), False)
    layer_check("GlobalAvg+Max pool (input)", GlobalPool(), rng.standard_normal((3, 5, 5, 4)), False)
    dl = Dropout(0.4, rng)
    xd = rng.standard_normal((4, 20))
    dl.forward(xd, True)
    dl.fixed = True
    layer_check("Dropout, mask fixed (input)", dl, xd, False)
    layer_check("Dense (W, b, input)", Dense(7, 5, rng, np.float64), rng.standard_normal((4, 7)), True)

    z = rng.standard_normal((6, 5))
    yy = rng.integers(0, 5, 6)
    for sm in (0.0, 0.1):
        f = lambda: ce_loss_grad(z, yy, sm)[0]
        rows.append(("Softmax-CE smooth=%.1f (logits)" % sm, check_gradient(f, [z], [ce_loss_grad(z, yy, sm)[1]])))

    net = Net(3, widths=(4, 6), pools=(True, False), hidden=8, p_conv=0.2, p_dense=0.4, rng=rng, dtype=np.float64)
    xb = rng.standard_normal((4, 8, 8, 3))
    yb = rng.integers(0, 5, 4)
    net.forward(xb, True)
    for l in net.layers:
        if isinstance(l, Dropout):
            l.fixed = True
    f = lambda: ce_loss_grad(net.forward(xb, True), yb, 0.1)[0]
    loss, d = ce_loss_grad(net.forward(xb, True), yb, 0.1)
    net.backward(d)
    rows.append(("Whole network, end to end (all params)", check_gradient(f, net.params(), net.grads(), n_checks=40)))

    print("\n%-44s %-14s %s" % ("backward pass checked", "rel. error", "verdict"))
    for n, e in rows:
        print("%-44s %-14.3e %s" % (n, e, "PASS" if e < 1e-4 else "FAIL"))
    assert all(e < 1e-3 for _, e in rows), "gradient check failed"
    return rows


DEFAULT_CFG = dict(
    chans=["raw", "res", "snr", "prof", "xc"],
    widths=(24, 48, 64),
    pools=(True, True, False),
    hidden=64,
    p_conv=0.1,
    p_dense=0.4,
    lr=2e-3,
    wd=0.02,
    smooth=0.1,
    batch=BATCH,
    aug=dict(gamma=True, affine=True, blur=True, noise=True, flip=True, shift=4),
)


def predict_logits(net, Xc, bs=128):
    outs = []
    for i in range(0, len(Xc), bs):
        outs.append(net.forward(Xc[i:i + bs], False))
    return np.concatenate(outs, 0)


def predict_proba_raw(net, Xraw, chans, tta=False, chunk=1000):
    flips = [(False, False)]
    if tta:
        flips += [(True, False), (False, True), (True, True)]
    probs = np.zeros((len(Xraw), len(CLASSES)), dtype=np.float64)
    for i in range(0, len(Xraw), chunk):
        xr = Xraw[i:i + chunk]
        for fh, fv in flips:
            z = xr
            if fh:
                z = z[:, :, ::-1]
            if fv:
                z = z[:, ::-1, :]
            z = np.ascontiguousarray(z)
            probs[i:i + chunk] += softmax(predict_logits(net, make_channels(z, chans)))
    return probs / len(flips)


def train_model(Xraw, y, cfg, seed, epochs, evals=None, verbose=True, tag=""):
    rng_init = np.random.default_rng(seed)
    rng_aug = np.random.default_rng(seed + 1)
    rng_perm = np.random.default_rng(seed + 2)
    rng_drop = np.random.default_rng(seed + 3)
    chans = cfg["chans"]
    net = Net(len(chans), cfg["widths"], cfg["pools"], cfg["hidden"], cfg["p_conv"], cfg["p_dense"], rng_init)
    for l in net.layers:
        if isinstance(l, Dropout):
            l.rng = rng_drop
    opt = AdamW(net.params(), wd=cfg["wd"])
    N = len(Xraw)
    bs = cfg["batch"]
    steps_per_epoch = int(np.ceil(N / bs))
    total = epochs * steps_per_epoch
    warm = min(100, total // 5 + 1)
    sub = rng_perm.choice(N, min(800, N), replace=False)
    Xsub = make_channels(Xraw[sub], chans)
    ysub = y[sub]
    evals = evals or {}
    evc = {k: (make_channels(v[0], chans), v[1]) for k, v in evals.items()}
    hist = dict(loss=[], train_batch_acc=[], train_clean_acc=[], lr=[], time=[])
    for k in evals:
        hist["val_" + k] = []
    step = 0
    aug = cfg["aug"]
    use_aug = bool(aug) and any(bool(v) for v in aug.values())
    for ep in range(epochs):
        t1 = time.time()
        Xa = augment(Xraw, rng_aug, aug) if use_aug else Xraw
        Xc = make_channels(Xa, chans)
        perm = rng_perm.permutation(N)
        tl, tc = 0.0, 0
        for i in range(0, N, bs):
            b = perm[i:i + bs]
            lr = cfg["lr"] * (min(1.0, (step + 1) / warm)) * 0.5 * (1 + np.cos(np.pi * step / total))
            logits = net.forward(Xc[b], True)
            loss, d = ce_loss_grad(logits, y[b], cfg["smooth"])
            net.backward(d)
            opt.step(net.grads(), lr)
            tl += loss * len(b)
            tc += int((logits.argmax(1) == y[b]).sum())
            step += 1
        hist["loss"].append(tl / N)
        hist["train_batch_acc"].append(tc / N)
        hist["train_clean_acc"].append(float((predict_logits(net, Xsub).argmax(1) == ysub).mean()))
        hist["lr"].append(lr)
        msg = "%s ep %2d/%d loss %.4f train(aug,drop) %.3f train(clean) %.3f" % (tag, ep + 1, epochs, hist["loss"][-1], hist["train_batch_acc"][-1], hist["train_clean_acc"][-1])
        for k, (xc_, yv) in evc.items():
            a = float((predict_logits(net, xc_).argmax(1) == yv).mean())
            hist["val_" + k].append(a)
            msg += " val_%s %.3f" % (k, a)
        hist["time"].append(time.time() - t1)
        if verbose:
            print(msg + " lr %.1e %.1fs" % (lr, hist["time"][-1]))
    return net, hist


def kmeans(F, k, seed, n_init=10, iters=100):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        C = F[rng.choice(len(F), k, replace=False)].copy()
        for _ in range(iters):
            d = ((F[:, None, :] - C[None]) ** 2).sum(2)
            lab = d.argmin(1)
            Cn = np.array([F[lab == j].mean(0) if (lab == j).any() else C[j] for j in range(k)])
            if np.allclose(Cn, C):
                break
            C = Cn
        d = ((F[:, None, :] - C[None]) ** 2).sum(2)
        inertia = d.min(1).sum()
        if best is None or inertia < best[0]:
            best = (inertia, d.argmin(1), C)
    order = np.argsort(best[2][:, 0])
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return remap[best[1]], best[2][order]


def image_stats(X):
    f = X.reshape(len(X), -1)
    mean = f.mean(1)
    grain = np.abs(np.diff(X, axis=2)).mean((1, 2))
    return mean, grain


print("\n================ EXPLORATORY DATA ANALYSIS ================")
mu_tr, gr_tr = image_stats(X_tr)
mu_te, gr_te = image_stats(X_te)
shop_id, shop_centres = kmeans(mu_tr[:, None].astype(np.float64), 3, SEED)
print("shop clusters by mean brightness (sizes):", np.bincount(shop_id), "centres:", np.round(shop_centres[:, 0], 3))
tab = pd.crosstab(pd.Series(shop_id, name="shop"), pd.Series([CLASSES[i] for i in y_tr], name="class"))[CLASSES]
print("\nclass counts per inferred shop:")
print(tab)
print("\nclass share within each shop:")
print((tab.div(tab.sum(axis=1), axis=0)).round(3))
print("\nper-shop grain (mean abs horizontal diff): ", [round(float(gr_tr[shop_id == s].mean()), 4) for s in range(3)])
dist_tr = np.abs(mu_tr[:, None] - shop_centres[None, :, 0]).min(1)
dist_te = np.abs(mu_te[:, None] - shop_centres[None, :, 0]).min(1)
print("distance to nearest shop brightness centre: train mean %.4f, 95th pct %.4f | test mean %.4f, 95th pct %.4f" % (dist_tr.mean(), np.percentile(dist_tr, 95), dist_te.mean(), np.percentile(dist_te, 95)))
print("fraction of test films farther from every shop centre than 95%% of train films: %.3f" % (dist_te > np.percentile(dist_tr, 95)).mean())
print("test grain: mean %.4f, std %.4f, [5%%,95%%] = [%.4f, %.4f] | train grain: mean %.4f, std %.4f, [5%%,95%%] = [%.4f, %.4f]" % (gr_te.mean(), gr_te.std(), *np.percentile(gr_te, [5, 95]), gr_tr.mean(), gr_tr.std(), *np.percentile(gr_tr, [5, 95])))
vert = lambda A: float((A.mean(1).std(1) > A.mean(2).std(1)).mean())
print("fraction of films with a vertical bead (train, test): %.3f, %.3f" % (vert(X_tr), vert(X_te)))

fig, ax = plt.subplots(5, 8, figsize=(16, 10.5))
rg = np.random.default_rng(SEED)
for i, c in enumerate(CLASSES):
    idx = rg.choice(np.where(y_tr == i)[0], 8, replace=False)
    for j, k in enumerate(idx):
        ax[i, j].imshow(X_tr[k], cmap="gray", vmin=0, vmax=1)
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
        if j == 0:
            ax[i, j].set_ylabel(c, fontsize=10)
        ax[i, j].set_title("shop %d" % shop_id[k], fontsize=8)
plt.suptitle("Random training films per class")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_samples.png"), dpi=100)
plt.show()

fig, ax = plt.subplots(1, 4, figsize=(20, 4))
bins = np.linspace(min(mu_tr.min(), mu_te.min()), max(mu_tr.max(), mu_te.max()), 50)
for s in range(3):
    ax[0].hist(mu_tr[shop_id == s], bins=bins, alpha=0.6, label="train shop %d" % s)
ax[0].hist(mu_te, bins=bins, histtype="step", color="k", lw=2, label="test")
ax[0].set_title("mean brightness")
ax[0].legend()
gb = np.linspace(min(gr_tr.min(), gr_te.min()), max(gr_tr.max(), gr_te.max()), 50)
ax[1].hist(gr_tr, bins=gb, alpha=0.6, label="train")
ax[1].hist(gr_te, bins=gb, alpha=0.6, label="test")
ax[1].set_title("film grain")
ax[1].legend()
for s in range(3):
    ax[2].scatter(mu_tr[shop_id == s], gr_tr[shop_id == s], s=3, label="shop %d" % s)
ax[2].scatter(mu_te[::4], gr_te[::4], s=3, c="k", alpha=0.3, label="test")
ax[2].set_xlabel("mean brightness")
ax[2].set_ylabel("grain")
ax[2].set_title("brightness vs grain")
ax[2].legend(markerscale=4)
w = 0.2
for s in range(3):
    ax[3].bar(np.arange(5) + (s - 1) * w, tab.loc[s].values / tab.loc[s].sum(), width=w, label="shop %d" % s)
ax[3].set_xticks(np.arange(5))
ax[3].set_xticklabels(CLASSES, rotation=20)
ax[3].set_title("class share per shop (shortcut risk)")
ax[3].legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_shift.png"), dpi=100)
plt.show()

ex_idx = [int(np.where(y_tr == c)[0][3]) for c in range(5)]
Xe = X_tr[ex_idx]
Ce = make_channels(Xe, ALL_CHANNELS)
fig, ax = plt.subplots(5, len(ALL_CHANNELS), figsize=(2.6 * len(ALL_CHANNELS), 13))
for i in range(5):
    for j, c in enumerate(ALL_CHANNELS):
        ax[i, j].imshow(Ce[i, :, :, j], cmap="gray")
        ax[i, j].set_xticks([])
        ax[i, j].set_yticks([])
        if i == 0:
            ax[i, j].set_title(c)
    ax[i, 0].set_ylabel(CLASSES[i])
plt.suptitle("Input channels (one film per class)")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_channels.png"), dpi=100)
plt.show()

fig, ax = plt.subplots(3, 8, figsize=(16, 6.5))
base = X_tr[ex_idx[1]][None].repeat(8, 0)
rga = np.random.default_rng(5)
augd = augment(base, rga, DEFAULT_CFG["aug"])
for j in range(8):
    ax[0, j].imshow(base[j], cmap="gray", vmin=0, vmax=1)
    ax[1, j].imshow(augd[j], cmap="gray", vmin=0, vmax=1)
    ax[2, j].imshow(stress_transform(base[j:j + 1], 100 + j)[0], cmap="gray", vmin=0, vmax=1)
    for r in range(3):
        ax[r, j].axis("off")
ax[0, 0].set_title("original", loc="left")
ax[1, 0].set_title("augmented", loc="left")
ax[2, 0].set_title("stress validation transform", loc="left")
plt.tight_layout()
plt.savefig(os.path.join(OUT, "fig_augmentation.png"), dpi=100)
plt.show()

if RUN_GRADCHECK:
    print("\n================ GRADIENT CHECKS (float64, central differences) ================")
    gc_rows = run_gradient_checks()

net_demo = Net(len(DEFAULT_CFG["chans"]), DEFAULT_CFG["widths"], DEFAULT_CFG["pools"], DEFAULT_CFG["hidden"], DEFAULT_CFG["p_conv"], DEFAULT_CFG["p_dense"], np.random.default_rng(0))
print("\n================ ARCHITECTURE ================")
print("input channels:", DEFAULT_CFG["chans"], "-> tensor (N, 48, 48, %d)" % len(DEFAULT_CFG["chans"]))
for i, (n, e, p) in enumerate(net_demo.describe()):
    print("%2d  %-12s %-14s params %6d" % (i, n, e, p))
print("TOTAL trainable parameters:", net_demo.n_params())
print("augmentation parameters:", DEFAULT_CFG["aug"], "| optimiser AdamW lr %.0e wd %.3f label smoothing %.2f batch %d" % (DEFAULT_CFG["lr"], DEFAULT_CFG["wd"], DEFAULT_CFG["smooth"], DEFAULT_CFG["batch"]))

if QUICK:
    keep = np.random.default_rng(0).choice(len(X_tr), 900, replace=False)
    X_tr, y_tr, shop_id = X_tr[keep], y_tr[keep], shop_id[keep]
    print("QUICK mode: using", len(X_tr), "training films")


def confusion(y, p):
    M = np.zeros((5, 5))
    for a, b in zip(y, p):
        M[a, b] += 1
    return M


def balanced_acc(y, p):
    M = confusion(y, p)
    return float(np.mean(np.diag(M) / np.maximum(M.sum(1), 1)))


def loso(cfg, epochs, verbose=True, tag="", seed=SEED):
    res = []
    for s in range(3):
        trm = shop_id != s
        vam = shop_id == s
        Xv = X_tr[vam]
        yv = y_tr[vam]
        Xs = stress_transform(Xv, 123 + s)
        net, h = train_model(X_tr[trm], y_tr[trm], cfg, seed + 10 * s, epochs, evals=dict(clean=(Xv, yv), stress=(Xs, yv)), verbose=verbose, tag="%s[hold shop %d]" % (tag, s))
        pc = predict_proba_raw(net, Xv, cfg["chans"], USE_TTA)
        ps = predict_proba_raw(net, Xs, cfg["chans"], USE_TTA)
        res.append(dict(shop=s, hist=h, acc_clean=float((pc.argmax(1) == yv).mean()), acc_stress=float((ps.argmax(1) == yv).mean()), bal_clean=balanced_acc(yv, pc.argmax(1)), bal_stress=balanced_acc(yv, ps.argmax(1)), yv=yv, pred=pc.argmax(1), n_train=int(trm.sum()), n_val=int(vam.sum()), params=net.n_params(), train_acc=float((predict_proba_raw(net, X_tr[trm][:1000], cfg["chans"], False).argmax(1) == y_tr[trm][:1000]).mean())))
        print("  -> shop %d held out: clean %.4f (balanced %.4f) | stress %.4f (balanced %.4f) | train acc %.4f | trained on %d, validated on %d" % (s, res[-1]["acc_clean"], res[-1]["bal_clean"], res[-1]["acc_stress"], res[-1]["bal_stress"], res[-1]["train_acc"], res[-1]["n_train"], res[-1]["n_val"]))
    return res


def plot_loso(res, title, fname):
    fig, ax = plt.subplots(1, 3, figsize=(18, 4.5))
    for r in res:
        h = r["hist"]
        e = np.arange(1, len(h["loss"]) + 1)
        ax[0].plot(e, h["loss"], label="shop %d" % r["shop"])
        ax[1].plot(e, h["train_clean_acc"], "--", label="train clean, hold %d" % r["shop"])
        ax[1].plot(e, h["val_clean"], label="val clean, hold %d" % r["shop"])
        ax[2].plot(e, h["val_stress"], label="val stress, hold %d" % r["shop"])
    ax[0].set_title("training loss (augmented, dropout on)")
    ax[1].set_title("accuracy: train (clean) vs held-out shop")
    ax[2].set_title("held-out shop under stress transform")
    for a in ax:
        a.set_xlabel("epoch")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    ax[1].set_ylim(0.2, 1.0)
    ax[2].set_ylim(0.2, 1.0)
    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, fname), dpi=100)
    plt.show()


loso_main = None
if RUN_LOSO:
    print("\n================ LEAVE-ONE-SHOP-OUT VALIDATION (main configuration) ================")
    t1 = time.time()
    loso_main = loso(DEFAULT_CFG, EPOCHS_MAIN, True, "main")
    print("\nLOSO summary: clean mean %.4f (min %.4f) | balanced clean mean %.4f | stress mean %.4f (min %.4f) | balanced stress mean %.4f | %.1f min" % (np.mean([r["acc_clean"] for r in loso_main]), np.min([r["acc_clean"] for r in loso_main]), np.mean([r["bal_clean"] for r in loso_main]), np.mean([r["acc_stress"] for r in loso_main]), np.min([r["acc_stress"] for r in loso_main]), np.mean([r["bal_stress"] for r in loso_main]), (time.time() - t1) / 60))
    print("parameters:", loso_main[0]["params"])
    plot_loso(loso_main, "Main configuration, leave-one-shop-out", "fig_loso_curves.png")
    yy = np.concatenate([r["yv"] for r in loso_main])
    pp = np.concatenate([r["pred"] for r in loso_main])
    M = confusion(yy, pp)
    Mn = M / M.sum(1, keepdims=True)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5.5))
    for a, Z, t in ((ax[0], M, "counts"), (ax[1], Mn, "row-normalised")):
        im = a.imshow(Z, cmap="Blues")
        a.set_xticks(range(5))
        a.set_yticks(range(5))
        a.set_xticklabels(CLASSES, rotation=30)
        a.set_yticklabels(CLASSES)
        a.set_xlabel("predicted")
        a.set_ylabel("true")
        a.set_title("confusion matrix, held-out shops pooled (%s)" % t)
        for i in range(5):
            for j in range(5):
                a.text(j, i, ("%d" % Z[i, j]) if t == "counts" else ("%.2f" % Z[i, j]), ha="center", va="center", color="white" if Z[i, j] > Z.max() * 0.55 else "black")
        plt.colorbar(im, ax=a)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_confusion.png"), dpi=100)
    plt.show()
    print("per-class recall on held-out shops:", {CLASSES[i]: round(float(Mn[i, i]), 3) for i in range(5)})
    print("overall pooled held-out accuracy: %.4f" % (np.trace(M) / M.sum()))

abl_table = None
if RUN_ABLATIONS:
    print("\n================ ABLATIONS (one change at a time, leave-one-shop-out, %d epochs) ================" % EPOCHS_ABL)

    def variant(**kw):
        c = dict(DEFAULT_CFG)
        c["aug"] = dict(DEFAULT_CFG["aug"])
        for k, v in kw.items():
            if k == "aug_off":
                for a in v:
                    c["aug"][a] = False if a != "shift" else 0
            else:
                c[k] = v
        return c

    variants = [
        ("full model (reference)", variant()),
        ("input: raw pixels only", variant(chans=["raw"])),
        ("input: raw + residual", variant(chans=["raw", "res"])),
        ("input: no profile/coord channels", variant(chans=["raw", "res", "snr"])),
        ("no augmentation", variant(aug={})),
        ("no blur/noise augmentation", variant(aug_off=["blur", "noise"])),
        ("no brightness/gamma augmentation", variant(aug_off=["gamma", "affine"])),
        ("no shift/flip augmentation", variant(aug_off=["flip", "shift"])),
        ("no dropout", variant(p_conv=0.0, p_dense=0.0)),
        ("stronger dropout (0.2 / 0.6)", variant(p_conv=0.2, p_dense=0.6)),
        ("no weight decay", variant(wd=0.0)),
        ("no label smoothing", variant(smooth=0.0)),
        ("smaller net (16,32,48)", variant(widths=(16, 32, 48))),
        ("wider net (32,64,96)", variant(widths=(32, 64, 96))),
    ]
    if QUICK:
        variants = variants[:3]
    rows = []
    for name, cfg in variants:
        t1 = time.time()
        r = loso(cfg, EPOCHS_ABL, False, name[:12])
        rows.append(dict(variant=name, clean_mean=np.mean([x["acc_clean"] for x in r]), clean_min=np.min([x["acc_clean"] for x in r]), bal_mean=np.mean([x["bal_clean"] for x in r]), stress_mean=np.mean([x["acc_stress"] for x in r]), stress_min=np.min([x["acc_stress"] for x in r]), train_acc=np.mean([x["train_acc"] for x in r]), params=r[0]["params"], minutes=(time.time() - t1) / 60))
        print("%-38s clean %.4f (min %.4f) | bal %.4f | stress %.4f (min %.4f) | train %.4f | params %6d | %.1f min" % (name, rows[-1]["clean_mean"], rows[-1]["clean_min"], rows[-1]["bal_mean"], rows[-1]["stress_mean"], rows[-1]["stress_min"], rows[-1]["train_acc"], rows[-1]["params"], rows[-1]["minutes"]))
    abl_table = pd.DataFrame(rows)
    ref = abl_table.loc[0, "clean_mean"]
    abl_table["delta_vs_full"] = abl_table["clean_mean"] - ref
    print("\n", abl_table.round(4).to_string(index=False))
    abl_table.to_csv(os.path.join(OUT, "ablation_table.csv"), index=False)
    fig, ax = plt.subplots(1, 1, figsize=(12, 6))
    yp = np.arange(len(abl_table))
    ax.barh(yp - 0.2, abl_table["clean_mean"], height=0.4, label="held-out shop, clean (mean)")
    ax.barh(yp + 0.2, abl_table["stress_mean"], height=0.4, label="held-out shop, stress (mean)")
    ax.set_yticks(yp)
    ax.set_yticklabels(abl_table["variant"])
    ax.invert_yaxis()
    ax.set_xlim(max(0.2, abl_table[["clean_mean", "stress_mean"]].min().min() - 0.05), 1.0)
    ax.axvline(ref, color="k", ls="--", lw=1)
    ax.set_xlabel("accuracy")
    ax.set_title("Ablations (%d epochs, leave-one-shop-out)" % EPOCHS_ABL)
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_ablation.png"), dpi=100)
    plt.show()
    best_name = abl_table.sort_values(["stress_mean", "clean_mean"], ascending=False).iloc[0]["variant"]
    print("best variant by stress accuracy:", best_name)


def write_submission_csv(path, ids_sorted, pred, sample_order_ids):
    pos = {int(i): k for k, i in enumerate(ids_sorted)}
    ordered = [CLASSES[int(pred[pos[int(i)]])] for i in sample_order_ids]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "defect_class"])
        for i, p in zip(sample_order_ids, ordered):
            w.writerow([int(i), p])
    chk = pd.read_csv(path)
    assert list(chk.columns) == ["id", "defect_class"]
    assert len(chk) == len(sample_order_ids) == 6000
    assert chk["defect_class"].isin(CLASSES).all()
    assert chk["id"].is_unique and set(chk["id"]) == set(int(i) for i in ids_sorted)
    assert (chk["id"].values == np.asarray(sample_order_ids)).all()
    print("wrote %s (%d rows) and verified: columns, ids, labels, order match sample_submission" % (path, len(chk)))


if RUN_FINAL:
    print("\n================ FINAL ENSEMBLE (trained on all three shops) ================")
    cfg = DEFAULT_CFG
    Xstress_tr = stress_transform(X_tr[:1000], 7)
    probs_all = []
    final_hist = []
    for m in range(N_FINAL_MODELS):
        sd = SEED + 1000 + 17 * m
        t1 = time.time()
        net, h = train_model(X_tr, y_tr, cfg, sd, EPOCHS_MAIN, evals=dict(stress=(Xstress_tr, y_tr[:1000])), verbose=True, tag="final %d/%d" % (m + 1, N_FINAL_MODELS))
        p_te = predict_proba_raw(net, X_te, cfg["chans"], USE_TTA)
        p_tr = predict_proba_raw(net, X_tr[:1500], cfg["chans"], False)
        print("  model %d: train acc (clean, first 1500) %.4f | stress-train acc %.4f | %.1f min" % (m + 1, (p_tr.argmax(1) == y_tr[:1500]).mean(), h["val_stress"][-1], (time.time() - t1) / 60))
        probs_all.append(p_te)
        final_hist.append(h)
        np.savez_compressed(os.path.join(OUT, "model_seed%d.npz" % sd), *net.params())
        if m == 0:
            write_submission_csv(os.path.join(OUT, "submission_single_model.csv"), te_ids, p_te.argmax(1), sample_ids)
    P = np.mean(probs_all, 0)
    pred = P.argmax(1)
    np.save(os.path.join(OUT, "test_probabilities_ensemble.npy"), P)
    write_submission_csv(os.path.join(OUT, "submission_ensemble.csv"), te_ids, pred, sample_ids)
    write_submission_csv(os.path.join(OUT, "submission.csv"), te_ids, pred, sample_ids)

    print("\npredicted class distribution on test:", {CLASSES[i]: int((pred == i).sum()) for i in range(5)})
    print("expected (classes roughly equal): about", len(pred) // 5, "each")
    conf = P.max(1)
    print("ensemble confidence: mean %.3f, median %.3f, share below 0.5: %.3f" % (conf.mean(), np.median(conf), (conf < 0.5).mean()))
    if len(probs_all) > 1:
        ag = np.mean([(p.argmax(1) == pred).mean() for p in probs_all])
        print("mean agreement of individual models with ensemble: %.4f" % ag)
        print("pairwise agreement between models 1 and 2: %.4f" % (probs_all[0].argmax(1) == probs_all[1].argmax(1)).mean())
    tert = np.quantile(mu_te, [1 / 3, 2 / 3])
    grp = np.digitize(mu_te, tert)
    tt = pd.crosstab(pd.Series(grp, name="test brightness tercile"), pd.Series([CLASSES[i] for i in pred], name="predicted"))[CLASSES]
    print("\npredicted class share by test brightness tercile (flat rows = no brightness shortcut):")
    print(tt.div(tt.sum(axis=1), axis=0).round(3))
    tg = np.digitize(gr_te, np.quantile(gr_te, [1 / 3, 2 / 3]))
    tt2 = pd.crosstab(pd.Series(tg, name="test grain tercile"), pd.Series([CLASSES[i] for i in pred], name="predicted"))[CLASSES]
    print("\npredicted class share by test grain tercile:")
    print(tt2.div(tt2.sum(axis=1), axis=0).round(3))

    fig, ax = plt.subplots(1, 4, figsize=(22, 4.5))
    for m, h in enumerate(final_hist):
        e = np.arange(1, len(h["loss"]) + 1)
        ax[0].plot(e, h["loss"], label="model %d" % (m + 1))
        ax[1].plot(e, h["train_clean_acc"], label="model %d" % (m + 1))
    ax[0].set_title("final models: training loss")
    ax[1].set_title("final models: clean train accuracy (800 films)")
    ax[0].set_xlabel("epoch")
    ax[1].set_xlabel("epoch")
    ax[0].legend()
    ax[1].legend()
    ax[2].hist(conf, bins=30)
    ax[2].set_title("ensemble confidence on test")
    ax[3].bar(range(5), [(pred == i).sum() for i in range(5)])
    ax[3].axhline(len(pred) / 5, color="k", ls="--")
    ax[3].set_xticks(range(5))
    ax[3].set_xticklabels(CLASSES, rotation=20)
    ax[3].set_title("predicted test class counts")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_final.png"), dpi=100)
    plt.show()

    W1 = np.load(os.path.join(OUT, "model_seed%d.npz" % (SEED + 1000)))["arr_0"]
    kk = W1.reshape(W1.shape[0], len(cfg["chans"]), 3, 3)
    fig, ax = plt.subplots(len(cfg["chans"]), 12, figsize=(12, 1.1 * len(cfg["chans"]) + 0.8))
    for c in range(len(cfg["chans"])):
        for f in range(12):
            ax[c, f].imshow(kk[f, c], cmap="coolwarm", vmin=-np.abs(kk[:12]).max(), vmax=np.abs(kk[:12]).max())
            ax[c, f].set_xticks([])
            ax[c, f].set_yticks([])
        ax[c, 0].set_ylabel(cfg["chans"][c], fontsize=8)
    plt.suptitle("first-layer filters of final model 1 (12 of %d filters)" % W1.shape[0])
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_filters.png"), dpi=100)
    plt.show()

    fig, ax = plt.subplots(3, 8, figsize=(16, 6.5))
    order = np.argsort(-conf)
    picks = list(order[:8]) + list(order[len(order) // 2:len(order) // 2 + 8]) + list(order[-8:])
    for k, i in enumerate(picks):
        a = ax[k // 8, k % 8]
        a.imshow(X_te[i], cmap="gray", vmin=0, vmax=1)
        a.set_title("%s %.2f" % (CLASSES[pred[i]][:9], conf[i]), fontsize=8)
        a.axis("off")
    plt.suptitle("test films: most confident (top), median (middle), least confident (bottom)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "fig_test_examples.png"), dpi=100)
    plt.show()

print("\n================ SUMMARY ================")
if loso_main is not None:
    print("expected accuracy on an unseen line (LOSO clean mean): %.4f | balanced: %.4f | stress mean: %.4f" % (np.mean([r["acc_clean"] for r in loso_main]), np.mean([r["bal_clean"] for r in loso_main]), np.mean([r["acc_stress"] for r in loso_main])))
    print("compare this with your Kaggle public score; the difference estimates how far the test regime sits from your validation")
print("files written to", os.path.abspath(OUT), ":", sorted(f for f in os.listdir(OUT) if f.startswith(("submission", "fig_", "model_", "ablation", "test_prob"))))
print("total wall time: %.1f min" % ((time.time() - T0) / 60))
print("README info -> numpy version:", np.__version__, "| seed:", SEED)