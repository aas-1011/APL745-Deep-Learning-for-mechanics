# =============================================================================
# APL745 Practical 2 - Optimisation in Deep Learning
#
# Update rule: Adam warm start (which also seeds curvature + the preconditioner)
#              -> weight-consistent, cautious, non-monotone L-BFGS with an
#                 ADAPTIVE diagonal initial Hessian and averaged self-scaling
#              -> preconditioned Adam tail as a never-stall fallback.
#
# RULE COMPLIANCE
#  * No torch.optim / scipy.optimize. Every update below is hand written:
#    Adam, the two-loop recursion, the line search and the memory management
#    are all implemented in this file.
#  * pinn_harness.py is imported, never edited. The model is untouched: no
#    added layers, no input/output rescaling, no ansatz. All scaling happens
#    inside the update rule, which spec 6a explicitly permits ("adaptive
#    per-coordinate scaling").
#  * Everything that steers the run comes from oracle.gradients(theta).
#    H.loss_terms / H.network_forward are called ONLY after the last query,
#    at the final parameters, for reporting and plots.
#  * All randomness is seeded before the first harness call.
#
# THREADS: pinned below. Use the SAME value for the reproducibility re-run,
# since CPU reduction order can depend on it.
#
# DEFAULTS REPRODUCE THE 1.63e-5 RUN.  The two new knobs added in this revision
# (GAMMA_AVG and the refresh-clip instrumentation) are set to values that leave
# behaviour bit-identical: GAMMA_AVG=1 is the textbook single-pair gamma_k, and
# the instrumentation only prints.  Flip them via SWEEPS once measured.
# =============================================================================

import warnings
warnings.filterwarnings("ignore", message=r".*requires_grad=True to a scalar.*",
                        category=UserWarning)

import csv, glob, inspect, math, os, random, time
from collections import deque

import numpy as np
import torch

# The oracle is essentially the entire runtime, so use the cores available.
N_THREADS = min(4, os.cpu_count() or 1)
torch.set_num_threads(N_THREADS)

import pinn_harness as H

# Matplotlib's backend is process-global and sticky: a prior Agg import in the
# same kernel makes plt.show() a silent no-op. Force the inline backend.
try:
    import matplotlib
    try:
        get_ipython()                                       # notebook?
        matplotlib.use("module://matplotlib_inline.backend_inline", force=True)
    except NameError:
        pass                                                # plain script
    import matplotlib.pyplot as plt
    HAVE_PLT = True
except Exception as _e:
    print(f"matplotlib unavailable: {_e}")
    HAVE_PLT = False


TOTAL_BUDGET = 1500                    # K = 1500 (spec)
KEYS = ("pde", "initial", "boundary")  # L1, L2, L3
NU = 0.01 / math.pi                    # viscosity; used only in the residual plot
SEED = 0                               # DO NOT CHANGE: seed_all runs before
                                       # H.initial_parameters() and
                                       # H.sample_collocation_points(), so this
                                       # fixes theta_0 and the sample sets, both
                                       # of which the spec freezes.
MAKE_PLOTS = True


# =============================================================================
# CONFIGURATION
# =============================================================================

# ---- Phase A: Adam warm start ----------------------------------------------
WARMUP     = 40          # queries.  Measured: at q=1500 the run is still
                         # improving by ~1.28x per 100 queries, so one recovered
                         # query is worth ~0.25% on the total and shaving the
                         # warm start from 40 to 30 buys ~2.5%.  This knob is
                         # spent; the remaining levers are the ones that change
                         # the QUALITY of all ~1450 iterations, not their count.
LR0, LR1   = 8e-3, 1e-3  # cosine-decayed learning rate across the warm start
B1, B2     = 0.9, 0.999
ADAM_EPS   = 1e-8

# ---- the diagonal initial Hessian H0 ---------------------------------------
PRECOND      = True
PRECOND_WIN  = 20        # build the initial D from an UNWEIGHTED window RMS of
                         # the last PRECOND_WIN warm-start gradients, not from
                         # Adam's beta2 EMA.  Bias correction fixes that EMA's
                         # mean but not its composition: it stays dominated by
                         # gradients taken near theta_0, which is the scaling
                         # you least want to freeze.
D_CLIP       = (3e-3, 3e2)   # MEASURED INERT at the initial D: the last run
                         # reported D in [4.71e-03, 4.00e+01] with 0 low / 0 high
                         # clipped and a ratio of 8493 against a pre-clip spread
                         # of 8484, i.e. the bounds now sit entirely outside the
                         # actual range.  Widening further would produce a
                         # bit-identical run, so there is no point sweeping up.
                         # The previous (1e-2, 1e2) DID bind - the minimum sat
                         # exactly on the floor - so releasing it was part of the
                         # 3.62e-5 -> 1.63e-5 improvement.
                         #
                         # What is NOT yet known is whether the ADAPTIVE
                         # refreshes clip, since the rebuilt D is computed at
                         # converged iterates where the gradient spread differs.
                         # That is what the instrumentation below measures.

D_ADAPT      = True      # refresh D during the L-BFGS phase.
D_REFRESH    = 50        # ...every this many accepted iterations.  Sweep 25.
D_EMA_B      = 0.99      # EMA decay for the squared scalarised gradient.
                         # Sweep 0.97: a shorter window tracks the scaling more
                         # closely as the iterates converge.
D_CLIP_LOG   = True      # print a line whenever a REFRESHED D hits either bound.
#
# Why refreshing D is admissible.  D is the initial Hessian approximation H0
# inside the two-loop recursion.  It is NOT part of the stored curvature: the
# memory holds s and dG, which are properties of the objective, not of the
# metric.  Textbook L-BFGS already replaces H0 every single iteration via the
# scalar gamma_k = (s.y)/(y.y); choosing a different DIAGONAL each iteration is
# the same operation with more degrees of freedom.  gamma_k is recomputed in the
# D metric below, so the two scalings do not compound.
#
# The gradients feeding the EMA are the ones at accepted iterates, which were
# already paid for, so this costs ZERO queries.

# ---- Phase B: L-BFGS -------------------------------------------------------
M_MEM        = 300       # curvature memory.  None = unlimited (with ~1450
                         # iterations that is full-memory BFGS up to the gamma_k
                         # rescaling - a well-defined algorithm, not a degenerate
                         # one).  Reported saturated at both 150 and 300.
                         #
                         # The textbook range m in [3, 20] assumes iterations
                         # >> dimensions, where old pairs describe curvature at
                         # points long since left.  Here ~1450 iterations in
                         # p=9601 dimensions never come close to spanning the
                         # space, so most discarded curvature is in directions
                         # sampled once rather than in stale ones.
                         #
                         # Left at the TESTED value.  Sweep {300, 600, None};
                         # at store_dg=False those are 44 / 88 / ~220 MB.

GAMMA_AVG    = 1         # how many trailing pairs to average gamma_k over.
                         # 1 = textbook single-pair self-scaling, which is what
                         # every run so far used.  Larger values average the
                         # scalar (s.y)/(y.D.y) over the last few pairs, which
                         # damps the iteration-to-iteration jitter in the step
                         # scale without touching the direction.  Costs a few
                         # extra dot products and no queries.  Sweep {1, 3, 5}.

STORE_DG     = None      # None = auto (True iff a weight schedule is active).
                         # True  : s, the 3xp per-term gradient difference dG,
                         #         and y -> 5p doubles.  Required for a moving
                         #         alpha, since y must be re-derivable.
                         # False : s and y only, 2p doubles.  Correct whenever
                         #         alpha is constant, because dG is then never
                         #         re-read.  This is what makes large or
                         #         unbounded m affordable.

SEED_PAIRS   = 25        # curvature pairs harvested from the Adam trajectory
                         # and pushed into the memory before the first L-BFGS
                         # direction.  Zero query cost: the gradients were
                         # already paid for during warm-up.  Last run: 24/25
                         # admitted.
SHRINK_FRAC  = 0.5       # on a bad direction, drop this fraction of the OLDEST
                         # pairs rather than clearing.  At m=150 clearing cost
                         # little; at m=600 or unlimited it would discard the
                         # entire run's curvature in one step, and larger m makes
                         # the event more likely rather than less.
MAX_LS       = 3         # line-search evaluations per iteration, normal case
MAX_LS_EMPTY = 6         # ...with an empty memory, where t=1 is only a guess
MAX_LS_WARM  = 5         # ...on the first iterations off a seeded memory, where
                         # the pairs come from Adam steps rather than a line
                         # search, so a unit step is less trustworthy
WARM_ITERS   = 3         # how many iterations count as "off a seeded memory"
C1, C2       = 1e-4, 0.9 # Armijo / curvature constants.  MEASURED SATURATED:
                         # 6 probes in 1454 iterations, 1.00 queries per accepted
                         # step, and the expansion branch never fires.  Tightening
                         # C2 can only pay if steps are systematically too short,
                         # and there is no evidence of that.
NONMONO      = 3         # accept against the worst of the last 3 accepted values
CAUTIOUS     = 1e-10     # Li-Fukushima filter for admitting a pair
EXPAND_GUARD = 60        # don't spend a probe on expansion below this budget
MAX_FAILS    = 3         # consecutive line-search failures before escalating
                         # (escalating means falling back to Adam, NOT stopping)

# ---- the weight policy -----------------------------------------------------
# alpha is applied as a 3-vector and then simplex-normalised x3 (spec 6c): any
# positive rescaling of alpha is absorbed by the step size, so the x3 costs no
# generality and keeps the gradient magnitude comparable across variants.
#
# An annealed alpha is only admissible because the memory can store per-term
# gradient differences and re-derive y = alpha . dG whenever alpha moves, so
# every stored pair always describes the objective currently being minimised.
W_END      = (1.0, 1.0, 1.0)
W_START    = None                 # e.g. (1.0, 3.0, 3.0) to start IC/BC-heavy
ANNEAL_Q   = 400                  # queries over which W_START -> W_END

# The submitted point is chosen by this FIXED reference, never by the (possibly
# moving) active weights.  A fixed selection rule is what makes runs with
# different alpha comparable to each other.
W_REF      = (1.0, 1.0, 1.0)

# ---- final candidate probe -------------------------------------------------
# Spend a query evaluating a short tail average and keep it only if MEASURED to
# be better.  Default OFF: the reference trace is monotone here, so an average
# of steadily-moving iterates lags the best point and the query is better spent
# stepping.
TAIL_PROBE   = False
TAIL_LEN     = 5

# ---- what to sweep ---------------------------------------------------------
# All of these hold alpha fixed, so they can be ranked OFFLINE by the total at
# q=1500 without spending submissions.  Change ONE group at a time; M_MEM and
# D_ADAPT interact, because more memory dilutes H0's influence on the direction.
#
# Only the alpha question needs the leaderboard, since different alpha means
# different points on the trade-off surface and the loss values are not
# comparable across them.  L3 is now 4.34e-8 against L1's 1.42e-5 - over-
# satisfied by nearly three orders of magnitude - so W_END=(1.0, 1.0, 0.2) is
# the one thing worth a submission.
#
# DO NOT use the antisymmetry residual to choose between runs.  Computing it
# calls network_forward at a candidate run's parameters, and only one candidate
# ends up being "your final ones"; using it to select theta_hat is exactly the
# informing-the-update-rule case the rules prohibit.  Keep it for the README.
SWEEPS = {
    "memory":  [dict(M_MEM=300), dict(M_MEM=600), dict(M_MEM=None)],
    "adaptD":  [dict(D_ADAPT=False),
                dict(D_ADAPT=True, D_REFRESH=50, D_EMA_B=0.99),
                dict(D_ADAPT=True, D_REFRESH=25, D_EMA_B=0.99),
                dict(D_ADAPT=True, D_REFRESH=25, D_EMA_B=0.97)],
    "gamma":   [dict(GAMMA_AVG=1), dict(GAMMA_AVG=3), dict(GAMMA_AVG=5)],
    # The clip is inert at the initial D, so only the narrow (previously
    # binding) setting is worth re-running as a control.  Anything wider than
    # (3e-3, 3e2) is bit-identical to it.
    "clip":    [dict(D_CLIP=(1e-2, 1e2)), dict(D_CLIP=(3e-3, 3e2))],
}


def seed_all(s):
    """Seed every RNG used by the Python/NumPy/PyTorch stack.  Called before
    collocation sampling and again before model initialisation."""
    os.environ["PYTHONHASHSEED"] = str(s)
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(s)
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


seed_all(SEED)                                  # before ANY harness call
COLLOCATION = H.sample_collocation_points()


# -----------------------------------------------------------------------------
# Harness plumbing
# -----------------------------------------------------------------------------
def make_raw_oracle():
    """Construct H.GradientOracle by introspecting its signature, so this file
    works whichever argument names the harness happens to use."""
    B = getattr(H, "DEFAULT_GRADIENT_BUDGET", TOTAL_BUDGET)
    kwargs = {}
    for n, prm in inspect.signature(H.GradientOracle.__init__).parameters.items():
        if n == "self":
            continue
        low = n.lower()
        if "colloc" in low or low in ("points", "data"):
            kwargs[n] = COLLOCATION
        elif "budget" in low or low in ("k", "max_queries", "n_queries"):
            kwargs[n] = B
        elif prm.default is inspect.Parameter.empty:
            raise RuntimeError(f"unknown required GradientOracle arg: {n}")
    return H.GradientOracle(**kwargs)


def net_forward(params, X):
    """Call the frozen network with either (params, X) or (params, x, t)."""
    try:
        return H.network_forward(params, X)
    except TypeError:
        return H.network_forward(params, X[:, 0:1], X[:, 1:2])


class Codec:
    """Flatten the harness parameter container to a float64 vector and back.
    All optimiser arithmetic happens on the flat vector."""

    def __init__(self, native):
        if isinstance(native, dict):
            self.kind, self.keys = "dict", list(native.keys())
            ts = [native[k] for k in self.keys]
        elif isinstance(native, (list, tuple)):
            self.kind, ts = "list", list(native)
        else:
            self.kind, ts = "tensor", [native]
        self.shapes = [tuple(t.shape) for t in ts]
        self.sizes = [int(t.numel()) for t in ts]
        self.dtype, self.device = ts[0].dtype, ts[0].device
        self.p = sum(self.sizes)

    def to_vec(self, native):
        if isinstance(native, dict):
            ts = [native[k] for k in self.keys]
        elif isinstance(native, (list, tuple)):
            ts = list(native)
        else:
            ts = [native]
        return torch.cat([t.detach().reshape(-1).to(torch.float64).cpu()
                          for t in ts])

    def to_native(self, vec):
        out, i = [], 0
        for shp, n in zip(self.shapes, self.sizes):
            out.append(vec[i:i + n].reshape(shp).to(dtype=self.dtype,
                                                    device=self.device))
            i += n
        if self.kind == "tensor":
            return out[0]
        if self.kind == "dict":
            return dict(zip(self.keys, out))
        return out


def predict_u(native, xt):
    X = torch.as_tensor(np.asarray(xt, dtype=np.float64))
    ref = native[0] if isinstance(native, (list, tuple)) else (
        native[list(native)[0]] if isinstance(native, dict) else native)
    X = X.to(dtype=ref.dtype, device=ref.device)
    with torch.no_grad():
        out = net_forward(native, X)
    return out.detach().cpu().numpy().astype(np.float64).reshape(-1)


class BudgetOut(Exception):
    """Raised once the 1500th query has been spent."""


# =============================================================================
# Weight policy
# =============================================================================
def _simplex3(a):
    """Normalise onto the simplex and scale by 3 (spec 6c)."""
    t = torch.tensor(a, dtype=torch.float64)
    return t * (3.0 / float(t.sum()))


def weight_at(q):
    """alpha as a function of queries spent.  Constant unless W_START is set.
    Read from the module globals on every call so that sweeps which patch the
    weights take effect without a re-import."""
    w_end = _simplex3(W_END)
    if W_START is None or q >= ANNEAL_Q:
        return w_end
    w_start = _simplex3(W_START)
    frac = q / max(ANNEAL_Q, 1)
    lam = 0.5 * (1.0 + math.cos(math.pi * frac))        # 1 at q=0, 0 at ANNEAL_Q
    return w_end + lam * (w_start - w_end)


def scalarize(L, G, w):
    """f = sum_i w_i L_i,  g = sum_i w_i grad L_i.  Costs no queries: one query
    already bought all three losses and all three gradients, so re-scalarising
    under any alpha is free.  This is what makes both the fixed-reference
    best-point tracking and the annealed weight policy cost nothing."""
    return float((w * L).sum()), (w.reshape(3, 1) * G).sum(0)


def store_dg_mode():
    """Auto-resolve STORE_DG: per-term differences are only needed when alpha
    moves, because that is the only situation in which y is re-derived."""
    return (W_START is not None) if STORE_DG is None else bool(STORE_DG)


# =============================================================================
# Oracle wrapper.
#
# Keeps the best point ever seen under the FIXED reference scalarisation W_REF,
# so (a) exhausting the budget mid-line-search never loses work, and (b) the
# submitted point is selected by a rule that does not move when alpha moves.
# =============================================================================
class Oracle:
    def __init__(self, codec, budget=TOTAL_BUDGET):
        self.raw = make_raw_oracle()
        self.codec = codec
        self.K = budget
        self.n = 0            # queries spent
        self.kept = 0         # queries that became accepted steps
        self.best = None      # (reference value, theta, losses)
        self.w_ref = _simplex3(W_REF)
        self.log = []
        self.phase = "init"
        self.t0 = time.time()

    def remaining(self):
        return self.K - self.n

    def eval(self, vec, w=None):
        """One paid query.  Returns (L[3], G[3, p])."""
        if self.n >= self.K:
            raise BudgetOut()
        try:
            ev = self.raw.gradients(self.codec.to_native(vec))
        except getattr(H, "BudgetExhausted", BudgetOut):
            raise BudgetOut()
        self.n += 1

        Ld, Gd = ev["losses"], ev["grads"]
        L = torch.tensor([float(Ld[k]) for k in KEYS], dtype=torch.float64)
        G = torch.stack([self.codec.to_vec(Gd[k]) for k in KEYS])

        ref = float((self.w_ref * L).sum())
        if math.isfinite(ref) and (self.best is None or ref < self.best[0]):
            self.best = (ref, vec.clone(), L.clone())

        nrm = G.norm(dim=1)

        def cos(i, j):
            den = float(nrm[i] * nrm[j])
            return float(G[i] @ G[j]) / den if den > 1e-300 else 0.0

        wv = self.w_ref if w is None else w
        self.log.append(dict(q=self.n, phase=self.phase,
                             L1=float(L[0]), L2=float(L[1]), L3=float(L[2]),
                             g1=float(nrm[0]), g2=float(nrm[1]), g3=float(nrm[2]),
                             c12=cos(0, 1), c13=cos(0, 2), c23=cos(1, 2),
                             ref=ref,
                             w1=float(wv[0]), w2=float(wv[1]), w3=float(wv[2]),
                             accepted=0, t=float("nan")))

        if self.n % 100 == 0:
            el = time.time() - self.t0
            eta = el / self.n * (self.K - self.n)
            print(f"    q={self.n:4d}/{self.K}  L=({float(L[0]):.2e}, "
                  f"{float(L[1]):.2e}, {float(L[2]):.2e})  "
                  f"{el:.0f}s elapsed, ~{eta:.0f}s left", flush=True)
        return L, G

    def mark_accepted(self, t):
        self.kept += 1
        self.log[-1]["accepted"] = 1
        self.log[-1]["t"] = float(t)


# =============================================================================
# Curvature memory.
#
# Two storage modes, chosen by store_dg_mode():
#
#  * store_dg=True   each slot holds s, the full 3 x p per-term gradient
#                    difference dG, and the derived y.  Because one query
#                    returns all three gradients separately, dG is available at
#                    no extra cost, and holding it means y = alpha . dG can be
#                    re-derived for ANY alpha at any time.  The memory therefore
#                    always describes the objective currently being minimised,
#                    even if alpha moves.  Storing a scalar y instead would
#                    silently mix curvature measured under one objective into a
#                    direction computed for another - the usual reason a moving
#                    alpha is incompatible with a quasi-Newton method.
#
#  * store_dg=False  each slot holds s and y only, 2p doubles.  Correct whenever
#                    alpha is constant, since dG is then never re-read.  This is
#                    what makes large or unbounded m affordable.
#
# Pairs are admitted by the Li-Fukushima cautious test.  Armijo alone does not
# guarantee s.y > 0, so rather than force it with extra queries (a strong-Wolfe
# search costs ~2-2.5 queries per iteration against ~1.00 here) we simply refuse
# to store a pair that would break positive definiteness of H.  The refused
# count is worth watching as m grows: it is the first sign of near-degenerate
# pairs, and it went 0 -> 1 between m=150 and m=300.
# =============================================================================
class Memory:
    def __init__(self, m, cautious, store_dg):
        self.m = m                       # None = unlimited
        self.cautious = cautious
        self.store_dg = store_dg
        self.S, self.DG, self.Y, self.R = [], [], [], []
        self.w = None
        self.dropped = 0
        self.refused = 0

    def __len__(self):
        return len(self.S)

    def nbytes(self):
        if not self.S:
            return 0
        per = (5 if self.store_dg else 2) * 8
        return len(self.S) * per * self.S[0].numel()

    def clear(self):
        self.S.clear(); self.DG.clear(); self.Y.clear(); self.R.clear()

    def shrink(self, frac=None):
        """Drop the oldest fraction of the memory.  Used instead of clear() when
        a direction comes back non-descent: at large m, clearing would throw away
        the entire run's curvature in a single step, and large m makes that event
        more likely rather than less."""
        frac = SHRINK_FRAC if frac is None else frac
        k = int(len(self.S) * frac)
        if k <= 0:
            self.clear()
            return
        del self.S[:k]; del self.Y[:k]; del self.R[:k]
        if self.store_dg:
            del self.DG[:k]

    def _trim(self):
        if self.m is None:
            return
        while len(self.S) > self.m:
            self.S.pop(0); self.Y.pop(0); self.R.pop(0)
            if self.store_dg:
                self.DG.pop(0)

    @staticmethod
    def _ok(s, y, cautious):
        sy = float(s @ y)
        ss = float(s @ s)
        yy = float(y @ y)
        if not (math.isfinite(sy) and math.isfinite(ss) and math.isfinite(yy)):
            return None
        if sy > cautious * math.sqrt(max(ss, 1e-300) * max(yy, 1e-300)):
            return sy
        return None

    def sync(self, w):
        """Re-derive every y and rho under the current alpha.  A no-op when alpha
        has not moved, so a constant-weight run pays nothing for this machinery.
        Only meaningful in store_dg mode; with a constant alpha it never fires."""
        if self.w is not None and torch.equal(self.w, w):
            return
        if not self.store_dg:
            if self.w is not None:
                raise RuntimeError(
                    "alpha moved but the memory is in y-only mode; set "
                    "STORE_DG=True whenever W_START is not None")
            self.w = w.clone()
            return
        self.w = w.clone()
        S, DG, Y, R = [], [], [], []
        for s, dg in zip(self.S, self.DG):
            y = (w.reshape(3, 1) * dg).sum(0)
            sy = self._ok(s, y, self.cautious)
            if sy is not None:
                S.append(s); DG.append(dg); Y.append(y); R.append(1.0 / sy)
            else:
                self.dropped += 1
        self.S, self.DG, self.Y, self.R = S, DG, Y, R

    def push(self, s, dg, w):
        self.sync(w)
        y = (w.reshape(3, 1) * dg).sum(0)
        sy = self._ok(s, y, self.cautious)
        if sy is None:
            self.refused += 1
            return False
        self.S.append(s); self.Y.append(y); self.R.append(1.0 / sy)
        if self.store_dg:
            self.DG.append(dg)
        self._trim()
        return True


def _gamma(S, Y, D, k):
    """Self-scaling factor for H0, averaged over the last k curvature pairs.

    Textbook L-BFGS uses only the most recent pair, gamma_k = (s.y)/(y.y), or
    (s.y)/(y.D.y) in the diagonal metric.  That single-pair estimate is noisy:
    it rescales the whole step by a quantity read off one difference.  Averaging
    the SCALAR over the last few pairs damps that jitter and leaves the direction
    untouched, because gamma multiplies z uniformly.  k=1 recovers the textbook
    rule exactly.  Costs k dot products and no queries."""
    n = min(max(1, k), len(S))
    gs = []
    for s, y in zip(S[-n:], Y[-n:]):
        den = float(y @ y) if D is None else float(y @ (D * y))
        if abs(den) > 1e-300:
            g = float(s @ y) / den
            if math.isfinite(g) and g > 0.0:
                gs.append(g)
    return (sum(gs) / len(gs)) if gs else 1.0


def two_loop(g, mem, D=None, gamma_avg=None):
    """Nocedal two-loop recursion: quasi-Newton direction -H*g.

    D is the diagonal initial Hessian estimate.  When present it replaces the
    scalar gamma*I, and gamma is recomputed against the diagonal metric so the
    two scalings do not compound."""
    S, Y, R = mem.S, mem.Y, mem.R
    k = GAMMA_AVG if gamma_avg is None else gamma_avg
    z = -g.clone()
    alphas = []
    for s, y, r in zip(reversed(S), reversed(Y), reversed(R)):
        a = r * float(s @ z)
        z -= a * y
        alphas.append(a)

    if S:
        if D is not None:
            z = z * D
        z *= _gamma(S, Y, D, k)
    elif D is not None:
        z = z * D                                        # first iteration

    for s, y, r, a in zip(S, Y, R, reversed(alphas)):
        z += (a - r * float(y @ z)) * s
    return z


def build_D(g2):
    """Diagonal H0 from a mean-square gradient estimate: mean-normalised so it
    does not fight gamma, then clipped to guard coordinates barely touched.

    Returns (D, pre-clip spread, coordinates pinned low, coordinates pinned
    high).  The two counts are the instrumentation: a clip that pins nothing is
    inert and can be ignored, while one that pins thousands of coordinates is a
    live constraint on the metric."""
    D = 1.0 / (g2.sqrt() + ADAM_EPS)
    D = D / D.mean()
    mn = float(D.min())
    raw_spread = (float(D.max()) / mn) if mn > 0 else float("inf")
    lo, hi = D_CLIP
    n_lo = int((D < lo).sum())
    n_hi = int((D > hi).sum())
    return D.clamp(lo, hi), raw_spread, n_lo, n_hi


# =============================================================================
# Phase A - Adam warm start (hand written)
#
# Deliberately short.  Adam is a first-order method: on a PINN it needs tens of
# thousands of steps to converge and 1500 is the entire budget, so it cannot be
# the main engine.  Its three jobs are to leave the badly conditioned
# neighbourhood of theta_0, to produce the initial diagonal H0, and to hand
# L-BFGS a curvature memory that is already populated.
#
# Returns the point where the LAST gradient was measured, not the point after
# the last update, so L-BFGS starts from a gradient already paid for.
# =============================================================================
def adam_phase(orc, theta, steps):
    m = torch.zeros_like(theta)
    v = torch.zeros_like(theta)
    theta_eval = theta
    L = G = None
    k = 0
    orc.phase = "adam"

    gwin = deque(maxlen=max(1, PRECOND_WIN))     # for the initial D
    traj = deque(maxlen=SEED_PAIRS + 1)          # (theta, G) for curvature pairs

    for k in range(1, steps + 1):
        if orc.remaining() <= 0:
            break
        w = weight_at(orc.n)
        L, G = orc.eval(theta, w)
        theta_eval = theta                      # the gradient belongs to THIS point
        f, g = scalarize(L, G, w)
        orc.mark_accepted(1.0)

        gwin.append(g * g)
        traj.append((theta.clone(), G.clone()))

        m = B1 * m + (1 - B1) * g               # first moment
        v = B2 * v + (1 - B2) * g * g           # second moment
        mh = m / (1 - B1 ** k)                  # bias correction
        vh = v / (1 - B2 ** k)
        frac = k / max(steps, 1)
        lr = LR1 + 0.5 * (LR0 - LR1) * (1 + math.cos(math.pi * frac))  # cosine
        theta = theta - lr * mh / (vh.sqrt() + ADAM_EPS)

    D, spread, n_lo, n_hi = None, float("nan"), 0, 0
    if PRECOND and len(gwin) > 0:
        D, spread, n_lo, n_hi = build_D(torch.stack(list(gwin)).mean(0))

    # ---- curvature pairs, harvested for free -------------------------------
    # Consecutive warm-start iterates give (s, dG) on exactly the objective
    # L-BFGS is about to minimise.  The gradients were already paid for, so
    # these pairs cost ZERO queries and remove the cold start in which the first
    # ~10-20 L-BFGS iterations are preconditioned steepest descent with a
    # guessed step length.
    pairs = []
    tl = list(traj)
    for (th_a, G_a), (th_b, G_b) in zip(tl[:-1], tl[1:]):
        pairs.append((th_b - th_a, G_b - G_a))

    return theta_eval, L, G, D, pairs, (spread, n_lo, n_hi)


# =============================================================================
# Phase B - L-BFGS
# =============================================================================
def line_search(orc, theta, w, f_ref, gtd0, d, t0, max_ls):
    """Armijo backtracking, unit step tried first.

    The cost model is the point.  A quasi-Newton unit step is accepted most of
    the time, and the gradient returned there is exactly the one the next
    iteration needs, so an iteration costs ~1 query where a strong-Wolfe search
    costs ~2-2.5.  Measured on this problem: 1.00 queries per accepted step.

    max_ls is supplied by the caller because an empty or freshly seeded memory
    needs a larger backtracking allowance than a matured quasi-Newton direction.

    One optional expansion probe recovers a usable curvature pair when the unit
    step was clearly too short, but only while budget is comfortable."""
    max_ev = max(1, min(max_ls, orc.remaining()))
    t, used, best = t0, 0, None

    while used < max_ev:
        L, G = orc.eval(theta + t * d, w)
        used += 1
        f, g = scalarize(L, G, w)

        if math.isfinite(f) and f <= f_ref + C1 * t * gtd0:      # Armijo ok
            gtd = float(g @ d)
            if best is None or f < best[2]:
                best = (t, theta + t * d, f, g, L, G)
            if abs(gtd) <= -C2 * gtd0 or used >= max_ev:         # curvature ok
                return best
            if gtd < 0.0 and orc.remaining() > EXPAND_GUARD:     # step too short
                t = min(2.0 * t, 1e6)
                continue
            return best

        # Armijo failed: safeguarded quadratic interpolation, else halve.
        if math.isfinite(f):
            den = f - f_ref - gtd0 * t
            t_new = -0.5 * gtd0 * t * t / den if abs(den) > 1e-300 else 0.5 * t
        else:
            t_new = 0.1 * t
        t = min(max(t_new, 0.1 * t), 0.5 * t)

    return best


def adam_tail(orc, theta, L, G, D):
    """Fallback engine.  Reached only if the line search fails repeatedly, which
    on a converged quasi-Newton run means progress has stopped at the achievable
    step lengths.

    The point is that a run which STOPS at q=900 is strictly worse than one that
    limps to q=1500: unused budget is forfeited, never banked.  So instead of
    breaking out of the loop we fall back to small preconditioned Adam steps and
    keep spending.  The best-point tracker guarantees this can never make the
    submitted point worse than the point the fallback started from."""
    orc.phase = "adam_tail"
    m = torch.zeros_like(theta)
    v = torch.zeros_like(theta)
    k = 0
    while orc.remaining() > 0:
        k += 1
        w = weight_at(orc.n)
        if k > 1:
            L, G = orc.eval(theta, w)
        f, g = scalarize(L, G, w)
        orc.mark_accepted(1.0)
        m = B1 * m + (1 - B1) * g
        v = B2 * v + (1 - B2) * g * g
        mh = m / (1 - B1 ** k)
        vh = v / (1 - B2 ** k)
        step = mh / (vh.sqrt() + ADAM_EPS)
        if D is not None:
            step = step * D
        theta = theta - LR1 * step
    return theta


def lbfgs_phase(orc, theta, L, G, D=None, seed_pairs=()):
    """Cautious, non-monotone, diagonally preconditioned L-BFGS.

    Both H0 and alpha may move during the phase.  H0 may move because it is not
    part of the stored curvature (see the D_ADAPT note in the config).  alpha may
    move because Memory.sync re-derives every y under the current alpha."""
    mem = Memory(M_MEM, CAUTIOUS, store_dg_mode())
    w = weight_at(orc.n)

    seeded = 0
    for s, dg in seed_pairs:
        if mem.push(s, dg, w):
            seeded += 1
    if seeded:
        print(f"  [seed] {seeded}/{len(seed_pairs)} warm-start curvature pairs "
              f"accepted at zero query cost", flush=True)

    f, g = scalarize(L, G, w)
    fhist = [f]
    iters = resets = rejects = d_refreshes = 0
    d_clip_events = 0            # refreshes whose D hit a bound
    d_clip_max = 0               # worst single refresh, in coordinates pinned
    d_clip_last = (0, 0)
    fail_streak = 0              # consecutive line-search failures
    t_scale = 1.0                # shrunk after a failure, restored on success
    steps = []
    events = []                  # (query, kind) for the plots
    orc.phase = "lbfgs"
    tail = deque(maxlen=max(TAIL_LEN, 1))
    tail.append(theta.clone())

    # EMA of the squared scalarised gradient at accepted iterates, for the
    # adaptive H0.  Fed by gradients already paid for, so it costs no queries.
    v_ema = torch.zeros_like(theta)
    v_cnt = 0

    while orc.remaining() > 0:
        w_new = weight_at(orc.n)
        if not torch.equal(w_new, w):
            w = w_new
            mem.sync(w)                       # curvature re-derived under new alpha
            f, g = scalarize(L, G, w)         # and so is the current f, g
            fhist = [f]                       # old f values are on a different scale
        else:
            mem.sync(w)

        d = two_loop(g, mem, D)
        gtd = float(g @ d)
        if (not math.isfinite(gtd)) or gtd >= 0.0:      # not a descent direction
            mem.shrink(); resets += 1
            events.append((orc.n, "reset"))
            d = -g if D is None else -(D * g)
            gtd = float(g @ d)
            if (not math.isfinite(gtd)) or gtd >= 0.0:
                d = -g
                gtd = -float(g @ g)

        # With an empty memory a unit step is only a guess, so scale it by
        # 1/||g||_1; t_scale shrinks it further after each consecutive failure.
        base = 1.0 if len(mem) else min(1.0, 1.0 / max(float(g.abs().sum()), 1e-12))
        t0 = base * t_scale

        if not len(mem):
            max_ls = MAX_LS_EMPTY
        elif iters < WARM_ITERS and seeded:
            max_ls = MAX_LS_WARM        # seeded pairs come from Adam steps, not
        else:                           # from a line search, so t=1 is less sure
            max_ls = MAX_LS

        # Non-monotone reference: worst of the last NONMONO accepted values.
        # Permits temporary uphill moves, which get through the flat regions
        # where a strictly monotone search stalls and burns budget.
        f_ref = max(fhist[-max(1, NONMONO):])

        res = line_search(orc, theta, w, f_ref, gtd, d, t0, max_ls)

        if res is None:
            # A failure is a signal to try a much shorter step, NOT to stop.
            rejects += 1
            fail_streak += 1
            t_scale *= 1e-2
            if len(mem):
                mem.shrink(); resets += 1
                events.append((orc.n, "reset"))
            if fail_streak >= MAX_FAILS:
                print(f"  line search failed {fail_streak}x in a row at "
                      f"q={orc.n}; handing the remaining {orc.remaining()} "
                      f"queries to the Adam tail", flush=True)
                events.append((orc.n, "tail"))
                theta = adam_tail(orc, theta, L, G, D)
                break
            continue

        fail_streak, t_scale = 0, 1.0            # recovered

        t, theta_new, f_new, g_new, L_new, G_new = res
        orc.mark_accepted(t)

        s = theta_new - theta
        dg = G_new - G
        mem.push(s, dg, w)

        theta, f, g, L, G = theta_new, f_new, g_new, L_new, G_new
        fhist.append(f)
        tail.append(theta.clone())
        steps.append((orc.n, t, float(s.norm())))
        iters += 1

        # ---- adaptive H0 ---------------------------------------------------
        v_ema = D_EMA_B * v_ema + (1 - D_EMA_B) * g * g
        v_cnt += 1
        if (D_ADAPT and PRECOND and D_REFRESH > 0
                and v_cnt >= D_REFRESH and iters % D_REFRESH == 0):
            D, spread, n_lo, n_hi = build_D(v_ema / (1 - D_EMA_B ** v_cnt))
            d_refreshes += 1
            d_clip_last = (n_lo, n_hi)
            if n_lo or n_hi:
                d_clip_events += 1
                d_clip_max = max(d_clip_max, n_lo + n_hi)
                if D_CLIP_LOG:
                    print(f"  [precond] refresh {d_refreshes} at q={orc.n}: "
                          f"spread {spread:.0f}x, clipped {n_lo} low / "
                          f"{n_hi} high", flush=True)
            events.append((orc.n, "d_refresh"))

    # ---- optional tail-average probe ---------------------------------------
    # Costs one query and is kept only if MEASURED to be better under the fixed
    # reference.  Off by default: the reference trace on this instance is
    # monotone, so an average of steadily-moving iterates lags the best point.
    if TAIL_PROBE and orc.remaining() > 0 and len(tail) >= 2:
        try:
            cand = torch.stack(list(tail)).mean(0)
            orc.eval(cand, w)         # the best-point tracker judges it for us
            events.append((orc.n, "tail_probe"))
        except BudgetOut:
            pass

    return theta, dict(iters=iters, resets=resets, rejects=rejects,
                       seeded=seeded, dropped=mem.dropped, refused=mem.refused,
                       mem=len(mem), mem_mb=mem.nbytes() / 2**20,
                       d_refreshes=d_refreshes, d_clip_events=d_clip_events,
                       d_clip_max=d_clip_max, d_clip_last=d_clip_last,
                       steps=steps, events=events)


# =============================================================================
# Driver
# =============================================================================
def run(budget=TOTAL_BUDGET, verbose=True):
    seed_all(SEED)
    native0 = H.initial_parameters()
    codec = Codec(native0)
    theta = codec.to_vec(native0)

    orc = Oracle(codec, budget=budget)
    info = dict(iters=0, resets=0, rejects=0, seeded=0, dropped=0, refused=0,
                mem=0, mem_mb=0.0, d_refreshes=0, d_clip_events=0,
                d_clip_max=0, d_clip_last=(0, 0), steps=[], events=[])
    t_start = time.time()

    try:
        theta, L, G, D, pairs, dstat = adam_phase(orc, theta, WARMUP)
        if verbose:
            print(f"  [adam] done at q={orc.n}: L=({float(L[0]):.3e}, "
                  f"{float(L[1]):.3e}, {float(L[2]):.3e})", flush=True)
            if D is not None:
                spread, n_lo, n_hi = dstat
                verdict = "INERT" if (n_lo + n_hi) == 0 else "BINDING"
                print(f"  [precond] initial D in [{float(D.min()):.2e}, "
                      f"{float(D.max()):.2e}], pre-clip spread {spread:.0f}x, "
                      f"clipped {n_lo} low / {n_hi} high of {D.numel()} "
                      f"-> clip {verdict}", flush=True)
        theta, info = lbfgs_phase(orc, theta, L, G, D, pairs)
    except BudgetOut:
        if verbose:
            print("  budget exhausted mid-step; using best tracked point",
                  flush=True)

    # Submit the best point under the FIXED reference scalarisation.  No
    # tie-break, no heuristic override: every point the run visited was measured,
    # and this is the best of them by the only criterion available.  Selecting
    # anything else means deliberately submitting a point known to be worse on
    # the observable in the hope it is better on the unobservable.
    if orc.best is not None:
        theta = orc.best[1]

    # POST-RUN ONLY: permitted diagnostic, at the final parameters.
    Ld = H.loss_terms(codec.to_native(theta), COLLOCATION)
    losses = [float(Ld[k]) for k in KEYS]

    return dict(theta=theta, codec=codec, log=orc.log, info=info,
                queries=orc.n, kept=orc.kept, probes=orc.n - orc.kept,
                L1=losses[0], L2=losses[1], L3=losses[2],
                total=sum(losses), seconds=time.time() - t_start)


def diagnostics(theta, codec, n=50):
    """Smell tests, computed ONCE at the submitted parameters.  u* for this
    problem is odd in x, so a large antisymmetry residual means the network has
    not found the right function.

    Reporting only.  Do not use these numbers to choose between candidate runs:
    that would be network_forward informing the selection of theta_hat."""
    x = np.linspace(-1.0, 1.0, 2 * n + 1)
    t = np.linspace(0.0, 1.0, n)
    Xp = np.stack(np.meshgrid(x, t, indexing="ij"), -1).reshape(-1, 2)
    Xm = Xp.copy(); Xm[:, 0] *= -1.0
    native = codec.to_native(theta)
    up, um = predict_u(native, Xp), predict_u(native, Xm)

    xi = np.linspace(-1.0, 1.0, 401)
    u0 = predict_u(native, np.stack([xi, np.zeros_like(xi)], -1))
    tb = np.linspace(0.0, 1.0, 201)
    ul = predict_u(native, np.stack([-np.ones_like(tb), tb], -1))
    ur = predict_u(native, np.stack([np.ones_like(tb), tb], -1))

    return dict(antisym_rms=float(np.sqrt(np.mean((up + um) ** 2))),
                ic_rms=float(np.sqrt(np.mean((u0 + np.sin(np.pi * xi)) ** 2))),
                bc_rms=float(np.sqrt(np.mean(ul ** 2 + ur ** 2) / 2)),
                max_abs_u=float(np.max(np.abs(up))),
                rms_u=float(np.sqrt(np.mean(up ** 2))))


# ------------------------------------------------------------------- sweep ---
def sweep(settings, label=""):
    """Run a list of config dicts and print the totals side by side.

    Valid only for settings that hold alpha fixed, because for a fixed alpha the
    total is the thing being descended and the runs are directly comparable.
    Across different alpha the values sit on different points of the trade-off
    surface and only the leaderboard can rank them."""
    saved, rows = {}, []
    for cfg in settings:
        for k, v in cfg.items():
            saved.setdefault(k, globals()[k])
            globals()[k] = v
        tag = ", ".join(f"{k}={v}" for k, v in cfg.items())
        print(f"\n=== {label} {tag} ".ljust(78, "=") + "\n", flush=True)
        r = run(verbose=True)
        rows.append((tag, r["L1"], r["L2"], r["L3"], r["total"],
                     r["info"]["iters"], r["info"]["refused"], r["seconds"]))
    for k, v in saved.items():                     # restore
        globals()[k] = v

    print(f"\n{'config':<40}{'L1':>10}{'L2':>10}{'L3':>10}{'total':>11}"
          f"{'iters':>7}{'refd':>6}{'s':>6}")
    print("-" * 100)
    best = min(row[4] for row in rows)
    for tag, l1, l2, l3, tot, it, rf, sec in rows:
        star = " *" if tot == best else "  "
        print(f"{tag:<40}{l1:>10.3e}{l2:>10.3e}{l3:>10.3e}{tot:>11.4e}"
              f"{it:>7d}{rf:>6d}{sec:>6.0f}{star}")
    return rows


# ------------------------------------------------------------------ plots ----
def make_plots(r, outdir, tag="best"):
    if not HAVE_PLT:
        print("  matplotlib unavailable, skipping plots")
        return
    log = r["log"]
    arr = lambda k: np.array([e[k] for e in log])
    q, L1, L2, L3 = arr("q"), arr("L1"), arr("L2"), arr("L3")
    g1, g2, g3 = arr("g1"), arr("g2"), arr("g3")
    c12, c13, c23 = arr("c12"), arr("c13"), arr("c23")
    ref = arr("ref")
    tsz = arr("t")
    native = r["codec"].to_native(r["theta"])
    ev = r["info"].get("events", [])

    # d_refresh is deliberately absent from the colour map: there are dozens of
    # them and the vertical lines would swamp the panels.
    colour = {"reset": "tab:red", "tail": "tab:purple", "tail_probe": "tab:green"}

    def mark(a):
        for qq, kind in ev:
            c = colour.get(kind)
            if c is not None:
                a.axvline(qq, color=c, ls=":", lw=.7, alpha=.6)

    # --- Figure 1: optimiser behaviour -------------------------------------
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    fig.suptitle(f"Optimiser diagnostics ({tag})")

    a = ax[0, 0]
    a.semilogy(q, L1, lw=.8, label="L1 pde")
    a.semilogy(q, L2, lw=.8, label="L2 initial")
    a.semilogy(q, L3, lw=.8, label="L3 boundary")
    a.axvline(WARMUP, color="k", ls=":", lw=1)
    mark(a)
    a.set_xlabel("oracle query"); a.set_ylabel("loss")
    a.set_title("individual objectives (black = handover)")
    a.legend(); a.grid(alpha=.3)

    a = ax[0, 1]
    a.semilogy(q, ref, lw=.7, color="0.6", label="every query")
    a.semilogy(q, np.minimum.accumulate(ref), lw=1.4, color="tab:red",
               label="best so far (submitted)")
    mark(a)
    a.set_xlabel("oracle query"); a.set_ylabel("fixed reference  w_ref . L")
    a.set_title("reference scalarisation"); a.legend(); a.grid(alpha=.3)

    a = ax[0, 2]
    a.semilogy(q, g1, lw=.8, label=r"$\|\nabla L_1\|$")
    a.semilogy(q, g2, lw=.8, label=r"$\|\nabla L_2\|$")
    a.semilogy(q, g3, lw=.8, label=r"$\|\nabla L_3\|$")
    a.set_xlabel("oracle query"); a.set_title("per-term gradient norms")
    a.legend(); a.grid(alpha=.3)

    a = ax[1, 0]
    a.plot(q, c12, lw=.6, label="cos(g1,g2)")
    a.plot(q, c13, lw=.6, label="cos(g1,g3)")
    a.plot(q, c23, lw=.6, label="cos(g2,g3)")
    a.axhline(0, color="k", lw=.8); a.set_ylim(-1, 1)
    a.set_xlabel("oracle query"); a.legend(); a.grid(alpha=.3)
    a.set_title("gradient conflict (-1 = stationarity of the weighted sum)")

    a = ax[1, 1]
    good = np.isfinite(tsz)
    a.semilogy(q[good], np.maximum(tsz[good], 1e-12), ".", ms=3)
    a.set_xlabel("oracle query"); a.set_ylabel("accepted step length t")
    a.set_title("line-search step lengths"); a.grid(alpha=.3)

    a = ax[1, 2]
    a.bar(["accepted", "probes"], [r["kept"], r["probes"]],
          color=["tab:green", "tab:orange"])
    per = r["queries"] / max(r["kept"], 1)
    a.set_title(f"budget {r['queries']}/{TOTAL_BUDGET}  "
                f"({per:.2f} queries per accepted step)")
    for i, v in enumerate([r["kept"], r["probes"]]):
        a.text(i, v, str(v), ha="center", va="bottom")

    fig.tight_layout()
    fig.savefig(f"{outdir}/fig_optimiser_{tag}.png", dpi=110)
    plt.show()

    # --- Figure 2: the solution --------------------------------------------
    x = np.linspace(-1, 1, 201); t = np.linspace(0, 1, 101)
    X, T = np.meshgrid(x, t, indexing="ij")
    U = predict_u(native, np.stack([X.ravel(), T.ravel()], -1)).reshape(201, 101)

    fig, ax = plt.subplots(2, 2, figsize=(13, 8.5))
    fig.suptitle(f"Solution at the submitted parameters ({tag})")

    im = ax[0, 0].imshow(U.T, origin="lower", aspect="auto",
                         extent=[-1, 1, 0, 1], cmap="RdBu_r", vmin=-1.1, vmax=1.1)
    ax[0, 0].set_xlabel("x"); ax[0, 0].set_ylabel("t"); ax[0, 0].set_title("u(x,t)")
    fig.colorbar(im, ax=ax[0, 0])

    a = ax[0, 1]
    for tt in (0.0, 0.25, 0.5, 0.75, 1.0):
        j = int(round(tt * 100))
        a.plot(x, U[:, j], label=f"t={t[j]:.2f}")
    a.plot(x, -np.sin(np.pi * x), "k--", lw=1, label="IC")
    a.set_xlabel("x"); a.set_ylabel("u"); a.legend(fontsize=8); a.grid(alpha=.3)
    a.set_title("snapshots (a steepening front near x=0 is the signature)")

    a = ax[1, 0]
    xi = np.linspace(-1, 1, 401)
    u0 = predict_u(native, np.stack([xi, np.zeros_like(xi)], -1))
    a.plot(xi, u0, label="u(x,0)")
    a.plot(xi, -np.sin(np.pi * xi), "k--", label="target")
    a.plot(xi, u0 + np.sin(np.pi * xi), color="tab:red", label="error")
    a.set_xlabel("x"); a.legend(); a.grid(alpha=.3); a.set_title("initial condition")

    a = ax[1, 1]
    tb = np.linspace(0, 1, 201)
    a.plot(tb, predict_u(native, np.stack([-np.ones_like(tb), tb], -1)),
           label="u(-1,t)")
    a.plot(tb, predict_u(native, np.stack([np.ones_like(tb), tb], -1)),
           label="u(+1,t)")
    a.axhline(0, color="k", ls="--", lw=.8)
    a.set_xlabel("t"); a.legend(); a.grid(alpha=.3); a.set_title("boundary condition")

    fig.tight_layout()
    fig.savefig(f"{outdir}/fig_solution_{tag}.png", dpi=110)
    plt.show()

    # --- Figure 3: structural diagnostics -----------------------------------
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.2))
    fig.suptitle(f"Structural diagnostics ({tag})")

    try:   # PDE residual by autograd, AFTER the run, at the final parameters
        nx, nt = 121, 61
        xr, tr = np.linspace(-1, 1, nx), np.linspace(0, 1, nt)
        Xr, Tr = np.meshgrid(xr, tr, indexing="ij")
        ref_t = native[0] if isinstance(native, (list, tuple)) else (
            native[list(native)[0]] if isinstance(native, dict) else native)
        Z = torch.tensor(np.stack([Xr.ravel(), Tr.ravel()], -1),
                         dtype=ref_t.dtype, requires_grad=True)
        u = net_forward(native, Z).reshape(-1)
        gr = torch.autograd.grad(u.sum(), Z, create_graph=True)[0]
        u_x, u_t = gr[:, 0], gr[:, 1]
        u_xx = torch.autograd.grad(u_x.sum(), Z, create_graph=True)[0][:, 0]
        R = (u_t + u * u_x - NU * u_xx).detach().numpy().reshape(nx, nt)
        im = ax[0].imshow(np.log10(np.abs(R.T) + 1e-16), origin="lower",
                          aspect="auto", extent=[-1, 1, 0, 1], cmap="magma")
        fig.colorbar(im, ax=ax[0])
    except Exception as e:
        print(f"  (residual plot skipped: {e})")
    ax[0].set_title(r"$\log_{10}|N[u]|$ : where the PDE is unsatisfied")
    ax[0].set_xlabel("x"); ax[0].set_ylabel("t")

    Um = predict_u(native, np.stack([(-X).ravel(), T.ravel()], -1)).reshape(201, 101)
    im = ax[1].imshow(np.abs(U + Um).T, origin="lower", aspect="auto",
                      extent=[-1, 1, 0, 1], cmap="viridis")
    fig.colorbar(im, ax=ax[1])
    ax[1].set_title("|u(x,t) + u(-x,t)| : u* is odd in x")
    ax[1].set_xlabel("x"); ax[1].set_ylabel("t")

    ax[2].hist(r["theta"].numpy(), bins=70, color="tab:blue")
    ax[2].set_yscale("log"); ax[2].set_title("final parameter distribution")

    fig.tight_layout()
    fig.savefig(f"{outdir}/fig_diagnostics_{tag}.png", dpi=110)
    plt.show()

    print("  wrote fig_optimiser / fig_solution / fig_diagnostics PNGs")


# --------------------------------------------------------------------- I/O ---
def find_test():
    for pat in ("/kaggle/input/*/test.csv", "/kaggle/input/*/*/test.csv",
                "test.csv", "*/test.csv"):
        hits = glob.glob(pat)
        if hits:
            return hits[0]
    return None


def write_submission(r, test_csv, path):
    rows = list(csv.DictReader(open(test_csv, newline="")))
    cols = {c.lower(): c for c in rows[0]}
    xc, tc, idc = cols.get("x"), cols.get("t"), cols.get("id")
    if xc is None or tc is None:
        raise RuntimeError(f"test.csv columns {list(rows[0])}, expected x and t")
    X = np.array([[float(rr[xc]), float(rr[tc])] for rr in rows])
    ids = [rr[idc] for rr in rows] if idc else list(range(len(rows)))
    u = predict_u(r["codec"].to_native(r["theta"]), X)
    with open(path, "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["id", "u"])
        for i, val in zip(ids, u):
            wtr.writerow([i, f"{val:.10f}"])
    print(f"  wrote {path}: {len(u)} rows, u in [{u.min():.4f}, {u.max():.4f}]")


def write_trace(r, path):
    keys = ["q", "phase", "L1", "L2", "L3", "g1", "g2", "g3",
            "c12", "c13", "c23", "ref", "w1", "w2", "w3", "accepted", "t"]
    with open(path, "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(keys)
        for e in r["log"]:
            wtr.writerow([e[k] for k in keys])
    print(f"  wrote {path}")


# =============================================================================
if __name__ == "__main__":
    print(f"PyTorch {torch.__version__} | threads={N_THREADS} | seed={SEED}")
    cd = Codec(H.initial_parameters())
    print(f"theta: {cd.kind}, {len(cd.shapes)} tensors, p={cd.p}, dtype={cd.dtype}")
    print(f"test.csv: {find_test()}")

    sdg = store_dg_mode()
    slot_kb = (5 if sdg else 2) * 8 * cd.p / 1024
    cap = M_MEM if M_MEM is not None else TOTAL_BUDGET
    print(f"config: warmup={WARMUP} seed_pairs={SEED_PAIRS} "
          f"m={'unlimited' if M_MEM is None else M_MEM} store_dg={sdg} "
          f"({slot_kb:.0f} kB/slot, <= {cap * slot_kb / 1024:.0f} MB) "
          f"shrink={SHRINK_FRAC} gamma_avg={GAMMA_AVG}")
    print(f"        precond={PRECOND}/win{PRECOND_WIN} clip={D_CLIP} "
          f"adaptD={D_ADAPT}/every{D_REFRESH}/b{D_EMA_B} "
          f"max_ls={MAX_LS}/{MAX_LS_EMPTY}/{MAX_LS_WARM} nonmono={NONMONO}")
    print(f"weights: end={W_END} start={W_START} anneal_q={ANNEAL_Q} "
          f"ref={W_REF}\n")

    r = run()
    d = diagnostics(r["theta"], r["codec"])
    i = r["info"]

    print(f"\nbudget {r['queries']}/{TOTAL_BUDGET} | accepted {r['kept']} | "
          f"probes {r['probes']} | "
          f"{r['queries'] / max(r['kept'], 1):.2f} queries per step")
    print(f"lbfgs: iters={i['iters']} resets={i['resets']} rejects={i['rejects']} "
          f"seeded={i['seeded']} mem={i['mem']} ({i['mem_mb']:.0f} MB) "
          f"refused={i['refused']} dropped={i['dropped']} | {r['seconds']:.0f}s")
    print(f"precond: refreshes={i['d_refreshes']} "
          f"clipping on {i['d_clip_events']} of them "
          f"(worst {i['d_clip_max']} coords, last {i['d_clip_last']})")
    print(f"L1={r['L1']:.4e}  L2={r['L2']:.4e}  L3={r['L3']:.4e}  "
          f"total={r['total']:.4e}")
    print(f"IC rms {d['ic_rms']:.3e} | BC rms {d['bc_rms']:.3e} | "
          f"antisym {d['antisym_rms']:.3e} | max|u| {d['max_abs_u']:.4f}")

    outdir = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
    write_trace(r, f"{outdir}/trace_best.csv")
    if MAKE_PLOTS:
        make_plots(r, outdir, "best")
    test = find_test()
    if test:
        write_submission(r, test, f"{outdir}/submission.csv")
    else:
        print("  !! test.csv not found, no submission written")

    # Offline sweeps (no submissions needed, alpha held fixed):
    #     sweep(SWEEPS["memory"], "memory")
    #     sweep(SWEEPS["gamma"],  "gamma")
    #     sweep(SWEEPS["adaptD"], "adaptD")
    # One group at a time; memory and adaptD interact.
