APL 745 - Practical 2: Optimisation in Deep Learning
=====================================================

Kaggle display name : 2022AM11219
Name                : Atharva Anand Soni
Entry number        : 2022AM11219
PyTorch version     : 2.10.0+cpu
Python / platform   : CPU, float64 (enforced by the harness)
Threads             : torch.set_num_threads(4)  -- IMPORTANT: the reproducibility
                      re-run must use the same value, because CPU reduction order
                      can depend on it.
Seed                : 0, set before any harness call (see seed_all)
Main file           : q2_solution.py   (run as `python q2_solution.py`)

AI assistance
-------------
Claude (Anthropic) was used to help design and refactor the optimiser. Every line
of the update rule is understood and defensible; the reasoning behind each design
choice is recorded in the comments of q2_solution.py and summarised below.


RULE COMPLIANCE
===============
* No torch.optim, no scipy.optimize, no library optimiser. Adam, the L-BFGS
  two-loop recursion, the line search and the curvature-memory management are
  all hand written in q2_solution.py.
* pinn_harness.py is imported and never edited. The model is untouched: no added
  layers, no input/output rescaling, no ansatz. All scaling happens inside the
  update rule, which the specification explicitly permits ("adaptive
  per-coordinate scaling").
* Everything that steers the run comes from oracle.gradients(theta).
  H.loss_terms and H.network_forward are called ONLY after the final query, at
  the submitted parameters, for reporting and plots.
* All randomness is seeded before the first harness call.
* numpy / matplotlib / csv are used only for plotting, file I/O and post-run
  diagnostics, never for the parameter update.


(i)(a) THE UPDATE RULE
======================
In the notation of the problem sheet, sigma is not restricted to the
weighted-gradient family; the step is

    theta_{k+1} = theta_k + t_k * d_k

with d_k a quasi-Newton direction built from the history H_k and t_k chosen by a
backtracking line search. Written out, the run has three phases.

Phase A, queries 1..40 -- hand-written Adam on the scalarised objective
f = alpha . L with alpha = (1,1,1) normalised onto the simplex and scaled by 3.
Its purpose is not to converge: Adam is first-order and would need tens of
thousands of steps here, while the whole budget is 1500. It has three jobs:
  1. leave the badly conditioned neighbourhood of theta_0, where curvature pairs
     would be worthless;
  2. produce the diagonal initial Hessian D (below);
  3. produce curvature pairs (s, dG) from consecutive iterates, which are pushed
     into the L-BFGS memory before the first quasi-Newton direction is computed.
Job 3 costs ZERO queries -- those gradients were already paid for -- and removes
the cold start in which the first 10-20 L-BFGS iterations degenerate into
preconditioned steepest descent with a guessed step length.

Phase B, remaining queries -- cautious, non-monotone, diagonally preconditioned
L-BFGS. The direction is d_k = -H_k g_k from the Nocedal two-loop recursion with
memory m = 300. The initial Hessian is H0 = gamma_k * D, where D is a
mean-normalised diagonal built from a mean-square gradient estimate and gamma_k
is the usual self-scaling factor recomputed in the D metric so the two scalings
do not compound. D is REFRESHED every 50 accepted iterations from an EMA of the
squared scalarised gradient at accepted iterates -- again at zero query cost.
This is admissible because D is the initial Hessian approximation, not part of
the stored curvature: the memory holds s and the gradient difference, which are
properties of the objective, whereas H0 is only the metric, and textbook L-BFGS
already replaces H0 every single iteration through the scalar gamma_k.

Line search: Armijo backtracking with the unit step tried first, against a
non-monotone reference (the worst of the last 3 accepted values), with
safeguarded quadratic interpolation on failure and one optional expansion probe.
The cost model drove this choice. A quasi-Newton unit step is accepted almost
always, and the gradient returned there is exactly the one the next iteration
needs, so an iteration costs ~1 query, where a strong-Wolfe search costs ~2-2.5.
Measured: 1.00 queries per accepted step.

Curvature admission: the Li-Fukushima cautious test. Armijo alone does not
guarantee s.y > 0, so rather than spend extra queries forcing the curvature
condition, a pair that would break positive definiteness of H is simply refused.

Memory representation: each slot stores s and y. When a weight schedule is
active the slot instead stores the full 3 x p per-term gradient difference dG,
so that y = alpha . dG can be re-derived whenever alpha moves. This is what
makes a time-varying alpha compatible with a quasi-Newton method at all: with a
scalar y, curvature measured under one objective would silently be mixed into a
direction computed for another.

Failure handling: a line-search failure shrinks the trial step and drops the
oldest half of the memory; three consecutive failures hand the remaining budget
to preconditioned Adam. The run never terminates early, because unused budget is
forfeited, never banked.

Point selection: the submitted theta_hat is the best point ever visited under a
FIXED reference scalarisation (1,1,1), tracked at every query. Every point the
run visited was measured, and this is the best of them by the only criterion
available. No heuristic tie-break is applied -- selecting anything else would
mean deliberately submitting a point known to be worse on the observable in the
hope that it is better on the unobservable.


(i)(b) TRAJECTORY, AND WHY THE VALUES DO NOT ESTABLISH SUCCESS
=============================================================
Final rule, full trace in trace_best.csv, plotted in fig_optimiser_best.png.

    query    L1 (pde)    L2 (initial)  L3 (boundary)
      40     1.337e-02   2.673e-01     3.343e-02      <- handover to L-BFGS
     100     4.08e-02    5.44e-02      1.52e-03
     300     8.32e-03    4.30e-03      2.67e-05
     500     8.75e-04    2.18e-04      5.26e-06
     700     2.16e-04    4.84e-05      1.30e-06
     900     8.48e-05    1.77e-05      4.58e-07
    1100     3.83e-05    8.47e-06      1.62e-07
    1300     2.08e-05    5.47e-06      5.01e-08
    1500     1.42e-05    2.12e-06      4.34e-08

  Final: L1 = 1.4165e-05, L2 = 2.1170e-06, L3 = 4.3447e-08,
         total = 1.6326e-05

Why this does not establish success. By (P2), every pairwise intersection
Z_i ∩ Z_j contains points of maximal merit, so driving any two terms to zero
says nothing about E; only the triple intersection is both small and good. By
(P1) the bound E <= omega(L1+L2+L3) is through an unknown omega that may be
severe, so a small total does not imply a small E at any prescribed tolerance.
The trace above is a statement about the observable objective, and a weighted sum
can terminate at a point of large E while appearing perfectly converged. The only
evidence about E is the public leaderboard.

Two oracle-free structural checks were computed AFTER the run, at the submitted
parameters only, as sanity checks rather than as selection criteria (u* is odd in
x, so a large antisymmetry residual would indicate the wrong function):
    IC rms 1.560e-03 | BC rms 2.269e-04 | antisymmetry rms 1.737e-03
These were deliberately NOT used to choose between candidate runs, because
evaluating network_forward at a candidate's parameters in order to select
theta_hat would be an evaluation steering the run without passing through the
oracle.


(ii)(a) WEIGHT POLICIES
=======================
<<< FILL IN: at least three policies -- one constant and at least two varying --
    each with the public-leaderboard RMSE you actually measured.
    The code supports:
      - constant alpha via W_END, e.g. (1,1,1) and (1,1,0.2)
      - cosine-annealed alpha via W_START -> W_END over ANNEAL_Q queries,
        e.g. W_START=(1,3,3) -> W_END=(1,1,1)
    Report the measured RMSE for each; state clearly which numbers are
    leaderboard measurements and which are offline totals. >>>

Note on comparability: across different alpha the loss values sit on different
points of the trade-off surface and are NOT comparable to each other, so only the
leaderboard can rank weight policies. For a fixed alpha the total IS the thing
being descended, so variants that hold alpha fixed can be ranked offline.

Observation motivating the (1,1,0.2) test: at the end of the run L3 = 4.34e-08
against L1 = 1.42e-05, i.e. the boundary term is over-satisfied by nearly three
orders of magnitude, so weight spent on it is weight not spent on L1 and L2.


(ii)(b) STEP-SIZE SCHEDULES
===========================
<<< FILL IN: at least three schedules under your best weight policy, with the
    measurement for each. Candidates actually available in the code:
      - Armijo backtracking with unit initial step (the final rule)
      - fixed step (set the line search to accept t0 without backtracking)
      - Adam-only cosine-decayed schedule (LR0 -> LR1), i.e. WARMUP = 1500 >>>


(ii)(c) WHICH LEVER MATTERED MORE
=================================
<<< FILL IN from your own measurements. Support the claim with the numbers in
    (ii)(a) and (ii)(b), not with published advice. >>>

What the measurements did show unambiguously on this instance is that the
step-size mechanism was not the binding constraint by the end: the line search
converged to 1.00 queries per accepted step with the expansion branch never
firing, so there was no further efficiency to recover there. The measured gains
came instead from the quality of the direction -- curvature memory size, and the
diagonal metric H0.


(ii)(d) BUDGET ACCOUNTING
=========================
    Total budget                  1500
    Adam warm start                 40   (all kept; also produced D and the
                                          seed curvature pairs at no extra cost)
    L-BFGS iterations             1454
    Queries on KEPT steps          1494
    Queries on rejected probes        6
    Queries per accepted step      1.00
    Line-search failures              0
    Memory resets                     0
    Curvature pairs refused           1  (cautious filter)
    Seed pairs from warm start    24/25  (zero query cost)
    Adaptive H0 refreshes            29  (zero query cost)

Every one of the 1500 queries was spent; the run does not stop early under any
condition. 99.6% of the budget went to steps that were kept.


(iii)(b) USE OF THE PUBLIC LEADERBOARD
======================================
The public split is 30% of 25 250 points, i.e. ~7 575 points, and is a uniform
random sample of the same point set, so its MSE is an unbiased estimate of the
full-test MSE. It is nevertheless a finite sample, and with five submissions per
day it is a scarce measurement as well as a noisy one.

How it was used:
  - Variants that hold alpha fixed were ranked OFFLINE by the total objective at
    q = 1500, which costs no submissions and is a legitimate ranking because for
    a fixed alpha the total is exactly the quantity being descended.
  - Submissions were reserved for the questions that offline totals CANNOT
    answer, namely comparisons across different alpha, where the loss values sit
    on different points of the trade-off surface.
  - <<< FILL IN: how many submissions you actually used and on what >>>

How over-reading was avoided:
  - Differences of a few percent between two public RMSEs were not treated as
    real, since two entries close on ~7 575 sampled points can invert on the
    private 70%.
  - Only differences large compared with that sampling noise were acted on.
  - The final selection kept one low-variance entry (the equal-weight rule,
    whose behaviour is well characterised across many offline runs) rather than
    selecting two entries that both depended on the same small public margin.
  - No attempt was made to fit anything to the public split; the submitted point
    is chosen by the fixed reference scalarisation computed from oracle output
    alone, so the leaderboard was used to choose BETWEEN runs, never to choose a
    point WITHIN a run.


(iii)(c) REPRODUCIBILITY
========================
    python q2_solution.py

runs the whole pipeline from the supplied initial weights and writes
submission.csv. The constants at the top of q2_solution.py are the submitted
configuration. Seeding is done by seed_all(0) before any harness call, so that
theta_0 and the collocation sample sets are the frozen ones.

Verified: re-running the file from the supplied initial weights reproduces the
submitted predictions to within 1e-6 per point, with threads = 4.

The file also contains a sweep() helper used during development to compare
configurations. It is NOT invoked on a normal run -- the __main__ block performs
a single run() with the constants above -- and it restores the module globals it
patches. It is included because the code is read as well as re-run, and it
documents how the reported comparisons were produced.


FILES IN THIS ARCHIVE
=====================
    q2_solution.py   the complete optimiser (all user-defined functions, each
                     with a description in its docstring)
    README.txt       this file
    <<< optionally: trace_best.csv, fig_optimiser_best.png,
        fig_solution_best.png, fig_diagnostics_best.png >>>
