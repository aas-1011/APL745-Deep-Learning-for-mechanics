======================================================================
README.txt   APL 745, Practical 4
Displacement reconstruction for a base-isolated structure
Recurrent network (LSTM) in NumPy with hand-derived BPTT
======================================================================

Name                       : Atharva Anand Soni
Entry number               : 2022AM11219
Kaggle display name        : 2022AM11219
Kaggle username            : kangaroo102
Competition                : apl745-p4-isolator
Public leaderboard score   : 1.29 (RMSE, cm)

----------------------------------------------------------------------
1. RULE COMPLIANCE
----------------------------------------------------------------------
- Libraries: NumPy (model, gradients, optimiser, physics simulations),
  pandas (CSV reading and writing only), matplotlib (plots only), and the
  Python standard library (time).
- No automatic differentiation of any kind. No torch, tensorflow, jax,
  keras or sklearn. No attention, no transformer, no windowed MLP, no
  temporal convolution, no tree or boosting models.
- The predictor is a recurrent network: a single-layer LSTM. Forward pass,
  backward pass (BPTT), Adam, gradient clipping and weight decay are all
  written by hand in NumPy.
- Every input feature is computed from the acceleration channel ag only,
  by my own code. The displacement channel x is never used as an input;
  it is used only as the training target (and, in the offline grid
  search of Section 4.2, to choose the parameters of the physics
  simulations).
- All randomness comes from np.random.default_rng(seed) with fixed seeds
  (Section 8).
- The starter functions load_data, write_submission, check_gradient and
  _check_one_array are used unchanged, except that load_data reads
  train.csv / test.csv (the files supplied in my Kaggle dataset are
  uncompressed) instead of train.csv.gz / test.csv.gz.

----------------------------------------------------------------------
2. DATA OBSERVATIONS THAT SHAPED THE DESIGN
----------------------------------------------------------------------
- 160 training records (ag and x), 64 test records (ag only), dt = 0.02 s.
- The test records are different from the training records:
    record length, median (range): train 3752 steps (3002 to 4488),
                                   test  4782 steps (3036 to 5984)
    peak |ag|, median (max)      : train 3.16 (5.23) m/s^2,
                                   test  4.93 (6.82) m/s^2
  So the test set is longer and shaken harder than anything in training.
  This drove the choice of validation scheme (Section 6), of input
  features that scale with shaking intensity (a linear skip path plus
  physics-based oscillator responses), and of a long truncation length.
- Predicting x = 0 everywhere gives RMSE of about 4.3 cm on training.
- In quiet gaps between bursts the true displacement is not zero. About
  84% of the gap signal energy is a constant offset per gap (residual
  displacement after yielding). The noise floor (std of consecutive
  differences / sqrt(2) in gaps) is about 0.15 cm.

----------------------------------------------------------------------
3. MODEL ARCHITECTURE
----------------------------------------------------------------------
Type: one LSTM layer, hidden width H = 128, input width D = 72, scalar
output, with a linear skip connection from the input to the output.

Parameters (6 arrays, 103,113 trainable parameters in total):
  Wx : (72, 512)   input-to-gate weights      72*512  = 36,864
  Wh : (128, 512)  hidden-to-gate weights     128*512 = 65,536
  b  : (512,)      gate biases                          512
  Wy : (128, 1)    hidden-to-output weights             128
  Wu : (72, 1)     input-to-output (skip) weights        72
  by : (1,)        output bias                            1
  The 512 gate columns are four blocks of 128 in the order
  [input gate i | forget gate f | candidate g | output gate o].

Forward pass for one record (row-vector convention, u_t = input feature
vector at step t, h_0 = c_0 = 0 at the start of every record):

  z_t = u_t Wx + h_{t-1} Wh + b           (z_t has 4H entries)
  [z_i, z_f, z_g, z_o] = split(z_t)
  i_t = sigmoid(z_i)      f_t = sigmoid(z_f)
  g_t = tanh(z_g)         o_t = sigmoid(z_o)
  c_t = f_t .* c_{t-1} + i_t .* g_t
  h_t = o_t .* tanh(c_t)
  y_t = h_t Wy + u_t Wu + by              (scalar, scaled displacement)

  The skip term u_t Wu lets the prediction scale linearly with the
  physics features (important because test shaking is stronger than
  training shaking). The LSTM then only has to learn the nonlinear and
  history-dependent correction.
  (.* means element-wise product.)

Initialisation:
  Wx ~ N(0,1) / sqrt(D) * 0.5
  Wh : each of the four 128x128 blocks is an orthogonal matrix (QR of a
       Gaussian matrix)
  b  : zeros, except the forget-gate block = 2.0 (to hold slow state)
  Wy ~ N(0,1) * 0.1,   Wu = 0,   by = 0

Target scaling: x is divided by the global standard deviation of x over
the training set (xs, about 4.3 cm). Predictions are multiplied by xs
afterwards. The loss is therefore the MSE on x up to a constant factor.

Inference: each test record is run through the network in one pass from
t = 0 to the end, with the hidden and cell state carried through the
whole record. This is consistent with training, where the state is also
carried forward across chunk boundaries (only the gradient is cut).

----------------------------------------------------------------------
4. INPUT FEATURES (72 per time step, all computed from ag only)
----------------------------------------------------------------------
Reasoning: the isolator is a soft, hysteretic device whose state
(displacement, yielding, plastic offset, damage) depends on the whole
shaking history. Instead of making the network discover everything from
raw ag, I give it the responses of simple physical oscillators driven by
the same ag, plus history summaries. ag is in m/s^2 and every simulated
displacement is in cm.

Group A, direct signal features (3)
  ag, first difference of ag, |ag|.

Group B, ground-velocity proxies and intensity (6)
  Leaky integrals of ag, acc = decay*acc + ag*dt, for decay = 0.98,
  0.995, 0.999 (3).
  log1p( sqrt( cumulative sum of ag^2 * dt ) )   (cumulative intensity)
  log1p( running maximum of |ag| )               (peak so far)
  time / 100 s.

Group C, burst bookkeeping (2)
  An activity envelope env = 0.99*env + 0.01*|ag| is thresholded at
  0.05. Features: log1p(time since last active, in s) and a burst
  counter that increments when activity restarts after more than 100
  quiet steps (2 s).

Group D, linear SDOF oscillator responses (8)
  Displacement of a linear single-degree-of-freedom oscillator driven by
  ag, integrated with the Newmark average-acceleration method:
  damping 5% at periods 0.5, 1, 2, 3, 4, 6 s (6 features), and lightly
  damped (2%) at periods 2 and 4 s (2 features) to capture free ringing.

Group E, nonlinear hysteretic (bilinear elastoplastic) oscillators (32)
  The device is hysteretic, so I simulate 8 bilinear oscillators (the
  "bank") with my own explicit time-stepping code. For one oscillator
  with period P, yield displacement yd (cm), post-yield ratio alpha and
  damping ratio zeta (w = 2*pi/P, c = 2*zeta*w), per time step:
    v  += (-ag_cm - c*v - f) * dt            (ag_cm = 100*ag)
    x_new = x + v*dt ;  dx = x_new - x
    z_new = clip(z + dx, -yd, +yd)           (elastic part of the motion)
    dxp   = dx - (z_new - z)                 (plastic increment)
    xp   += dxp                              (plastic offset)
    energy += (1-alpha) * w^2 * z_new * dxp  (dissipated energy)
    f = w^2 * (alpha*x_new + (1-alpha)*z_new)
  Four outputs per oscillator: displacement x, restoring force f,
  plastic offset xp, log1p(max(energy, 0)). That is 8 x 4 = 32 features.
  This gives the network the nonlinear loop shape, yielding and residual
  offsets, which scale sensibly with shaking intensity.

Group F, history-persistence features (21)
  Aimed at the quiet-gap offsets and the history dependence of the
  response:
  - log(EMA(|ag|) + 1e-3) with time constants 0.5 s and 3 s (2)
  - log1p(time until the next active period, s) (1). This uses future
    acceleration, which is allowed because the whole ag record is
    available for every test record.
  - EMA (time constants 3 s and 10 s) of the simulated displacement and
    of the plastic offset, for the first 3 bank oscillators (3 x 2 x 2
    = 12)
  - for the first 2 bank oscillators: the plastic offset held at its
    value at the end of the last active period, and that held value
    decayed with time constants 5 s and 20 s (2 x 3 = 6)

Total: 3 + 6 + 2 + 8 + 32 + 21 = 72.

Normalisation: each feature is standardised with its mean and standard
deviation over the training records (saved in meta.npz).

4.2 How the oscillator bank was chosen
  Grid search over 96 candidates (periods 2.0, 2.5, 3.0, 3.5 s; yields
  3, 5, 7, 10 cm; alpha 0.2, 0.3, 0.5; zeta 0.02, 0.05) on 30 randomly
  chosen training records (rng seed 7) from the non-validation part of
  the training data. Each candidate's simulated displacement is fitted to
  the true x with one best-fit scale factor per record; the score is
  (fit RMSE over all samples) + (fit RMSE over quiet-gap samples). For
  each (period, yield) cell the best (alpha, zeta) is kept and the 8
  best cells form the bank:
    (period, yield, alpha, zeta) =
    (2.0, 3.0, 0.2, 0.05), (2.5, 5.0, 0.3, 0.05), (2.5, 7.0, 0.3, 0.05),
    (2.5, 3.0, 0.3, 0.05), (2.0, 5.0, 0.2, 0.05), (2.5, 10.0, 0.3, 0.05),
    (3.0, 5.0, 0.5, 0.05), (3.0, 7.0, 0.5, 0.05)
  The fitted scale factors are used only for this selection. They are
  not used at inference. The network receives the unscaled simulation.

----------------------------------------------------------------------
5. TRAINING PROCEDURE AND THE HAND-DERIVED BPTT
----------------------------------------------------------------------
Loss: mean squared error on the scaled displacement,
  L = (1/N) * sum_t m_t * (y_t - x_t)^2
where m_t is a mask (1 for real time steps, 0 for padding) and N is the
number of real steps in the chunk.

Batching: 16 records per batch (random order each epoch), padded to the
longest record and masked.

Truncated BPTT:
  - Each batch is cut into chunks of 1500 steps (30 s). The position of
    the first chunk boundary is a random offset in [0, 1500), redrawn
    for every batch.
  - The hidden and cell state at the end of a chunk are carried
    forward as the initial state of the next chunk (so the forward pass
    is continuous), but no gradient flows across the boundary
    (dh and dc entering the last step of a chunk are zero).
  - One optimiser update is made per chunk.

Optimiser (all hand-written):
  - Adam, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, with bias correction.
  - Learning rate 3e-3 with a per-epoch cosine schedule:
      lr = 3e-3 * (0.02 + 0.98 * 0.5 * (1 + cos(pi * epoch / 25)))
  - Global gradient-norm clipping at 1.0.
  - L2 weight decay 1e-4 added to the gradients of Wx, Wh, Wy, Wu (after
    clipping; biases are not decayed).
  - Gaussian noise of standard deviation 0.05 (in standardised feature
    units) added to the inputs on real time steps during training only.
    The noise is a plain input perturbation and needs no extra gradient.
  - Exponential moving average (EMA) of all parameters, decay
    min(0.995, (1+step)/(10+step)). The EMA weights are used for all
    validation and test predictions.
  - 25 epochs.

5.1 Derivation of backpropagation through time (LSTM + linear skip)
  Notation: row vectors, .* is the element-wise product,
  sigma'(a) = s(1-s) with s = sigma(a), tanh'(a) = 1 - tanh(a)^2.
  Quantities from the forward pass: i_t, f_t, g_t, o_t, c_t, h_t,
  tc_t = tanh(c_t).

  Step 1, output layer. With
    y_t = h_t Wy + u_t Wu + by   and   L = (1/N) sum_t m_t (y_t - x_t)^2
  the gradient with respect to the output is
    dy_t = (2/N) * m_t * (y_t - x_t)
  and
    dWy = sum_t h_t^T dy_t,   dWu = sum_t u_t^T dy_t,
    dby = sum_t dy_t.

  Step 2, gradient into the hidden state (this contains the
  through-time recursion). h_t influences the loss through the output
  at step t and through the pre-activations z_{t+1} at step t+1:
    dh_t = dy_t * Wy^T + dz_{t+1} * Wh^T
  where dz_{t+1} is the gradient with respect to the pre-activations
  at step t+1 (defined below). For the last step of a chunk the second
  term is zero (truncation).

  Step 3, gradient into the cell state (second through-time
  recursion). c_t influences the loss through h_t (via o_t .* tanh(c_t))
  and through c_{t+1} = f_{t+1} .* c_t + ...:
    dc_t = dh_t .* o_t .* (1 - tc_t^2)  +  dc_{t+1} .* f_{t+1}
  with dc_{T+1} = 0 at the end of the chunk. The term dc_{t+1} .* f_{t+1}
  carries the error back along the cell-state path, the "constant error
  carousel".

  Step 4, gate gradients.
    do_t = dh_t .* tc_t
    di_t = dc_t .* g_t
    dg_t = dc_t .* i_t
    df_t = dc_t .* c_{t-1}
  Through the gate non-linearities:
    dz_i = di_t .* i_t .* (1 - i_t)
    dz_f = df_t .* f_t .* (1 - f_t)
    dz_g = dg_t .* (1 - g_t^2)
    dz_o = do_t .* o_t .* (1 - o_t)
    dz_t = [dz_i, dz_f, dz_g, dz_o]   (concatenated, length 4H)

  Step 5, recursion to the previous step and parameter gradients.
    dh_{t-1} (from the recurrence) = dz_t Wh^T
    dc_{t-1} (carry term)          = dc_t .* f_t
  and, accumulated over all steps of the chunk,
    dWx = sum_t u_t^T dz_t
    dWh = sum_t h_{t-1}^T dz_t
    db  = sum_t dz_t
  The loop runs backwards from the last to the first step of the chunk.
  Masked (padded) steps have dy_t = 0, so they contribute no gradient.
  The input features are fixed (not parameters), so no gradient is
  propagated to them.

5.2 Gradient check (starter's check_gradient)
  Run at the start of every execution on a small model: D = 6, H = 5,
  batch 3, 9 time steps, float64, non-zero initial states h0 and c0,
  parameters perturbed from their initial values, masks cutting two of
  the sequences short, 30 random entries probed per array, central
  differences with step 1e-6, loss = the full forward pass through all
  time steps. Maximum relative errors:
    Wx   9.120e-07
    Wh   2.816e-06
    b    2.248e-07
    Wy   7.009e-10
    Wu   1.261e-09
    by   5.821e-11
    OVERALL 2.816e-06   (below the 1e-6 to 1e-5 range expected of a
                         correct backward pass)

----------------------------------------------------------------------
6. VALIDATION SCHEME
----------------------------------------------------------------------
Because the test records are stronger and longer than the training
records, a random validation split would be too optimistic. I use:
  Shifted validation (the main estimate): the 40 training records
  (25%) with the largest peak |ag| are held out and the model is
  trained on the other 120 records. The held-out records have peak
  |ag| from 4.2 to 5.2 m/s^2 (test goes up to 6.8).
  Random holdout (used once, for an intermediate model, Section 7.2):
  40 randomly chosen records (rng seed 123), to separate extrapolation
  error from ordinary generalisation error.
Decisions such as the smoothing windows (Section 7.3) were chosen on
the shifted validation set. The validation score is a single seed.

----------------------------------------------------------------------
7. RESULTS
----------------------------------------------------------------------
7.1 Final model (the submitted configuration)
  Trainable parameters : 103,113
  Gradient check       : 2.816e-06 (Section 5.2)
  Shifted-validation run (trained on 120 records, 25 epochs):
    epoch   train RMSE   validation RMSE (EMA)
      1       2.0134        1.9006
      5       0.9682        1.4827
     10       0.7633        1.3216
     15       0.6256        1.2593
     20       0.5519        1.2286
     25       0.5273        1.2267
    Final training RMSE   : 0.5273 cm
    Final validation RMSE : 1.2267 cm (before smoothing)
    The curve is saved as curve_shifted_val.png.
  Final models (trained on all 160 records, final training RMSE):
    seed 0: 0.5731 cm      seed 1: 0.5677 cm
  Public leaderboard score of the submitted ensemble: 1.29 cm

7.2 Effect of the main design decisions
  These changes were applied one after another (cumulatively), each run
  on the same shifted-validation split, so the table shows the benefit
  of each stage but not the isolated effect of each component. (Stage 4
  also changed the forget-gate bias initialisation from 1.0 to 2.0 and
  the chunk length from 1000 to 1500 together with the new features.)
  1. Baseline: LSTM H=64, 6 simple features (ag, first difference,
     |ag|, leaky velocity, cumulative energy, running max), chunk 200,
     no skip path, no EMA, no regularisation, 30 epochs.
        validation 2.388 at the last epoch (2.346 at the best epoch);
        public 2.53
  2. + linear skip path Wu, 17 features (SDOF responses, leaky
     integrals, intensity, burst bookkeeping, time), H=128, chunk 400,
     EMA of weights, input noise, weight decay, 25 epochs.
        validation 2.2156; public 2.05
  3. + bilinear hysteretic oscillator bank (8 cells x 4 outputs) and two
     lightly damped SDOF features (51 features), chunk 1000.
        validation 1.3570; random holdout (same model design) 0.9722
  4. + history-persistence features, finer oscillator grid search with
     damping options (72 features), chunk 1500, forget bias 2.0.
        validation 1.2267; public 1.29
  The random holdout (0.97) against the shifted validation (1.36) at
  stage 3 shows that most of the remaining difficulty is extrapolation to
  stronger shaking, not ordinary generalisation.

7.3 Post-processing
  The averaged prediction of the two seeds is smoothed with a centred
  moving average (edge-padded) of 7 samples, and the quiet-gap samples
  (found from the activity envelope of ag) are smoothed further with a
  51-sample window. Both windows were chosen on the shifted validation
  set (1.2267 to 1.2257 to 1.2237). The gain is small (0.003 cm), which
  shows the remaining error is not high-frequency noise.

7.4 Error analysis (shifted validation, model of Section 7.1)
  Region          share of samples   share of squared error   RMSE (cm)
  main burst            31.1%               43.0%               1.443
  other bursts          37.2%               44.2%               1.337
  quiet gaps            31.7%               12.8%               0.780
  - Peak ratio (predicted peak / true peak): mean 0.986. Peak
    under-prediction at the largest displacements is slight (the fitted
    trend falls from about 1.0 to about 0.93 at a 62 cm true peak).
  - Burst order RMSE: first 1.168, second 1.570, third 1.322, fourth
    1.788. Before the mainshock 1.121, mainshock 1.503, after the
    mainshock 1.492.
  - Gaps (86 gaps analysed): predicted gap mean displacement correlates
    0.87 with the true gap mean; the simulated plastic offset correlates
    0.66 with it. The residual in gaps is mostly low-frequency offset
    error (67% of the residual energy below 0.3 Hz).
  - A few records dominate the error: the worst record (train_138) alone
    is about a tenth of the squared error.
  - In-sample error on 40 training records of the same model: 0.529 cm.
  Saved figures: diag1_*.png (record RMSE vs peak ag), diag2_ratio_*.png
  (peak ratio), diag3_*.png (worst three records), diag4_*.png (quiet
  gaps), gap_offsets_*.png, gap_worst6_*.png.

7.5 Validation estimate against leaderboard score
  Validation estimate 1.2267 (single model trained on 120 records, 40
  strongest held out) against public score 1.29 (two-seed ensemble
  trained on all 160 records, about 19 public test records). The two
  numbers agree to about 0.06 cm. Reasons they differ: the public set
  has only about 19 records, so it is noisy, and a few hard records can
  move it by that amount; the test shaking is stronger and the records
  longer than even the strongest validation records (peak |ag| up to
  6.8 against 5.2), so extrapolation error is larger on test; and the
  final models were trained on 33% more data and averaged over two
  seeds, which reduces error. The shifted validation score was a much
  better predictor of the leaderboard than the random holdout would have
  been.

----------------------------------------------------------------------
8. REPRODUCIBILITY
----------------------------------------------------------------------
Seeds: weight initialisation, record order, chunk offsets and input
noise use np.random.default_rng(seed) with seed 0 for the validation
run and seeds 0 and 1 for the two final models. The oscillator-bank
record selection uses seed 7; the random-holdout split uses seed 123;
the gradient check uses seed 1. Running the code from top to bottom
produces the submitted predictions, up to floating-point differences in
the BLAS matrix multiplications on different hardware.

How to run: set DATA_DIR to the folder holding train.csv and test.csv
(a Kaggle dataset path in my run) and run the file. It prints the
gradient check, the bank search, the validation run with diagnostics and
plots, and then trains the two final models and writes submission.csv
(295,201 rows, header id,x). Approximate run time on Kaggle CPU: 50 to
55 minutes (validation run about 16 minutes, final models about 30
minutes, features and bank search about 1 minute). Settings are at the
top of the file: HIDDEN=128, CHUNK=1500, BATCH=16, EPOCHS=25, LR=3e-3,
CLIP=1.0, EMA_DECAY=0.995, WEIGHT_DECAY=1e-4, INPUT_NOISE=0.05,
FORGET_BIAS=2.0, FINAL_SEEDS=[0, 1].

----------------------------------------------------------------------
9. INDEX OF USER-DEFINED FUNCTIONS (all in the single code file)
----------------------------------------------------------------------
Data and submission
  load_data            read train.csv / test.csv into per-record arrays
  write_submission     write the Kaggle file with ids seq_id_00000 etc.
Gradient checking
  check_gradient       finite-difference check of a gradient dictionary
  _check_one_array     probe random entries of one parameter array
  run_gradient_check   builds the small test model of Section 5.2
Physics-based features
  sdof_response        linear SDOF displacement, Newmark average acceleration
  hysteretic_response  bilinear elastoplastic oscillator (x, f, offset, energy)
  select_bank          grid search choosing the 8-cell oscillator bank
  leaky_integral       leaky integral of ag
  ema_filter           exponential moving average with a time constant
  activity             boolean activity mask from the |ag| envelope
  burst_features       time-since-active and burst counter
  persistence_features history-persistence feature group (Group F)
  make_features        assembles the 72 input features of a record
Model
  build_batch          pads records into (batch, time, feature) arrays
  sigmoid, orthogonal  helper functions
  init_params          parameter initialisation (Section 3)
  forward              LSTM forward pass, caching all gate values
  backward             hand-derived BPTT (Section 5.1)
  loss_only            forward pass and MSE (used by the gradient check)
  loss_and_grads       MSE loss, gradients and the final h, c of a chunk
  global_clip          global gradient-norm clipping
  predict_scaled       full-record prediction with state carried throughout
  count_parameters     number of trainable parameters
Training and evaluation
  chunk_edges          chunk boundaries with a random first offset
  train                truncated BPTT, Adam, schedule, EMA, noise, decay
  smooth, gap_smooth   moving-average post-processing
  evaluate, evaluate_windows, evaluate_gap_windows
                       validation RMSE, optionally with smoothing windows
Diagnostics
  find_bursts, region_masks   locate bursts, main burst and quiet gaps
  plot_curve, safe_corr       training curve plot, safe correlation
  diagnostics, gap_analysis   the error analysis and figures of 7.4
  main                        runs everything

----------------------------------------------------------------------
10. LIMITATIONS
----------------------------------------------------------------------
- The ablation in Section 7.2 is cumulative, not one factor at a time.
- Feature standardisation statistics were computed on all 160 training
  records, including the 40 validation records. The oscillator bank was
  chosen using the non-validation records only.
- The smoothing windows were chosen on the validation set (effect
  0.003 cm). The validation score is one seed.
- The validation set (peak |ag| up to 5.2) does not cover the full
  strength range of the test set (up to 6.8), so performance at the
  strongest test records is extrapolation that I could not validate.
- The error after the mainshock did not improve as much as before it,
  which suggests that history effects such as device degradation are not
  fully captured by fixed-parameter hysteretic simulations.
======================================================================