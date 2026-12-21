================================================================================
APL 745 - Practical 3: Defect Screening in Weld Radiographs
CNN + Dropout, NumPy only, hand-derived backward passes
================================================================================

Kaggle display name : 2022AM11219
Entry number        : 2022AM11219
Name                : Atharva Anand Soni
NumPy version       : 2.1.3
Python version      : 3.13.15   (Kaggle notebook, CPU)
pandas / matplotlib : 2.3.3 / 3.10.0   (pandas: file I/O and printed tables only)
Global seed         : 745


--------------------------------------------------------------------------------
1. CONTENTS OF THE ZIP  (P3_Atharva_2022AM11219.zip)
--------------------------------------------------------------------------------

  P3_code.py               the single notebook/script that produced every
                           number and every submission file below
  README.txt               this file
  submission.csv           5-model ensemble (the Kaggle upload)
  submission_single_model.csv   model 1 alone
  ablation_table.csv       ablation results (Section 8)
  fig_*.png                figures written by the notebook:
      fig_samples, fig_shift, fig_channels, fig_augmentation   (data, input)
      fig_loso_curves, fig_confusion                           (validation)
      fig_ablation                                             (ablations)
      fig_final, fig_filters, fig_test_examples                (final models)

The three required derivations (convolution, pooling, dropout) are written out
in Section 5 of this README. The code itself carries no comments by design.


--------------------------------------------------------------------------------
2. HOW TO REPRODUCE
--------------------------------------------------------------------------------

1. Open the code in a Kaggle notebook with the competition data attached.
   The loader finds train.npz, test_images_a.npz, test_images_b.npz and
   sample_submission.csv by exact file name under /kaggle/input.
2. Run all cells. Switches at the top of the file:
      QUICK = False            (True = 2-3 epoch smoke test)
      RUN_GRADCHECK / RUN_LOSO / RUN_ABLATIONS / RUN_FINAL = True
      EPOCHS_MAIN = 40, EPOCHS_ABL = 12, N_FINAL_MODELS = 5, BATCH = 64
3. Output goes to /kaggle/working. submission.csv is the file uploaded.

Run time of the submitted run: 460 min in total
(validation 62 min, ablations 276 min, five final models 122 min at about
24 min each). A submission-only run (RUN_LOSO = RUN_ABLATIONS = False) with
one model takes about 25 min.

Seeding. Every random choice is seeded: weight initialisation, shuffling,
augmentation and dropout masks each use their own numpy Generator derived from
the model seed (seed, seed+1, seed+2, seed+3). LOSO fold models use seeds
745, 755, 765. Final models use seeds 1745, 1762, 1779, 1796, 1813. The shop
clustering uses seed 745. The stress transform uses fixed seeds.
Caveat: results are reproducible on the same software stack; floating-point
summation order inside BLAS can differ between machines or thread counts, so
a re-run elsewhere may differ in the last digits.

Safeguards in the notebook: files are located by exact name; test ids are
checked for uniqueness and compared to sample_submission.csv; the output is
written in sample_submission order and re-read to verify the columns
(id, defect_class), 6000 rows, valid class strings and matching ids.


--------------------------------------------------------------------------------
3. RULE COMPLIANCE
--------------------------------------------------------------------------------

Libraries used: numpy, pandas (reading sample_submission.csv, building
printed tables), matplotlib (plots), and the standard library (os, time, csv,
platform). Nothing else is imported.

Not used: any automatic differentiation; torch / tensorflow / jax / keras /
sklearn; scipy.ndimage, PIL, OpenCV, scikit-image; any boosting, forest or
AutoML package.

All image processing is written in NumPy: Gaussian blur (separable
convolution with reflect padding), the per-image robust normalisation, the
median-profile background removal, every augmentation, the stress transform
and the flip-based test-time augmentation. The 3x3 convolution is implemented
with numpy's sliding_window_view plus a matrix multiply; the backward pass is
derived by hand (Section 5) and coded explicitly. k-means for the shop
clustering is also written by hand.

check_gradient in the notebook is an identical copy of the checker in
p3_starter.py, embedded so the notebook is self-contained.

Work is individual.


--------------------------------------------------------------------------------
4. DATA, INPUT, MODEL AND TRAINING
--------------------------------------------------------------------------------

4.1 What the data look like (from the notebook's exploratory output)
  * 3500 labelled films (48x48). Class counts: no_defect 724, porosity 773,
    crack 738, inclusion 647, lack_of_fusion 618. No duplicate images.
  * 6000 test films, ids 0..5999.
  * The weld bead is a vertical band in 99.7% of train films and 99.8% of
    test films.
  * Training films come from three shops. They are not labelled, so I
    recovered them by 1-D k-means (k = 3) on mean image brightness. Sizes
    1349 / 906 / 1245, centres 0.474 / 0.554 / 0.634.
  * Class mix differs strongly by shop (share within shop):
        shop 0: no_defect 34%, porosity 34%, crack 10%, inclusion 10%, lof 12%
        shop 1: no_defect 14%, porosity 17%, crack 14%, inclusion 37%, lof 19%
        shop 2: no_defect 11%, porosity 14%, crack 38%, inclusion 14%, lof 23%
    So brightness alone predicts the label in the archive (a shortcut that
    cannot carry over to the newer line).
  * Test films sit between and beyond the shop brightness centres: 17% of
    test films are farther from every shop centre than 95% of train films.
    Test film grain is wider than train (5-95% range 0.0203-0.0440 against
    0.0228-0.0386; std 0.0072 against 0.0049).

4.2 Input representation (5 channels, 48x48x5)
  Computed per image, entirely from its own pixels, so shop-level brightness
  and contrast do not enter. "Robust standardise" means (a - median) /
  (1.4826 * MAD + 1e-3).
    raw   pixels, robust standardised, clipped to [-8, 8].
    res   image minus its per-column median (the median over rows is the bead
          profile, because the bead is vertical), robust standardised, clipped
          to [-8, 8]. Removes bead shading and smooth background so that
          marks stand out.
    snr   res smoothed with a Gaussian (sigma 1.5), robust standardised,
          clipped to [-10, 10]. Film grain is nearly white, so smoothing lifts
          small blobs and thin lines above it.
    prof  the column-median profile minus its median, divided by its maximum
          absolute value, repeated down the rows. Tells the network where the
          bead is and how wide.
    xc    column coordinate in [-1, 1] (CoordConv).
  Why: porosity and inclusion lie inside the bead, a crack in or beside it,
  lack of fusion along its edge, while scratches and dust can be anywhere
  (Remark 4 of the handout). The network therefore needs both the mark and its
  position relative to the bead. A 6th channel (difference of Gaussians) is
  implemented but not used.

4.3 Architecture (47,813 trainable parameters)
   0  Conv2D 3x3, 5->24    (1,104)     stride 1, zero padding 1
   1  ReLU
   2  MaxPool 2x2          48x48 -> 24x24
   3  Dropout p = 0.10
   4  Conv2D 3x3, 24->48   (10,416)
   5  ReLU
   6  MaxPool 2x2          24x24 -> 12x12
   7  Dropout p = 0.10
   8  Conv2D 3x3, 48->64   (27,712)
   9  ReLU
  10  Dropout p = 0.10
  11  Global pooling: concatenation of global average and global max -> 128
  12  Dropout p = 0.40
  13  Dense 128->64        (8,256)
  14  ReLU
  15  Dropout p = 0.20
  16  Dense 64->5          (325)     output weights scaled by 0.1 at init
  Loss: cross-entropy with label smoothing 0.1 (softmax output).
  Initialisation: He normal for convolution and dense layers, zero biases.

4.4 Training
  AdamW (beta 0.9 / 0.999, eps 1e-8), learning rate 2e-3 with linear warm-up
  (min(100, total_steps/5 + 1) steps) then cosine decay to 0, weight decay
  0.02 applied to weight arrays only (decoupled), batch size 64, 40 epochs.
  Final weights of the last epoch are used (no checkpoint selection).

4.5 Augmentation (all NumPy, seeded; applied in this order, once per epoch)
    gamma      x -> x ** exp(u), u ~ U(-0.3, 0.3), per image
    contrast / brightness   x -> (x - 0.5) * c + 0.5 + b, c ~ U(0.7, 1.3),
               b ~ U(-0.08, 0.08), clipped to [0, 1]
    blur       with probability 0.3, Gaussian blur with sigma chosen uniformly
               from {0.6, 0.9, 1.2}
    grain      with probability 0.5, additive Gaussian noise with standard
               deviation ~ U(0, 0.04), clipped to [0, 1]
    flips      horizontal flip with probability 0.5, vertical flip with
               probability 0.5 (the bead is symmetric under both)
    shift      reflect-pad 4 pixels, random crop back to 48x48 (shift of up
               to +-4 pixels in each axis)
  Channels are recomputed after augmentation, so the bead-relative channels
  always match the augmented image.
  Test-time augmentation: the average of softmax outputs over the image, its
  horizontal flip, vertical flip and both flips.

4.6 Final model
  Five models with identical settings and different seeds, each trained on all
  3500 films. Prediction = mean of the five models' (4-flip averaged) softmax
  outputs, argmax.


--------------------------------------------------------------------------------
5. HAND-DERIVED BACKWARD PASSES
--------------------------------------------------------------------------------

Notation: L is the loss, g = dL/d(output of the layer) is the incoming
gradient, N batch size, activations stored as (N, H, W, C).

5.1 Convolution layer (stride 1, kernel k x k, padding p = k // 2)
  Forward. Let xp be the zero-padded input. For filter f,
      y[n,h,w,f] = b[f] + sum_{c,i,j} W[f,c,i,j] * xp[n, h+i, w+j, c].
  Each output depends on its own window of k*k*C inputs and on the shared
  parameters W[f,...], b[f].
  Backward. By the chain rule dL/dtheta = sum over outputs of g * dy/dtheta:
      dL/db[f]        = sum_{n,h,w} g[n,h,w,f]
                        (y depends on b[f] with coefficient 1)
      dL/dW[f,c,i,j]  = sum_{n,h,w} g[n,h,w,f] * xp[n, h+i, w+j, c]
                        (the coefficient of W[f,c,i,j] in y[n,h,w,f] is
                         xp[n,h+i,w+j,c]; the weight is shared across all
                         positions, so contributions add)
      dL/dxp[n,a,b,c] = sum_{f,i,j} g[n, a-i, b-j, f] * W[f,c,i,j]
                        (xp[n,a,b,c] enters y[n,h,w,f] with h = a-i and
                         w = b-j, for every window position that covers it;
                         terms with indices outside the output are absent)
  and dL/dx is dL/dxp with the padding border cropped away.
  Matrix form used in the code. Let X_col be the (N*H*W) x (C*k*k) matrix of
  flattened windows and W_mat the F x (C*k*k) weight matrix. Then
      Y = X_col W_mat^T + b,
      dW_mat = G^T X_col,   db = 1^T G,   dX_col = G W_mat,
  where G is g reshaped to (N*H*W) x F. The last step, dX_col -> dxp, is the
  "col2im" scatter-add: for each offset (i,j), the slice of dX_col belonging to
  that offset is added into dxp[:, i:i+H, j:j+W, :]. For the first layer dx is
  not needed and is skipped.

5.2 Max pooling (2x2, stride 2) - the pooling layer
  Forward. Each output is the maximum of a 2x2 window:
      y[n,u,v,c] = max over (a,b) in {0,1}^2 of x[n, 2u+a, 2v+b, c].
  Backward. y equals one input element (the argmax) and is locally
  independent of the other three, so
      dy / dx[n,2u+a,2v+b,c] = 1 if (a,b) is the argmax, else 0,
  and therefore dL/dx at the argmax position equals g[n,u,v,c], and 0 at the
  other three positions. The code stores the argmax index in the forward pass
  and routes g to it. Ties take the first maximum; ties occur mainly among
  zeros after a ReLU, and the ReLU backward then sets that gradient to zero
  anyway, so nothing is lost.

5.3 Global average + max pooling (the pooling before the dense layers)
  For a map x of size H x W per channel c:
      avg_c = (1/(H W)) sum_{h,w} x[h,w,c],   max_c = max_{h,w} x[h,w,c].
  Output = concatenation [avg, max] (2C features). Backward:
      d avg_c / d x[h,w,c] = 1/(H W)   at every position,
      d max_c / d x[h,w,c] = 1 at the argmax position, 0 elsewhere.
  Gradients of the two parts add: dL/dx[h,w,c] = g_avg[c]/(H W)
  + g_max[c] * 1[(h,w) = argmax_c].

5.4 Dropout
  Train time (inverted dropout). Draw an independent mask
  m_i ~ Bernoulli(1 - p) per element and compute
      y_i = m_i * x_i / (1 - p).
  Test time. y = x (identity: no mask, no rescaling).
  Why they differ. At train time a random subset of units is silenced, which
  prevents units from co-adapting. The factor 1/(1-p) makes the expected
  output unchanged: E[y_i] = x_i * (1-p)/(1-p) = x_i. At test time the full,
  deterministic network is used, which approximates averaging over the
  ensemble of thinned networks; because of the 1/(1-p) rescaling during
  training, no weight rescaling is needed at test time. Keeping dropout on at
  test time would only add noise and make predictions random.
  Backward. For fixed mask m, y_i = (m_i/(1-p)) x_i is linear in x_i, so
      dL/dx_i = g_i * m_i / (1 - p),
  i.e. the stored mask is reused. In evaluation mode the layer is the identity
  and passes g through unchanged. The implementation takes a train flag and
  every prediction function calls the network with train = False. During
  gradient checking the mask is frozen (fixed = True).

5.5 Other layers
  ReLU:   y = max(0, x);  dL/dx = g * 1[x > 0].
  Dense:  y = xW + b;     dL/dW = x^T g,  dL/db = sum_n g,  dL/dx = g W^T.
  Softmax cross-entropy with label smoothing e and optional sample weights w:
      p = softmax(z); target t = (1 - e) * onehot(y) + e/K, sum_k t_k = 1;
      per-sample loss l = - sum_k t_k log p_k;  L = sum_i w_i l_i / sum_i w_i.
      d l / d z_j = - sum_k t_k (delta_kj - p_j) = p_j - t_j,
      so dL/dz_i = w_i (p_i - t_i) / sum w   (w = 1 for the submitted models).
  AdamW update (no derivative needed): m <- b1 m + (1-b1) g,
      v <- b2 v + (1-b2) g^2, w <- w - lr * wd * w - lr * mhat/(sqrt(vhat)+eps),
      with mhat = m/(1-b1^t), vhat = v/(1-b2^t).


--------------------------------------------------------------------------------
6. GRADIENT CHECKS (float64, central differences, eps = 1e-5, 25 probes per
   parameter array; dropout mask held fixed)
--------------------------------------------------------------------------------

  backward pass checked                        relative error   verdict
  Conv2D 3x3 (W, b, input)                     2.215e-09        PASS
  Conv2D 5x5 (W, b, input)                     1.662e-09        PASS
  ReLU (input)                                 7.798e-09        PASS
  MaxPool 2x2 (input)                          2.133e-10        PASS
  GlobalAvg+Max pool (input)                   6.771e-09        PASS
  Dropout, mask fixed (input)                  1.183e-10        PASS
  Dense (W, b, input)                          4.382e-10        PASS
  Softmax-CE, smoothing 0.0 (logits)           2.574e-09        PASS
  Softmax-CE, smoothing 0.1 (logits)           2.304e-09        PASS
  Whole network end to end (all params)        1.284e-07        PASS

Pass threshold used: 1e-4. All errors are far below it. The end-to-end check
runs a small network (conv + pool + dropout + dense) in float64.


--------------------------------------------------------------------------------
7. TRAINING CURVE, PARAMETERS AND ACCURACIES
--------------------------------------------------------------------------------

Trainable parameters: 47,813.

Training curve of final model 1 (all 3500 films, 40 epochs). "aug/drop" is
accuracy on the augmented training batches with dropout active; "clean" is
accuracy in evaluation mode on a fixed 800-film training subset.
  epoch   loss    acc (aug/drop)   acc (clean)
     1    1.666       0.217           0.246
     5    1.351       0.405           0.541
    10    1.133       0.590           0.708
    20    1.013       0.669           0.805
    30    0.968       0.703           0.797
    40    0.943       0.719           0.816
The loss sits near chance (ln 5 = 1.609) for the first 3-4 epochs and then
falls steadily. The full per-epoch logs and plots are in fig_final.png and
fig_loso_curves.png.

Final training accuracy (evaluation mode, clean, first 1500 train films):
  model 1: 0.8113   model 2: 0.7820   model 3: 0.8007
  model 4: 0.8027   model 5: 0.8047   mean 0.800
Same films under the stress transform (Section 9): 0.733 / 0.715 / 0.726 /
0.722 / 0.719, mean 0.723.

Validation accuracy (leave-one-shop-out, Section 9): mean 0.662 (balanced
accuracy 0.688). Training accuracy of those fold models: 0.760 / 0.774 / 0.773.

The model is under-fitted rather than over-fitted: clean training accuracy is
only about 0.80, and the held-out-shop accuracy is 0.66.


--------------------------------------------------------------------------------
8. EFFECT OF THE DESIGN DECISIONS (ablations)
--------------------------------------------------------------------------------

Protocol. One change at a time against the full model, with leave-one-shop-out
validation (3 folds), 12 epochs per fold, one seed per fold. Columns: mean
held-out accuracy (clean), mean balanced held-out accuracy, mean held-out
accuracy under the stress transform, mean training accuracy of the fold models.

  variant                            clean   balanced  stress   train  params
  full model (reference)            0.2770   0.4160   0.2504   0.570   47,813
  input: raw pixels only            0.2189   0.3564   0.2058   0.466   46,949
  input: raw + residual             0.2581   0.3980   0.2393   0.550   47,165
  input: no profile/coord channels  0.2497   0.3883   0.2239   0.501   47,381
  no augmentation                   0.3632   0.4961   0.3037   0.650   47,813
  no blur/noise augmentation        0.3214   0.4569   0.2718   0.625   47,813
  no brightness/gamma augmentation  0.2669   0.4123   0.2522   0.566   47,813
  no shift/flip augmentation        0.3031   0.4307   0.2753   0.596   47,813
  no dropout                        0.6204   0.6584   0.5123   0.745   47,813
  stronger dropout (0.2 / 0.6)      0.2347   0.3775   0.2200   0.488   47,813
  no weight decay                   0.2700   0.4080   0.2488   0.562   47,813
  no label smoothing                0.2921   0.4224   0.2603   0.576   47,813
  smaller net (16,32,48)            0.2298   0.3683   0.2179   0.490   25,781
  wider net (32,64,96)              0.3403   0.4703   0.2868   0.617   88,037

How to read this table - important caveat. The 12-epoch budget is too short
for the full model: its training accuracy is only 0.57 here, against about
0.76 after 40 epochs (validation run, Section 9). These ablations therefore
mostly measure how fast each variant starts learning, not its converged
quality. Variants that make optimisation easier (no dropout, no
augmentation, wider network) score higher; variants that make it harder
(stronger dropout, smaller network, extra regularisation) score lower.
Consequences:
  * Dropout. Removing dropout gives the largest gain at 12 epochs (+0.343
    clean). This shows that dropout slows convergence a great deal at this
    budget. It does not show that dropout hurts the converged model: the
    40-epoch full model (clean 0.662) is better than the 12-epoch no-dropout
    model (0.620), but I did not run a 40-epoch no-dropout model, so the
    converged effect of dropout is not established. Dropout is kept because
    the assignment requires it and because the final model is under-fitted
    for other reasons.
  * Augmentation. Same pattern: removing it speeds convergence at 12 epochs
    (+0.086), and removing blur/noise (+0.044) is next. Whether augmentation
    helps converged generalisation to the new line is not settled by this
    table.
  * Input channels. Richer input helps in the expected direction: raw only
    0.219, raw + residual 0.258, adding snr 0.250 (no profile/coord), full
    0.277. The full set is +0.058 over raw only, but single-seed differences
    of about 0.02 between neighbouring variants are within fold-to-fold
    noise and should not be over-interpreted.
  * Width. The wider net (+0.063) and the smaller net (-0.047) both move in
    the direction of "more capacity = faster at this budget".
  * Weight decay (-0.007) and label smoothing (+0.015) make no clear
    difference at this budget.
Take-away: the ablation table supports "richer, bead-relative input helps"
and "regularisation costs speed of learning"; it does not rank the
regularisers at convergence. I did not have time to repeat the ablations at
40 epochs.


--------------------------------------------------------------------------------
9. VALIDATION SCHEME AND ESTIMATE FOR THE TEST REGIME
--------------------------------------------------------------------------------

Why not random k-fold. Films from the same shop look alike and the class mix
differs by shop (Section 4.1), so random folds would leak shop identity and
overestimate accuracy. The test films come from a new line, so the right
question is how the model does on a shop it has not seen.

Scheme. Leave-one-shop-out (LOSO): shops are the three brightness clusters.
Train on two shops, validate on the third, rotate (3 folds, 40 epochs each,
full model). Each held-out shop is scored twice:
  clean   the held-out films as they are.
  stress  the same films after a deterministic harshening transform meant to
          mimic the faint, marginal test films: Gaussian blur sigma 0.8,
          contrast x0.8 about mid-grey with +0.04 brightness shift, additive
          Gaussian noise sd 0.02 (seeded), clipped to [0, 1]. This transform
          is deliberately severe; I use it to compare models, not as a
          predicted score.
Both are reported with test-time augmentation. Balanced accuracy (mean
per-class recall) is also reported, because the test set is class-balanced
while the held-out shops are not (shop 0 is 68% no_defect/porosity, shop 1
is 37% inclusion, shop 2 is 38% crack).

Results (40 epochs, full model):
  held-out shop   n    clean acc  balanced  stress acc  balanced(stress)
  shop 0        1349    0.5604     0.7112     0.5345       0.6770
  shop 1         906    0.7594     0.7280     0.6490       0.6544
  shop 2        1245    0.6667     0.6243     0.4353       0.5037
  mean                  0.6622     0.6878     0.5396       0.6117
  pooled accuracy over the three held-out shops: 0.6497.

Per-class recall on the held-out shops (pooled):
  no_defect 0.119, porosity 0.792, crack 0.912, inclusion 0.927,
  lack_of_fusion 0.490.
The model rarely says "no defect": it treats benign marks (scratches, dust,
ripples) as defects. Part of this is the shop prior shift (shop 0 holds 459
of the 724 no_defect films, so it is poorly represented when shop 0 is held
out). The ensemble also under-predicts no_defect on the test films
(Section 11), so a representation limit, not only the prior shift, is likely.

My validation estimate for the test regime was a clean accuracy of about
0.66 (balanced about 0.69), lower if the new line were harder than my stress
transform suggests. The final models are trained on all three shops (more
data), so they could do somewhat better than the LOSO folds. The public score
(Section 10) turned out well above this estimate, so the estimate was
pessimistic.


--------------------------------------------------------------------------------
10. LEADERBOARD
--------------------------------------------------------------------------------

Validation estimate           : clean 0.662, balanced 0.688 (LOSO mean)
Public leaderboard score      : 0.74472
Gap (public - validation)     : 0.08272

Account of the gap:
The public score (0.74472) is 8.3 points above my clean validation estimate
(0.662) and 5.6 points above the balanced estimate (0.688). Sampling noise
cannot explain this. The public leaderboard is 30% of the test rows (1800
films), so its standard error is about 1.0 point, and the gap is roughly
eight standard errors. My validation estimate was therefore too pessimistic.
Without test labels I cannot prove why, but these are the reasons I think
are most likely, in order of how much evidence I have for them:
  (1) Class prior shift inside the folds. Each held-out shop had a very
      different class mix from the two shops it was trained on (Section 4.1).
      Shop 0 holds 459 of the 724 no_defect films, so when it was held out
      the model saw only 265 no_defect films, and no_defect recall on the
      held-out shops was 0.119. The test set is class-balanced, and the
      final models are trained on all 3500 films, whose class shares
      (no_defect 20.7%, porosity 22.1%, crack 21.1%, inclusion 18.5%,
      lack_of_fusion 17.7%) are close to balanced. The folds therefore
      penalised a prior mismatch that the final models do not have. The
      difference between clean and balanced accuracy (0.662 against 0.688),
      and between 0.560 and 0.711 for shop 0, shows how large this effect was
      in validation.
  (2) More training data. Each fold model was trained on 2151-2594 films from
      two shops. The final models use all 3500 films (35-63% more) from all
      three shops, so they have to extrapolate less.
  (3) My stress transform was harsher than the test films. The stress score
      (0.540) was meant to imitate faint, marginal films. The public score
      shows that the test films are not degraded as much as that transform, or
      that the model copes with them better. I used the stress score only to
      compare models and it should not be read as a forecast.
One cause I can rule out: predicted class shares are almost identical in the
three test-brightness terciles (Section 11), so the model is not using
brightness as a stand-in for the shop.
I cannot say how the gain splits between (1), (2) and (3), because I did not
run an experiment that isolates them (for example class-balanced resampling
of the held-out fold, or a learning curve against training-set size).
Consequences: the leave-one-shop-out number is a conservative lower bound on
test accuracy. It is useful for comparing variants against each other, but its
absolute level should not be trusted. Because the handout states that the
public and private rows come from the same distribution, and because only two
submissions were made (so the public score is not inflated by picking the best
of many), I expect the private score to be close to the public one, within
roughly two standard errors (about 2 points) plus the difference between the
two samples of films.

Submission log. Two submissions were made in total, under the Kaggle names
"prac_3-prac3" and "submission". The public score reported above is 0.74472.
With only two submissions there was no room to tune the model against the
public leaderboard, so design choices were made on the validation results of
Sections 8 and 9. What the submissions taught: the public score is much
higher than the leave-one-shop-out estimate, which is the lesson in the
account above.

Final two submissions selected on Kaggle:
  1. prac_3-prac3
  2. submission
Reason: only two submissions were made, so both were selected; there was no
choice to be made between candidates on public score versus validation.


--------------------------------------------------------------------------------
11. DIAGNOSTICS ON THE TEST PREDICTIONS AND KNOWN WEAKNESSES
--------------------------------------------------------------------------------

Predicted class counts of the ensemble on the 6000 test films (test is meant
to be roughly balanced, about 1200 per class):
  no_defect 761, porosity 1186, crack 1237, inclusion 1538,
  lack_of_fusion 1278.
no_defect is under-predicted (13% against an expected 20%) and inclusion
over-predicted (26%).

Confidence: mean 0.593, median 0.539; 42.5% of test films have a top-class
probability below 0.5 (the model is uncertain on many films).
Agreement: individual models agree with the ensemble on 93.9% of films on
average (models 1 and 2 agree with each other on 91.1%), so a good part of
the remaining error is seed-to-seed variability that the ensemble averages.

Brightness shortcut check. Predicted class shares are nearly the same in all
three test-brightness terciles (e.g. no_defect 12.5% / 12.2% / 13.4%,
inclusion 25.8% / 25.5% / 25.6%), so the model is not using brightness as a
shortcut on the test films. This supports the per-image normalisation.

Grain sensitivity. Predictions do change with grain: from the least to the
most grainy test tercile, crack share rises from 14.7% to 25.6% and
lack_of_fusion falls from 24.4% to 17.2%. This could be real (noisier films
may contain more cracks) or a sensitivity to noise level; the test grain range
is wider than the training grain range, so I cannot rule out the second.

Known weaknesses:
  * Under-fitting: clean training accuracy only about 0.80.
  * Low no_defect recall (benign marks mistaken for defects).
  * Sensitivity to blur and noise (held-out accuracy falls by about 12
    points under the stress transform, 23 points for shop 2).
  * Global pooling discards where a mark is; the 3x3 conv stack sees only
    about 18 pixels of context, so judging a mark against the bead edges
    relies mainly on the profile and coordinate channels.
  * Ablations were run at 12 epochs only (Section 8).
  * Shops are inferred from brightness, not given, so the LOSO folds are an
    approximation to a true unseen-line split.

What I would do with more time: add bead-relative distance and mask channels,
keep spatial position in the pooling, add batch normalisation (with a
hand-derived backward pass), train longer with lighter dropout and
augmentation, repeat the ablations at 40 epochs, and use the unlabelled test
films for pseudo-labelling validated on a held-out shop.

================================================================================
END
================================================================================