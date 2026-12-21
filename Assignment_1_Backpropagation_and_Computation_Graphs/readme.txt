APL 745: Deep Learning for Mechanics
Practical 1 - Backpropagation and Computation Graphs in Deep Learning
Question 1: First-Ply Failure Mode of a Composite Laminate

===========================================================================
SUBMISSION DETAILS
===========================================================================

Name                  : Atharva Anand Soni
Entry Number          : 2022AM11219
Kaggle display name   : 2022AM11219
Competition           : kaggle.com/competitions/apl745-p1-laminate

===========================================================================
FILES IN THIS ARCHIVE
===========================================================================

README.txt                  This file.
train_laminate_mlp.py       Complete solution. Feature construction, MLP
                            forward pass, hand-derived backward pass,
                            gradient checking, grid searches, training,
                            ensembling and submission writing. All
                            user-defined functions are in this single file.

===========================================================================
HOW TO REPRODUCE
===========================================================================

Environment:
    Python 3.12, NumPy 2.4.4, pandas, matplotlib.
    No other packages are required.

    NOTE ON NUMPY VERSION: the batched linear solve in
    compute_mechanics_fields uses the NumPy 2.x gufunc convention for
    np.linalg.solve (the right-hand side is passed with an explicit
    trailing axis). This is correct on NumPy 2.x, which is what the
    Kaggle image ships.

Place train.csv, test.csv, q1_starter.py and train_laminate_mlp.py in one
directory, then run:

    python train_laminate_mlp.py --data_dir <directory containing the CSVs>

On Kaggle, with the competition data attached:

    python train_laminate_mlp.py \
        --data_dir /kaggle/input/competitions/apl745-p1-laminate \
        --submission_path submission.csv

The script writes submission.csv and training_curve.png, and prints the
gradient-check table, the grid-search tables and the full training curve.

Reproducibility: every random choice is seeded. Parameter initialisation,
the train/validation group split and minibatch shuffling all draw from
np.random.default_rng with a seed derived from --seed (default 0). Running
the command above reproduces the submitted predictions exactly.

===========================================================================
AUTOMATIC DIFFERENTIATION
===========================================================================

No automatic differentiation is used anywhere in this solution. There is no
import of torch, tensorflow, jax, sklearn or any gradient-boosting or
AutoML library. Only numpy, pandas (CSV I/O via the supplied loader),
matplotlib (plotting), and the Python standard library modules argparse,
itertools and sys are imported.

Every gradient is derived by hand in derivation.pdf and implemented in the
function backward() in train_laminate_mlp.py. The layer types used are the
affine layer, the ReLU activation and the softmax + cross-entropy output
layer. All feature construction (classical lamination theory, the
symmetry transforms, standardisation) is a fixed preprocessing map applied
before the network; it contains no trainable parameters and therefore
requires no backward pass.

===========================================================================
GRADIENT VERIFICATION
===========================================================================

Every backward pass is verified against the forward pass with the supplied
check_gradient routine. Maximum relative errors from the submitted run:

    W1      <FILL IN>
    b1      <FILL IN>
    W2      <FILL IN>
    b2      <FILL IN>
    W3      <FILL IN>
    b3      <FILL IN>
    OVERALL <FILL IN>

The script aborts with a RuntimeError if the overall relative error exceeds
1e-3, so a completed run is itself evidence that the check passed. The full
table is in run_log.txt.

===========================================================================
SUMMARY OF THE APPROACH
===========================================================================

Input. The 26 released columns are not used raw. They are passed through
classical lamination theory to recover the quantities the label actually
depends on. For each specimen the eight-ply symmetric stack is expanded,
the transformed reduced stiffness Qbar is formed per ply, the A and D
matrices are assembled, the midplane strains are obtained from A e = N, and
the resulting stresses are rotated into each ply's material axes to give
sigma_1, sigma_2 and tau_12 per ply. From these, proxies for the five
mechanisms are built: maximum fibre tension and compression, maximum
transverse tension and in-plane shear, interlaminar stress jumps between
neighbouring plies, and a buckling ratio from the D matrix and the plate
dimensions. Ply angles enter only as sin/cos of 2*theta and 4*theta, since
a fibre direction is a line rather than a ray. Because the label is an
argmin over five load multipliers, the pairwise log-ratios of the five
mechanism proxies are supplied directly, along with the margin between the
smallest and second-smallest, which identifies the ambiguous rows.

Architecture. A fully connected network, ReLU hidden activations, softmax
output over the five classes, trained on cross-entropy with Adam and L2
weight decay. Depth, width and the L2 coefficient are chosen by grid
search on the validation split; the selected configuration and the
parameter count are printed at the start of the run and recorded in
run_log.txt.

Invariances. Three exact symmetries of the label are used: reflection of
all ply angles with the sign of Nxy reversed; reversal of the stacking
order; and a 90-degree rotation with Nx and Ny exchanged, Nxy negated and
the plate dimensions swapped. Their eight combinations are used both to
augment the training set and, at prediction time, to average the softmax
outputs over all eight views of each test specimen.

Ensembling. Several models differing only in random seed are averaged.

===========================================================================
VALIDATION SCHEME
===========================================================================

Remark 3 of the problem statement warns that the test set was not drawn the
way the training set was, so a naive row-level split would be optimistic.
Rows sharing a material system are near-duplicates of one another, and a
random split would place such rows on both sides of the split and leak
information across it.

The split used here is therefore by group, not by row. Specimens are
grouped by their material and process signature (elastic constants,
density, thermal and moisture coefficients, cure temperature, fibre volume
fraction, void content, batch sensor reading) and whole groups are assigned
to training or validation. A validation group is never represented in
training in any form.

Model selection uses validation loss rather than validation accuracy.
Accuracy is a noisy, piecewise-constant signal near its ceiling and tends to
select a lucky epoch; validation loss degrades smoothly and identifies the
onset of overfitting more reliably. Training stops early once validation
loss has not improved for a fixed patience, and the parameters from the
best epoch are restored.

Reported figures from the submitted run:

    Single model, validation accuracy          <FILL IN>
    Ensemble, no test-time augmentation        <FILL IN>
    Ensemble, with test-time augmentation      <FILL IN>
    Public leaderboard score                   <FILL IN>

Comment on the difference between the validation estimate and the public
leaderboard score: <FILL IN AFTER SUBMITTING>. Two effects are expected to
contribute. First, the final model is retrained on all 20 000 labelled rows
rather than the training portion alone, which should help slightly. Second,
the shift between the training and test distributions means the grouped
validation estimate is an estimate of performance on unseen material
systems, which is the intended proxy for the test set but not identical to
it.

An accuracy of 1.0 is unattainable by construction: the strength allowables
are withheld, each specimen carries an unmeasured geometric imperfection,
and two specimens identical in every released column may carry different
labels.

===========================================================================
NOTES
===========================================================================

Angles are handled in radians internally and converted from the degrees
supplied in the CSVs. Divisions by quantities that can vanish are floored
at a small positive constant, and quantities spanning many orders of
magnitude are represented on a logarithmic scale so that standardisation is
not dominated by a few extreme rows.