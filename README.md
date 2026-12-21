# APL745: Deep Learning for Mechanics (IIT Delhi)

## Practical 1: Backpropagation and Computation Graphs
[Composite Laminate Failure-Mode Classification](./Assignment_1_Backpropagation_and_Computation_Graphs)

* Implemented a multi-layer perceptron in NumPy with a hand-derived backward pass and no automatic differentiation.
* Classified the first-ply failure mode of eight-ply symmetric laminates into five classes, using 20,000 labelled and 8,000 test specimens.
* Engineered physics-based input features with classical lamination theory, including ply-level stresses and proxies for each failure mechanism.
* Used symmetry transforms (angle reflection, stacking-order reversal, 90° rotation) for data augmentation and test-time averaging.
* Verified gradients by finite differences, chose depth, width and L2 regularisation by grid search, trained with Adam and ensembled across seeds.
* Validated on a grouped split by material and process signature to prevent leakage, with early stopping on validation loss.

## Practical 2: Optimisation in Deep Learning
[Optimising a Physics-Informed Neural Network Under a Gradient Budget](./Assignment_2_Optimisation_in_Deep_Learning)

* Wrote the optimiser by hand, without `torch.optim` or `scipy.optimize`, to train a fixed 9,601-parameter PINN for the viscous Burgers equation in PyTorch.
* Worked within a budget of 1,500 gradient queries across three objectives: PDE residual, initial condition and boundary condition.
* Combined a 40-query Adam warm start with diagonally preconditioned L-BFGS (memory 300), reusing warm-start gradients to seed the curvature history.
* Added non-monotone Armijo backtracking, cautious curvature-pair filtering and periodic refresh of the initial Hessian at no extra query cost.
* Reached a total loss of 1.63e-5, at about 1.00 queries per accepted step, with 99.6% of the budget spent on kept steps.
* Reproduced submitted predictions to within 1e-6 per point using fixed seeds and thread count.

## Practical 3: Convolutional Neural Networks and Dropout
[Defect Screening in Weld Radiographs](./Assignment_3_Convolutional_Neural_Networks_and_Dropout)

* Built a 47,813-parameter CNN in NumPy with hand-derived backward passes for convolution, pooling, dropout and dense layers.
* Classified 48×48 weld radiographs into five classes (no defect, porosity, crack, inclusion, lack of fusion) from 3,500 labelled films.
* Designed five input channels (normalised pixels, bead-removed residual, smoothed residual, bead profile, column coordinate) to counter shop-level brightness shortcuts.
* Implemented all augmentations, AdamW with warm-up and cosine decay, flip-based test-time augmentation and a five-model ensemble.
* Validated with leave-one-shop-out cross-validation and a stress test simulating fainter films, and ran one-change-at-a-time ablations.
* Scored 0.745 public leaderboard accuracy against a 0.662 validation estimate, and analysed the gap.

## Practical 4: Sequence Modelling and Backpropagation Through Time
[Displacement Reconstruction for a Base-Isolated Structure](./Assingment_4_Sequence_Modelling_and_Backpropagation_Through_Time)

* Implemented an LSTM with a linear skip connection (103,113 parameters) in NumPy, with hand-derived truncated BPTT.
* Reconstructed structural displacement from ground acceleration alone, using 160 training and 64 test records.
* Engineered 72 features, including linear and bilinear hysteretic oscillator responses and shaking-history summaries.
* Wrote Adam with cosine scheduling, gradient clipping, weight decay, input noise and an exponential moving average of weights.
* Held out the records with the strongest shaking for validation, to mimic the harsher test distribution.
* Improved public leaderboard RMSE from 2.53 cm (baseline) to 1.29 cm, and analysed errors by shaking phase.

## Practical 5: Graph Neural Networks
[Steady Temperature Field Prediction on Plates with Holes](./Assignment_5_Graph_Neural_Networks)

* Built an 8-layer message-passing GNN (1,109,633 parameters) from scratch in PyTorch, without PyTorch Geometric or DGL.
* Predicted node-level temperatures on unseen irregular meshes, using 800 training and 400 test plates.
* Engineered 29 node and 10 edge features covering geometry, boundary distances, mesh statistics and harmonic (Laplace) FEM solutions.
* Learned a residual correction to the harmonic solution, enforcing prescribed temperatures and physical bounds.
* Built a test-like validation set by matching plate size and mesh statistics, to address the train-test distribution shift.
* Reached a public leaderboard RMSE of 0.0275, with final predictions averaged over two independently seeded models.
