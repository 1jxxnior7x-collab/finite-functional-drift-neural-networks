Reproducibility Guide

1. Project Overview

This repository investigates finite functional drift along locally insensitive directions in neural networks.

The experiments examine how perturbations in parameter space affect model predictions, including the relationship between local sensitivity, functional drift, direction selection, and calibration.

Experiments 4E, 4F, and 4G form the primary experimental sequence.

2. Environment Requirements

The project uses Python and the following primary dependencies:

- NumPy
- pandas
- PyTorch
- scikit-learn
- tabulate

Install the dependencies with:

pip install -r requirements.txt

3. Datasets

The experiments use the following datasets:

- Digits
- Breast Cancer Wisconsin

Fashion-MNIST was not included in the reported experiments because of network and DNS access limitations.

4. Experimental Configuration

The reported experimental configuration includes:

Setting| Configuration
Shared model cohort| 120 models
Datasets| 2
Activation functions| 3
Data partitions| 2
Hidden-layer widths| 8 and 8
Optimizer| Adam
Learning rate| 0.01
Training epochs| 55
Batch size| 128
Data partitions| 60% / 20% / 10% / 10%

The three experiments use the same underlying model cohort. They should therefore be interpreted as complementary analyses, not independent replications.

5. Candidate Direction Construction

Candidate directions are constructed using a probe subset of the training data.

The reported procedure includes:

1. Evaluating local model sensitivity.
2. Computing a Jacobian-based representation.
3. Using float64 singular value decomposition.
4. Applying a numerical rank threshold of "1e-8".
5. Constructing an approximate eight-dimensional nullspace.

Numerical results may depend on the software environment and linear algebra implementation.

6. Experiments

Experiment 4E — Rotation

The rotation experiment investigates functional changes associated with candidate directions and their transformations.

Main script:

python run_experiment4e_rotation.py

Experiment 4F — Orientation

The orientation experiment examines how direction selection and orientation affect functional drift.

Main script:

python run_experiment4f_orientation.py

Experiment 4G — Calibration

The calibration experiment evaluates the relationship between calibration and functional drift.

Main script:

python run_experiment4g_calibration.py

7. Stage 5 Statistical Reanalysis

The Stage 5 analysis independently recomputes statistical summaries from the available experimental records.

The reported procedure includes:

- 20,000 bootstrap resamples.
- Model-level, split-stratified resampling.
- 95% percentile confidence intervals.
- Bootstrap sign-tail p-values.
- Holm correction across 12 primary contrasts.

Run the analysis with:

python analysis_reproduction_17_Dec_2026/recompute_stage5.py

The reanalysis uses existing experimental records. It does not constitute a clean-room retraining of all original models.

8. Evidence and Supporting Files

The "evidence/" directory contains the original experimental archives:

evidence/
├── README.md
├── experiment4e_rotation.zip
├── experiment4f_orientation.zip
├── experiment4g_final.zip
├── stage5_reproducibility_package.zip
└── SHA256SUMS.txt

The Stage 5 analysis directory contains:

analysis_reproduction_17_Dec_2026/
├── recompute_stage5.py
└── stage5_independent_bootstrap_reanalysis.csv

The original experimental archives should remain unchanged.

9. Reproduction Sequence

From the repository root, install dependencies and run:

pip install -r requirements.txt

python run_experiment4e_rotation.py

python run_experiment4f_orientation.py

python run_experiment4g_calibration.py

python analysis_reproduction_17_Dec_2026/recompute_stage5.py

These commands document the intended execution sequence. Successful execution may depend on the availability of the required datasets, experimental inputs, and compatible software environment.

10. Limitations

The following limitations apply to the current reproducibility package:

- The Stage 5 analysis is based on existing experimental records.
- A complete clean-room reproduction has not been established.
- Intermediate model checkpoints and saved SVD bases are not included.
- Exact candidate vectors and all random-number generator states are not preserved.
- Complete BLAS/LAPACK environment metadata is unavailable.
- Fashion-MNIST experiments were not completed.
- The experiments share a model cohort and should not be treated as independent replications.

11. Interpretation

The reported results provide evidence about finite functional drift under the tested experimental conditions.

The findings should be interpreted within the scope of the available datasets, model configurations, experimental archives, and statistical procedures.

The repository is a research and reproducibility package. The current materials should not be interpreted as establishing a complete independent replication or definitive superiority over alternative methods.
