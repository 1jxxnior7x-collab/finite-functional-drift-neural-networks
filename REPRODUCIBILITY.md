# Reproducibility and Data Statement

## Research Overview

This repository accompanies the study of finite functional drift along locally insensitive directions in neural networks.

It contains experiment scripts, archived experimental records, statistical analyses, and supporting reproducibility materials.

## Datasets

The Stage 5 experiments use two benchmark datasets:

- Digits
- Breast Cancer Wisconsin

The datasets are accessed through scikit-learn.

Fashion-MNIST was not executed because network and DNS access failed during the experiment period.

## Experimental Design

The Stage 5 studies (4E–4G) use a shared cohort of 120 trained models across two datasets, three activation functions, and two fixed data partition schemes.

The models use:

- A multilayer perceptron with hidden widths 8 and 8.
- Adam optimization.
- Learning rate of 0.01.
- 55 training epochs.
- Batch size of 128.
- StandardScaler fitted using training data only.

The data partitions are:

- Training: 60%
- Probe: 20%
- Calibration: 10%
- Test: 10%

The test partition is reserved for final evaluation.

## Candidate Direction Construction

A 60-example probe set is used to construct an approximate-nullspace slice from the probe Jacobian.

The computation uses:

- Direct float64 singular value decomposition.
- Relative numerical rank threshold of 1e-8.
- An eight-dimensional approximate-nullspace slice.

The threshold is an operational numerical choice and may affect the resulting candidate subspace.

## Studies

### Study 4E — Basis Orientation

Compares the original SVD basis with alternative basis orientations, including random rotations and random combinations.

### Study 4F — Candidate Pool Size

Evaluates candidate pool sizes ranging from 1 to 128.

### Study 4G — Calibration Sample Size

Evaluates calibration sample sizes of 8, 16, 32, and the full calibration set, across candidate pool sizes of 1, 8, 32, and 128.

## Statistical Reanalysis

The Stage 5 primary reanalysis uses:

- Model-level, split-stratified bootstrap resampling.
- 20,000 bootstrap draws.
- Two-sided 95% percentile confidence intervals.
- Holm correction across 12 primary contrasts.

The trained model is the independent experimental unit. Candidate directions, configurations, matched pairs, and path lengths are nested observations.

The 120 models are shared across Studies 4E–4G. These studies should not be interpreted as independent replications.

## Reproduction Materials

The repository is intended to preserve:

- Primary experiment execution scripts.
- Dataset loading and model construction code.
- Candidate generation routines.
- Archived experiment outputs.
- CSV experimental records.
- Statistical reanalysis scripts.
- SHA-256 integrity manifests.

Consult the repository's scripts and archived experiment files for the corresponding execution details.

## Reproduction Status and Limitations

The archived rerun outputs and SHA-256 manifests were checked in the same software environment.

A separately provisioned clean-room environment was not used. Therefore, artifact integrity verification should not be interpreted as independent reproduction.

The reported finite-path evaluations are empirical. They do not establish population-level generalization, continuous-path guarantees for GELU, or a deterministic stability certificate.

The analytic tanh envelope in the manuscript applies only to the stated one-hidden-layer tanh architecture and bounded input domain.

Results should be interpreted within the experimental designs and limitations described in the accompanying manuscript.
