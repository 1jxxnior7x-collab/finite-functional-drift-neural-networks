Calibration-to-Test Transfer of Finite Functional Drift Along Locally Insensitive Directions in Neural Networks

Author: Jermaine Jones Jr.
Affiliation: Independent Researcher

---

Overview

This repository accompanies the research study Calibration-to-Test Transfer of Finite Functional Drift Along Locally Insensitive Directions in Neural Networks.

The study investigates whether parameter-space directions that appear locally insensitive can produce measurable functional changes over finite displacement intervals, and whether calibration-set measurements can help predict functional drift on held-out test data.

The central focus is the relationship between local parameter sensitivity and finite functional behavior.

Research Objectives

The project examines:

- How local sensitivity measurements relate to finite functional drift.
- Whether calibration-set measurements transfer to held-out test data.
- How candidate-direction selection affects observed functional drift.
- Whether observed effects vary across datasets and neural-network activation functions.
- How the results compare with related null-space continuation approaches.

Experimental Scope

The experimental program includes Studies 4E, 4F, and 4G.

The Stage 5 cohort contains 120 model configurations involving:

- Datasets: Breast Cancer Wisconsin and Digits.
- Activation functions: GELU, ReLU, and tanh.
- Partition schemes: Two fixed partition schemes.
- Random seeds: Ten per experimental cell.
- Approximate locally insensitive slice: Eight dimensions.

The data partitions consist of training, probe, calibration, and test subsets.

The experiments investigate finite functional drift along signed calibration displacements.

Statistical Analysis

The reported statistical reanalysis uses:

- Split-stratified bootstrap procedures.
- 20,000 bootstrap draws per contrast.
- Two-sided 95% percentile confidence intervals.
- Joint Holm correction across 12 primary contrasts.

The results are conditional rather than universal.

The clearest corrected findings occur in selected Breast Cancer experiments involving GELU and ReLU. Most other contrasts are inconclusive.

The repository should be consulted alongside the manuscript for the precise definitions, experimental conditions, and interpretation of each result.

Repository Contents

The repository contains the following research materials:

finite-functional-drift-neural-networks/
│
├── README.md
├── CITATION.cff
├── LICENSE
├── REPRODUCIBILITY.md
├── requirements.txt
│
├── run_experiment4e_rotation.py
├── run_experiment4f_orientation.py
├── run_experiment4g_calibration.py
│
├── scripts/
│
├── analysis_reproduction_17_Dec_2026/
│   ├── recompute_stage5.py
│   └── stage5_independent_bootstrap_reanalysis.csv
│
└── evidence/
    ├── README.md
    ├── experiment4e_rotation.zip
    ├── experiment4f_orientation.zip
    ├── experiment4g_final.zip
    ├── stage5_reproducibility_package.zip
    └── SHA256SUMS.txt

Only files actually present in the repository should be considered available research materials.

Reproducibility

The project includes experimental scripts, archived outputs, statistical analysis materials, and SHA-256 integrity information.

The SHA-256 manifest is intended to help verify the integrity of the distributed research files.

Important reproducibility limitations remain:

- A fully independent clean-room reproduction has not been established.
- Available environment testing did not establish a completely isolated dependency installation.
- Some intermediate computational artifacts, including checkpoints, SVD bases, and random-number generator states, are not included.
- Full BLAS/LAPACK environment metadata is not available.

Accordingly, the repository documents the available research materials and their limitations rather than claiming complete independent reproduction.

See "REPRODUCIBILITY.md" (REPRODUCIBILITY.md) for additional details.

Running the Experiments

Install the required dependencies:

pip install -r requirements.txt

Run the experimental scripts from the repository root:

python run_experiment4e_rotation.py

python run_experiment4f_orientation.py

python run_experiment4g_calibration.py

Run the Stage 5 statistical reanalysis:

python analysis_reproduction_17_Dec_2026/recompute_stage5.py

Successful execution may depend on the availability of required datasets, experimental inputs, and compatible software environments.

Relationship to Prior Work

The manuscript discusses Hessian Null-space Continuation (HNC) as related prior work.

The comparison conducted for this study uses a source-informed local reimplementation and should not be interpreted as execution of the official HNC package.

The research focuses on calibration-to-test ranking transfer of finite functional drift along a fixed approximate locally insensitive slice.

It does not claim to introduce null-space construction or continuation methods generally.

No claim of overall superiority over HNC is made.

Limitations

The findings should be interpreted within the scope of the tested datasets, architectures, activation functions, partitions, and experimental procedures.

The experiments do not establish that:

- Calibration-to-test transfer is universal.
- The observed behavior is unique to the proposed protocol.
- The method consistently outperforms related approaches.

Studies 4E, 4F, and 4G share a common experimental cohort and should not be treated as fully independent replications.

Fashion-MNIST is not included as a completed experimental result.

Citation

If you use this repository or its accompanying research, please cite the associated manuscript:

Jones, Jermaine. Calibration-to-Test Transfer of Finite Functional Drift Along Locally Insensitive Directions in Neural Networks.

Publication details will be added if the manuscript is accepted or published.

Contact

Jermaine Jones Jr.
Independent Researcher

Contact information will be provided with the final research release.
