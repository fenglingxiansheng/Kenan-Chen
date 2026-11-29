# Poisson interface experiments

This directory accompanies the observation-budget, CPU timing, finite-difference and noise comparisons in *An Observation-Guided Adaptive Collocation Method for Poisson Interface Problems Using Data-Informed Neural Solvers*. The benchmark uses a manufactured solution; no external measurements are required.

## Rebuild the reported comparisons

Run these commands from this directory with Python 3.10 or newer:

~~~sh
python summarize_records.py
python -m pip install numpy scipy torch
python finite_difference_reference.py
python run_paper_sections_33_34.py --quick --output smoke
~~~

The summary script reads the archived JSON without retraining. The numerical reference reports errors both on the native grids and on a common 100 by 100 test grid. For the manuscript comparison use the *test* errors for the 161 by 161 grid per subdomain. This solver takes the exact interface trace as a Dirichlet input; it is not a coupled solver with the same information as ORDM. Timing depends on hardware.

The training script is the current implementation of the continuous-interface experiment and selects CUDA if available. Use the following commands to run the clean and noisy settings with that implementation:

~~~sh
python run_paper_sections_33_34.py --seeds 11 22 33 44 55 --output rerun_clean
python run_paper_sections_33_34.py --noise-only --seeds 11 22 33 --noise-levels 0.01 0.05 0.1 0.2 0.5 1 2 5 --output rerun_ordm_noise
python run_paper_sections_33_34.py --datann-noise-only --seeds 11 22 33 --noise-levels 0.01 0.05 0.1 0.2 0.5 1 2 5 --output rerun_datann_noise
~~~

These commands use the current code and one device per invocation. They do not guarantee exact reproduction of historical runs from different batches or devices.

## Archived batch provenance

- **Clean errors:** the local-only rows from the original CUDA batch (11, 22, 33) plus the CPU follow-up (44, 55). Only the CPU follow-up is used for the neural timings reported in the manuscript.
- **Noise sweep:** 200 observations per subdomain, CUDA seeds 11, 22, 33. The clean ORDM reference comes from the original CUDA batch. The clean DataNN reference comes from a separate historical batch, whose results differ even for the same seed labels. It is not pooled with the main comparison or used to estimate a controlled clean-to-noisy fold increase.
- The JSON files are original batch records. Some include older exploratory runs; the summarizer excludes all rows with nonzero exploration.
