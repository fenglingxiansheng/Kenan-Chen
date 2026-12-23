# Revised experiments: observation-guided Poisson interface solvers

This directory contains revised experiment implementations, not archived outputs or
checkpoints. Run commands from `revision_code/`. Install Python 3, PyTorch, NumPy,
SciPy, Matplotlib, and Pillow. Use the existing `../reproducibility/` directory
for the initial short-training and finite-difference reference scripts.

- Fixed-collocation PINN/HCP comparison: `python fixed35.py`.
- Long paired comparisons: `python run_paired_case.py --case sun --method OHCRDM --seed 1201 --budget 200 --sensors 200`.
  Repeat for the methods and seeds defined in the manuscript. Use `--case smooth`
  for straight-interface comparisons, including DataNN. RAR-D is internally named RAD
  in this runner and appends residual-weighted points.
- Use `--smoke` with that command for a short executable check that does not save results.
- Sunflower sampling controls: `python night_queue.py` (200 sensors) and
  `python sunflower50_queue.py` (50 sensors after the 200-sensor runs, for the nested
  comparison).
- Straight-interface noise, sampling, and inverse-source tests use `smooth_suite.py`;
  `night_extra.py` runs the main cases and `night_stress.py` runs the 20% inverse-source case.
  Run the 200-sensor sunflower queue first so its local output directory exists.
- Solution-amplitude sensitivity: `python r13_pairs.py`.

Seeds and budgets are configuration, not measured data. Full training writes new results
locally and can take substantial time and storage. This code-only release does not
include the weights or outputs from the original single-run tables or any other run.
