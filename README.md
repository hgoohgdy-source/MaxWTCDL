# MaxWTCDL: ALNS with Online Double DQN Operator Selection

Reference implementation of the paper *Adaptive Large Neighborhood Search with
Subarea-Guided Refinement for the Maximum Weighted Target Cover Problem with
Distance Limitations*.

The solver combines a single-solution Adaptive Large Neighborhood Search (ALNS)
with five destroy and four repair operators, a simulated-annealing acceptance
criterion, an optional subarea-guided CP-SAT repair, and an online Double
Deep Q-Network that selects the destroy/repair pair while solving each instance
within a fixed wall-clock budget.

## Requirements

- Python 3.10+
- numpy, scipy, torch, matplotlib, ortools (Google OR-Tools), networkx

Install with:

```bash
pip install -r requirements.txt
```

## Repository layout

```
env/        ALNS environment (single solution), state and reward definitions
model/      Graph encoder, feature construction, online Double DQN agent
evalkit/    Coverage utilities, operators, ALNS driver, CP-SAT baselines
scripts/    Experiment and plotting entry points
tools/      Auditing and verification utilities
data/       One example instance per scale (see below)
results/    Summary tables and statistics used in the paper
```

## Example data

For size reasons this release ships one instance per scale:
`data/wtcdl/<ratio>/<scale>/test/inst_000.pt`. The complete benchmark contains
ten instances per scale and can be regenerated with the generator script in
`scripts/` (uniform positions, weights in [1, 10], r = 50, b = 250, B = 2000).

## Reproducing the main experiment

Run the online Double DQN on one instance:

```bash
python scripts/run_baselines_70_120s.py --methods dqn --scales m10_n50 \
    --seeds 42 --workers 1 --time_budget 120
```

The command writes one JSON per instance and seed under
`results/stage_f/baselines_70/dqn/seed42/m10_n50/`, containing the final
covered weight, the verification status, the best-so-far trajectory sampled
every 10 seconds, the per-step trajectory, and the operator usage counts.

## Reproducing the classical baselines

```bash
python scripts/run_classic_baselines_6scales.py --workers 6
```

This computes Greedy, GreedyCov, and CP-SAT Candidate on the available
instances. CP-SAT Subarea results can be reproduced with:

```bash
python scripts/run_cpsat_workers_120s.py --scale m10_n50 --workers 8
```

## Reproducing the tables

The tables reported in the paper are generated from the per-run JSON files:

```bash
python scripts/summarize_baselines_70.py
python scripts/summarize_paper_experiments.py
```

The summary statistics used in the paper are included under
`results/stage_f/`: per-scale seed means, classical baseline results, the
initial-solution ablation, the paired statistical tests, and the runtime
summary. The six experimental tables are regenerated from the per-run outputs
with the scripts below; the complete set of per-run files is produced by the
experiment commands in the previous sections.

```bash
python scripts/run_stat_tests.py
```

## Notes

- All methods run under a 120-second wall-clock budget per instance; CP-SAT
  baselines use the same limit with 1 or 8 search threads.
- The coverage tolerance is 1e-6 everywhere, and every solution is re-checked
  by an independent feasibility checker.
- The online learner is trained per instance during the solve; no offline
  training or pretrained weights are required.
