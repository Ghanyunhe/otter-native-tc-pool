# Original-definition IC evaluation

`scripts/evaluate_results.py` is a CPU-only adapter for complete `timing_multi` arms. It imports the frozen `fast_A_source/model/joint_binning/rolling_ic.py` and the released IC 1.1 statistics unchanged, after verifying the complete release source manifest. It reuses the existing SciPy 1.14.1 installation in `ic_eval_20261126/ic_dependencies`; it neither installs packages nor initializes CUDA.

The prediction for each security-day/horizon is the mean of its valid path simple returns, `target_mid / initial_mid - 1`. All planned paths are required (`min_valid_paths = path_count`, normally MC16). Original Pearson IC is correlation of these security-level means and the true returns. Original RankIC is Pearson correlation of SciPy average ranks. Correlations require at least three valid securities; constant or undersized cross-sections remain null with their original reason. Daily summaries weight each valid trading day equally, use sample standard deviation, and leave ICIR unavailable for one day.

True returns come from the same hashed prepared manifest embedded in the run inputs. These are the **archived float32-aligned labels**, not newly recomputed labels. The preparation source deliberately retains legacy returns after comparing them with native as-of-midprice `truth_audit`, using its existing absolute tolerance `2^-22`. The evaluator validates that audit and alignment while preserving the exact archived labels. This is label provenance checking, not a new candidate acceptance tolerance.

Each arm must provide `inputs.json` and `repeat-N/result.json` plus `repeat-N/trajectories.json`. The evaluator checks prepared-manifest hashes/content, source identities, initial mids, every path ID/index/seed, every 5/30-minute observation, physical coverage, full-task counts, and attempt/execution/rejection/refresh traces. It hashes files before and after reading and processes trajectories one path at a time to avoid retaining all event payloads. Missing or inconsistent evidence raises an error rather than becoming an empty successful comparison. Invalid observed returns remain visible in the matrix and distributions; an invalid forecast/token yields an `anomaly` result and CLI exit code 2.

Baseline and candidate must have identical seeds and model/generation/input identities. The third `--noise-reference` arm must use disjoint model, simulator and base path seeds with the same inputs, weights, horizons and path count. A same-seed timing repeat is rejected as a sampling-noise control. The report includes original common-valid and per-model-available IC statistics, per-security path-return distributions, coverage and invalidity, exact event status/rejection counts, candidate-minus-reference forecast/IC changes, and independent-reference-minus-reference changes. It does not infer equivalence or create a business-tolerance threshold from this small sample.

Run from the new workspace, substituting the actual arm directories:

```bash
/hanv/hyh/projects/otter_parallel_20261113/speed/OTTER/.venv-bench/bin/python -B scripts/evaluate_results.py \
  --baseline raw/paired-seed0/baseline \
  --candidate raw/paired-seed0/candidate \
  --noise-reference raw/paired-seed100/baseline \
  --output reports/ic-results.json
```

An existing output is never overwritten. `--repeat N` selects the same repeat index within all three arms. Execution-guardian, model numerical correctness and performance acceptance remain separate checks; a completed statistics report is not final project acceptance.

Validation completed during implementation:

- Focused unit tests cover original statistics, independent-seed enforcement, malformed/streamed JSON, identity/count/coverage corruption, one-sided-book missingness, and original aligned-label preservation.
- A read-only scan of the existing `raw/tensorcore-full-pair-v1/baseline` arm validated all 64 paths and both horizons: 920,879 attempts, 920,815 executed events, 24,986 simulator rejections, zero out-of-range tokens, and 41 refreshes. Rejections were all `no_cancel_candidate`; each path had one `horizons_covered` terminal trace. Scan time was 83.92 seconds. This is existing raw evidence, not a new inference run.
- The real prepared manifest's native audit and archived-label alignment were separately checked with the final implementation rule; AST syntax checks pass.

The complete three-arm statistics run still needs a newly generated independent-seed reference arm. The declared four-security cohort on 2025-12-15 is a smoke evaluation only: one date/four securities cannot establish across-day uncertainty, market-wide quality, or statistical equivalence.
