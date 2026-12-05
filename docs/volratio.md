# Volume ratio on the extended polytope (`src/volratio`)

Estimates, for a data point x of class c, the volume ratio (17) on the extended polytope

    γ_x = vol{y ∈ Ξ̄_x : Ñ(y) predicts c} / vol(Ξ̄_x),

with no surrogate (no mean width) and no partition of Ξ̄_x.

| file | content |
|---|---|
| `src/volratio/line.py` | `LineRestrictor`: exact restriction of a `ReLUNet` to a segment (ExactLine); class fractions of a chord |
| `src/volratio/hitrun.py` | `Polytope` (chords), `run_chain`: Hit-and-Run recording the exact class fraction of each chord |
| `src/volratio/diagnostics.py` | ESS (Geyer), split R̂, `summarize` of several chains |
| `src/volratio/store.py` | `save_chains` / `load_chains`: per data point, the total length of every recorded chord and the length of its part classified c (per network), one `.npz`; `estimates` recomputes γ_x, se, ESS, R̂ and the mean chord length from these lengths |
| `src/volratio/rounding.py` | `Rounding` (y = mu + L w), `fit_rounding` (sample mean and covariance), `fit_rounding_iteratively` (pilot chains, a few rounds); used by `run_chain(..., rounding=R)` |
| `src/volratio/realdata.py` | Fashion-MNIST glue: Ξ̄_x, Ñ_b as `ReLUNet`, cached Chebyshev start (`python -m src.volratio.realdata --model cnn --idx 0`) |
| `src/partition/relu_net.py` | `ReLUNet.from_torch` now linearises `MaxPool2d` (needed for the CNN) |
| `tests/test_volratio.py` | 31 tests (`pytest tests/test_volratio.py`) |
| `notebooks/test_volume_ratio_hitrun.ipynb` | 2-D exact check, variance reduction, 6-D check, real MLP and CNN smoke tests |

## Large-scale runs (Jean Zay)

| file | role |
|---|---|
| `src/volratio/pipeline.py` | `run_point`: one data point, M chains in parallel (one process each), in blocks; saves after every block (atomic), stops when every bit-width has split R̂ < 1.01 and ESS ≥ 400 (after `min_records`; a constant bit-width, all chords entirely classified c or none, needs `min_records_constant` = 2000 instead), or at `max_records`; a finished point that the current settings would not have stopped is continued; resumes exactly where it stopped (chain points and random-generator states are saved) |
| `scripts/volratio_point.py` | command line for one point (`--model --idx --run --bits --chains --scheme --rounding --max-records --time-budget-h ...`) |
| `scripts/make_volratio_tasks.py` | task table `data/volratio/tasks_<name>.txt` (`pilot`: 10 points misclassified at b = 4, 10 classified correctly, indices 0–9, per model; `first --n N`; `indices`) and the exact `sbatch` command |
| `slurms/volratio_jz.slurm` | one array task per point, `--cpus-per-task` = number of chains (default 4), 20 h, `BUDGET_H=19` |
| `scripts/aggregate_volratio.py` | `summary.csv` per point and bit-width (chord-based `gamma`, point-based `gamma_pt` from the class at each chain state, se, ESS, R̂, constant flag), classical accuracy, plain and chord-length-weighted means and the point-based mean per model and bit-width, number of constant points, list of non-converged points |
| `scripts/classical_accuracy.py` | classical accuracy of the original and b-bit networks (torch) on the points of a task table; with `--run`, CSV in the run directory and cross-check with the predictions recorded by the runs |

Output per point: `results/volratio/jz/<run>/<model>_s<idx>/` with `chains.npz` (total and classified-c length of
every recorded chord, per chain and bit-width; read with `load_chains`), `state.npz`, `status.json`.

Speed on a laptop core, 5 bit-widths (4, 8, 10, 12, 16) on the same chains, mixed scheme, 784 moves per record:
MLP about 0.06 s per record, CNN about 0.2 s per record (each chain on its own core). The quantised networks
equal torch to 5e-14 at every bit-width (MLP and CNN).

Tests: `tests/test_volratio.py` (pipeline: convergence to the exact ratio on a toy problem, resume bit for bit
identical to an uninterrupted run, recovery from a crash between data and state writes, parallel = serial).

## Method

**Chain.** Hit-and-Run (Smith 1984): from y_t, draw a direction u_t, compute the chord
{y_t + t u_t} ∩ Ξ̄_x (one product A u_t; the box [-1, 1]^n is handled analytically, never by
clipping), move to a uniform point of the chord. The stationary law is uniform on Ξ̄_x.

**Exact chord fractions (Rao–Blackwellisation).** On a recorded chord, Ñ is restricted exactly
to the segment: it is continuous and piecewise linear in t, and its breakpoints are found layer
by layer (Sotoudeh & Thakur, *Computing Linear Restrictions of Neural Networks*, NeurIPS 2019).
On each piece the logits are affine, so the part where class c wins is an interval in closed form.
This gives r_t = fraction of the chord where Ñ predicts c. As the next point is uniform on that
chord, r_t = P(Ñ(y_{t+1}) = c | y_t, u_t), hence E[r_t] = γ_x at stationarity: the mean of the
r_t estimates γ_x, with less variance than counting the class of the visited points.

**Moves.** The scheme is chosen by the `directions` flag of `run_chain`. Default `"mixed"` (faster,
described below). `"sphere"`: the *pure* scheme, every move along a uniform random direction (covered by the variance theorem of
`paper/volratio/rb_variance.tex`); `"coord"` is the pure scheme along coordinate axes. Cost per recorded
chord with `thin=784`, 3 bit-widths: MLP 0.23 s (pure) vs 0.05 s (mixed); CNN 3.0 s vs 0.14 s.
`directions="mixed"` (default; used in the notebook's real-network runs): between two recorded chords the chain
makes `thin` coordinate moves, each costing one column of A (O(m) instead of O(mn)); recorded
moves use uniform random directions. Each kind of move leaves the uniform law invariant, so their
composition does too.

**Rounding (optional, `run_chain(..., rounding=R)`).** Hit-and-Run mixes in about n² (R/r)² moves, so an
elongated Ξ̄_x mixes very slowly. With a `Rounding` R = (mu, L) fitted on pilot samples (mean and Cholesky
factor of their covariance, `fit_rounding_iteratively`), the *unrecorded* moves (burn-in and thinning) are made
in the coordinates w, y = mu + L w, where the polytope is near-isotropic: rounded axes for `"mixed"`/`"coord"`,
uniform directions in w for `"sphere"`. The box becomes 2n general rows. The *recorded* chords are unchanged
(uniform directions in the original space), so the chord lengths and fractions keep their meaning. An affine map
preserves the uniform law, so the target is the same. `rounding=None` (default) is the standard chain, bit for
bit identical to the code before rounding was added. `scripts/fit_rounding.py` fits and saves a rounding
(`results/volratio/rounding/`), `scripts/investigate_mixing.py --rounding FILE` uses it.

**Start.** The Chebyshev centre z of Ξ̄_x ∩ box (one LP per data point, cached in
`results/volratio/starts/`). The data point x cannot be used: it lies on hundreds of faces of the
pixel box (and, for the CNN, about 7e-8 outside Ξ̄_x because A is built in float32). Further
chains start at x + λ(z − x), λ ∈ (0, 1), which are strictly interior; the limit does not depend
on the start, so the agreement of chains from different starts (R̂) is the convergence check.

**Several bit-widths on one chain.** Ξ̄_x does not depend on Ñ, so one chain serves all b: the
estimates across b are paired.

## Relation to the earlier script

`scripts/volume_ratio_hitrun.py` (September) already sampled Ξ̄_x uniformly with coordinate
Hit-and-Run from the Chebyshev centre and counted the class of the samples. `src/volratio`
keeps that design (analytic box, Chebyshev start, coordinate moves) and adds: the exact chord
fractions instead of 0/1 counts, ESS / R̂ diagnostics, several chains, the CNN without calling
torch per sample (max-pools linearised), and tests.

## Measurements

See the notebook for the full output. Speed on a laptop (Apple, one core):

| | rows of Ξ̄_x | Chebyshev LP | per recorded chord (thin = 784, 3 bit-widths) |
|---|---|---|---|
| MLP, sample 0 | 1 929 | 4 s | 0.045 s |
| CNN, sample 0 | 20 685 (16 149 non-zero) | 400 s | 0.15 s |

Results of the notebook (executed locally, about 4 min; re-executed after adding the saved lengths):

* **2-D toy, exact reference.** γ_x = 0.69605 exactly (deterministic partition + polygon areas;
  grid check 0.69608). Four chains of 4000 recorded chords: 0.6960 ± 0.0029 (R̂ 1.000); counting
  the visited points: 0.6952 ± 0.0049. Over 200 independent short chains the variance of the
  count estimator is **2.9 times** that of the chord fractions (same number of steps), and the
  chord-fraction estimator has no detectable bias (−0.0009 ± 0.0011).
* **6-D, against i.i.d. rejection sampling.** 0.8864 ± 0.0079 vs 0.8903 ± 0.0018.
* **Real networks (smoke tests, 2 chains, thin = 784, b ∈ {4, 8, 16} on the same chain):**

  | point | Ñ_b at x | γ_x, b = 4 | b = 8 | b = 16 |
  |---|---|---|---|---|
  | MLP 0 | correct for all b | 1 | 1 | 1 |
  | MLP 9764 | wrong at b = 4 | 0.44 ± 0.14 (ESS 13, R̂ 1.30); an earlier run gave 0.876 ± 0.031 | 1 | 1 |
  | CNN 0 | correct for all b | 1 | 1 | 1 |
  | CNN 11269 | wrong at b = 4 | 0.003 ± 0.003 | 1 | 1 |

  "1" and "0" mean that every recorded chord was entirely classified c (resp. not c): no
  variation was seen, so the reported se = 0 is not a convergence guarantee
  (`summarize(...)[key]["constant"]` flags this). The only non-trivial case (MLP 9764, b = 4)
  has R̂ = 1.30 after 2 × 321 000 moves, and two runs gave 0.88 and 0.44: **far from converged** — longer chains are needed, which
  is a Jean Zay job (one task per point, all bit-widths on one chain).
* The CNN polytopes are very thin (Chebyshev radius 1e-3 to 4e-3, median chord 6e-4 to 2e-3),
  so Ñ_b crosses few linear pieces per chord (median 2–3, max 13).

## Open points

* **Notes.** `paper/volratio/volratio_algorithm.tex` (precise description of the algorithm and a proposed
  stopping rule) and `paper/volratio/rb_variance.tex` (theorem: for Hit-and-Run the chord estimator has
  asymptotic variance smaller by Var f + Var r; numerical check by `scripts/check_rb_variance.py`). The
  guarantee does not cover the `mixed` scheme.
* **Stopping rule (not implemented).** Fixed-width rule: M >= 4 chains, stop when R̂ < 1.01, ESS >= 400 and
  1.96 se <= ε; a criterion on consecutive estimates is uninformative (|γ̂_{T+1} − γ̂_T| <= 1/(T+1) always).
* **Chain length.** R̂ < 1.01 and an ESS of a few hundred per point should be required before a
  γ_x is used; the laptop runs here are far from that in the only non-trivial case.
* **x vs Chebyshev centre** only affects the burn-in (the limit is the same); kept open as decided.
* **CNN ties.** Ξ̄_x of the max-pool CNN depends on the argmax tie-break at x (see
  `results/audit/FINDINGS_FOR_JIRI.md`, section 4); this concerns the polytope, not the sampler.
* **Saved data.** Every run should save its chains with `save_chains` (one file per data point under
  `results/volratio/chains/`): total and classified-c length of every chord, plus counts, pieces, starts and
  metadata. γ_x = mean of correct/total per chord (not Σcorrect/Σtotal); the dataset measures (plain mean,
  chord-length-weighted mean) are computed afterwards from these files.
* **Mixing on real points (investigated on MLP 9764, b = 4; `scripts/investigate_mixing.py`,
  `scripts/analyse_mixing.py`, data in `results/volratio/investigate/`).** Runs are bit-for-bit reproducible
  (same seed, any number of threads). Four chains from x + λ(z − x), λ ∈ {0.1, 0.5, 0.9} and z, keep a memory
  of their start after 3.1 M moves (mixed: chain means 0.49, 0.73, 0.92, 0.86, R̂ 1.12) and 0.47 M moves
  (pure: 0.42, 0.48, 0.89, 1.00, R̂ 1.47), although they travel about 20 units. The per-chain ESS misses this
  slow component, so ESS-based se are too small; only the agreement of chains from dispersed starts (R̂) is
  reliable. Cause: Ξ̄_x is large and very anisotropic (|z − x| = 21.9, Chebyshev radius 0.106; sample
  standard deviations from 2.6 down to 0.005 along principal axes), and Hit-and-Run mixes in about
  n² (R/r)² moves. Pure vs mixed is not the cause (both fail). Remedy to try: rounding (an affine map to
  near-isotropic position estimated from the samples), which leaves the chord ratios unchanged.
* **Rounding does not fix MLP 9764 (same 4 starts and seeds).** Rounding fitted in 3 rounds
  (`results/volratio/rounding/mlp_s9764.npz`; axis sd 4.3 down to 0.002). Mixed + rounding, 4 × 4000 records:
  chain means 0.36, 0.92, 0.55, 0.65, R̂ 1.13 (standard: R̂ 1.12). Pure + rounding, 4 × 600 records: 0.35, 0.88,
  1.00, 1.00, R̂ 1.45 (standard: 1.47). Per second, the mixed scheme makes about 14 times more moves (MLP) and still
  has the better R̂. The chains switch rarely between long stretches where every chord is classified c and
  stretches where none is: the slow component is this switching, not only the start.
