# Exact Max-Cut via open-source MIP (PuLP + CBC) — QCentroid Solver

Exact solver for the **Maximum Cut** problem on an undirected (optionally weighted) graph.
The QUBO formulation of Max-Cut is reformulated as a **binary MIP** with one binary variable
per vertex plus one auxiliary edge variable per edge, and solved locally with the
license-free **CBC** backend bundled with `PuLP`.

## Problem

Given `G(V, E)` with adjacency matrix `A_ij` and edge weights `w_ij`, partition `V` into
`V_A` and `V_B` so that the severed edge weight is maximal:

```
max  C(x) = sum_{(i,j) in E} w_ij * (x_i + x_j - 2 x_i x_j)
s.t. x_i in {0,1}                                   (no other constraints)
```

Equivalent canonical QUBO (what the benchmark metric `Q_x` measures):

```
min  Q(x) = 2 * sum_{(i,j) in E} w_ij x_i x_j - sum_i d_i x_i = -C(x)
Q_ii = -d_i ,  Q_ij = Q_ji = w_ij  for (i,j) in E
```

### MIP reformulation actually solved

The bilinear product `x_i x_j` is linearized **exactly** with `y_ij in [0,1]`:

```
max  sum_{(i,j) in E} w_ij * y_ij
s.t. y_ij <= x_i + x_j            for all (i,j) in E
     y_ij <= 2 - x_i - x_j        for all (i,j) in E
     x_1  = 0                     (optional symmetry breaking, C(x) = C(1-x))
     x_i in {0,1},  y_ij in [0,1]
```

Because `w_ij >= 0` the maximization drives `y_ij` to its upper bound, so `y_ij = 1` iff
`x_i != x_j`. No penalty multipliers are needed; when CBC reports `Optimal`, the returned
cut is a **proven global optimum**.

## Files

| File | Purpose |
|---|---|
| `qcentroid.py` | Mandatory solver entry point (`run()`), deployed to the platform |
| `app.py` | Local test harness — static, never edited; loads `input.json` and calls `run()` |
| `input.json` | Local fixture: `{"data": ..., "solver_params": ...}`; edit this to try scenarios |
| `requirements.txt` | Non-stdlib dependencies (pinned) |
| `pseudocode.txt` / `mermaid_flow_chart` | Walkthrough and flowchart of `run()` |
| `README.md` | This document |

## Input format (`input_data`)

```json
{
  "V": 5,
  "E": 6,
  "Aij": [[0,1,1,0,0],[1,0,0,1,0],[1,0,0,1,1],[0,1,1,0,1],[0,0,1,1,0]],
  "wij": [[0,1,1,0,0],[1,0,0,1,0],[1,0,0,1,1],[0,1,1,0,1],[0,0,1,1,0]]
}
```

- `V` (required): number of vertices. Vertices are labelled `1..V` in all outputs.
- `Aij` (required): `V x V` symmetric 0/1 adjacency matrix with zero diagonal.
- `wij` (optional): `V x V` symmetric non-negative weight matrix; defaults to `Aij`
  (unweighted Max-Cut, `w_ij = 1`). Non-zero weights on non-edges are rejected.
- `E` (optional): declared edge count, cross-checked against `Aij`; a mismatch is logged
  and the value derived from `Aij` is used.

Unrecognized keys raise a `ValueError` instead of being silently ignored.

## Solver parameters (`solver_params`)

| Key | Default | Description |
|---|---|---|
| `time_limit` | `null` | CBC wall-clock limit in seconds (`PULP_CBC_CMD(timeLimit=...)`); `null` = no limit |
| `mip_gap` | `0.0` | Relative MIP optimality gap (`gapRel`); `0.0` forces a proven optimum |
| `threads` | `null` | CBC worker threads; `null` lets CBC decide |
| `solver_msg` | `false` | Stream the raw CBC log (`msg`) — useful for debugging large instances |
| `symmetry_breaking` | `true` | Add `x_1 = 0`, halving the search space without losing any optimal cut value |
| `generate_plots` | `true` | Write visual assets to `additional_output/` |

Unrecognized keys raise a `ValueError`. An omitted-but-known key still defaults, and that
fallback is logged to `qcentroid-user-log` — check the Execution logs (or stdout locally)
to see exactly which defaults a job used.

## Output (`run()` return value)

Matches the registered output schema exactly, key for key:

```json
{
  "x": [0, 1, 1, 0, 0],
  "V_A": [2, 3],
  "V_B": [1, 4, 5],
  "E_cut": [[1, 2], [1, 3], [2, 4], [3, 4], [3, 5]],
  "Q_x": -5.0,
  "CutSize": 5.0,
  "Efficiency": 0.8333333333333334
}
```

### Benchmark metrics

| Metric | Goal | Meaning |
|---|---|---|
| `Q_x` | lower is better | QUBO objective at `x*`, equal to `-CutSize` |
| `CutSize` | higher is better | Total severed edge weight `C(x*)` |
| `Efficiency` | higher is better | `CutSize / W`, comparable across graphs |

All three are returned in `run()`'s result under those exact names, logged at the end of the
solve, written to `additional_output/metadata.json`, and plotted in `benchmark_metrics.png`.

## Visual assets

With `generate_plots = true`, `additional_output/` receives:

- `graph_partition.png` — node-link diagram of the partition, severed edges in red.
- `qubo_matrix.png` — heatmap of the QUBO matrix `Q` (`-d_i` on the diagonal, `w_ij` off it).
- `solution_summary.png` — partition sizes and severed-vs-intact edge weight.
- `benchmark_metrics.png` — `Q_x`, `CutSize` (against the bound `W`) and `Efficiency`.

Always written (independent of the flag): `input_used.json` (resolved input snapshot) and
`metadata.json` (CBC status, model size, degrees, QUBO matrix, per-vertex assignment).

## Running locally

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Edit `input.json` to try a different graph or tuning — `app.py` itself never needs touching.

## Deploying to QCentroid

1. Register the use case with the input spec `{"V", "E", "Aij", "wij"}`.
2. Push this repository to Git (do not rename `qcentroid.py` or change `run()`'s signature).
3. Connect the repo via an SSH deploy key on the platform, then pull and build.
4. Launch jobs; inspect the Execution logs and the Assets tab.

## Caveats

- Max-Cut is NP-hard: CBC proves optimality quickly for small/sparse graphs, but runtime
  grows exponentially. For large graphs set a `time_limit` and/or a non-zero `mip_gap`; the
  best incumbent is then returned and the non-optimal status is logged and stored in
  `metadata.json`.
- Vertex labels in `x`, `V_A`, `V_B` and `E_cut` are **1-based**, consistent with the
  mathematical definition (`V = {1, ..., V}`); `x` is ordered by vertex `1..V`.
