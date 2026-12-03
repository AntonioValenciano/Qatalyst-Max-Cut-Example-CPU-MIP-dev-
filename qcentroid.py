"""QCentroid solver entry point - Exact Max-Cut via open-source MIP (PuLP + CBC).

Do not rename this file and do not change the run() signature - the platform's
execution engine looks specifically for qcentroid.py::run().

Mathematical model implemented (see README / mathematical definition):

    max  C(x) = sum_{(i,j) in E} w_ij * (x_i + x_j - 2 x_i x_j)      (objective)
    s.t. x_i in {0,1}  for all i in V                                 (domain)

The bilinear term x_i*x_j is linearized exactly with one auxiliary variable
y_ij in [0,1] per edge (standard Max-Cut MIP linearization):

    y_ij <= x_i + x_j
    y_ij <= 2 - x_i - x_j

Since the objective maximizes sum w_ij y_ij with w_ij >= 0, y_ij is pushed to
its upper bound, so y_ij = 1 iff x_i != x_j and 0 otherwise. The MIP is
therefore an *exact* reformulation of the QUBO

    min Q(x) = 2 * sum_{(i,j) in E} w_ij x_i x_j - sum_i d_i x_i = -C(x)
"""

import json
import logging
import math
import os
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib

matplotlib.use("Agg")  # headless: the platform has no display, only additional_output/ files
import matplotlib.pyplot as plt
import pulp

logger = logging.getLogger("qcentroid-user-log")

ADDITIONAL_OUTPUT_DIR = "additional_output"

# ---------------------------------------------------------------------------
# Contract: the exact set of keys this solver understands.
# ---------------------------------------------------------------------------
KNOWN_INPUT_DATA_KEYS = {"V", "E", "Aij", "wij"}
KNOWN_SOLVER_PARAMS = {
    "time_limit",
    "mip_gap",
    "threads",
    "solver_msg",
    "symmetry_breaking",
    "generate_plots",
}


# Catches typos (e.g. "Aij" -> "AIj") that .get(key, default) would otherwise
# silently ignore by falling back to the default with no error.
def validate_input_data_keys(input_data: dict) -> None:
    unknown = set(input_data) - KNOWN_INPUT_DATA_KEYS
    if unknown:
        raise ValueError(
            f"Unknown input_data key(s): {sorted(unknown)}. "
            f"Valid keys are: {sorted(KNOWN_INPUT_DATA_KEYS)}."
        )


def validate_solver_params(solver_params: dict) -> None:
    unknown = set(solver_params) - KNOWN_SOLVER_PARAMS
    if unknown:
        raise ValueError(
            f"Unknown solver_params key(s): {sorted(unknown)}. "
            f"Valid keys are: {sorted(KNOWN_SOLVER_PARAMS)}."
        )


# Like dict.get(key, default), but logs when the key is absent and the default
# is applied - so a caller who omitted a key can see it in the Execution logs
# instead of silently losing control over that value.
def get_with_default(source: dict, key: str, default, label: str):
    if key in source:
        return source[key]
    logger.info(f"{label}: '{key}' not provided, using default {default!r}")
    return default


# ---------------------------------------------------------------------------
# Data loading - maps V, E, A_ij and w_ij from the registered input schema
# ---------------------------------------------------------------------------
def load_problem_data(input_data: dict) -> Tuple[int, np.ndarray, np.ndarray, Optional[int]]:
    validate_input_data_keys(input_data)

    if "V" not in input_data:
        raise ValueError("Mandatory input_data key 'V' (number of vertices) is missing.")
    if "Aij" not in input_data:
        raise ValueError("Mandatory input_data key 'Aij' (adjacency matrix) is missing.")

    V = int(input_data["V"])
    A = np.array(input_data["Aij"], dtype=int)

    # w_ij is optional: the unweighted Max-Cut default is w_ij = 1 on every edge,
    # i.e. the weight matrix coincides with the adjacency matrix.
    wij_raw = get_with_default(input_data, "wij", None, "input_data")
    if wij_raw is None:
        logger.info("No 'wij' supplied: assuming unweighted graph (w_ij = A_ij).")
        W_mat = A.astype(float)
    else:
        W_mat = np.array(wij_raw, dtype=float)

    E_declared = get_with_default(input_data, "E", None, "input_data")
    E_declared = int(E_declared) if E_declared is not None else None

    return V, A, W_mat, E_declared


# ---------------------------------------------------------------------------
# Data validation - enforces the structural assumptions of the formulation:
# A symmetric, binary, zero diagonal; w symmetric, non-negative, supported on E
# ---------------------------------------------------------------------------
def validate_graph(V: int, A: np.ndarray, W_mat: np.ndarray) -> None:
    if V <= 0:
        raise ValueError(f"V must be a positive integer, got {V}.")
    if A.shape != (V, V):
        raise ValueError(f"Adjacency matrix shape {A.shape} does not match V={V}.")
    if W_mat.shape != (V, V):
        raise ValueError(f"Weight matrix shape {W_mat.shape} does not match V={V}.")
    if not np.array_equal(A, A.T):
        raise ValueError("Adjacency matrix must be symmetric (undirected graph).")
    if not np.all(np.diag(A) == 0):
        raise ValueError("Adjacency matrix diagonal must be zero (no self-loops).")
    if not np.all((A == 0) | (A == 1)):
        raise ValueError("Adjacency matrix must contain only the values 0 or 1.")
    if not np.allclose(W_mat, W_mat.T):
        raise ValueError("Weight matrix must be symmetric (undirected graph).")
    if np.any(W_mat < 0):
        raise ValueError("Edge weights w_ij must be non-negative.")
    # Weights outside the edge set are meaningless and would silently distort the objective.
    if np.any((A == 0) & (W_mat != 0)):
        raise ValueError("Non-zero weight found on a non-existing edge (A_ij = 0 but w_ij != 0).")


# Edge construction - maps E = {(i,j) : i < j, A_ij = 1}; vertices labelled 1..V
def build_edge_set(V: int, A: np.ndarray) -> List[Tuple[int, int]]:
    edges: List[Tuple[int, int]] = []
    for i in range(V):
        for j in range(i + 1, V):
            if A[i, j] == 1:
                edges.append((i + 1, j + 1))
    return edges


# Derived parameters - weighted degrees d_i = sum_{j in N(i)} w_ij and total weight W
def compute_degrees_and_total_weight(
    V: int, edges: List[Tuple[int, int]], W_mat: np.ndarray
) -> Tuple[Dict[int, float], float]:
    degrees: Dict[int, float] = {i: 0.0 for i in range(1, V + 1)}
    total_weight = 0.0
    for i, j in edges:
        w = float(W_mat[i - 1, j - 1])
        degrees[i] += w
        degrees[j] += w
        total_weight += w
    return degrees, total_weight


# QUBO matrix - Q_ii = -d_i, Q_ij = Q_ji = w_ij for (i,j) in E, 0 otherwise.
# Not used by the MIP solve itself, but it is the canonical artefact of the
# formulation (and is plotted so the model can be sanity-checked visually).
def build_qubo_matrix(
    V: int, edges: List[Tuple[int, int]], degrees: Dict[int, float], W_mat: np.ndarray
) -> np.ndarray:
    Q = np.zeros((V, V), dtype=float)
    for i in range(1, V + 1):
        Q[i - 1, i - 1] = -float(degrees[i])
    for i, j in edges:
        w = float(W_mat[i - 1, j - 1])
        Q[i - 1, j - 1] = w
        Q[j - 1, i - 1] = w
    return Q


# ---------------------------------------------------------------------------
# MIP model construction - exact linearization of the Max-Cut objective
# ---------------------------------------------------------------------------
def build_mip_model(
    V: int,
    edges: List[Tuple[int, int]],
    W_mat: np.ndarray,
    symmetry_breaking: bool,
) -> Tuple[pulp.LpProblem, Dict[int, pulp.LpVariable], Dict[Tuple[int, int], pulp.LpVariable]]:
    model = pulp.LpProblem("ExactMaxCut", pulp.LpMaximize)

    # Decision variables x_i in {0,1}: 1 -> Partition A, 0 -> Partition B
    x = {i: pulp.LpVariable(f"x_{i}", cat=pulp.LpBinary) for i in range(1, V + 1)}

    # Auxiliary edge variables y_ij in [0,1] modelling Cut_ij(x) = x_i + x_j - 2 x_i x_j
    y = {
        (i, j): pulp.LpVariable(f"y_{i}_{j}", lowBound=0.0, upBound=1.0, cat=pulp.LpContinuous)
        for (i, j) in edges
    }

    # Objective - max C(x) = sum_{(i,j) in E} w_ij * y_ij
    model += (
        pulp.lpSum(float(W_mat[i - 1, j - 1]) * y[(i, j)] for (i, j) in edges),
        "Total_cut_weight",
    )

    # Linearization constraints - force y_ij = 1 iff x_i != x_j
    for (i, j) in edges:
        model += y[(i, j)] <= x[i] + x[j], f"cut_upper_a_{i}_{j}"
        model += y[(i, j)] <= 2 - x[i] - x[j], f"cut_upper_b_{i}_{j}"

    # Optional symmetry breaking - C(x) = C(1-x), so fixing x_1 = 0 halves the
    # search space without excluding any optimal cut value.
    if symmetry_breaking and V > 0:
        model += x[1] == 0, "symmetry_breaking_x1"

    return model, x, y


# Solver execution - open-source CBC bundled with PuLP (local CPU, license free)
def solve_mip(
    model: pulp.LpProblem,
    time_limit: Optional[float],
    mip_gap: Optional[float],
    threads: Optional[int],
    solver_msg: bool,
) -> Tuple[int, float]:
    cbc = pulp.PULP_CBC_CMD(
        msg=bool(solver_msg),
        timeLimit=time_limit,
        gapRel=mip_gap,
        threads=threads,
    )
    t0 = time.time()
    status = model.solve(cbc)
    return status, time.time() - t0


# ---------------------------------------------------------------------------
# Solution evaluation
# ---------------------------------------------------------------------------
def extract_assignment(V: int, x: Dict[int, pulp.LpVariable]) -> List[int]:
    assignment: List[int] = []
    for i in range(1, V + 1):
        value = x[i].value()
        if value is None:
            raise RuntimeError(
                "CBC returned no value for at least one decision variable; no feasible "
                "Max-Cut partition could be retrieved. Try increasing 'time_limit' or "
                "set 'solver_msg' to true to inspect the CBC log."
            )
        assignment.append(int(round(float(value))))
    return assignment


# Output construction - V_A = {i : x_i = 1}, V_B = {i : x_i = 0}
def build_partitions(V: int, assignment: List[int]) -> Tuple[List[int], List[int]]:
    V_A = [i for i in range(1, V + 1) if assignment[i - 1] == 1]
    V_B = [i for i in range(1, V + 1) if assignment[i - 1] == 0]
    return V_A, V_B


# Severed edge set - E_cut = {(i,j) in E : x_i != x_j}
def build_cut_edges(
    edges: List[Tuple[int, int]], assignment: List[int]
) -> List[Tuple[int, int]]:
    return [(i, j) for (i, j) in edges if assignment[i - 1] != assignment[j - 1]]


# Cut value - C(x) = sum_{(i,j) in E_cut} w_ij
def compute_cut_size(
    cut_edges: List[Tuple[int, int]], W_mat: np.ndarray
) -> float:
    return float(sum(float(W_mat[i - 1, j - 1]) for (i, j) in cut_edges))


# QUBO objective evaluated at x* - Q(x) = 2*sum_{(i,j) in E} w_ij x_i x_j - sum_i d_i x_i
def compute_qubo_objective(
    V: int,
    edges: List[Tuple[int, int]],
    W_mat: np.ndarray,
    degrees: Dict[int, float],
    assignment: List[int],
) -> float:
    quadratic = 2.0 * sum(
        float(W_mat[i - 1, j - 1]) * assignment[i - 1] * assignment[j - 1] for (i, j) in edges
    )
    linear = sum(float(degrees[i]) * assignment[i - 1] for i in range(1, V + 1))
    return float(quadratic - linear)


# ---------------------------------------------------------------------------
# Visualization helpers
# The platform runs headless: figures are written as files under
# additional_output/ and surfaced in the job's Assets tab.
# ---------------------------------------------------------------------------
def circular_layout(V: int, radius: float = 1.0) -> Dict[int, Tuple[float, float]]:
    positions: Dict[int, Tuple[float, float]] = {}
    for idx, vertex in enumerate(range(1, V + 1)):
        angle = 2.0 * math.pi * idx / max(V, 1) + math.pi / 2.0
        positions[vertex] = (radius * math.cos(angle), radius * math.sin(angle))
    return positions


# The problem IS a graph: the partitioned node-link diagram with severed edges
# highlighted is the most direct visual answer to "what did the solver decide?"
def save_graph_partition_plot(
    out_dir: str,
    V: int,
    edges: List[Tuple[int, int]],
    W_mat: np.ndarray,
    assignment: List[int],
    cut_size: float,
    efficiency: float,
) -> str:
    positions = circular_layout(V)
    fig, ax = plt.subplots(figsize=(8, 8))
    for i, j in edges:
        x1, y1 = positions[i]
        x2, y2 = positions[j]
        is_cut = assignment[i - 1] != assignment[j - 1]
        ax.plot(
            [x1, x2],
            [y1, y2],
            color="crimson" if is_cut else "lightgray",
            linewidth=2.8 if is_cut else 1.2,
            linestyle="-" if is_cut else "--",
            alpha=0.95 if is_cut else 0.65,
            zorder=1,
        )
        # Annotate the edge weight at the mid-point (useful for weighted instances)
        ax.text(
            (x1 + x2) / 2.0,
            (y1 + y2) / 2.0,
            f"{float(W_mat[i - 1, j - 1]):g}",
            fontsize=8,
            color="dimgray",
            ha="center",
            va="center",
            zorder=2,
        )
    for vertex in range(1, V + 1):
        xv, yv = positions[vertex]
        in_a = assignment[vertex - 1] == 1
        ax.scatter(
            xv,
            yv,
            s=900,
            color="royalblue" if in_a else "darkorange",
            edgecolor="black",
            linewidth=1.5,
            zorder=3,
        )
        ax.text(
            xv,
            yv,
            f"{vertex}\n{'A' if in_a else 'B'}",
            ha="center",
            va="center",
            color="white",
            fontsize=10,
            fontweight="bold",
            zorder=4,
        )
    ax.set_title(
        f"Exact Max-Cut partition\nCutSize = {cut_size:g}, Efficiency = {efficiency:.2%}",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("equal")
    ax.axis("off")
    path = os.path.join(out_dir, "graph_partition.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# The objective has a matrix-valued form (the QUBO matrix Q): a heatmap lets a
# reader sanity-check the formulation (degrees on the diagonal, weights off it).
def save_qubo_matrix_plot(out_dir: str, Q: np.ndarray) -> str:
    fig, ax = plt.subplots(figsize=(7, 6))
    limit = float(np.max(np.abs(Q))) if Q.size else 1.0
    limit = limit if limit > 0 else 1.0
    im = ax.imshow(Q, cmap="coolwarm", vmin=-limit, vmax=limit, interpolation="nearest")
    ax.set_title("QUBO matrix $Q$  (min $x^T Q x$)", fontsize=14, fontweight="bold")
    ax.set_xlabel("Vertex index")
    ax.set_ylabel("Vertex index")
    n = Q.shape[0]
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(range(1, n + 1))
    ax.set_yticklabels(range(1, n + 1))
    for r in range(n):
        for c in range(n):
            if Q[r, c] != 0:
                ax.text(c, r, f"{Q[r, c]:g}", ha="center", va="center", fontsize=8, color="black")
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label("QUBO coefficient")
    path = os.path.join(out_dir, "qubo_matrix.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# Direct visualization of the returned Output Data fields: partition sizes and
# the cut / non-cut split of the edge weight.
def save_solution_summary_plot(
    out_dir: str,
    V_A: List[int],
    V_B: List[int],
    cut_size: float,
    total_weight: float,
) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].bar(
        ["Partition A\n$x_i=1$", "Partition B\n$x_i=0$"],
        [len(V_A), len(V_B)],
        color=["royalblue", "darkorange"],
        edgecolor="black",
    )
    axes[0].set_title("Partition sizes", fontweight="bold")
    axes[0].set_ylabel("Number of vertices")
    axes[0].grid(axis="y", alpha=0.3)

    uncut_weight = max(total_weight - cut_size, 0.0)
    axes[1].bar(
        ["Severed ($E_{cut}$)", "Intact"],
        [cut_size, uncut_weight],
        color=["crimson", "lightgray"],
        edgecolor="black",
    )
    axes[1].set_title(f"Edge weight split (W = {total_weight:g})", fontweight="bold")
    axes[1].set_ylabel("Edge weight")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, "solution_summary.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


# The three benchmark metrics requested by the use case (Q_x, CutSize,
# Efficiency) shown together against their theoretical bounds.
def save_benchmark_metrics_plot(
    out_dir: str,
    q_x: float,
    cut_size: float,
    efficiency: float,
    total_weight: float,
) -> str:
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    axes[0].bar(["Q_x"], [q_x], color="slateblue", edgecolor="black")
    axes[0].axhline(0.0, color="black", linewidth=1)
    axes[0].set_title("Q_x  (lower is better)", fontweight="bold")
    axes[0].set_ylabel("QUBO objective")
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].text(0, q_x, f"{q_x:g}", ha="center", va="bottom" if q_x >= 0 else "top", fontweight="bold")

    axes[1].bar(["CutSize", "W (bound)"], [cut_size, total_weight],
                color=["crimson", "lightgray"], edgecolor="black")
    axes[1].set_title("CutSize  (higher is better)", fontweight="bold")
    axes[1].set_ylabel("Severed edge weight")
    axes[1].grid(axis="y", alpha=0.3)
    axes[1].text(0, cut_size, f"{cut_size:g}", ha="center", va="bottom", fontweight="bold")

    axes[2].bar(["Efficiency"], [efficiency], color="seagreen", edgecolor="black")
    axes[2].set_ylim(0.0, 1.0)
    axes[2].set_title("Efficiency  (higher is better)", fontweight="bold")
    axes[2].set_ylabel("CutSize / W")
    axes[2].grid(axis="y", alpha=0.3)
    axes[2].text(0, efficiency, f"{efficiency:.2%}", ha="center", va="bottom", fontweight="bold")

    fig.suptitle("Benchmark metrics", fontsize=14, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(out_dir, "benchmark_metrics.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def save_metadata_json(out_dir: str, metadata: dict) -> str:
    path = os.path.join(out_dir, "metadata.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    return path


# Written unconditionally (not gated by generate_plots) so every job leaves a
# record of exactly what input_data/solver_params produced its output.
# Deliberately excludes extra_arguments - it may carry platform-injected
# credential context, and additional_output/ assets are visible to end users.
def save_input_snapshot(out_dir: str, input_data: dict, solver_params: dict) -> str:
    path = os.path.join(out_dir, "input_used.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"data": input_data, "solver_params": solver_params}, f, indent=2)
    return path


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def run(input_data: dict, solver_params: dict, extra_arguments: dict) -> dict:
    logger.info("Starting exact Max-Cut MIP solver (PuLP + CBC)...")
    start_time = time.time()

    # --- 1. Validate the contract before reading any value ---
    validate_input_data_keys(input_data)
    validate_solver_params(solver_params)

    # --- 2. Solver parameters (end-user configurable, defaults logged) ---
    time_limit = get_with_default(solver_params, "time_limit", None, "solver_params")
    time_limit = float(time_limit) if time_limit is not None else None
    mip_gap = get_with_default(solver_params, "mip_gap", 0.0, "solver_params")
    mip_gap = float(mip_gap) if mip_gap is not None else None
    threads = get_with_default(solver_params, "threads", None, "solver_params")
    threads = int(threads) if threads is not None else None
    solver_msg = bool(get_with_default(solver_params, "solver_msg", False, "solver_params"))
    symmetry_breaking = bool(
        get_with_default(solver_params, "symmetry_breaking", True, "solver_params")
    )
    generate_plots = bool(get_with_default(solver_params, "generate_plots", True, "solver_params"))

    # --- 3. Traceability snapshot (always written) ---
    os.makedirs(ADDITIONAL_OUTPUT_DIR, exist_ok=True)
    save_input_snapshot(ADDITIONAL_OUTPUT_DIR, input_data, solver_params)

    # --- 4. Load and validate the graph instance ---
    V, A, W_mat, E_declared = load_problem_data(input_data)
    validate_graph(V, A, W_mat)

    edges = build_edge_set(V, A)
    num_edges = len(edges)
    if E_declared is not None and E_declared != num_edges:
        logger.info(
            f"Declared E={E_declared} differs from the {num_edges} edge(s) derived from Aij; "
            f"using the derived value."
        )

    degrees, total_weight = compute_degrees_and_total_weight(V, edges, W_mat)
    Q_matrix = build_qubo_matrix(V, edges, degrees, W_mat)
    logger.info(f"Graph loaded: |V|={V}, |E|={num_edges}, total edge weight W={total_weight:g}")

    if num_edges == 0:
        logger.info("Graph has no edges: the trivial all-zero assignment is optimal (CutSize = 0).")

    # --- 5. Build the MIP model (objective + linearization + domain) ---
    model, x_vars, _y_vars = build_mip_model(V, edges, W_mat, symmetry_breaking)
    logger.info(
        f"MIP built: {len(model.variables())} variable(s), {len(model.constraints)} constraint(s), "
        f"symmetry_breaking={symmetry_breaking}"
    )

    # --- 6. Solve with the open-source CBC backend ---
    logger.info(
        f"Invoking PULP_CBC_CMD(timeLimit={time_limit}, gapRel={mip_gap}, threads={threads}, "
        f"msg={solver_msg})..."
    )
    status, solve_seconds = solve_mip(model, time_limit, mip_gap, threads, solver_msg)
    status_name = pulp.LpStatus[status]
    logger.info(f"CBC finished in {solve_seconds:.3f}s with status '{status_name}'")

    if status_name in ("Infeasible", "Unbounded", "Undefined"):
        raise RuntimeError(
            f"CBC could not produce a usable solution (status '{status_name}'). "
            f"Check that Aij/wij describe a valid undirected graph, or relax 'time_limit'."
        )
    if status_name != "Optimal":
        logger.info(
            f"Status '{status_name}' is not proven optimal: the returned partition is the best "
            f"incumbent found within the given limits."
        )

    # --- 7. Extract and evaluate the solution ---
    assignment = extract_assignment(V, x_vars)
    V_A, V_B = build_partitions(V, assignment)
    cut_edges = build_cut_edges(edges, assignment)
    cut_size = compute_cut_size(cut_edges, W_mat)
    q_x = compute_qubo_objective(V, edges, W_mat, degrees, assignment)
    efficiency = (cut_size / total_weight) if total_weight > 0 else 0.0

    # Consistency check between the MIP objective and the recomputed cut value
    mip_objective = pulp.value(model.objective)
    mip_objective = float(mip_objective) if mip_objective is not None else float("nan")
    if not math.isnan(mip_objective) and abs(mip_objective - cut_size) > 1e-6:
        logger.info(
            f"MIP objective ({mip_objective:g}) differs from the recomputed CutSize "
            f"({cut_size:g}); the recomputed value is reported."
        )

    logger.info(
        f"Best solution: CutSize={cut_size:g}, Q_x={q_x:g}, Efficiency={efficiency:.4f}, "
        f"|E_cut|={len(cut_edges)}"
    )

    elapsed = time.time() - start_time

    # --- 8. Diagnostics outside the registered output schema -> assets ---
    metadata = {
        "graph": {
            "V": V,
            "E_derived": num_edges,
            "E_declared": E_declared,
            "total_edge_weight_W": total_weight,
            "weighted_degrees": {str(k): float(v) for k, v in degrees.items()},
        },
        "benchmark_metrics": {
            "Q_x": q_x,
            "CutSize": cut_size,
            "Efficiency": efficiency,
        },
        "solver_metadata": {
            "solver": "PuLP PULP_CBC_CMD (open-source CBC MIP)",
            "status": status_name,
            "proven_optimal": status_name == "Optimal",
            "mip_objective": mip_objective,
            "num_variables": len(model.variables()),
            "num_constraints": len(model.constraints),
            "time_limit": time_limit,
            "mip_gap": mip_gap,
            "threads": threads,
            "symmetry_breaking": symmetry_breaking,
            "solve_seconds": round(solve_seconds, 3),
            "total_elapsed_seconds": round(elapsed, 3),
        },
        "qubo_matrix": Q_matrix.tolist(),
        "assignment_by_vertex": {str(i): int(assignment[i - 1]) for i in range(1, V + 1)},
    }
    save_metadata_json(ADDITIONAL_OUTPUT_DIR, metadata)

    # --- 9. Visual assets ---
    if generate_plots:
        saved: List[str] = [
            save_graph_partition_plot(
                ADDITIONAL_OUTPUT_DIR, V, edges, W_mat, assignment, cut_size, efficiency
            ),
            save_qubo_matrix_plot(ADDITIONAL_OUTPUT_DIR, Q_matrix),
            save_solution_summary_plot(ADDITIONAL_OUTPUT_DIR, V_A, V_B, cut_size, total_weight),
            save_benchmark_metrics_plot(
                ADDITIONAL_OUTPUT_DIR, q_x, cut_size, efficiency, total_weight
            ),
        ]
        logger.info(f"Saved {len(saved)} plot(s) to '{ADDITIONAL_OUTPUT_DIR}/'")

    # --- 10. Schema-compliant output (keys exactly as registered) ---
    output = {
        "x": [int(v) for v in assignment],
        "V_A": [int(i) for i in V_A],
        "V_B": [int(i) for i in V_B],
        "E_cut": [[int(i), int(j)] for (i, j) in cut_edges],
        "Q_x": float(q_x),
        "CutSize": float(cut_size),
        "Efficiency": float(efficiency),
    }

    logger.info(f"Ending Solver... (total {elapsed:.3f}s)")
    return output
