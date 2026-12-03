# Member 6 Implementation Report: Non-Convex Cardinality-Constrained Portfolio Optimization

**Project:** Project 2 — Financial Data Analysis (Markowitz Portfolio Optimization)  
**Role:** Member 6 — Non-Convex Modification, Approximate Search & Comparison  
**Date:** 2026-12-03  

---

## 1. Implementation Summary

Member 6's non-convex modification has been implemented in a new standalone notebook:

- `notebooks/04_nonconvex_cardinality_optimization.ipynb` (16 cells, executed top-to-bottom)

All original notebooks (`01_data_preparation.ipynb`, `02_return_analysis.ipynb`, `03_portfolio_optimization.ipynb`), original datasets, and existing figures were preserved untouched.

---

## 2. Mathematical Explanation

Starting from Member 5's convex minimum-variance model over the 6 stocks (`AAPL`, `MSFT`, `JPM`, `JNJ`, `XOM`, `KO`) with annualized expected returns $\mu$, annualized covariance matrix $\Sigma \succ 0$, and minimum return target $R_{\min} = 0.10$:

$$
\begin{aligned}
\min_{w \in \mathbb{R}^6} \quad & f(w) = w^T \Sigma w \\
\text{subject to} \quad & \mathbf{1}^T w = 1, \quad \mu^T w \ge 0.10, \quad w \ge 0, \quad \|w\|_0 \le 3
\end{aligned}
$$

- **Why $\|w\|_0 \le 3$ is genuinely non-convex:** The feasible set $\mathcal{F}_{\text{card}} = \bigcup_{|S|=3} \mathcal{F}_S$ is the union of $\binom{6}{3} = 20$ lower-dimensional convex polytopes (faces of the simplex). A union of convex sets is not convex in general. For example, $w^{(1)} = (0.5, 0, 0, 0.5, 0, 0)^T \in \mathcal{F}_{\text{card}}$ and $w^{(2)} = (0, 0.5, 0, 0, 0, 0.5)^T \in \mathcal{F}_{\text{card}}$, but their midpoint $0.5 w^{(1)} + 0.5 w^{(2)} = (0.25, 0.25, 0, 0.25, 0, 0.25)^T$ has $\|w\|_0 = 4 > 3$ and lies outside $\mathcal{F}_{\text{card}}$.
- **Why CVXPY DCP cannot certify it:** Even though the objective $w^T \Sigma w$ remains strictly convex, minimizing over a non-convex feasible set makes the problem mathematically non-convex. Therefore, CVXPY's Disciplined Convex Programming (DCP) rules cannot certify or solve it as a continuous convex program without discrete variables (MIQP) or an external search.

---

## 3. Search Methodology

1. **Randomized Approximate Search (Primary Method):**
   - Implemented in NumPy with fixed seed `42` and `N_ITERATIONS = 50,000`.
   - Each iteration samples `K_MAX = 3` distinct stocks, draws simplex weights from $\text{Dirichlet}(1, 1, 1)$ ($w \ge 0, \sum w_i = 1$), rejects candidates with $\mu^T w < 0.10$, and retains the feasible portfolio with the lowest variance $w^T \Sigma w$.
2. **Exhaustive Subset Benchmark (Exact 3-Stock Reference):**
   - Enumerates all $\binom{6}{3} = 20$ three-stock subsets and solves the restricted convex QP on each subset (allowing zero weights within the subset).
   - Because `cvxpy` is not installed in the local `/usr/bin/python3` environment, the notebook checks `import cvxpy` and cleanly falls back to `scipy.optimize.minimize(..., method="SLSQP", ftol=1e-12)` for the 20 convex subproblems.

---

## 4. Actual Numerical Results

### Randomized Search Statistics (`seed = 42`, `50,000` iterations)
- **Generated candidates:** `50,000`
- **Feasible candidates:** `44,081` (`88.16%`)
- **Rejected candidates ($\mu^T w < 0.10$):** `5,919` (`11.84%`)

### Exhaustive Subset Benchmark Statistics
- **Enumerated 3-stock subsets:** `20`
- **Feasible subsets:** `20` | **Infeasible subsets:** `0`
- **Best 3-stock subset:** `AAPL, JNJ, KO`

---

## 5. Comparison with Member 5

| Portfolio Type | Feasible | Variance | Risk (Std Dev) | Expected Return | Active Stocks | Weights (`AAPL, MSFT, JPM, JNJ, XOM, KO`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Original Convex (Member 5)** | True | `0.031302` | `17.69%` (`0.176923`) | `10.00%` (`0.100000`) | 5 | `0.054610, 0.092956, 0.000000, 0.470076, 0.084797, 0.297561` |
| **Non-Convex $K \le 3$ (Randomized)** | True | `0.032524` | `18.03%` (`0.180345`) | `10.06%` (`0.100604`) | 3 | `0.173885, 0.000000, 0.000000, 0.473501, 0.000000, 0.352615` |
| **Non-Convex $K \le 3$ (Benchmark)** | True | `0.032486` | `18.02%` (`0.180240`) | `10.00%` (`0.100000`) | 3 | `0.170785, 0.000000, 0.000000, 0.471091, 0.000000, 0.358124` |

- **Diversification vs. Concentration Trade-Off:** Restricting the portfolio from 5 active stocks to at most 3 drops `MSFT` and `XOM`, increasing minimum portfolio variance from `0.031302` to `0.032486` (exact) / `0.032524` (randomized), i.e., $+0.33$–$+0.34$ percentage points of annualized volatility.
- **Randomized Search Quality:** The `50,000`-sample randomized search identified the optimal 3-stock subset (`AAPL, JNJ, KO`) within `0.000038` variance (`0.0105%` risk) of the exhaustive benchmark.

Exported data files:
- `data/member6_comparison_results.csv`
- `data/member6_modified_weights.csv`

---

## 6. Generated Figures

All figures are saved in `figures/` with the `member6_` prefix:
1. `figures/member6_allocation_comparison.png` (`102,917` bytes) — Grouped bar chart of portfolio weights (Original Convex vs. Randomized $K \le 3$ vs. Exhaustive Benchmark $K \le 3$).
2. `figures/member6_risk_return_comparison.png` (`696,772` bytes) — Risk–return scatter of individual stocks, 44,081 feasible $K \le 3$ samples, Original Convex optimum, and Modified Non-Convex solutions.
3. `figures/member6_search_convergence.png` (`110,903` bytes) — Best portfolio variance vs. iteration (log scale) compared against the exhaustive benchmark and original convex baseline.

---

## 7. Limitations

1. **No Global Optimality Guarantee:** Randomized sampling provides a feasible upper bound, not a certified global optimum.
2. **Search Budget Sensitivity:** Solution quality depends on iteration count and Dirichlet sampling.
3. **Feasibility Filtering:** Tighter return targets or additional constraints would increase the rejection rate (`11.84%` here).
4. **Combinatorial Scaling:** Exhaustive enumeration ($\binom{n}{K} = 20$ for $n=6, K=3$) scales combinatorially and becomes intractable for large asset universes.
5. **Diversification Loss:** Cardinality limits inherently sacrifice diversification, raising minimum achievable risk.
6. **Numerical Solver Tolerances:** Different QP solvers/tolerances can introduce minor numerical differences ($\sim 10^{-7}$).

---

## 8. Verification Results

- Executed `notebooks/04_nonconvex_cardinality_optimization.ipynb` top-to-bottom via `nbclient` (`python3` 3.14.10) with **0 errors**.
- Verified all constraints on both randomized and benchmark portfolios: $\sum w_i = 1.000000$, $w_i \ge 0$, $\mu^T w \ge 0.10$, and active stock count $= 3 \le 3$.
- Verified `data/member6_comparison_results.csv`, `data/member6_modified_weights.csv`, and all three `figures/member6_*.png` files exist and contain actual computed results.
- Verified via `git status --short` that no existing project files were modified.

---

## 9. Remaining Issues

- **CVXPY not installed in local `/usr/bin/python3`:** `import cvxpy` raised `ModuleNotFoundError` in the local kernel, so the DCP demonstration cell reported the missing package and the exhaustive subset benchmark used the built-in `scipy.optimize.minimize` (SLSQP) QP fallback. Running the notebook in an environment with `cvxpy` installed will execute the native CVXPY DCP check and CVXPY subset QP solver automatically.
- **Step 4 (Restored Convex Model):** Remains to be implemented as the next phase of the team's overall workflow.

---

## 10. Final Technical Validation Summary

### 10.1 Python Environment & Jupyter Kernel Inspection
All existing Python environments and Jupyter kernels on this machine were inspected without modifying the system Python installation:
- `/usr/bin/python3` (`3.14.10`, active `python3` Jupyter kernel): `numpy==2.4.6`, `pandas==2.3.3`, `matplotlib==3.10.8`, `scipy==1.16.2`, `nbclient==0.11.0`, `nbconvert==7.17.2` — **`cvxpy` NOT installed**.
- `/mnt/Basic\x20data\x20partition/environments/tf_env/bin/python` (`3.12.16`, `tf_env` kernel): **`cvxpy` NOT installed**.
- `/home/abdelrahman/.conda/envs/ml_env/bin/python` (`3.10.20`): **`cvxpy` NOT installed**.
- `/home/abdelrahman/.conda/envs/tf_env_old_backup/bin/python` (`3.10.20`): **`cvxpy` NOT installed**.

**Recommended Safest Project-Local Installation (if native CVXPY execution is desired):**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install numpy pandas matplotlib scipy cvxpy ipykernel
python -m ipykernel install --user --name=convex_project --display-name="Python (Convex Project)"
```

### 10.2 DCP Verification Status (Distinguishing Verified vs. Skipped)
- **Original Model DCP:** Because `cvxpy` is absent in all local environments, `problem.is_dcp()` could **not** be re-executed locally in Member 6's kernel; it remains verified from Member 5's saved notebook outputs (`notebooks/03_portfolio_optimization.ipynb` Cell 37: `Objective is DCP: True`, `Problem is DCP: True`, `Solver Status: optimal`, variance `0.0313018111399649`, and `figures/person5_portfolio_optimization_results.csv`).
- **Modified Model DCP:** `||w||_0 <= 3` is mathematically non-convex (the feasible set is a union of 20 convex polytopes, disproven by midpoint counterexample) and cannot be represented as a standard continuous DCP-compliant constraint in CVXPY.

### 10.3 Exhaustive 20-Subset Benchmark Verification (SciPy SLSQP, `ftol=1e-12`)
All $\binom{6}{3} = 20$ three-stock subsets were independently verified:
- **Solver Success:** `20 / 20` subsets converged (`ok=True`, `status=0`).
- **Constraint Tolerances Across All 20 Subsets:**
  - Budget constraint $|\mathbf{1}^T w - 1| = 0.0 \times 10^0$
  - Non-negativity $\min_i w_i = 0.0 \times 10^0$
  - Target return slack $\mu^T w - 0.10 \ge -1.27 \times 10^{-12}$
- **Global Optimality:** Because $\Sigma \succ 0$ ($\lambda_{\min} = 0.016109 > 0$), each restricted 3-stock QP is strictly convex with a unique global minimum, and the 20 subsets cover all supports of size $\le 3$. Therefore, `AAPL, JNJ, KO` (variance `0.032486`, risk `18.02%`) is the **global optimum** of the $\|w\|_0 \le 3$ problem, subject to SciPy SLSQP's `ftol=1e-12` numerical tolerance.
