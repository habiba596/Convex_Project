"""
Generate corrected 2D-slice objective-function visualization (Image 2)
for the Markowitz Mean-Variance Portfolio Optimization project.
"""

import os
import numpy as np
import pandas as pd
from scipy.optimize import minimize
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# ---------------------------------------------------------------------------
# 1. Load actual project datasets (no fabricated or random data)
# ---------------------------------------------------------------------------
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
REPO_DIR = BASE_DIR if (BASE_DIR / "data").is_dir() else BASE_DIR.parent

DATA_DIR = REPO_DIR / "data"
FIG_DIR = REPO_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)
OUT_PATH = FIG_DIR / "objective_function_convexity.png"

returns_df = pd.read_csv(DATA_DIR / "return_summary.csv", index_col=0)
cov_df = pd.read_csv(DATA_DIR / "covariance_annual.csv", index_col=0)
m5_df = pd.read_csv(FIG_DIR / "person5_portfolio_optimization_results.csv")

assets = list(cov_df.index)
assert assets == ["AAPL", "MSFT", "JPM", "JNJ", "XOM", "KO"], f"Unexpected order: {assets}"
assert list(returns_df.index) == assets
assert list(m5_df["Asset"]) == assets

mu = returns_df["annualized_mean_return"].values.astype(float)
Sigma = cov_df.values.astype(float)
TARGET_RETURN = 0.10

# ---------------------------------------------------------------------------
# 2. Recover exact optimal convex weights w* matching CVXPY solution
# ---------------------------------------------------------------------------
n_assets = len(assets)
res = minimize(
    lambda w: float(w @ Sigma @ w),
    np.ones(n_assets) / n_assets,
    jac=lambda w: 2.0 * (Sigma @ w),
    method="SLSQP",
    bounds=[(0.0, 1.0)] * n_assets,
    constraints=[
        {"type": "eq", "fun": lambda w: np.sum(w) - 1.0, "jac": lambda w: np.ones(n_assets)},
        {"type": "ineq", "fun": lambda w: float(mu @ w) - TARGET_RETURN, "jac": lambda w: mu},
    ],
    options={"ftol": 1e-15, "maxiter": 2000},
)
assert res.success, f"Optimization failed: {res.message}"

w_star = np.where(res.x < 1e-9, 0.0, res.x)
w_star = w_star / w_star.sum()
f_star = float(w_star @ Sigma @ w_star)
ret_star = float(mu @ w_star)

# Cross-check against saved Member 5 CSV (rounded to 6 decimals in CSV)
csv_diff = float(np.max(np.abs(w_star - m5_df["Weight"].values)))
assert csv_diff < 1e-6, f"Mismatch with person5 CSV: {csv_diff}"
assert abs(f_star - 0.0313018111399649) < 1e-12, f"Unexpected optimal variance: {f_star}"
assert ret_star >= TARGET_RETURN - 1e-12

# ---------------------------------------------------------------------------
# 3. Define the 2D budget-preserving weight slice around w*
#    a > 0 shifts weight from JNJ (idx 3) to KO (idx 5)
#    b > 0 shifts weight from MSFT (idx 1) to AAPL (idx 0)
# ---------------------------------------------------------------------------
d_a = np.array([0.0, 0.0, 0.0, -1.0, 0.0, 1.0])   # JNJ -> KO
d_b = np.array([1.0, -1.0, 0.0, 0.0, 0.0, 0.0])   # MSFT -> AAPL

# Exact non-negativity bounds (w_i >= 0 for all i)
a_min, a_max = -w_star[5], w_star[3]   # [-0.297561, +0.470076]
b_min, b_max = -w_star[0], w_star[1]   # [-0.054610, +0.092956]

N_A, N_B = 320, 240
a_vals = np.linspace(a_min, a_max, N_A)
b_vals = np.linspace(b_min, b_max, N_B)
A, B = np.meshgrid(a_vals, b_vals)

# Portfolio weights W(a, b) across the grid: shape (N_B, N_A, 6)
W_grid = w_star[None, None, :] + A[..., None] * d_a + B[..., None] * d_b

# Objective value f(w) = w^T Sigma w, expected return mu^T w, and sum(w)
F_grid = np.einsum("ijk,kl,ijl->ij", W_grid, Sigma, W_grid)
R_grid = W_grid @ mu
S_grid = W_grid.sum(axis=-1)

# ---------------------------------------------------------------------------
# 4. Strict Mathematical & Feasibility Verification
# ---------------------------------------------------------------------------
nonneg_ok = np.all(W_grid >= -1e-12, axis=-1)
budget_err = float(np.max(np.abs(S_grid - 1.0)))
feasible_mask = nonneg_ok & (R_grid >= TARGET_RETURN - 1e-12)
infeasible_mask = ~feasible_mask

assert np.all(nonneg_ok), "Grid contains negative weights!"
assert budget_err < 1e-12, f"Budget constraint violated: {budget_err}"

min_feasible_f = float(np.min(F_grid[feasible_mask]))
max_feasible_f = float(np.max(F_grid[feasible_mask]))
min_infeasible_f = float(np.min(F_grid[infeasible_mask]))
inf_idx = np.unravel_index(np.argmin(np.where(infeasible_mask, F_grid, np.inf)), F_grid.shape)

# Ensure no feasible grid point beats f(w*)
assert min_feasible_f >= f_star - 1e-12, (
    f"Feasible grid point {min_feasible_f} < f(w*) {f_star}!"
)

# Return boundary line mu^T w(a, b) = 0.10:
# slope = -(mu_KO - mu_JNJ) / (mu_AAPL - mu_MSFT)
dmu_a = float(mu @ d_a)
dmu_b = float(mu @ d_b)
a_line = np.linspace(a_min, a_max, 400)
b_line = -(dmu_a / dmu_b) * a_line
in_box = (b_line >= b_min) & (b_line <= b_max)
a_line_vis = a_line[in_box]
b_line_vis = b_line[in_box]
W_line = w_star[None, :] + a_line_vis[:, None] * d_a + b_line_vis[:, None] * d_b
F_line = np.einsum("ij,jk,ik->i", W_line, Sigma, W_line)

print("=== NUMERICAL VERIFICATION REPORT ===")
print(f"Assets: {assets}")
print(f"Exact w*: {np.round(w_star, 8)}")
print(f"Max |w* - person5_csv|: {csv_diff:.3e}")
print(f"f(w*) = {f_star:.10f}, mu^T w* = {ret_star:.10f}, sum(w*) = {w_star.sum():.10f}")
print(f"Valid weight box: a in [{a_min:.6f}, {a_max:.6f}], b in [{b_min:.6f}, {b_max:.6f}]")
print(f"Max budget error |sum(w)-1| on grid: {budget_err:.3e}")
print(f"Min weight across entire grid: {W_grid.min():.3e} (all w_i >= 0 verified)")
print(f"Feasible grid points (mu^T w >= 0.10): {feasible_mask.sum()} / {F_grid.size} "
      f"({feasible_mask.mean()*100:.2f}%)")
print(f"Min f(w) on feasible grid: {min_feasible_f:.8f} (>= f(w*) = {f_star:.8f})")
print(f"Max f(w) on feasible grid: {max_feasible_f:.8f}")
print(f"Unconstrained (infeasible) min on slice: a={A[inf_idx]:+.4f}, b={B[inf_idx]:+.4f}, "
      f"f={min_infeasible_f:.8f}, mu^T w={R_grid[inf_idx]:.6f} (< 0.10)")

# ---------------------------------------------------------------------------
# 5. Plot Publication-Quality Figure (3D Surface + 2D Contours)
# ---------------------------------------------------------------------------
plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.labelsize": 10,
})

fig = plt.figure(figsize=(14.5, 6.2), facecolor="white")
gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15], wspace=0.22)

vmin = float(F_grid.min())
vmax = float(F_grid.max())
levels = np.linspace(vmin, vmax, 22)

# --- Left Subplot: 3D Surface ---
ax3d = fig.add_subplot(gs[0, 0], projection="3d", computed_zorder=False)
ax3d.set_facecolor("white")

# Plot feasible and infeasible surfaces separately for clear distinction
F_feas_3d = np.where(feasible_mask, F_grid, np.nan)
F_inf_3d = np.where(infeasible_mask, F_grid, np.nan)

ax3d.plot_surface(
    A, B, F_inf_3d,
    color="#cfd4da", alpha=0.48, edgecolor="#9aa0a6", linewidth=0.15,
    rstride=10, cstride=10, shade=True, antialiased=True, zorder=1,
)
surf = ax3d.plot_surface(
    A, B, F_feas_3d,
    cmap="viridis", vmin=vmin, vmax=vmax, alpha=0.96,
    edgecolor="none", rstride=4, cstride=4, antialiased=True, zorder=2,
)

# Boundary curve mu^T w = 0.10 on the 3D surface
ax3d.plot(
    a_line_vis, b_line_vis, F_line + 0.00004,
    color="#d62728", linestyle="--", linewidth=2.3, zorder=6,
)
# Optimal portfolio w*
ax3d.scatter(
    [0.0], [0.0], [f_star + 0.00010],
    color="#d62728", marker="*", s=240, edgecolor="black", linewidth=0.9, zorder=10,
)

ax3d.set_xlim(a_min, a_max)
ax3d.set_ylim(b_min, b_max)
ax3d.set_zlim(vmin - 0.0002, vmax + 0.0003)
ax3d.set_xlabel("a: weight shift JNJ → KO", labelpad=8)
ax3d.set_ylabel("b: weight shift MSFT → AAPL", labelpad=10)
ax3d.set_zlabel("f(w) = wᵀΣw", labelpad=8)
ax3d.set_title("3D Objective Surface f(w) = wᵀΣw (Convex Bowl)", pad=12, fontweight="bold")
ax3d.view_init(elev=27, azim=-52)
ax3d.set_box_aspect((1.15, 0.95, 0.78))

# --- Right Subplot: 2D Contour Plot ---
ax2d = fig.add_subplot(gs[0, 1])

# Base filled contours across valid w >= 0 slice
cf = ax2d.contourf(A, B, F_grid, levels=levels, cmap="viridis")
cs = ax2d.contour(A, B, F_grid, levels=levels, colors="black", linewidths=0.45, alpha=0.55)
ax2d.clabel(cs, levels=levels[[3, 9, 15, 19]], inline=True, fontsize=7.5, fmt="%.4f")

# Shade & hatch infeasible region (mu^T w < 0.10)
ax2d.contourf(
    A, B, R_grid,
    levels=[-1.0, TARGET_RETURN],
    colors=["#e9ecef"],
    alpha=0.72,
    zorder=3,
)
ax2d.contourf(
    A, B, R_grid,
    levels=[-1.0, TARGET_RETURN],
    colors="none",
    hatches=["///"],
    zorder=4,
)

# Return constraint boundary line mu^T w = 0.10
ax2d.plot(
    a_line_vis, b_line_vis,
    color="#d62728", linestyle="--", linewidth=2.2, zorder=6,
    label="Return boundary: μᵀw(a,b) = 0.10",
)

# Mark actual optimal portfolio w*
ax2d.scatter(
    [0.0], [0.0],
    color="#d62728", marker="*", s=260, edgecolor="black", linewidth=0.9, zorder=8,
    label=f"Optimal w* (f(w*) = {f_star:.8f})",
)

# Mark unconstrained slice minimum inside infeasible region so reader sees why it is excluded
ax2d.scatter(
    [A[inf_idx]], [B[inf_idx]],
    color="#495057", marker="x", s=70, linewidth=1.6, zorder=7,
    label=f"Unconstrained slice min (infeasible: μᵀw={R_grid[inf_idx]*100:.2f}%)",
)

# Text annotations for regions
ax2d.text(
    0.26, -0.025, "FEASIBLE REGION\n(w ≥ 0, μᵀw ≥ 0.10)",
    fontsize=9, fontweight="bold", color="white",
    bbox=dict(boxstyle="round,pad=0.35", facecolor="#1b4332", alpha=0.82, edgecolor="none"),
    ha="center", va="center", zorder=9,
)
ax2d.text(
    -0.16, -0.032, "INFEASIBLE\n(μᵀw < 0.10)",
    fontsize=9, fontweight="bold", color="#7f1d1d",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.90, edgecolor="#d62728", linewidth=0.8),
    ha="center", va="center", zorder=9,
)

ax2d.set_xlim(a_min, a_max)
ax2d.set_ylim(b_min, b_max)
ax2d.set_xlabel(r"a: weight shift JNJ $\rightarrow$ KO  ($w_{\mathrm{JNJ}} \geq 0,\; w_{\mathrm{KO}} \geq 0$)")
ax2d.set_ylabel(r"b: weight shift MSFT $\rightarrow$ AAPL  ($w_{\mathrm{MSFT}} \geq 0,\; w_{\mathrm{AAPL}} \geq 0$)")
ax2d.set_title("2D Contour Map: Convex Sublevel Sets & Return Constraint", pad=12, fontweight="bold")
ax2d.grid(alpha=0.25, linestyle=":")

# Combined clean legend
handles, labels = ax2d.get_legend_handles_labels()
handles.append(Patch(facecolor="#e9ecef", edgecolor="#6c757d", hatch="///", alpha=0.85,
                     label="Infeasible region (μᵀw < 0.10)"))
ax2d.legend(handles=handles, loc="upper left", fontsize=8.0, framealpha=0.94)

cbar = fig.colorbar(cf, ax=ax2d, pad=0.025, fraction=0.046)
cbar.set_label("Portfolio Variance f(w) = wᵀΣw (decimal²/yr)")

fig.suptitle(
    "Markowitz Objective Function Convexity on Valid 2D Portfolio Slice Around Optimal w*",
    fontsize=13, fontweight="bold", y=0.98,
)
fig.subplots_adjust(left=0.04, right=0.94, top=0.87, bottom=0.12)

fig.savefig(OUT_PATH, dpi=300, bbox_inches="tight")
print(f"\nSaved corrected Image 2 to: {OUT_PATH}")