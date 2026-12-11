# %% [markdown]
# # Solutions · 00 — Why Sequential Design? Expensive Evaluations and the Value of a Surrogate
#
# Worked quantitative solutions to the exercises in [Chapter 00](../notebooks/00_why_sequential_design.ipynb). Attempt each problem independently before consulting the derivations and verification code below.

# %%
import itertools
from engbayesopt import acquisition as acq
from engbayesopt import baselines
from engbayesopt import bayesopt as bo
from engbayesopt import benchmarks as bm
from engbayesopt import gp
from engbayesopt import kernels as kn

# %% [markdown]
# ## Exercise 1
#
# **Problem restatement:** Repeat the $T = 12$ budget study on the two-dimensional six-hump camel benchmark `bm.CATALOG["six_hump_camel"]` over $[-3, 3] \times [-2, 2]$ (global minimum $f^{\ast} = -1.031628$ ). Compare a deterministic $3 \times 4$ Cartesian grid against Latin hypercube sampling ( $T = 12$ ) and Bayesian optimization ( $n_{\mathrm{init}} = 4$, $n_{\mathrm{iter}} = 8$ ) across 5 seeds (`0` through `4`), reporting best objective values and simple regrets.

# %%
camel = bm.CATALOG["six_hump_camel"]
f_camel = camel["f"]
b_camel = camel["bounds"]
fmin_camel = camel["fmin"]

# Deterministic 3 x 4 Cartesian grid (12 total evaluations)
x1_grid = np.linspace(b_camel[0][0], b_camel[0][1], 3)
x2_grid = np.linspace(b_camel[1][0], b_camel[1][1], 4)
y_grid12 = np.array([f_camel(pt) for pt in itertools.product(x1_grid, x2_grid)])
best_grid12 = float(np.min(y_grid12))
reg_grid12 = best_grid12 - fmin_camel

rows_ex1 = []
lhs_regrets, bo_regrets = [], []
for seed in range(5):
    res_lhs = baselines.lhs_search(f_camel, b_camel, 12, R(seed))
    res_bo = bo.optimize(f_camel, b_camel, n_init=4, n_iter=8, rng=R(seed))
    r_lhs = res_lhs["best_y"] - fmin_camel
    r_bo = res_bo["best_y"] - fmin_camel
    lhs_regrets.append(r_lhs)
    bo_regrets.append(r_bo)
    rows_ex1.append((seed, res_lhs["best_y"], r_lhs, res_bo["best_y"], r_bo))

print(f"Deterministic 3 x 4 grid (12 evals): best f = {best_grid12:.4f}, simple regret = {reg_grid12:.4f} (true f* = {fmin_camel:.6f})\n")
table(rows_ex1, ["Seed", "LHS-12 best f", "LHS-12 regret", "BO (4+8) best f", "BO (4+8) regret"], fmt="%.4f")
print(f"\n5-seed median simple regret: Grid = {reg_grid12:.4f}, LHS = {float(np.median(lhs_regrets)):.4f}, BO = {float(np.median(bo_regrets)):.4f}")
print(f"5-seed best (min) regret   : LHS = {float(np.min(lhs_regrets)):.4f}, BO = {float(np.min(bo_regrets)):.4f}")

assert len(y_grid12) == 12, "3 x 4 grid must evaluate exactly 12 points"
assert float(np.median(bo_regrets)) < float(np.median(lhs_regrets)), (
    "Expected BO (4+8) median simple regret to beat space-filling LHS-12 on six-hump camel"
)
assert float(np.min(bo_regrets)) < float(np.min(lhs_regrets)), (
    "Best BO (4+8) seed should improve upon best space-filling LHS-12 seed"
)

# %% [markdown]
# **Interpretation:** Examining the printed numbers reveals three instructive two-dimensional behaviors:
#
# 1. **Accidental box-symmetry alignment of the $3 \times 4$ grid:** On $[-3, 3] \times [-2, 2]$, `np.linspace(-3, 3, 3)` contains $x_1 = 0$ and `np.linspace(-2, 2, 4)` contains $x_2 = -2/3 \approx -0.6667$, which happens by symmetry of the benchmark box to sit right beside six-hump camel's global minimum $(0.0898, -0.7127)$, yielding $f(0, -2/3) = -80/81 = -0.9877$ (regret $0.0440$ ). On a non-centered engineering box without symmetric alignment, a coarse $3 \times 4$ mesh enjoys no such luck.
# 2. **Sequential gain over space-filling LHS:** Across the five random seeds on this steep $[-3, 3] \times [-2, 2]$ box (where corner values exceed $+160$ while the central basin occupies less than one-sixth of the area), `BO (4 + 8)` beats `LHS-12` in both 5-seed median simple regret ( $0.8174$ vs. $0.8897$ ) and best-seed regret, reaching $f_{\min, 12} = -0.6396$ (regret $0.3920$ ) on seed `4` versus $f_{\min, 12} = -0.3630$ (regret $0.6686$ ) for the best `LHS-12` seed.
# 3. **Starved initial-design outlier (seed `2`):** Because $f(\mathbf{x})$ climbs steeply above $+150$ near the corners of $[-3, 3] \times [-2, 2]$, a 4-point random LHS draw in 2-D can occasionally land exclusively on steep outer walls (seed `2`, $r_{12} = 3.1455$ ), leaving only 8 sequential steps to locate the narrow central valley — directly illustrating Chapter 00's rule of thumb $n_{\mathrm{init}} \ge \max(4, 2d)$ (or $6$ to $8$ initial points in 2-D when dynamic range is extreme).

# %% [markdown]
# ## Exercise 2
#
# **Problem restatement:** Starting from the four-point Forrester dataset $X_4 = [[0.10], [0.40], [0.60], [0.95]]^{\top}$, run five sequential Expected Improvement updates using `gp.GP(kn.Matern(0.20, 1.0, 2.5), noise=1e-6, fit_noise=False)`. At each step, compare $\arg\max_x \sigma_t(x)$ (pure exploration), $\arg\min_x \mu_t(x)$ (pure exploitation), and $\arg\max_x \operatorname{EI}_t(x)$, showing how EI resolves the deceptive left dip before jumping into the $[0.60, 0.95]$ global basin.

# %%
X_seq = np.array([[0.10], [0.40], [0.60], [0.95]])
y_seq = np.array([bm.forrester(x) for x in X_seq])
xx_dense = np.linspace(0.0, 1.0, 401)[:, None]

step_rows = []
for step_idx in range(5):
    m_seq = gp.GP(kn.Matern(0.20, 1.0, 2.5), noise=1e-6, fit_noise=False).fit(X_seq, y_seq, rng=R(step_idx))
    p_seq = m_seq.predict(xx_dense)
    ei_seq = acq.expected_improvement(p_seq["mean"], p_seq["std"], float(np.min(y_seq)))

    x_explore = float(xx_dense[int(np.argmax(p_seq["std"])), 0])
    x_exploit = float(xx_dense[int(np.argmin(p_seq["mean"])), 0])
    x_next = float(xx_dense[int(np.argmax(ei_seq)), 0])
    y_next = float(bm.forrester(x_next))

    X_seq = np.vstack([X_seq, [[x_next]]])
    y_seq = np.r_[y_seq, y_next]
    step_rows.append((step_idx + 1, x_explore, x_exploit, x_next, y_next, float(np.min(y_seq))))

table(step_rows, ["Step", "argmax std", "argmin mean", "EI argmax x_next", "f(x_next)", "Incumbent min y"], fmt="%.4f")

assert float(np.min(y_seq[:7])) < -0.97, "First 3 EI updates resolve the deceptive left local minimum (~ -0.98)"
assert float(np.min(y_seq)) < -4.00, f"By step 5, EI must jump into the right-hand global well (< -4.0), got {np.min(y_seq)}"

# %% [markdown]
# **Interpretation:** Notice how transparently the five rows expose the exploration-exploitation trade-off:
#
# - Pure exploration (`argmax std`) always points near $x \approx 0.78$ (inside the widest gap $[0.60, 0.95]$ ), whereas pure exploitation (`argmin mean`) remains pinned near the observed left dip $x \in [0.11, 0.15]$.
# - Because the initial four values (`[-0.6566, +0.1148, -0.1494, +12.3033]`) straddle the wide $[0.60, 0.95]$ gap across the narrow global canyon without resolving it — leaving the 4-point incumbent at $f(0.10) = -0.6566$ — Expected Improvement first investigates the promising left neighborhood over steps 1 to 3 (`0.2250 -> 0.0000 -> 0.1500`), refining the deceptive local minimum to $f = -0.9783$. Once those three evaluations collapse uncertainty on $[0, 0.40]$, EI pivots rightward on step 4 (`0.5175`) and plunges into the wide $[0.60, 0.95]$ band at $x = 0.6875$ on step 5, discovering $f = -4.0414$ inside the global well.

# %% [markdown]
# ## Exercise 3
#
# **Problem restatement:** Write a self-contained 1-D sequential loop using `bo.fit_model` and `acq.expected_improvement` maximized over a 2001-point uniform grid on $[0, 1]$, starting from four equally spaced points `np.linspace(0.0, 1.0, 4)` and running 8 sequential steps on Forrester's function. Compare its trajectory and final simple regret against `bo.optimize(bm.forrester, [(0.0, 1.0)], n_init=4, n_iter=8, rng=R(3))` and against `bo.optimize` initialized with the same four endpoint-inclusive points `X0`, explaining how both the initial design and the inner acquisition optimizer differ while verifying all three reach $r_{12} < 10^{-3}$.

# %%
f_forr = bm.forrester
fmin_forr = bm.CATALOG["forrester"]["fmin"]

# 1. Hand-written 1-D grid BO loop from deterministic endpoint design np.linspace(0, 1, 4)
X0_equi = np.linspace(0.0, 1.0, 4)[:, None]
y0_equi = np.array([f_forr(x) for x in X0_equi])
xx_2001 = np.linspace(0.0, 1.0, 2001)[:, None]

X_hand, y_hand = X0_equi.copy(), y0_equi.copy()
seq_hand = []
for it in range(8):
    m_fit, y_mu, y_sd = bo.fit_model(X_hand, y_hand, rng=R(it))
    p_grid = m_fit.predict(xx_2001)
    best_std = float((np.min(y_hand) - y_mu) / y_sd)
    ei_grid = acq.expected_improvement(p_grid["mean"], p_grid["std"], best_std)
    x_choice = xx_2001[int(np.argmax(ei_grid))]
    seq_hand.append(round(float(x_choice[0]), 4))
    X_hand = np.vstack([X_hand, x_choice])
    y_hand = np.r_[y_hand, f_forr(x_choice)]

# 2. Default bo.optimize (uses random Latin hypercube initial design + multi-start bounded L-BFGS)
res_bo_lhs = bo.optimize(f_forr, [(0.0, 1.0)], n_init=4, n_iter=8, rng=R(3))

# 3. bo.optimize sharing the exact same deterministic X0_equi (isolates inner optimizer difference)
res_bo_same_x0 = bo.optimize(f_forr, [(0.0, 1.0)], X0=X0_equi, y0=y0_equi, n_iter=8, rng=R(3))

reg_hand = float(np.min(y_hand) - fmin_forr)
reg_bo_lhs = float(res_bo_lhs["best_y"] - fmin_forr)
reg_bo_same = float(res_bo_same_x0["best_y"] - fmin_forr)

comp_rows = [
    ("Hand-written loop (equispaced X0 + 2001-pt grid)", float(np.min(y_hand)), f"{reg_hand:.2e}"),
    ("bo.optimize (random LHS X0 + multi-start L-BFGS)", res_bo_lhs["best_y"], f"{reg_bo_lhs:.2e}"),
    ("bo.optimize (equispaced X0 + multi-start L-BFGS)", res_bo_same_x0["best_y"], f"{reg_bo_same:.2e}"),
]
print("Hand-written 8-step query sequence:", seq_hand)
print("bo.optimize (same X0) 8-step sequence:", [round(float(v), 4) for v in res_bo_same_x0["X"][4:, 0]])
print("bo.optimize (LHS X0) initial 4 pts   :", [round(float(v), 4) for v in res_bo_lhs["X"][:4, 0]])
print()
table(comp_rows, ["Implementation variant (T = 12)", "Best y_12", "Simple regret r_12"], fmt="%.7f")

assert reg_hand < 1e-3, f"Hand-written loop regret exceeded 1e-3: {reg_hand}"
assert reg_bo_lhs < 1e-3, f"Default bo.optimize regret exceeded 1e-3: {reg_bo_lhs}"
assert reg_bo_same < 1e-3, f"Same-X0 bo.optimize regret exceeded 1e-3: {reg_bo_same}"
assert reg_bo_same < reg_hand, "Continuous L-BFGS inner optimizer should refine slightly finer than 0.0005 grid mesh"

# %%
# Publication figure comparing regret trajectories across Exercise 1 (2-D Camel) and Exercise 3 (1-D loop variants)
fig, (ax1, ax2) = figure(1, 2, width=6.8, height=2.9)

seeds_idx = np.arange(5)
ax1.axhline(reg_grid12, ls="--", color="#666666", lw=1.3, label=f"3x4 Grid ({reg_grid12:.3f})")
ax1.plot(seeds_idx - 0.08, lhs_regrets, "o", color=COLORS["coral"], ms=5.5, label="LHS (12 evals)")
ax1.plot(seeds_idx + 0.08, bo_regrets, "D", color=COLORS["cobalt"], ms=5.5, label="BO (4 + 8 evals)")
ax1.set_xticks(seeds_idx)
ax1.set_xlabel("Random seed index (-)")
ax1.set_ylabel(r"Six-hump camel regret $r_{12}$ (-)")
ax1.set_yscale("log")
ax1.set_ylim(1e-4, 6.0)
ax1.legend(loc="lower left", fontsize=7.5)
panel_label(ax1, "(a)", x=0.86, y=0.16)

t_axis = np.arange(1, 13)
ax2.semilogy(t_axis, np.maximum(bo.simple_regret(y_hand, fmin_forr), 1e-9), "o-", color=COLORS["cerulean"], lw=1.5, ms=4.0, label="Hand loop (equispaced + grid)")
ax2.semilogy(t_axis, np.maximum(bo.simple_regret(res_bo_lhs["y"], fmin_forr), 1e-9), "s--", color=COLORS["coral"], lw=1.5, ms=4.0, label="bo.optimize (LHS + L-BFGS)")
ax2.semilogy(t_axis, np.maximum(bo.simple_regret(res_bo_same_x0["y"], fmin_forr), 1e-9), "D-.", color=COLORS["crimson"], lw=1.5, ms=4.0, label="bo.optimize (equispaced + L-BFGS)")
ax2.axvline(4.5, ls=":", color="#555555", lw=1.0)
ax2.set_xlabel("Cumulative evaluations $t$ (-)")
ax2.set_ylabel(r"Forrester simple regret $r_t$ (-)")
ax2.set_xlim(0.75, 12.25)
ax2.set_ylim(3e-9, 25.0)
ax2.legend(loc="lower left", fontsize=7.2)
panel_label(ax2, "(b)", x=0.88, y=0.95)

show_figure(fig, "sol00_camel_and_forrester_loop")

# %% [markdown]
# **Interpretation of Exercise 3 and Figure 1:** Comparing the hand-written 1-D loop against `bo.optimize` highlights **two distinct algorithmic differences**:
#
# 1. **Initial 4-point design:** The hand-written loop starts from the deterministic endpoint-inclusive mesh `np.linspace(0, 1, 4)` $= [0.0, 0.3333, 0.6667, 1.0]$, which immediately pins down the steep right boundary $f(1) = 15.83$, whereas default `bo.optimize(..., n_init=4, rng=R(3))` draws a stratified random Latin hypercube (`[0.9503, 0.6455, 0.2735, 0.1083]`) inside the interior strata $(k/4, (k+1)/4)$ via `bo.initial_design`. Consequently, their iteration-by-iteration sequences differ during early exploration even though both achieve simple regret well below $10^{-3}$ ( $r_{12} = 3.30 \times 10^{-5}$ vs. $1.60 \times 10^{-5}$ ).
# 2. **Inner acquisition maximizer:** When we hold the initial design fixed by passing `X0=X0_equi` to `bo.optimize`, the remaining discrepancy comes solely from how $\arg\max_x \operatorname{EI}_t(x)$ is solved: the hand-written loop restricts queries to a 2001-point mesh of spacing $\Delta x = 5 \times 10^{-4}$ (limiting quadratic objective resolution near $x^{\ast} = 0.757249$ to $r_{12} = 3.30 \times 10^{-5}$ ), whereas `bo.maximize_acquisition` polishes random candidates continuously with multi-start bounded L-BFGS, reaching $r_{12} = 1.17 \times 10^{-8}$ — and avoiding the exponential $2001^d$ grid explosion in higher dimensions.
