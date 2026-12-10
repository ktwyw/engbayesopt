"""Dependency-free optimisers used throughout: L-BFGS with a projected-gradient backtracking line search
and optional box bounds, multi-start wrappers, Nelder-Mead for derivative-free problems, and central
finite differences.

>>> import numpy as np
>>> from engbayesopt import optim
>>> r = optim.lbfgs(lambda x: (float((x - 1) @ (x - 1)), 2 * (x - 1)), np.zeros(3))
>>> r["x"].round(6).tolist()
[1.0, 1.0, 1.0]
"""

from __future__ import annotations

import numpy as np


def lbfgs(
    fun_grad, x0, bounds=None, max_iter: int = 200, m: int = 10, tol: float = 1e-8, max_evals: int = 2000
) -> dict:
    """Minimise f(x) given fun_grad(x) -> (f, grad). ``bounds``: list of (lo, hi) or None; active-set
    projected L-BFGS keeps iterates inside the box with exact projected-gradient convergence checks."""
    x = np.array(x0, float)
    lo = hi = None
    if bounds is not None:
        lo = np.array([b[0] for b in bounds], float)
        hi = np.array([b[1] for b in bounds], float)
        x = np.clip(x, lo, hi)

    def proj(z):
        return z if lo is None else np.clip(z, lo, hi)

    def projected_grad(z, grad):
        if lo is None:
            return grad
        return np.where(((z <= lo) & (grad > 0)) | ((z >= hi) & (grad < 0)), 0.0, grad)

    def project_dir(z, d):
        if lo is None:
            return d
        return np.where(((z <= lo) & (d < 0)) | ((z >= hi) & (d > 0)), 0.0, d)

    def line_search(x_cur, f_cur, g_cur, direction, has_history, pg_l2_cur):
        nonlocal evals
        step = 1.0
        d_use = direction
        if not has_history:
            d_norm = float(np.linalg.norm(d_use))
            if d_norm > 0:
                d_use = d_use / d_norm * min(1.0, 1.0 / max(pg_l2_cur, 1e-300))
        for _ in range(60):
            x_try = proj(x_cur + step * d_use)
            if np.array_equal(x_try, x_cur):
                break
            f_try, g_try = fun_grad(x_try)
            evals += 1
            if f_try < f_cur and f_try <= f_cur + 1e-4 * float(g_cur @ (x_try - x_cur)):
                return True, x_try, f_try, g_try
            step *= 0.5
        return False, None, None, None

    f, g = fun_grad(x)
    evals = 1
    S, Y = [], []
    history = [f]
    iters = 0
    prev_free = None
    for it in range(max_iter):
        pg = projected_grad(x, g)
        pg_norm = float(np.max(np.abs(pg)))
        if pg_norm < tol or evals >= max_evals:
            break
        iters = it + 1
        free = np.ones(len(x), bool) if lo is None else ~(((x <= lo) & (g > 0)) | ((x >= hi) & (g < 0)))
        if prev_free is not None and not np.array_equal(free, prev_free):
            # Active set changed: reset curvature pairs so L-BFGS operates cleanly on the free subspace
            S, Y = [], []
        prev_free = free
        # Two-loop recursion on the free subspace
        q = pg.copy()
        alphas = []
        for s, y in reversed(list(zip(S, Y))):
            rho = 1.0 / (y @ s)
            a = rho * (s @ q)
            alphas.append(a)
            q -= a * y
        if S:
            yy = float(Y[-1] @ Y[-1])
            gamma = float(S[-1] @ Y[-1]) / max(yy, 1e-300)
            q *= gamma
        for (s, y), a in zip(zip(S, Y), reversed(alphas)):
            rho = 1.0 / (y @ s)
            b = rho * (y @ q)
            q += (a - b) * s
        d = project_dir(x, np.where(free, -q, 0.0))
        pg_l2 = float(np.linalg.norm(pg))
        d_l2 = float(np.linalg.norm(d))
        if d_l2 == 0.0 or float(pg @ d) >= -1e-12 * pg_l2 * d_l2:
            d = -pg
            S, Y = [], []

        accepted, x_new, f_new, g_new = line_search(x, f, g, d, bool(S), pg_l2)
        if not accepted and S:
            S, Y = [], []
            accepted, x_new, f_new, g_new = line_search(x, f, g, -pg, False, pg_l2)
        if not accepted:
            break
        s = np.where(free, x_new - x, 0.0)
        y = np.where(free, g_new - g, 0.0)
        sy = float(s @ y)
        if sy > 1e-12 * float(np.linalg.norm(s)) * float(np.linalg.norm(y)):
            S.append(s)
            Y.append(y)
            if len(S) > m:
                S.pop(0)
                Y.pop(0)
        x, f_old, f, g = x_new, f, f_new, g_new
        history.append(f)
        pg_after = projected_grad(x, g)
        if float(np.max(np.abs(pg_after))) < tol or (
            abs(f_old - f) < 1e-14 * (1.0 + abs(f)) and float(np.max(np.abs(pg_after))) < 1e-6
        ):
            break
    return {"x": x, "fun": f, "grad": g, "iterations": iters, "evals": evals, "history": np.array(history)}


def multistart(fun_grad, starts, bounds=None, **kw) -> dict:
    """Run lbfgs from several starting points and keep the best."""
    best = None
    for x0 in starts:
        r = lbfgs(fun_grad, x0, bounds, **kw)
        if best is None or r["fun"] < best["fun"]:
            best = r
    return best


def nelder_mead(
    fun, x0, bounds=None, max_iter: int = 2000, tol: float = 1e-10, step: float = 0.1, max_evals: int | None = None
) -> dict:
    """Nelder-Mead simplex minimiser (reflection, expansion, contraction, shrink), with bounds by projection."""
    x0 = np.asarray(x0, float)
    n = len(x0)
    lo = hi = None
    if bounds is not None:
        lo = np.array([b[0] for b in bounds], float)
        hi = np.array([b[1] for b in bounds], float)

    def proj(z):
        return z if lo is None else np.clip(z, lo, hi)

    evals = 0

    def evaluate(p):
        nonlocal evals
        if max_evals is not None and evals >= max_evals:
            return None
        evals += 1
        return float(fun(p))

    pts = [proj(x0)]
    vals = []
    v0 = evaluate(pts[0])
    if v0 is None:
        return {"x": pts[0], "fun": np.inf, "iterations": 0, "evals": 0}
    vals.append(v0)
    for i in range(n):
        p_i = proj(x0 + step * max(1.0, abs(x0[i])) * np.eye(n)[i])
        vi = evaluate(p_i)
        if vi is None:
            break
        pts.append(p_i)
        vals.append(vi)

    iters = 0
    if len(pts) == n + 1:
        for it in range(max_iter):
            if max_evals is not None and evals >= max_evals:
                break
            iters = it + 1
            order = np.argsort(vals)
            pts = [pts[i] for i in order]
            vals = [vals[i] for i in order]
            if abs(vals[-1] - vals[0]) < tol * (1 + abs(vals[0])) and np.max(
                np.abs(np.array(pts[1:]) - pts[0])
            ) < tol * (1 + np.max(np.abs(pts[0]))):
                break
            c = np.mean(pts[:-1], axis=0)
            xr = proj(c + (c - pts[-1]))
            fr = evaluate(xr)
            if fr is None:
                break
            if fr < vals[0]:
                xe = proj(c + 2 * (c - pts[-1]))
                fe = evaluate(xe)
                if fe is None:
                    pts[-1], vals[-1] = xr, fr
                    break
                pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
            elif fr < vals[-2]:
                pts[-1], vals[-1] = xr, fr
            else:
                xc = proj(c + 0.5 * ((xr if fr < vals[-1] else pts[-1]) - c))
                fc = evaluate(xc)
                if fc is None:
                    break
                if fc < min(fr, vals[-1]):
                    pts[-1], vals[-1] = xc, fc
                else:
                    new_pts = [pts[0]]
                    new_vals = [vals[0]]
                    for p in pts[1:]:
                        ps = proj(pts[0] + 0.5 * (p - pts[0]))
                        vs = evaluate(ps)
                        if vs is None:
                            break
                        new_pts.append(ps)
                        new_vals.append(vs)
                    if len(new_pts) < len(pts):
                        pts = new_pts
                        vals = new_vals
                        break
                    pts, vals = new_pts, new_vals
    i = int(np.argmin(vals))
    return {"x": pts[i], "fun": vals[i], "iterations": iters, "evals": evals}


def finite_difference_grad(fun, x, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, float)
    g = np.empty(len(x))
    for j in range(len(x)):
        h = eps * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        g[j] = (fun(xp) - fun(xm)) / (2 * h)
    return g
