"""Dependency-free optimisers used throughout: L-BFGS with a backtracking Armijo line search and optional
box bounds (by projection), multi-start wrappers, and Nelder-Mead for derivative-free problems.

>>> import numpy as np
>>> from engbayesopt import optim
>>> r = optim.lbfgs(lambda x: (float((x - 1) @ (x - 1)), 2 * (x - 1)), np.zeros(3))
>>> r["x"].round(6).tolist()
[1.0, 1.0, 1.0]
"""

from __future__ import annotations

import numpy as np


def lbfgs(
    fun_grad,
    x0,
    bounds=None,
    max_iter: int = 200,
    m: int = 10,
    tol: float = 1e-8,
    max_evals: int = 2000,
    ftol: float | None = None,
) -> dict:
    """Minimise f(x) given fun_grad(x) -> (f, grad). bounds: list of (lo, hi) or None; projected-gradient
    handling keeps iterates inside the box and checks first-order KKT optimality on the projected gradient."""
    if max_iter < 0 or m < 1:
        raise ValueError("Require max_iter >= 0 and m >= 1")
    x = np.asarray(x0, float)
    if x.ndim == 0:
        x = x.reshape(1)
    x = x.copy()
    if len(x) == 0:
        f0, g0 = fun_grad(x)
        return {
            "x": x,
            "fun": float(f0),
            "grad": np.asarray(g0, float),
            "iterations": 0,
            "evals": 1,
            "history": np.array([float(f0)]),
        }
    lo = hi = None
    if bounds is not None:
        lo = np.array([b[0] for b in bounds], float)
        hi = np.array([b[1] for b in bounds], float)
        if np.any(lo > hi):
            raise ValueError("bounds require lo <= hi")
        x = np.clip(x, lo, hi)

    def proj(z):
        return z if lo is None else np.clip(z, lo, hi)

    def proj_grad(xv, gv):
        return gv if lo is None else np.where(((xv <= lo) & (gv > 0)) | ((xv >= hi) & (gv < 0)), 0.0, gv)

    f, g = fun_grad(x)
    evals = 1
    S, Y = [], []
    history = [f]
    nit = 0
    for _it in range(max_iter):
        pg = proj_grad(x, g)
        if np.max(np.abs(pg)) < tol or evals >= max_evals:
            break
        nit += 1
        # two-loop recursion
        q = g.copy()
        alphas = []
        for s, y in reversed(list(zip(S, Y))):
            rho = 1.0 / (y @ s)
            a = rho * (s @ q)
            alphas.append(a)
            q -= a * y
        if S:
            gamma = (S[-1] @ Y[-1]) / max(float(Y[-1] @ Y[-1]), 1e-300)
            q *= gamma
        for (s, y), a in zip(zip(S, Y), reversed(alphas)):
            rho = 1.0 / (y @ s)
            b = rho * (y @ q)
            q += (a - b) * s
        d = -q
        if lo is not None:
            d = np.where(((x <= lo) & (d < 0)) | ((x >= hi) & (d > 0)), 0.0, d)
        if g @ d >= 0:
            d = -pg
            S, Y = [], []
        if np.max(np.abs(d)) == 0.0:
            break
        if not S:
            d = d / max(np.linalg.norm(d), 1e-300) * min(1.0, 1.0 / max(np.linalg.norm(pg), 1e-300))
        def _backtrack(x_cur, f_cur, g_cur, direction):
            nonlocal evals
            step_ = 1.0
            for _ in range(60):
                if evals >= max_evals:
                    return False, None, None, None
                xn_ = proj(x_cur + step_ * direction)
                if np.array_equal(xn_, x_cur):
                    break
                fn_, gn_ = fun_grad(xn_)
                evals += 1
                if fn_ < f_cur and fn_ <= f_cur + 1e-4 * (g_cur @ (xn_ - x_cur)):
                    return True, xn_, fn_, gn_
                step_ *= 0.5
            return False, None, None, None

        accepted, x_new, f_new, g_new = _backtrack(x, f, g, d)
        if not accepted and S and np.max(np.abs(pg)) > 1e-4:
            S, Y = [], []
            d = -pg / max(np.linalg.norm(pg), 1e-300) * min(1.0, 1.0 / max(np.linalg.norm(pg), 1e-300))
            if np.max(np.abs(d)) > 0.0:
                accepted, x_new, f_new, g_new = _backtrack(x, f, g, d)
        if not accepted:
            break
        s = x_new - x
        y = g_new - g
        if s @ y > 1e-12:
            S.append(s)
            Y.append(y)
            if len(S) > m:
                S.pop(0)
                Y.pop(0)
        x, f_old, f, g = x_new, f, f_new, g_new
        history.append(f)
        f_tol = tol if ftol is None else ftol
        if np.max(np.abs(proj_grad(x, g))) < tol or abs(f_old - f) < f_tol * (1.0 + abs(f)) or evals >= max_evals:
            break
    return {"x": x, "fun": f, "grad": g, "iterations": nit, "evals": evals, "history": np.array(history)}


def multistart(fun_grad, starts, bounds=None, **kw) -> dict:
    """Run lbfgs from several starting points and keep the best."""
    if len(starts) == 0:
        raise ValueError("starts must be non-empty")
    best = None
    for x0 in starts:
        r = lbfgs(fun_grad, x0, bounds, **kw)
        if best is None or r["fun"] < best["fun"]:
            best = r
    return best


def nelder_mead(
    fun, x0, bounds=None, max_iter: int = 2000, tol: float = 1e-10, step: float = 0.1, max_evals: int | None = None
) -> dict:
    """Nelder-Mead simplex minimiser (reflection, expansion, contraction, shrink), with bounds by projection
    and strict enforcement of `max_evals`."""
    if max_iter < 0:
        raise ValueError("max_iter must be >= 0")
    if max_evals is not None and max_evals < 1:
        raise ValueError("max_evals must be >= 1")
    x0 = np.asarray(x0, float)
    if x0.ndim == 0:
        x0 = x0.reshape(1)
    n = len(x0)
    lo = hi = None
    if bounds is not None:
        lo = np.array([b[0] for b in bounds], float)
        hi = np.array([b[1] for b in bounds], float)
        if np.any(lo > hi):
            raise ValueError("bounds require lo <= hi")

    def proj(z):
        return z if lo is None else np.clip(z, lo, hi)

    p0 = proj(x0)
    pts = [p0]
    for i in range(n):
        delta = step * max(1.0, abs(p0[i]))
        if lo is not None:
            span = hi[i] - lo[i]
            if span > 0.0:
                delta = min(delta, span)
                if p0[i] + delta > hi[i]:
                    delta = -delta if p0[i] - delta >= lo[i] else -0.5 * span
        ei = np.zeros(n)
        ei[i] = delta
        pts.append(proj(p0 + ei))

    if max_evals is not None and max_evals <= n + 1:
        pts_eval = pts[:max_evals]
        vals_eval = [float(fun(p)) for p in pts_eval]
        best_i = int(np.argmin(vals_eval))
        return {"x": pts_eval[best_i], "fun": vals_eval[best_i], "iterations": 0, "evals": len(vals_eval)}

    vals = [float(fun(p)) for p in pts]
    evals = n + 1
    best_x, best_f = pts[int(np.argmin(vals))], float(np.min(vals))

    def eval_pt(pt):
        nonlocal evals, best_x, best_f
        val = float(fun(pt))
        evals += 1
        if val < best_f:
            best_f = val
            best_x = pt
        return val

    nit = 0
    for _it in range(max_iter):
        if max_evals is not None and evals >= max_evals:
            break
        order = np.argsort(vals)
        pts = [pts[i] for i in order]
        vals = [vals[i] for i in order]
        if abs(vals[-1] - vals[0]) < tol * (1.0 + abs(vals[0])) and np.max(np.abs(np.array(pts[1:]) - pts[0])) < tol * (
            1.0 + np.max(np.abs(pts[0]))
        ):
            break
        nit += 1
        c = np.mean(pts[:-1], axis=0)
        xr = proj(c + (c - pts[-1]))
        fr = eval_pt(xr)
        if fr < vals[0]:
            if max_evals is not None and evals >= max_evals:
                pts[-1], vals[-1] = xr, fr
                break
            xe = proj(c + 2.0 * (c - pts[-1]))
            fe = eval_pt(xe)
            pts[-1], vals[-1] = (xe, fe) if fe < fr else (xr, fr)
        elif fr < vals[-2]:
            pts[-1], vals[-1] = xr, fr
        else:
            if max_evals is not None and evals >= max_evals:
                if fr < vals[-1]:
                    pts[-1], vals[-1] = xr, fr
                break
            xc = proj(c + 0.5 * ((xr if fr < vals[-1] else pts[-1]) - c))
            fc = eval_pt(xc)
            if fc < min(fr, vals[-1]):
                pts[-1], vals[-1] = xc, fc
            else:
                shrunk_pts = [pts[0]]
                shrunk_vals = [vals[0]]
                exhausted = False
                for p in pts[1:]:
                    if max_evals is not None and evals >= max_evals:
                        exhausted = True
                        break
                    ps = proj(pts[0] + 0.5 * (p - pts[0]))
                    shrunk_pts.append(ps)
                    shrunk_vals.append(eval_pt(ps))
                if exhausted:
                    break
                pts, vals = shrunk_pts, shrunk_vals
    i = int(np.argmin(vals))
    if vals[i] < best_f:
        best_x, best_f = pts[i], vals[i]
    return {"x": best_x, "fun": best_f, "iterations": nit, "evals": evals}


def finite_difference_grad(fun, x, eps: float = 1e-6) -> np.ndarray:
    x = np.asarray(x, float)
    g = np.empty(len(x))
    for j in range(len(x)):
        h = eps * max(1.0, abs(x[j]))
        xp, xm = x.copy(), x.copy()
        xp[j] += h
        xm[j] -= h
        g[j] = (fun(xp) - fun(xm)) / (2.0 * h)
    return g
