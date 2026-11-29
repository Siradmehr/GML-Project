"""Few-label extension of DRoL: simulations for the GML26 talk.

Methods (source models assumed known/perfectly fitted, to isolate the role of target labels):
  DRoL        : argmin_{q in simplex} q' G q                         (no target labels)
  TargetOnly  : learner fitted on the m labelled target points only
  PlugIn      : argmax_{q in simplex} 2 q' b_hat - q' G q            (empirical target reward)
  CS-DRoL     : argmin q' G q  s.t. q in simplex and |G q - b_hat|_l <= z * s_l / sqrt(m)  (Bonferroni box)
Key identity: if Q_{Y|X} = sum_l q^Q_l P^{(l)}_{Y|X}, then b_l := E_Q[Y f_l(X)] = (G q^Q)_l,
and R_Q(sum q_l f_l) = 2 q'b - q'Gq.  G needs only unlabelled X, b needs labels.
Certified reward of CS-DRoL = q_hat' G q_hat <= R_Q(f_hat) whenever q^Q is in the box.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.ensemble import RandomForestRegressor
import csv, sys

rng = np.random.default_rng(2026)
ALPHA = 0.05


def simplex_qp(G, lin=None, A=None, lo=None, hi=None):
    """min q'Gq - 2 lin'q over simplex, optional box lo <= A q <= hi. Returns (q, feasible)."""
    L = G.shape[0]
    lin = np.zeros(L) if lin is None else lin
    cons = [{"type": "eq", "fun": lambda q: q.sum() - 1, "jac": lambda q: np.ones(L)}]
    if A is not None:
        cons += [{"type": "ineq", "fun": lambda q: A @ q - lo, "jac": lambda q: A},
                 {"type": "ineq", "fun": lambda q: hi - A @ q, "jac": lambda q: -A}]
    best = None
    for q0 in [np.full(L, 1 / L)] + [np.eye(L)[k] for k in range(L)]:
        r = minimize(lambda q: q @ G @ q - 2 * lin @ q, q0, jac=lambda q: 2 * G @ q - 2 * lin,
                     bounds=[(0, 1)] * L, constraints=cons, method="SLSQP",
                     options={"ftol": 1e-12, "maxiter": 500})
        ok = r.success and (A is None or (np.all(A @ r.x >= lo - 1e-6) and np.all(A @ r.x <= hi + 1e-6)))
        if ok and (best is None or r.fun < best.fun):
            best = r
    if best is None:
        return None, False
    return np.clip(best.x, 0, None) / np.clip(best.x, 0, None).sum(), True


def cs_drol(G, F_lab, y_lab, alpha=ALPHA, q_anchor=None):
    m, L = F_lab.shape
    if q_anchor is None:
        Z = y_lab[:, None] * F_lab
        b = Z.mean(0)
    else:  # rectified: b = G q_anchor + mean[(Y - F q_anchor) F]   (anchor fixed without labels)
        Z = (y_lab - F_lab @ q_anchor)[:, None] * F_lab
        b = G @ q_anchor + Z.mean(0)
    s = Z.std(0, ddof=1)
    z = norm.ppf(1 - alpha / (2 * L))
    half = z * s / np.sqrt(m)
    q, feas = simplex_qp(G, A=G, lo=b - half, hi=b + half)
    if not feas:  # empty set (misspecification / bad luck): fall back to plug-in
        q, _ = simplex_qp(G, lin=b)
    return q, b, half, feas


def plugin(G, F_lab, y_lab, q_anchor=None):
    if q_anchor is None:
        b = (y_lab[:, None] * F_lab).mean(0)
    else:
        b = G @ q_anchor + ((y_lab - F_lab @ q_anchor)[:, None] * F_lab).mean(0)
    return simplex_qp(G, lin=b)[0]


def box_vertices(G, lo, hi):
    """Vertices of {q in simplex : lo <= G q <= hi} by enumerating active constraints."""
    import itertools
    L = G.shape[0]
    A = np.vstack([np.eye(L), G, -G]); c = np.r_[np.zeros(L), lo, -hi]   # A q >= c
    V = []
    for act in itertools.combinations(range(A.shape[0]), L - 1):
        M = np.vstack([np.ones(L), A[list(act)]]); r = np.r_[1.0, c[list(act)]]
        if abs(np.linalg.det(M)) < 1e-10:
            continue
        q = np.linalg.solve(M, r)
        if np.all(A @ q >= c - 1e-8):
            V.append(q)
    return np.unique(np.round(np.array(V), 10), axis=0) if V else None


def cs_regret(G, F_lab, y_lab, alpha=ALPHA, q_anchor=None):
    """Chebyshev centre (in the Gamma metric) of the label-driven set: minimise worst-case regret."""
    m, L = F_lab.shape
    if q_anchor is None:
        Z = y_lab[:, None] * F_lab; b = Z.mean(0)
    else:
        Z = (y_lab - F_lab @ q_anchor)[:, None] * F_lab; b = G @ q_anchor + Z.mean(0)
    half = norm.ppf(1 - alpha / (2 * L)) * Z.std(0, ddof=1) / np.sqrt(m)
    V = box_vertices(G, b - half, b + half)
    if V is None:
        return simplex_qp(G, lin=b)[0], np.inf
    def obj(z): return z[-1]
    cons = [{"type": "ineq", "fun": (lambda z, v=v: z[-1] - (v - z[:-1]) @ G @ (v - z[:-1]))} for v in V]
    z0 = np.r_[V.mean(0), np.max([(v - V.mean(0)) @ G @ (v - V.mean(0)) for v in V])]
    r = minimize(obj, z0, constraints=cons, method="SLSQP", options={"ftol": 1e-12, "maxiter": 500})
    return r.x[:-1], r.x[-1]


# ----------------------------------------------------------------- toy example
def toy(ms, reps=4000):
    G = np.array([[1., -1.], [-1., 1.]])
    qQ = np.array([0.9, 0.1])
    rows = []
    for m in ms:
        gaps = {"DRoL": [], "TargetOnly": [], "PlugIn": [], "CS-DRoL": []}
        cover, certok = 0, 0
        for _ in range(reps):
            X = rng.choice([-1., 1.], size=m)
            comp = rng.random(m) < qQ[0]
            y = np.where(comp, X, -X) + rng.normal(0, 0.5, m)
            F = np.c_[X, -X]
            # f = a x ; gap = (a - 0.8)^2
            a_to = np.mean(X * y)
            gaps["TargetOnly"].append((a_to - 0.8) ** 2)
            gaps["DRoL"].append(0.64)
            q = plugin(G, F, y); a = q[0] - q[1]
            gaps["PlugIn"].append((a - 0.8) ** 2)
            q, b, half, feas = cs_drol(G, F, y); a = q[0] - q[1]
            gaps["CS-DRoL"].append((a - 0.8) ** 2)
            cover += np.all(np.abs(G @ qQ - b) <= half)
            certok += (1.6 * a - a * a) >= (q @ G @ q) - 1e-9
            lo_a = max(-1, b[0] - half[0], -(b[1] + half[1])); hi_a = min(1, b[0] + half[0], -(b[1] - half[1]))
            a_r = (lo_a + hi_a) / 2 if lo_a <= hi_a else np.clip(a_to, -1, 1)
            gaps.setdefault("CS-Regret", []).append((a_r - 0.8) ** 2)
        rows.append([m] + [np.mean(gaps[k]) for k in ["DRoL", "TargetOnly", "PlugIn", "CS-DRoL", "CS-Regret"]]
                    + [0.61 / m, cover / reps, certok / reps])
        print("toy", rows[-1], flush=True)
    with open("toy.csv", "w", newline="") as f:
        w = csv.writer(f, delimiter=" ")
        w.writerow(["m", "drol", "targetonly", "plugin", "csdrol", "csregret", "theory", "coverage", "certified"])
        w.writerows(rows)


# ----------------------------------------------------------------- paper design (Sec. 5.2-like)
def paper_design(ms, reps=200, L=4, p=5, N=20000):
    betas = rng.uniform(-1, 1, (L, p))
    As = rng.uniform(-0.5, 0.5, (L, p, p)); As = (As + As.transpose(0, 2, 1)) / 2
    mu = np.array([1, -1, 0.5, 0, 0.])
    qQ = np.array([0.6] + [0.4 / 3] * 3)

    def Fmat(X):
        return np.stack([np.sin(X @ betas[l]) + np.einsum("ij,jk,ik->i", X, As[l], X) - np.trace(As[l])
                         for l in range(L)], 1)

    def draw_target(n):
        X = rng.normal(size=(n, p)) + mu
        F = Fmat(X)
        comp = rng.choice(L, size=n, p=qQ)
        y = F[np.arange(n), comp] + rng.normal(0, 1, n)
        return X, F, y

    Xu = rng.normal(size=(N, p)) + mu          # unlabelled target covariates
    Fu = Fmat(Xu); G = Fu.T @ Fu / N
    Xe = rng.normal(size=(50000, p)) + mu      # evaluation sample
    Fe = Fmat(Xe); fQ = Fe @ qQ
    gap = lambda pred: np.mean((pred - fQ) ** 2)
    q_drol, _ = simplex_qp(G)
    g_drol = gap(Fe @ q_drol)
    print("DRoL weights", np.round(q_drol, 3), "gap", round(g_drol, 3), "||fQ||^2", round(np.mean(fQ**2), 3))
    rows = []
    for m in ms:
        g = {"to": [], "pi": [], "cs": [], "csr": [], "rg": []}; cover = certok = feas_n = cover_r = certok_r = rgok = 0
        for _ in range(reps):
            X, F, y = draw_target(m)
            rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1,
                                       random_state=int(rng.integers(1e9))).fit(X, y)
            g["to"].append(gap(rf.predict(Xe)))
            g["pi"].append(gap(Fe @ plugin(G, F, y)))
            q, b, half, feas = cs_drol(G, F, y)
            fh = Fe @ q
            g["cs"].append(gap(fh))
            feas_n += feas
            cover += np.all(np.abs(G @ qQ - b) <= half)
            certok += np.mean(2 * fh * fQ - fh ** 2) >= q @ G @ q - 1e-9
            q, b, half, feas = cs_drol(G, F, y, q_anchor=q_drol)
            fh = Fe @ q
            g["csr"].append(gap(fh))
            cover_r += np.all(np.abs(G @ qQ - b) <= half)
            certok_r += np.mean(2 * fh * fQ - fh ** 2) >= q @ G @ q - 1e-9
            p_, R2 = cs_regret(G, F, y, q_anchor=q_drol)
            gg = gap(Fe @ p_); g["rg"].append(gg); rgok += gg <= R2 + 1e-9
        mean_se = lambda v: (np.mean(v), np.std(v) / np.sqrt(len(v)))
        r = [m, g_drol]
        for k in ["to", "pi", "cs", "csr", "rg"]:
            r += list(mean_se(g[k]))
        r += [cover / reps, certok / reps, feas_n / reps, cover_r / reps, certok_r / reps, rgok / reps]
        rows.append(r); print("paper", np.round(r, 4), flush=True)
    with open("paper.csv", "w", newline="") as f:
        w = csv.writer(f, delimiter=" ")
        w.writerow(["m", "drol", "to", "tose", "pi", "pise", "cs", "csse", "csr", "csrse", "rg", "rgse", "coverage", "certified", "feasible", "coverager", "certifiedr", "rgcertified"])
        w.writerows(rows)


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("toy", "both"):
        toy([2, 5, 10, 20, 50, 100, 200])
    if which in ("paper", "both"):
        paper_design([5, 10, 20, 50, 100, 200])
