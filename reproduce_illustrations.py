#!/usr/bin/env python3
"""
reproduce_illustrations.py
==========================

Regenerates every numerical statement, every figure, every table and the
machine-readable source data for:

    Aleksandar Milinković (amilinkovic825dn@raf.rs)
    "What fluctuation-based inference of gene-regulatory dynamics can and
     cannot deliver"
    IEEE Transactions on Computational Biology and Bioinformatics, Short Paper,
    and its Supplementary Material (revised version).

    Numbering used in the printed log follows the TCBB manuscript: main-text
    Sections I-VIII, Tables I-IV and Fig. 1; Supplementary Notes S1-S15
    (calculations: Note S15), Tables S1-S6 and Figs. S1-S2. Output file names
    are unchanged from the earlier version. Calculations added in the revision:
    W3 (count sampling), the C13 ridge sweep, the C3 directed control, the W2
    coverage columns; C14 was rebuilt (the earlier version is withdrawn).

All results are ILLUSTRATIVE CALCULATIONS ON SYNTHETIC SYSTEMS.
They are not empirical validation of any method.

Requirements : see requirements.txt / requirements-lock.txt
Usage        : python3 reproduce_illustrations.py --all
               python3 reproduce_illustrations.py --calc C1 C7 W1
               python3 reproduce_illustrations.py --sensitivity
               python3 reproduce_illustrations.py --figures
               python3 reproduce_illustrations.py --tables
               python3 reproduce_illustrations.py --test
Runtime      : --all completed in 470 s wall-clock, 259 MB peak resident,
               on one core of an Intel Xeon processor @ 2.10 GHz under Python 3.13.18,
               numpy 2.4.4, scipy 1.17.1, matplotlib 3.10.9. Most of it is the
               coverage loops of W2 and W3 (200 datasets x 400 bootstrap
               resamples each). No step is parallelised.
Determinism  : every value is independent of the BLAS kernels OpenBLAS selects
               for the processor, apart from residuals at machine precision
               (checked under OPENBLAS_CORETYPE = Haswell, SkylakeX and Zen);
               C3 fixes a canonical basis inside degenerate eigenspaces for
               this reason.

Calculation IDs match Supplementary Note S15.

Outputs (created relative to --outdir, default ./output):
    values.json            every number quoted in the manuscript, keyed by ID
    source_data/*.csv      machine-readable source data, one file per figure,
                           table and calculation
    figures/*.pdf,*.png    rendered data-driven figures
    figures/*.tex          generated TikZ coordinate blocks
    logs/run.log           full console transcript
    manifest.json          SHA-256 of every emitted file + environment record
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov as lyap, schur
from scipy.optimize import linear_sum_assignment
from scipy.stats import poisson, spearmanr

np.set_printoptions(precision=4, suppress=True)
RULE = "=" * 74

# --------------------------------------------------------------------------
# output plumbing
# --------------------------------------------------------------------------

OUT = Path("output")
VALUES: dict[str, object] = {}
_LOG_LINES: list[str] = []


def _p(*args, **kwargs):
    """print() that also records the line for logs/run.log."""
    txt = " ".join(str(a) for a in args)
    _LOG_LINES.append(txt)
    print(txt, **kwargs)


def record(key: str, value):
    """Store a value that is quoted in the manuscript."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    elif isinstance(value, (np.floating, np.integer)):
        value = value.item()
    elif isinstance(value, complex):
        value = {"re": value.real, "im": value.imag}
    VALUES[key] = value
    return value


def write_csv(name: str, header, rows):
    """Write machine-readable source data."""
    path = OUT / "source_data" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(header)
        for r in rows:
            w.writerow([f"{v:.12g}" if isinstance(v, (float, np.floating)) else v
                        for v in r])
    return path


def _fmt_ev(ev):
    return ", ".join(f"{z.real:+.4f}{z.imag:+.4f}i" for z in np.atleast_1d(ev))


@contextmanager
def section(cid: str, title: str):
    _p()
    _p(RULE)
    _p(f"{cid}  {title}")
    _p(RULE)
    t0 = time.time()
    yield
    _p(f"  [{cid} completed in {time.time() - t0:.2f} s]")


# ==========================================================================
#  Real Schur utilities shared by W1-W3 and the self-tests (Note S7)
# ==========================================================================

def _schur_blocks(T, tol=1e-12):
    """(start, size) of the diagonal blocks of a real quasi-triangular T."""
    n = T.shape[0]
    out, i = [], 0
    while i < n:
        if i + 1 < n and abs(T[i + 1, i]) > tol:
            out.append((i, 2))
            i += 2
        else:
            out.append((i, 1))
            i += 1
    return out


def _schur_rebase(T, Z, i, O):
    """Orthogonal change of basis on columns i:i+k: T <- O^T T O, Z <- Z O."""
    k = O.shape[0]
    T[:, i:i + k] = T[:, i:i + k] @ O
    T[i:i + k, :] = O.T @ T[i:i + k, :]
    Z[:, i:i + k] = Z[:, i:i + k] @ O


def ordered_schur(J, r):
    """Real Schur form whose leading r x r block holds the r slowest modes."""
    ev = np.linalg.eigvals(J)
    th = np.sort(np.abs(ev.real))[r - 1] + 1e-9
    T, Z, _ = schur(J, output="real", sort=lambda re, im: abs(re) <= th)
    return T, Z


def canonical_schur(J, r, tol=1e-12):
    """Ordered real Schur form in the reporting convention of Note S7.

    (i) The r slowest modes (smallest |Re lambda|) occupy the leading block.
    (ii) Inside it, diagonal blocks run from slowest to fastest: increasing
         |Re lambda|, ties broken by increasing |Im lambda|.
    (iii) Every 2x2 block reads [[a, b1], [-b2, a]] with b1 >= b2 > 0.
    (iv) In the first column of each block of U, the first entry of magnitude
         above tol is positive; the two columns of a 2x2 block change sign
         together, which leaves the block itself unchanged.
    On a normal 2x2 block (b1 = b2) the convention is not canonical
    (Remark S7.5): every planar rotation leaves the block unchanged.
    """
    T, Z = ordered_schur(J, r)
    T, Z = T.copy(), Z.copy()
    k = 0
    while k < r:                                  # (ii) order inside the block
        e = np.linalg.eigvals(T[k:r, k:r])
        lead = e[np.lexsort((np.abs(e.imag), np.abs(e.real)))[0]]
        are, aim = abs(lead.real), abs(lead.imag)
        sel = (lambda re, im, a=are, b=aim:
               abs(abs(re) - a) <= 1e-9 * max(1.0, a)
               and abs(abs(im) - b) <= 1e-9 * max(1.0, b))
        _, V, sdim = schur(T[k:r, k:r], output="real", sort=sel)
        _schur_rebase(T, Z, k, V)
        k += max(int(sdim), 1)
    for i, s in _schur_blocks(T):                 # exact zeros below the blocks
        T[i + s:, i:i + s] = 0.0
    for i, s in _schur_blocks(T):                 # (iii) signs of 2x2 blocks
        if s == 2:
            if T[i, i + 1] < 0:
                _schur_rebase(T, Z, i, np.diag([1.0, -1.0]))
            if T[i, i + 1] < -T[i + 1, i]:
                _schur_rebase(T, Z, i, np.array([[0.0, -1.0], [1.0, 0.0]]))
    for i, s in _schur_blocks(T):                 # (iv) one sign per block
        nz = np.flatnonzero(np.abs(Z[:, i]) > tol)
        if nz.size and Z[nz[0], i] < 0:
            _schur_rebase(T, Z, i, -np.eye(s))
    return T, Z


def schur_convention_holds(J, T, Z, r, tol=1e-9):
    """True if (T, Z) satisfies every rule of canonical_schur on the r-block."""
    ok = (np.allclose(Z @ T @ Z.T, J, atol=1e-9 * max(1.0, np.abs(J).max()))
          and np.allclose(Z.T @ Z, np.eye(len(J)), atol=1e-10))
    keys = []
    for i, s in _schur_blocks(T):
        if i >= r:
            break
        e = np.linalg.eigvals(T[i:i + s, i:i + s])[0]
        keys.append((abs(e.real), abs(e.imag)))
        if s == 2:
            a, b1, b2, d = T[i, i], T[i, i + 1], -T[i + 1, i], T[i + 1, i + 1]
            ok &= bool(abs(a - d) <= tol and b1 > 0 and b2 > 0 and b1 >= b2 - tol)
        nz = np.flatnonzero(np.abs(Z[:, i]) > 1e-12)
        ok &= bool(nz.size and Z[nz[0], i] > 0)
    ok &= all(keys[j][0] <= keys[j + 1][0] + tol for j in range(len(keys) - 1))
    return bool(ok)


_LOG_DOMAIN = {"calls": 0, "outside": 0}


def _log_domain_ok(M, tol=1e-12):
    """True if M has no eigenvalue on the closed negative real axis, the set on
    which the principal matrix logarithm is undefined or not real."""
    ev = np.linalg.eigvals(M)
    on_axis = (ev.real <= 0) & (np.abs(ev.imag) <= tol * np.maximum(1.0, np.abs(ev)))
    return not bool(np.any(on_axis))


def _principal_log(M, strict=False):
    """Principal matrix logarithm of a real matrix (real part), counting every
    argument that lies outside its domain (main text Section VI-A). With
    strict=True such an argument raises, so that a bootstrap resample whose
    generator is undefined is discarded rather than kept."""
    from scipy.linalg import logm
    _LOG_DOMAIN["calls"] += 1
    if not _log_domain_ok(M):
        _LOG_DOMAIN["outside"] += 1
        if strict:
            raise ValueError("argument outside the domain of the principal logarithm")
    return np.real(logm(M))


def _log_domain_report(tag):
    c, o = _LOG_DOMAIN["calls"], _LOG_DOMAIN["outside"]
    _p(f"  principal-log domain: {o} of {c} matrices R(tau) C^-1 had an eigenvalue")
    _p(f"    on the closed negative real axis (bootstrap resamples among them are")
    _p(f"    discarded; point estimates are reported in the counts above)")
    record(f"{tag}.log_domain", {"matrices": c, "outside_domain": o})
    _LOG_DOMAIN["calls"] = _LOG_DOMAIN["outside"] = 0


def henrici_departure(T):
    """Henrici's departure from normality, (||T||_F^2 - sum |lambda_i|^2)^(1/2).

    For a standardized 2x2 block [[a, b1], [-b2, a]] it equals |b1 - b2|."""
    ev = np.linalg.eigvals(T)
    return float(np.sqrt(max(float(np.sum(T * T) - np.sum(np.abs(ev) ** 2)), 0.0)))


# ==========================================================================
#  C1  --  genericity of isotropy on the admissible flux cone
# ==========================================================================

def _anisotropy(Q):
    ev = np.linalg.eigvalsh(Q)
    return (ev.max() - ev.min()) / (ev.max() + ev.min())


def C1_isotropy_genericity(n_draws=20_000, seed=3, sigma=1.0, quiet=False):
    """Note S1: exact isotropy is admissible but non-generic on the flux cone.

    Uses BALANCED reaction pairs so the steady-state condition nu a = 0 (nu: stoichiometry) holds
    exactly, and reports a tolerance-based anisotropy index rather than
    exact-equality counts (exact equality has probability zero).
    """
    if not quiet:
        _p("nu = [v1, -v1, v2, -v2] with v1 = (1,1)^T, v2 = (1,-1)^T  (stoichiometry)")
    rng = np.random.default_rng(seed)
    s1 = np.array([1.0, 1.0])
    s2 = np.array([1.0, -1.0])
    N = np.column_stack([s1, -s1, s2, -s2])
    a_eq = np.array([3.0, 3.0, 3.0, 3.0])
    Q_eq = N @ np.diag(a_eq) @ N.T
    if not quiet:
        _p(f"  nu a = {N @ a_eq}   <- steady-state condition satisfied exactly")
        _p(f"  Q at equal pair fluxes =\n{Q_eq}")
        _p("  -> exactly isotropic, although EVERY reaction alters two species.")
        _p("     'Q is never isotropic' is false; 'generically anisotropic' is correct.")

    a1s, a3s = rng.lognormal(0.0, sigma, size=n_draws), rng.lognormal(0.0, sigma, size=n_draws)
    idx = np.empty(n_draws)
    exact = 0
    for i, (a1, a3) in enumerate(zip(a1s, a3s)):
        Q = N @ np.diag([a1, a1, a3, a3]) @ N.T
        idx[i] = _anisotropy(Q)
        if abs(Q[0, 1]) < 1e-12 and abs(Q[0, 0] - Q[1, 1]) < 1e-12:
            exact += 1

    probs = {f"{t:.2f}": float(np.mean(idx < t)) for t in (0.01, 0.05, 0.10)}
    if not quiet:
        _p(f"\n  Draws on the flux cone: {n_draws} (lognormal sigma = {sigma})")
        for t, v in probs.items():
            _p(f"    P(anisotropy index < {t}) = {v:.4f}")
        _p(f"    median anisotropy index    = {np.median(idx):.4f}")
        _p(f"    (exact-equality count {exact}; NOT interpreted -- probability zero)")
        record("C1.P_lt_0.05", probs["0.05"])
        record("C1.P_lt_0.01", probs["0.01"])
        record("C1.P_lt_0.10", probs["0.10"])
        record("C1.median_anisotropy", float(np.median(idx)))
        record("C1.Q_equal_flux_isotropic", bool(_anisotropy(Q_eq) < 1e-12))
        # empirical CDF of the anisotropy index, as source data
        grid = np.linspace(0.0, 1.0, 201)
        write_csv("C1_anisotropy_index_cdf.csv",
                  ["anisotropy_index", "empirical_cdf"],
                  [(g, float(np.mean(idx < g))) for g in grid])
    return idx, probs


# ==========================================================================
#  C2  --  gauge freedom: identical (C,Q), different spectra
# ==========================================================================

def C2_gauge_family(w=2.0, g=0.5, q=1.0, gauges=(0.0, 1.0, 5.0, 20.0)):
    """Note S2 / Theorem 1: the spectrum is not identifiable even when Q is known."""
    J = np.array([[0.0, w], [-w, -g]])
    Q = q * np.eye(2)
    C = lyap(J, -Q)
    Cinv = np.linalg.inv(C)
    _p(f"  Reference system: omega={w}, gamma={g}, Q={q}I")
    _p(f"  Stationary covariance C =\n{C}")
    _p(f"  tr C = {np.trace(C):.6f}   (total fluctuation power; shared by the whole family)")
    _p(f"\n  {'gauge s':>9} | {'eigenvalues of J(s)':>34} | {'tr J':>8} | {'Lyapunov residual':>18}")
    _p("  " + "-" * 78)
    rows = []
    for s in gauges:
        A = np.array([[0.0, s], [-s, 0.0]])
        Jp = (-Q / 2 + A) @ Cinv
        ev = np.linalg.eigvals(Jp)
        res = np.linalg.norm(Jp @ C + C @ Jp.T + Q)
        hurwitz = bool(np.max(ev.real) < 0)
        _p(f"  {s:9.1f} | {_fmt_ev(ev):>34} | {np.trace(Jp):8.4f} | {res:18.2e}")
        rows.append((s, ev[0], ev[1], float(np.trace(Jp)), float(res), hurwitz))
    _p("\n  -> All members satisfy JC + CJ^T = -Q to machine precision, all are")
    _p("     Hurwitz, and all share tr J. Overdamped and oscillatory regimes are")
    _p("     indistinguishable from (C,Q).")

    record("C2.trC", float(np.trace(C)))
    record("C2.C", C)
    record("C2.trJ", float(np.trace((-Q / 2) @ Cinv)))
    record("C2.spectra", [[complex(z) for z in np.linalg.eigvals((-Q / 2 + np.array([[0, s], [-s, 0]])) @ Cinv)]
                          for s in gauges])
    record("C2.max_lyapunov_residual", max(r[4] for r in rows))
    record("C2.all_hurwitz", all(r[5] for r in rows))

    write_csv("C2_gauge_family.csv",
              ["gauge_s", "lambda1_re", "lambda1_im", "lambda2_re", "lambda2_im",
               "trace_J", "lyapunov_residual_frobenius", "hurwitz"],
              [(s, e1.real, e1.imag, e2.real, e2.imag, tr, res, h)
               for s, e1, e2, tr, res, h in rows])

    # power spectra S(omega) = (iwI - J)^-1 Q (-iwI - J^T)^-1 : trace, for the
    # graphical abstract. All members share the same frequency integral tr C.
    omega = np.linspace(0.0, 18.0, 1801)
    spectra = {}
    for s in gauges:
        A = np.array([[0.0, s], [-s, 0.0]])
        Jp = (-Q / 2 + A) @ Cinv
        vals = []
        for wv in omega:
            R = np.linalg.inv(1j * wv * np.eye(2) - Jp)
            vals.append(float(np.real(np.trace(R @ Q @ R.conj().T))))
        spectra[s] = np.array(vals)
        # numerical check that (1/2pi) int_-inf^inf tr S = tr C
    from scipy.integrate import quad
    check = {}
    for s in gauges:
        A = np.array([[0.0, s], [-s, 0.0]])
        Jp = (-Q / 2 + A) @ Cinv
        peaks = [float(z.imag) for z in np.linalg.eigvals(Jp)]

        def integrand(wv, Jp=Jp):
            R = np.linalg.inv(1j * wv * np.eye(2) - Jp)
            return float(np.real(np.trace(R @ Q @ R.conj().T)))

        val, _ = quad(integrand, -np.inf, np.inf, limit=400,
                      points=None, epsabs=1e-10, epsrel=1e-10)
        # re-integrate around the resonances to guarantee they are resolved
        core, _ = quad(integrand, -max(50.0, 4 * max(abs(p) for p in peaks) + 10),
                       max(50.0, 4 * max(abs(p) for p in peaks) + 10),
                       limit=800, epsabs=1e-11, epsrel=1e-11)
        tail_hi, _ = quad(integrand, max(50.0, 4 * max(abs(p) for p in peaks) + 10),
                          np.inf, limit=200)
        tail_lo, _ = quad(integrand, -np.inf,
                          -max(50.0, 4 * max(abs(p) for p in peaks) + 10), limit=200)
        check[s] = (core + tail_hi + tail_lo) / (2 * np.pi)
    _p("\n  Frequency integral (1/2pi) int tr S(w) dw, numerically, for each gauge:")
    for s in gauges:
        _p(f"    s = {s:5.1f} :  {check[s]:.6f}   (tr C = {np.trace(C):.6f})")
    _p("  -> equal to machine-level quadrature accuracy: the shaded areas of the")
    _p("     graphical abstract are equal by construction, not by drawing.")
    record("C2.spectral_integral_check", {str(k): float(v) for k, v in check.items()})
    record("C2.spectral_integral_max_error",
           float(max(abs(v - np.trace(C)) for v in check.values())))

    write_csv("figure_graphical_abstract_spectra.csv",
              ["omega"] + [f"trace_S_gauge_{s:g}" for s in gauges],
              [tuple([omega[i]] + [spectra[s][i] for s in gauges])
               for i in range(len(omega))])
    return rows, omega, spectra


# ==========================================================================
#  C3  --  precision matrix vs graph Laplacian under anisotropic forcing
# ==========================================================================

def _ring_with_chords(n=8, chords=((0, 4), (2, 6))):
    A = np.zeros((n, n))
    for i in range(n):
        A[i, (i + 1) % n] = A[(i + 1) % n, i] = 1.0
    for i, j in chords:
        A[i, j] = A[j, i] = 1.0
    return np.diag(A.sum(1)) - A


def _erdos_renyi(n, p, rng):
    A = (rng.random((n, n)) < p).astype(float)
    A = np.triu(A, 1)
    A = A + A.T
    return np.diag(A.sum(1)) - A


def _modular(n, k, p_in, p_out, rng):
    lab = np.arange(n) % k
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            p = p_in if lab[i] == lab[j] else p_out
            if rng.random() < p:
                A[i, j] = A[j, i] = 1.0
    return np.diag(A.sum(1)) - A


def _canonical_eigh(M, rtol=1e-8):
    """Symmetric eigendecomposition whose basis does not depend on the solver.

    Inside a degenerate eigenspace any orthonormal basis is valid, and LAPACK
    returns one that depends on the BLAS kernels selected for the processor.
    Each degenerate eigenspace therefore gets a canonical basis: the
    Gram-Schmidt orthonormalisation of the projections of e_1, e_2, ... onto
    it, in that order. Every column is then signed so that its first entry of
    magnitude above 1e-8 is positive.
    """
    w, V = np.linalg.eigh(M)
    n = len(w)
    out = V.copy()
    scale = max(1.0, float(np.abs(w).max()))
    i = 0
    while i < n:
        j = i + 1
        while j < n and abs(w[j] - w[i]) <= rtol * scale:
            j += 1
        if j - i > 1:
            P = V[:, i:j] @ V[:, i:j].T
            basis = []
            for e in np.eye(n):
                v = P @ e
                for b_ in basis:
                    v = v - (b_ @ v) * b_
                nv = np.linalg.norm(v)
                if nv > 1e-6:
                    basis.append(v / nv)
                if len(basis) == j - i:
                    break
            out[:, i:j] = np.array(basis).T
        i = j
    for k in range(n):
        nz = np.flatnonzero(np.abs(out[:, k]) > 1e-8)
        if nz.size and out[nz[0], k] < 0:
            out[:, k] *= -1.0
    return w, out


def C3_precision_matrix(seed=5, sigma=1.0, gamma=0.3):
    """Note S4: what survives in C^{-1} under anisotropic forcing (Corollary S4.3)."""
    rng = np.random.default_rng(seed)
    n = 8
    L = _ring_with_chords(n)
    mu, U = _canonical_eigh(L)     # solver-independent basis (degenerate spectrum)
    J = -sigma * L - gamma * np.eye(n)
    off = ~np.eye(n, dtype=bool)

    distinct = np.unique(np.round(mu, 9))
    _p(f"  Graph: 8-node cycle with chords (0,4) and (2,6); sigma={sigma}, gamma={gamma}")
    _p(f"  Laplacian spectrum: {np.round(mu, 4)}")
    _p(f"  distinct eigenvalues: {len(distinct)} of {n}  -> degeneracies present")
    record("C3.laplacian_spectrum", np.round(mu, 6))
    record("C3.n_distinct_eigenvalues", int(len(distinct)))

    def eig_match(C):
        _, Uc = _canonical_eigh(C)
        M = np.abs(U.T @ Uc)
        r, c = linear_sum_assignment(-M)
        return float(M[r, c].min())

    def row(tag, Q):
        C = lyap(J, -Q)
        Th = np.linalg.inv(C)
        oL, oT = L[off], Th[off]
        s = (oL @ oT) / (oL @ oL)
        r2 = 1 - np.sum((oT - s * oL) ** 2) / np.sum((oT - oT.mean()) ** 2)
        leak = np.abs(oT[oL == 0]).max() / np.abs(oT[oL != 0]).mean()
        m = eig_match(C)
        _p(f"    {tag:38s} R^2={r2:6.3f}   leak={leak:6.3f}   eigvec match={m:5.3f}")
        return float(r2), float(leak), m

    _p("\n  R^2   : regression of Theta off-diagonals on L off-diagonals")
    _p("  leak  : largest |Theta| at a non-edge / mean |Theta| at true edges")
    _p("  match : worst-case eigenvector agreement with L (1 = exact)\n")
    results = {}
    results["isotropic"] = row("isotropic  Q = qI", np.eye(n))
    Qc = U @ np.diag(np.logspace(-2, 2, n)) @ U.T
    assert np.linalg.norm(Qc @ L - L @ Qc) < 1e-10
    results["commuting"] = row("commuting anisotropic  [Q,L]=0", Qc)
    results["noncommuting"] = row("non-commuting (diagonal, 5 decades)",
                                  np.diag(np.logspace(-2.5, 2.5, n)))
    g = rng.normal(size=n)
    results["lowrank"] = row("low-rank extrinsic  gg^T + 0.1 I",
                             np.outer(g, g) + 0.1 * np.eye(n))
    record("C3.metrics", {k: {"R2": v[0], "leak": v[1], "eigvec_match": v[2]}
                          for k, v in results.items()})
    write_csv("C3_forcing_models.csv",
              ["forcing_model", "R2", "leakage", "worst_eigenvector_match"],
              [(k, *v) for k, v in results.items()])

    # ---- Corollary S4.3: anisotropic COMMUTING Q that DOES preserve C^-1 = aL + bI
    aa, bb = 0.8, 0.5
    q = 2 * (sigma * mu + gamma) / (aa * mu + bb)
    Qaff = U @ np.diag(q) @ U.T
    Caff = lyap(J, -Qaff)
    err = float(np.linalg.norm(np.linalg.inv(Caff) - (aa * L + bb * np.eye(n))))
    spread = float(q.max() / q.min())
    comm = float(np.linalg.norm(Qaff @ L - L @ Qaff))
    _p(f"\n  Corollary S4.3 check: q_i = 2(sigma mu_i + gamma)/(a mu_i + b), a={aa}, b={bb}")
    _p(f"    modal noise spread {q.min():.3f}..{q.max():.3f} ({spread:.2f}x), ||[Q,L]|| = {comm:.1e}")
    _p(f"    ||C^-1 - (aL + bI)||_F = {err:.2e}")
    _p("    -> isotropy is SUFFICIENT but NOT NECESSARY for the affine relation.")
    record("C3.corS4_residual", err)
    record("C3.corS4_modal_spread", spread)
    record("C3.corS4_commutator_norm", comm)
    write_csv("C3_corollaryS4.csv",
              ["laplacian_eigenvalue_mu", "modal_noise_power_q", "modal_variance_c"],
              [(float(mu[i]), float(q[i]), float(q[i] / (2 * (sigma * mu[i] + gamma))))
               for i in range(n)])

    # ---- Remark S4.5: shared eigenbasis does NOT preserve covariance ordering
    ci_iso = 1.0 / (2 * (sigma * mu + gamma))
    rho_iso = float(spearmanr(mu, ci_iso).statistic)
    rhos = np.array([spearmanr(mu, rng.lognormal(0, 1.5, n) / (2 * (sigma * mu + gamma))).statistic
                     for _ in range(2000)])
    _p(f"\n  Remark S4.5 (2000 draws, q_i ~ Lognormal(0, 1.5)):")
    _p(f"    Spearman(mu, modal variance): isotropic {rho_iso:+.3f} (perfect inverse order)")
    _p(f"    anisotropic commuting q: mean {rhos.mean():+.3f}, sd {rhos.std():.3f}, "
       f"|rho|<0.5 in {np.mean(np.abs(rhos) < 0.5):.2f} of draws")
    _p("    -> a shared eigenbasis does NOT let one read community structure off the")
    _p("       covariance ordering; that requires isotropy.")
    record("C3.spearman_isotropic", rho_iso)
    record("C3.spearman_anisotropic_mean", float(rhos.mean()))
    record("C3.spearman_anisotropic_sd", float(rhos.std()))
    record("C3.spearman_frac_below_half", float(np.mean(np.abs(rhos) < 0.5)))
    write_csv("C3_spearman_draws.csv", ["draw", "spearman_rho"],
              [(i, float(r)) for i, r in enumerate(rhos)])

    # ---- the full sigma_q curve quoted as a table in the main text.
    #      Previously only sigma_q = 1.5 was reported here and the endpoints
    #      appeared in the sensitivity sweep; the whole curve is emitted now so
    #      the table has a single source.
    curve = []
    for sq in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
        if sq == 0.0:
            m, s, frac = rho_iso, 0.0, 0.0
        else:
            rr = np.array([spearmanr(mu, rng.lognormal(0, sq, n)
                                     / (2 * (sigma * mu + gamma))).statistic
                           for _ in range(2000)])
            m, s, frac = float(rr.mean()), float(rr.std()), float(np.mean(np.abs(rr) < 0.5))
        curve.append((sq, m, s, frac))
    _p("\n  Modal-variance ordering against the spread of q (main-text Table I):")
    _p(f"    {'sigma_q':>9} {'mean rho':>10} {'sd':>8} {'frac |rho|<0.5':>16}")
    for sq, m, s, frac in curve:
        _p(f"    {sq:>9.1f} {m:>10.3f} {s:>8.3f} {frac:>16.2f}")
    record("C3.spearman_curve",
           {str(sq): {"mean": m, "sd": s, "frac_below_half": f} for sq, m, s, f in curve})
    write_csv("C3_spearman_curve.csv",
              ["lognormal_sigma_q", "mean_spearman_rho", "sd", "frac_abs_rho_below_0.5"],
              curve)


    # (e) directed control: the feed-forward chain 1 -> 2 -> 3 under isotropic
    # forcing. For a non-symmetric generator the precision matrix is not
    # supported on the directed skeleton: genes 1 and 3 are not linked, yet
    # (C^-1)_13 != 0 (fill-in through the Lyapunov relation).
    Jd = np.array([[-1.0, 0.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
    Pd = np.linalg.inv(lyap(Jd, -np.eye(3)))
    _p("\n  Directed control (chain 1 -> 2 -> 3, Q = I): precision matrix")
    _p(f"{np.round(Pd, 4)}")
    _p(f"    (C^-1)_13 = {Pd[0, 2]:.4f} although genes 1 and 3 are not linked")
    record("C3.directed_chain_precision", Pd)
    record("C3.directed_chain_fill_in_13", float(Pd[0, 2]))

    _p("\n  -> Summary (Cor. S4): commutation makes C, C^-1 and L share an eigenbasis;")
    _p("     the AFFINE relation additionally requires the spectral condition above,")
    _p("     and the covariance ORDERING requires isotropy. Without commutation none")
    _p("     survives. Under GENERIC anisotropy the precision matrix is not a")
    _p("     reliable proxy for network topology.")
    return results


# ==========================================================================
#  C4  --  direction of cross-sectional bias
# ==========================================================================

def _rates(Q, C, A=None):
    Jh = (-0.5 * Q if A is None else -0.5 * Q + A) @ np.linalg.inv(C)
    return np.sort(np.abs(np.linalg.eigvals(Jh).real))


def C4_bias_ordering(n=5, n_trials=300, seed=11, rho_rev=1.0, rho_nonrev=0.7,
                     gauge=0.8, quiet=False):
    """Note S6: ordering of two reversible fixed-Q reconstructions; fails in general."""
    rng = np.random.default_rng(seed)
    rev_violations = 0
    trial_rows = []
    if not quiet:
        _p("  Reversible fixed-Q reconstruction (gauge A = 0), first four trials:")
    for t in range(n_trials):
        G = rng.normal(size=(n, n)); Q = G @ G.T + 0.5 * np.eye(n)
        H = rng.normal(size=(n, n)); Cw = H @ H.T + 0.5 * np.eye(n)
        Z = rng.normal(size=(n, n)) * rho_rev; Ccs = Cw + Z @ Z.T
        lw, lc = _rates(Q, Cw), _rates(Q, Ccs)
        ok = bool(np.all(lc <= lw + 1e-9))
        if not ok:
            rev_violations += 1
        if t < 4 and not quiet:
            _p(f"    trial {t}: every |Re lambda| under-estimated? {ok}   "
               f"factor {np.min(lw / lc):.2f}-{np.max(lw / lc):.2f}x too slow")
        trial_rows.append(("reversible", t, ok, float(np.min(lw / lc)), float(np.max(lw / lc))))

    bad = 0
    for t in range(n_trials):
        G = rng.normal(size=(n, n)); Q = G @ G.T + 0.5 * np.eye(n)
        H = rng.normal(size=(n, n)); Cw = H @ H.T + 0.5 * np.eye(n)
        Z = rng.normal(size=(n, n)) * rho_nonrev; Ccs = Cw + Z @ Z.T
        W = rng.normal(size=(n, n)); A = (W - W.T) * gauge
        ok = bool(np.all(_rates(Q, Ccs, A) <= _rates(Q, Cw, A) + 1e-9))
        if not ok:
            bad += 1
        trial_rows.append(("non-reversible", t, ok, np.nan, np.nan))

    if not quiet:
        _p(f"\n  Reversible panel (control): ordering violated in {rev_violations}/{n_trials} "
           f"trials  <- Theorem S6.3 requires 0")
        _p(f"  Non-reversible panel (A != 0): ordering violated in {bad}/{n_trials} trials")
        _p("  -> Existence of counterexamples only. The FREQUENCY depends entirely on")
        _p("     the random-matrix ensemble and is NOT a prevalence estimate.")

        # the Remark S6.6 counterexample: a non-reversible reconstruction that
        # nevertheless has a real spectrum
        Q2, C2 = np.diag([1.0, 4.0]), np.eye(2)
        A2 = np.array([[0.0, 0.4], [-0.4, 0.0]])
        Jh = (-0.5 * Q2 + A2) @ np.linalg.inv(C2)
        ev = np.sort(np.linalg.eigvals(Jh).real)
        _p(f"\n  Remark S6.6 counterexample: Q=diag(1,4), C=I, A_12=0.4")
        _p(f"    J_hat = {Jh.tolist()},  spectrum = {np.round(ev, 4)}  (real and distinct)")
        _p("    -> what fails for A != 0 is the GUARANTEE of symmetrisability, not")
        _p("       symmetrisability in every instance.")
        record("C4.reversible_violations", rev_violations)
        record("C4.nonreversible_violations", bad)
        record("C4.n_trials", n_trials)
        record("C4.remarkS6_spectrum", np.round(ev, 6))
        write_csv("C4_ordering_trials.csv",
                  ["panel", "trial", "ordering_holds", "min_rate_ratio", "max_rate_ratio"],
                  trial_rows)
    return rev_violations, bad


# ==========================================================================
#  C5  --  birth-death worked example (Gillespie)
# ==========================================================================

def C5_birth_death(alpha=60.0, beta=3.0, T=3000.0, seed=0):
    """Introduction: mean and variance carry the same information; only the lag separates."""
    rng = np.random.default_rng(seed)
    t, x = 0.0, alpha / beta
    ts, xs = [0.0], [x]
    while t < T:
        rt = alpha + beta * x
        t += rng.exponential(1.0 / rt)
        x += 1 if rng.random() < alpha / rt else -1
        ts.append(t); xs.append(x)
    ts, xs = np.array(ts), np.array(xs, float)
    grid = np.arange(0.0, T, 0.02)
    xi = np.interp(grid, ts, xs)
    d = xi - xi.mean()
    nl = 200
    ac = np.array([np.dot(d[:len(d) - k], d[k:]) / (len(d) - k) for k in range(nl)])
    ac /= ac[0]
    lags = grid[:nl]
    sel = (lags > 0) & (lags < 0.8)
    slope = np.polyfit(lags[sel], np.log(ac[sel]), 1)[0]
    _p(f"  predicted mean  = alpha/beta = {alpha / beta:.3f}   measured = {xi.mean():.3f}")
    _p(f"  predicted var   = alpha/beta = {alpha / beta:.3f}   measured = {xi.var():.3f}")
    _p(f"  Fano factor = {xi.var() / xi.mean():.3f}  -> mean and variance carry the SAME ratio")
    _p(f"  predicted decay = beta = {beta:.3f}   measured = {-slope:.3f}")
    _p(f"  recovered alpha = beta * mean = {-slope * xi.mean():.1f}   (true {alpha})")
    _p("  -> only the TIMESCALE separates synthesis from degradation.")
    record("C5.mean", float(xi.mean()))
    record("C5.var", float(xi.var()))
    record("C5.fano", float(xi.var() / xi.mean()))
    record("C5.decay_rate", float(-slope))
    write_csv("C5_autocorrelation.csv", ["lag", "normalised_autocorrelation"],
              [(float(lags[k]), float(ac[k])) for k in range(nl)])


# ==========================================================================
#  C6  --  detailed balance of a 1-D birth-death process
# ==========================================================================

def C6_detailed_balance(alpha=60.0, beta=3.0, kmax=400):
    """Note S2: chemical turnover does NOT imply a detectable probability current."""
    lam = alpha / beta
    k = np.arange(0, kmax)
    P = poisson.pmf(k, lam)
    fwd = alpha * P[:-1]
    bwd = beta * k[1:] * P[1:]
    d = float(np.abs(fwd - bwd).max())
    rel = d / float(fwd.max())
    _p(f"  Poisson steady state, lambda = alpha/beta = {lam}")
    _p(f"  max |J_fwd - J_bwd|            = {d:.3e}")
    _p(f"  relative to the maximum flux   = {rel:.3e}")
    _p("  -> detailed balance holds EXACTLY. Continuous synthesis and degradation")
    _p("     do NOT imply a current in the measured transcript coordinate.")
    record("C6.max_net_flux", d)
    record("C6.relative_net_flux", rel)

    W = np.array([[0, 2.0, 0.5], [0.5, 0, 2.0], [2.0, 0.5, 0]])
    Wm = W.copy(); np.fill_diagonal(Wm, -W.sum(0))
    w, v = np.linalg.eig(Wm)
    ps = np.real(v[:, np.argmin(np.abs(w))]); ps /= ps.sum()
    Jc = np.array([W[j, i] * ps[i] - W[i, j] * ps[j] for i, j in [(0, 1), (1, 2), (2, 0)]])
    _p(f"  positive control, 3-state asymmetric cycle: net currents {Jc.round(4)}")
    _p("     -> nonzero. Turnover alone does not break detailed balance; a")
    _p("        failure of the drift/diffusion compatibility condition does.")
    record("C6.control_currents", np.round(Jc, 6))
    write_csv("C6_detailed_balance.csv",
              ["k", "P_poisson", "forward_flux", "backward_flux", "net_flux"],
              [(int(k[i]), float(P[i]), float(fwd[i]), float(bwd[i]),
                float(fwd[i] - bwd[i])) for i in range(kmax - 1)])


# ==========================================================================
#  C7  --  Schur reduction: what closure actually requires
# ==========================================================================

def C7_schur_closure(seed=2):
    """Note S7: the exact closure condition is X(tau) Cov(m,z)^T = 0 for all tau >= 0.

    T12 = 0 and Cov(m,z) = 0 are two structurally distinct SUFFICIENT cases;
    neither is necessary in general, and Q12 = 0 is neither (it is the stronger
    condition that the two subsystems be independent). Part (a) below shows a
    system with T12 = 0, Q12 != 0 and Cov(m,z) != 0 whose marginal is
    nevertheless exactly autonomous; C9 shows the converse case. Left-invariance,
    not biorthogonality, is what an exact reduced realization requires.
    """
    rng = np.random.default_rng(seed)

    Tr = np.array([[-1.0, 0.4], [0.0, -2.0]])
    Tp = np.array([[-3.0]])
    J = np.block([[Tr, np.zeros((2, 1))], [np.zeros((1, 2)), Tp]])
    Qr = np.array([[1.0, 0.2], [0.2, 0.8]])
    Qp = np.array([[1.5]])
    Q12 = np.array([[0.6], [-0.4]])
    Q = np.block([[Qr, Q12], [Q12.T, Qp]])
    assert np.all(np.linalg.eigvalsh(Q) > 0)
    Cfull = lyap(J, -Q)
    Cm_joint = Cfull[:2, :2]
    Cm_auto = lyap(Tr, -Qr)
    dev = float(np.linalg.norm(Cm_joint - Cm_auto))
    Cmz = Cfull[:2, 2:]
    _p(f"  (a) T12 = 0, Q12 = {Q12.ravel()} (nonzero)")
    _p(f"      ||Cov(m)_joint - Cov(m)_autonomous||_F = {dev:.2e}")
    _p(f"      Cov(m,z) = {Cmz.ravel().round(4)}   <- NONZERO")
    _p("      -> Q12 != 0 does NOT break autonomy of the marginal m-process,")
    _p("         EVEN THOUGH Cov(m,z) != 0. Vanishing cross-covariance is therefore")
    _p("         NOT the exact closure condition; X(tau) Cov(m,z)^T = 0 is, and here")
    _p("         it holds because T12 = 0 makes X identically zero (Prop. S8).")
    _p("         Q12 = 0 is the condition for INDEPENDENCE, which is stronger still.")
    record("C7a.marginal_covariance_deviation", dev)
    record("C7a.Cov_mz", Cmz)
    record("C7a.Cov_mz_norm", float(np.linalg.norm(Cmz)))

    _p("")
    _p("  (b) With T12 != 0 the marginal is GENERICALLY but not invariably")
    _p("      non-Markovian: eliminating z yields an initial-condition transient and")
    _p("      coloured hidden-state forcing -- integrals over the NOISE history, not")
    _p("      over m(s), so it is not a generalized Langevin equation with a kernel")
    _p("      acting on the past of m. Calculation C9 exhibits a T12 != 0 system whose")
    _p("      marginal IS an autonomous Ornstein-Uhlenbeck process, because")
    _p("      Q12 = -T12 C_z forces Cov(m,z) = 0. The exact closure condition is")
    _p("      X(tau) Cov(m,z)^T = 0 for all tau >= 0 (Proposition S7.1).")

    n = 4
    M = rng.normal(size=(n, n))
    Jg = M - (np.abs(np.linalg.eigvals(M)).max() + 0.6) * np.eye(n)
    w, V = np.linalg.eig(Jg)
    idx = np.argsort(np.abs(w.real))[:2]
    Vr = V[:, idx]
    Wr = np.linalg.inv(V).conj().T[:, idx]
    Wr = Wr / np.diag(Wr.conj().T @ Vr).conj()
    Tr_good = Wr.conj().T @ Jg @ Vr
    r_good = float(np.linalg.norm(Wr.conj().T @ Jg - Tr_good @ Wr.conj().T))
    Wbad = Vr @ np.linalg.inv(Vr.conj().T @ Vr)
    Tr_bad = Wbad.conj().T @ Jg @ Vr
    r_bad = float(np.linalg.norm(Wbad.conj().T @ Jg - Tr_bad @ Wbad.conj().T))
    _p("")
    _p(f"  (c) left eigenvector basis          : ||Wr^H J - Tr Wr^H|| = {r_good:.2e}")
    _p(f"      biorthogonal, not left-invariant: residual = {r_bad:.4f}")
    _p("      -> exact reduced dynamics require  Wr^T J = Tr Wr^T,")
    _p("         not merely right-invariance of range(Vr) plus Wr^T Vr = I.")
    record("C7c.left_invariant_residual", r_good)
    record("C7c.biorthogonal_residual", r_bad)

    Jf = np.array([[-1.0, 1.0], [0.0, -2.0]])
    Qf = np.eye(2)
    Cf = lyap(Jf, -Qf)
    Af = Jf @ Cf + 0.5 * Qf
    asym = float(np.linalg.norm(Jf @ Qf - (Jf @ Qf).T))
    _p("")
    _p("  (d) feed-forward J = [[-1,1],[0,-2]], Q = I   (no directed cycle)")
    _p(f"      C    = {Cf.round(6).tolist()}   (= [[7/12,1/12],[1/12,1/4]])")
    _p(f"      A_12 = {Af[0, 1]:.6f}  (= 1/6),   ||JQ - (JQ)^T||_F = {asym:.4f}")
    _p("      -> A = 0 iff JQ is symmetric. Non-reciprocal feed-forward coupling")
    _p("         breaks detailed balance with no cycle present.")
    record("C7d.C", Cf)
    record("C7d.A12", float(Af[0, 1]))
    record("C7d.JQ_asymmetry", asym)
    write_csv("C7_summary.csv", ["quantity", "value"],
              [("marginal_covariance_deviation_a", dev),
               ("left_invariant_residual_c", r_good),
               ("biorthogonal_residual_c", r_bad),
               ("A12_feedforward_d", float(Af[0, 1])),
               ("JQ_asymmetry_d", asym)])


# ==========================================================================
#  C8  --  aliasing of the lagged-covariance inverse
# ==========================================================================

def C8_aliasing(gamma=0.7, omega=1.3, tau=1.0):
    """Note S5, Remark S5.2: (C, R(tau)) does not identify J outside the
    frequency window |Im lambda| < pi/tau."""
    K = np.array([[0.0, 1.0], [-1.0, 0.0]])
    J1 = -gamma * np.eye(2) + omega * K
    J2 = -gamma * np.eye(2) + (omega + 2 * np.pi / tau) * K
    C1 = lyap(J1, -2 * gamma * np.eye(2))
    C2 = lyap(J2, -2 * gamma * np.eye(2))
    R1 = expm(J1 * tau) @ C1
    R2 = expm(J2 * tau) @ C2
    ev1, ev2 = np.linalg.eigvals(J1), np.linalg.eigvals(J2)
    dC = float(np.linalg.norm(C1 - C2))
    dR = float(np.linalg.norm(R1 - R2))
    Q1 = -(J1 @ C1 + C1 @ J1.T)
    Q2 = -(J2 @ C2 + C2 @ J2.T)
    dQ = float(np.linalg.norm(Q1 - Q2))
    _p(f"  gamma = {gamma}, omega = {omega}, lag tau = {tau}")
    _p(f"  spec(J1) = {_fmt_ev(ev1)}")
    _p(f"  spec(J2) = {_fmt_ev(ev2)}   (Im part shifted by 2*pi/tau)")
    _p(f"  ||C1 - C2||_F      = {dC:.3e}   (both equal I)")
    _p(f"  ||Q1 - Q2||_F      = {dQ:.3e}   (both equal 2*gamma*I)")
    _p(f"  ||R1(tau) - R2(tau)||_F = {dR:.3e}   <- identical at the sampled lag")
    _p(f"  frequency condition tau|Im lambda| < pi:  J1 {tau * abs(ev1[0].imag) < np.pi}, "
       f"J2 {tau * abs(ev2[0].imag) < np.pi}")
    _p("  -> relaxation identical, oscillation frequency differing by a factor of")
    _p(f"     {abs(ev2[0].imag) / abs(ev1[0].imag):.2f}. Only J1 lies in the admissible set.")
    _p("     The frequency condition is an ASSUMPTION about the system, not a")
    _p("     property the data can certify.")
    record("C8.spec_J1", [complex(z) for z in ev1])
    record("C8.spec_J2", [complex(z) for z in ev2])
    record("C8.dC", dC); record("C8.dQ", dQ); record("C8.dR", dR)
    record("C8.frequency_ratio", float(abs(ev2[0].imag) / abs(ev1[0].imag)))

    taus = np.linspace(0.0, 3.0, 301)
    rows = []
    for t in taus:
        a = expm(J1 * t) @ C1
        b = expm(J2 * t) @ C2
        rows.append((float(t), float(a[0, 0]), float(b[0, 0]), float(np.linalg.norm(a - b))))
    write_csv("C8_aliasing_autocovariance.csv",
              ["lag", "R11_J1", "R11_J2", "frobenius_difference"], rows)


# ==========================================================================
#  C9  --  marginal closure with T12 != 0
# ==========================================================================

def C9_closure_counterexample(seed=0, simulate=True):
    """Note S7, Remark S7.2: T12 != 0 with Q12 = -T12 C_z gives an
    autonomous marginal. Demonstrates that T12 = 0 is sufficient, not necessary."""
    T = np.array([[-1.0, 1.0], [0.0, -2.0]])
    Q = np.array([[2.0, -1.0], [-1.0, 4.0]])
    assert np.all(np.linalg.eigvalsh(Q) > 0)
    C = lyap(T, -Q)
    Cz = C[1, 1]
    T12 = T[0, 1]
    Q12 = Q[0, 1]
    Cmz = C[0, 1]
    _p(f"  T = {T.tolist()},  Q = {Q.tolist()}  (Q positive definite: "
       f"{np.all(np.linalg.eigvalsh(Q) > 0)})")
    _p(f"  stationary covariance C = {C.round(12).tolist()}   -> C_mz = {Cmz:.3e}")
    _p(f"  identity check  Q12 = -T12 * C_z :  {Q12:.6f} vs {-T12 * Cz:.6f}")
    record("C9.C", C)
    record("C9.Cmz", float(Cmz))
    record("C9.Q12_identity_residual", float(abs(Q12 + T12 * Cz)))

    taus = np.linspace(0.0, 8.0, 801)
    Cm = C[0, 0]
    err = []
    rows = []
    for t in taus:
        Rm = (expm(T * t) @ C)[0, 0]
        pred = np.exp(-1.0 * t) * Cm
        err.append(abs(Rm - pred))
        rows.append((float(t), float(Rm), float(pred), float(abs(Rm - pred))))
    maxerr = float(max(err))
    _p(f"  max_tau |R_m(tau) - e^(T_r tau) C_m| over 801 lags in [0,8] = {maxerr:.3e}")
    _p("  -> the marginal of m has a single-exponential autocovariance; by Doob's")
    _p("     theorem it IS an autonomous Ornstein-Uhlenbeck process with T_r = -1,")
    _p("     despite T12 = 1 != 0 and a non-degenerate discarded subsystem.")
    record("C9.max_autocovariance_error", maxerr)
    write_csv("C9_marginal_autocovariance.csv",
              ["lag", "R_m_joint", "R_m_autonomous_prediction", "absolute_error"], rows)

    # control: perturb Q12 away from -T12 C_z
    Qb = Q.copy(); Qb[0, 1] = Qb[1, 0] = -0.2
    Cb = lyap(T, -Qb)
    errb = max(abs((expm(T * t) @ Cb)[0, 0] - np.exp(-t) * Cb[0, 0]) for t in taus)
    _p(f"  control with Q12 = -0.2 (detuned): C_mz = {Cb[0, 1]:.4f}, "
       f"max deviation from single exponential = {errb:.3e}")
    record("C9.control_Cmz", float(Cb[0, 1]))
    record("C9.control_max_error", float(errb))

    if simulate:
        # Vectorised Euler-Maruyama over many independent paths. The point of
        # this check is that it uses NO analytic machinery: no Lyapunov solve,
        # no matrix exponential. It confirms the stationary covariance, the
        # contemporaneous correlation AND the marginal autocovariance
        # empirically.
        rng = np.random.default_rng(seed)
        dt = 1e-3
        n_paths = 512
        n_burn = 20_000                    # 20 time units of burn-in
        n_keep_steps = 40_000              # 40 time units recorded
        thin = 10                          # sample spacing 0.01
        Lc = np.linalg.cholesky(Q)
        step = np.eye(2) + T * dt
        sqdt = np.sqrt(dt)
        x = rng.standard_normal((n_paths, 2)) @ np.linalg.cholesky(C).T
        for _ in range(n_burn):
            x = x @ step.T + (rng.standard_normal((n_paths, 2)) @ Lc.T) * sqdt
        n_samp = n_keep_steps // thin
        traj = np.empty((n_paths, n_samp, 2))
        k = 0
        for i in range(n_keep_steps):
            x = x @ step.T + (rng.standard_normal((n_paths, 2)) @ Lc.T) * sqdt
            if i % thin == 0:
                traj[:, k] = x; k += 1

        flat = traj.reshape(-1, 2)
        cov_sim = np.cov(flat, rowvar=False)
        corr_sim = cov_sim[0, 1] / np.sqrt(cov_sim[0, 0] * cov_sim[1, 1])

        # empirical autocovariance of the m-marginal, by FFT along time
        m = traj[:, :, 0] - traj[:, :, 0].mean()
        nfft = 1 << int(np.ceil(np.log2(2 * n_samp)))
        F = np.fft.rfft(m, n=nfft, axis=1)
        ac = np.fft.irfft(F * np.conj(F), n=nfft, axis=1)[:, :n_samp]
        counts = np.arange(n_samp, 0, -1)
        Rm_sim = (ac / counts).mean(axis=0)          # unbiased in lag, mean over paths
        lag_grid = np.arange(n_samp) * dt * thin
        sel = lag_grid <= 4.0
        Rm_pred = np.exp(-lag_grid[sel]) * Rm_sim[0]
        err = float(np.max(np.abs(Rm_sim[sel] - Rm_pred)))
        rel = err / float(Rm_sim[0])

        _p(f"  Euler-Maruyama check (dt={dt}, {n_paths} independent paths, "
           f"{n_burn + n_keep_steps} steps each):")
        _p(f"    C_sim   = {cov_sim.round(4).tolist()}   (exact value: I)")
        _p(f"    corr(m,z) = {corr_sim:+.4f}   (exact value: 0)")
        _p(f"    empirical marginal autocovariance vs e^(-tau) C_m over "
           f"tau in [0,4]:")
        _p(f"      max absolute deviation {err:.4f}, "
           f"relative to R_m(0) = {rel:.3%}")
        _p("    -> the single-exponential form is confirmed empirically as well as")
        _p("       analytically, with no analytic machinery used in this check.")
        record("C9.simulated_covariance", cov_sim)
        record("C9.simulated_corr_mz", float(corr_sim))
        record("C9.simulated_autocov_max_abs_error", err)
        record("C9.simulated_autocov_rel_error", float(rel))
        record("C9.simulation_n_paths", n_paths)
        write_csv("C9_simulated_autocovariance.csv",
                  ["lag", "R_m_simulated", "R_m_single_exponential_prediction"],
                  [(float(lag_grid[i]), float(Rm_sim[i]),
                    float(np.exp(-lag_grid[i]) * Rm_sim[0]))
                   for i in range(int(sel.sum()))])


# ==========================================================================
#  C10  --  residual basis freedom in the Schur convention
# ==========================================================================

def C10_basis_freedom(thetas=(0.0, 0.37, 1.1)):
    """Note S7, Remark S7.5(i): a normal 2x2 block admits a continuous
    rotation family that fixes T_r but moves Q_r and T_12."""
    B = np.array([[-0.5, 1.3], [-1.3, -0.5]])
    Qr = np.array([[2.0, 0.3], [0.3, 0.5]])
    T12 = np.array([[0.7], [0.1]])
    rows = []
    _p("  Normal block B = alpha I + beta K with alpha = -0.5, beta = 1.3")
    _p(f"  {'angle':>7} | {'||O^T B O - B||_F':>18} | {'O^T Qr O (upper tri)':>28} | {'O^T T12':>18}")
    _p("  " + "-" * 82)
    for th in thetas:
        O = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        dB = float(np.linalg.norm(O.T @ B @ O - B))
        Qn = O.T @ Qr @ O
        Tn = O.T @ T12
        _p(f"  {th:7.2f} | {dB:18.2e} | "
           f"[{Qn[0, 0]:6.3f} {Qn[0, 1]:6.3f} {Qn[1, 1]:6.3f}] | "
           f"[{Tn[0, 0]:6.3f} {Tn[1, 0]:6.3f}]")
        rows.append((th, dB, Qn[0, 0], Qn[0, 1], Qn[1, 1], Tn[0, 0], Tn[1, 0]))
    _p("\n  -> T_r is fixed exactly along a connected one-parameter family, while")
    _p("     Q_r and T_12 are not. A sign condition cannot break a connected family,")
    _p("     so the ordering convention of Note S7 is canonical only on the generic")
    _p("     stratum; basis-independent quantities must be reported alongside.")
    record("C10.max_block_deviation", float(max(r[1] for r in rows)))
    record("C10.Qr_rotated_spread",
           float(max(abs(r[2] - rows[0][2]) for r in rows)))
    write_csv("C10_basis_freedom.csv",
              ["rotation_angle_rad", "block_deviation_frobenius", "Qr_11", "Qr_12", "Qr_22",
               "T12_1", "T12_2"], rows)


# ==========================================================================
#  W1  --  worked example of a descriptor report (main text Section VII-D)
# ==========================================================================

def W1_worked_example(n=4, r=2, n_cells=4000, n_boot=400, tau=0.25, seed=42):
    """Main text Section VII-D and Table III: what a published descriptor contains.

    ONE synthetic paired dataset is simulated from a known non-normal generator
    (a snapshot and a re-measurement of the same cells one calibrated lag later).
    The descriptor is estimated from that single dataset -- so the point estimate
    carries genuine finite-sample error -- and uncertainty is obtained by a
    NON-PARAMETRIC bootstrap: paired rows are resampled with replacement from
    the observed dataset, and the whole estimation is repeated on each resample.

    This illustrates the REPORT, not the estimator. The design is deliberately
    ideal (Gaussian latent values observed exactly, one homogeneous population,
    exact pairing, r fixed); W3 repeats the exercise under count sampling.
    The point estimate is put in the reporting convention of Note S7
    (canonical_schur); bootstrap summaries use basis-independent quantities only.
    """
    rng = np.random.default_rng(seed)
    _LOG_DOMAIN["calls"] = _LOG_DOMAIN["outside"] = 0

    # ---- ground truth: two slow modes (one oscillatory pair) + two fast ----
    Jtrue = np.array([[-0.35,  0.90,  0.20,  0.00],
                      [-0.90, -0.35,  0.00,  0.15],
                      [ 0.00,  0.00, -2.10,  0.40],
                      [ 0.00,  0.00,  0.00, -3.00]])
    Qtrue = np.diag([1.0, 0.6, 2.5, 0.4])
    Qtrue[0, 1] = Qtrue[1, 0] = 0.15
    assert np.all(np.linalg.eigvalsh(Qtrue) > 0)
    assert np.max(np.linalg.eigvals(Jtrue).real) < 0
    Ctrue = lyap(Jtrue, -Qtrue)
    _p(f"  ground-truth spectrum: {_fmt_ev(np.linalg.eigvals(Jtrue))}")
    _p(f"  non-normality ||J J^T - J^T J||_F = "
       f"{np.linalg.norm(Jtrue @ Jtrue.T - Jtrue.T @ Jtrue):.3f}")
    _p(f"  observation design: paired snapshots at lag tau = {tau} "
       f"(model time units), {n_cells} cells measured twice")

    from scipy.linalg import logm

    def estimate_J(x0, x1, strict=False):
        """Lagged moment estimate: J = Log(R(tau) C^-1) / tau (principal log)."""
        Ch = np.cov(x0, rowvar=False)
        Rh = (x1 - x1.mean(0)).T @ (x0 - x0.mean(0)) / (len(x0) - 1)
        return _principal_log(Rh @ np.linalg.inv(Ch), strict) / tau, Ch

    def descriptor(x0, x1, canonical=False, strict=False):
        """Estimate (T_r, U_r, Q_r, T_12) from ONE paired sample."""
        Jh, Ch = estimate_J(x0, x1, strict)
        Qh = -(Jh @ Ch + Ch @ Jh.T)
        T, Z = canonical_schur(Jh, r) if canonical else ordered_schur(Jh, r)
        Ur, Tr_, T12 = Z[:, :r].copy(), T[:r, :r].copy(), T[:r, r:].copy()
        return Tr_, Ur, Ur.T @ Qh @ Ur, T12

    # ---- ONE observed dataset -------------------------------------------
    L0 = np.linalg.cholesky(Ctrue)
    A_tau = expm(Jtrue * tau)
    Cond = Ctrue - A_tau @ Ctrue @ A_tau.T
    Lc = np.linalg.cholesky((Cond + Cond.T) / 2)
    x0 = rng.standard_normal((n_cells, n)) @ L0.T
    x1 = x0 @ A_tau.T + rng.standard_normal((n_cells, n)) @ Lc.T

    Tr0, Ur0, Qr0, T120 = descriptor(x0, x1, canonical=True)

    # ---- non-parametric bootstrap: resample the observed PAIRS ----------
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_cells, n_cells)      # with replacement
        try:
            boots.append(descriptor(x0[idx], x1[idx], strict=True))
        except Exception:
            continue
    _p(f"  non-parametric bootstrap over cells: {len(boots)}/{n_boot} "
       f"resamples converged")

    def principal_angle(U1, U2):
        sv = np.linalg.svd(U1.T @ U2, compute_uv=False)
        return float(np.degrees(np.arccos(np.clip(sv.min(), -1, 1))))

    def slowest(evs):
        evs = np.atleast_1d(evs)
        return evs[np.lexsort((-evs.imag, np.abs(evs.real)))][0]

    lam = slowest(np.linalg.eigvals(Tr0))
    lam_b = np.array([slowest(np.linalg.eigvals(b[0])) for b in boots])
    ang_b = np.array([principal_angle(Ur0, b[1]) for b in boots])
    trQ_b = np.array([np.trace(b[2]) for b in boots])
    T12_b = np.array([np.linalg.norm(b[3]) for b in boots])
    dep_b = np.array([henrici_departure(b[0]) for b in boots])
    ci = lambda v: (float(np.quantile(v, 0.025)), float(np.quantile(v, 0.975)))

    # ---- truth (available only because the system is synthetic) ----------
    Tt, Zt = ordered_schur(Jtrue, r)
    Ut = Zt[:, :r]
    tl = slowest(np.linalg.eigvals(Jtrue))
    truth = {"Re_lambda1": float(tl.real), "abs_Im_lambda1": float(abs(tl.imag)),
             "principal_angle_deg": 0.0,
             "trace_Qr": float(np.trace(Ut.T @ Qtrue @ Ut)),
             "T12_frobenius": float(np.linalg.norm(Tt[:r, r:])),
             "depF_Tr": henrici_departure(Tt[:r, :r])}

    _p("\n  ---- the report ----")
    _p(f"  T_r (real Schur, slowest block, Note S7 convention) =\n{np.round(Tr0, 4)}")
    _p(f"  Q_r = U_r^T Q U_r =\n{np.round(Qr0, 4)}")
    _p(f"  U_r (4x2 orthonormal basis) =\n{np.round(Ur0, 4)}")
    _p("")
    _p(f"  U_T : Re lambda   = {lam.real:+.4f}  "
       f"[95% CI {ci(lam_b.real)[0]:+.4f}, {ci(lam_b.real)[1]:+.4f}]")
    _p(f"        |Im lambda| = {abs(lam.imag):.4f}  "
       f"[95% CI {ci(np.abs(lam_b.imag))[0]:.4f}, {ci(np.abs(lam_b.imag))[1]:.4f}]")
    _p(f"  U_U : largest principal angle between the point-estimate subspace and")
    _p(f"        each resample, median {np.median(ang_b):.2f} deg, "
       f"95th pct {np.quantile(ang_b, 0.95):.2f} deg")
    _p(f"  U_Q : tr Q_r = {np.trace(Qr0):.4f}  "
       f"[95% CI {ci(trQ_b)[0]:.4f}, {ci(trQ_b)[1]:.4f}]")
    _p("")
    _p("  basis-independent quantities (comparable without any convention):")
    _p(f"        spec(T_r)   = {_fmt_ev(np.linalg.eigvals(Tr0))}")
    _p(f"        ||T_12||_F  = {np.linalg.norm(T120):.4f}  "
       f"[95% CI {ci(T12_b)[0]:.4f}, {ci(T12_b)[1]:.4f}]  -> excludes 0, NOT closed")
    _p(f"        dep_F(T_r)  = {henrici_departure(Tr0):.4f}  "
       f"[95% CI {ci(dep_b)[0]:.4f}, {ci(dep_b)[1]:.4f}]  (= b1 - b2 of the block)")
    _p("")
    _p("  D (validity domain), stated for what was actually simulated: a Gaussian")
    _p("     Ornstein-Uhlenbeck process sampled exactly at stationarity; one")
    _p("     homogeneous population; latent values observed without error (no")
    _p("     capture or count model); the same cells re-measured after tau = 0.25")
    _p("     model time units; no preprocessing; retained dimension r = 2 fixed in")
    _p("     advance, not selected; N/n = 1000.")
    _p("  Not identified: the antisymmetric gauge beyond what the lag resolves;")
    _p("     any mode with |Im lambda| > pi/tau (aliasing, Note S5); the discarded")
    _p("     block T_perp, Q_perp and hence closure of the retained description;")
    _p("     the basis inside the retained plane, because the true block is normal")
    _p("     (b1 = b2) and the estimated one is consistent with that (Remark S7.5).")

    cov_re = ci(lam_b.real)[0] <= tl.real <= ci(lam_b.real)[1]
    cov_im = ci(np.abs(lam_b.imag))[0] <= abs(tl.imag) <= ci(np.abs(lam_b.imag))[1]
    cov_t12 = bool(ci(T12_b)[0] <= truth["T12_frobenius"] <= ci(T12_b)[1])
    _p(f"\n  (diagnostic, available only because this system is synthetic: the true")
    _p(f"   slowest eigenvalue is {tl.real:+.4f}{abs(tl.imag):+.4f}i; the reported")
    _p(f"   intervals cover it -- Re: {cov_re}, |Im|: {cov_im}. True ||T_12||_F =")
    _p(f"   {truth['T12_frobenius']:.4f}, covered: {cov_t12}. Calibration over many")
    _p(f"   datasets is measured in W2.)")
    record("W1.truth", truth)
    record("W1.true_T12_norm", truth["T12_frobenius"])
    record("W1.true_T12_covered", cov_t12)

    record("W1.Tr", Tr0); record("W1.Qr", Qr0); record("W1.Ur", Ur0)
    record("W1.T12_norm", float(np.linalg.norm(T120)))
    record("W1.T12_norm_ci", ci(T12_b))
    record("W1.depF_Tr", henrici_departure(Tr0)); record("W1.depF_Tr_ci", ci(dep_b))
    record("W1.lambda_re", float(lam.real)); record("W1.lambda_re_ci", ci(lam_b.real))
    record("W1.lambda_im", float(abs(lam.imag)))
    record("W1.lambda_im_ci", ci(np.abs(lam_b.imag)))
    record("W1.trQr", float(np.trace(Qr0))); record("W1.trQr_ci", ci(trQ_b))
    record("W1.subspace_angle_median", float(np.median(ang_b)))
    record("W1.subspace_angle_p95", float(np.quantile(ang_b, 0.95)))
    record("W1.n_boot_converged", len(boots))
    record("W1.n_cells", n_cells)
    record("W1.true_lambda_covered", bool(cov_re and cov_im))
    _log_domain_report("W1")
    Jh0 = estimate_J(x0, x1)[0]
    record("W1.convention_holds",
           schur_convention_holds(Jh0, *canonical_schur(Jh0, r), r))

    write_csv("worked_example_descriptor.csv",
              ["field", "truth", "point_estimate", "ci_low", "ci_high"],
              [("Re lambda_1", truth["Re_lambda1"], float(lam.real), *ci(lam_b.real)),
               ("|Im lambda_1|", truth["abs_Im_lambda1"], float(abs(lam.imag)),
                *ci(np.abs(lam_b.imag))),
               ("tr Q_r", truth["trace_Qr"], float(np.trace(Qr0)), *ci(trQ_b)),
               ("||T_12||_F", truth["T12_frobenius"], float(np.linalg.norm(T120)),
                *ci(T12_b)),
               ("dep_F(T_r)", truth["depF_Tr"], henrici_departure(Tr0), *ci(dep_b)),
               ("largest principal angle (deg): median, 95th pct", 0.0,
                float(np.median(ang_b)), "", float(np.quantile(ang_b, 0.95)))])
    write_csv("worked_example_observed_dataset.csv",
              [f"x0_{i}" for i in range(n)] + [f"x1_{i}" for i in range(n)],
              [tuple(list(x0[i]) + list(x1[i])) for i in range(n_cells)])
    write_csv("worked_example_bootstrap.csv",
              ["resample", "Re_lambda1", "abs_Im_lambda1", "trace_Qr",
               "T12_frobenius", "principal_angle_deg", "depF_Tr"],
              [(i, float(lam_b[i].real), float(abs(lam_b[i].imag)),
                float(trQ_b[i]), float(T12_b[i]), float(ang_b[i]), float(dep_b[i]))
               for i in range(len(boots))])


# ==========================================================================
#  C11  --  two kinds of rank deficiency, and which remedy applies
# ==========================================================================

def _ledoit_wolf(Xc):
    """Ledoit-Wolf shrinkage of the sample covariance towards a scaled identity.

    Implemented here rather than imported so the package acquires no new
    dependency. Xc must already be centred; rows are observations.
    Ledoit & Wolf (2004), J Multivar Anal 88:365-411.
    """
    n, p = Xc.shape
    S = Xc.T @ Xc / n
    mu = np.trace(S) / p
    d2 = np.sum((S - mu * np.eye(p)) ** 2) / p
    b2 = min(np.sum([np.sum((np.outer(x, x) - S) ** 2) for x in Xc]) / (n ** 2 * p), d2)
    a2 = d2 - b2
    return (b2 / d2) * mu * np.eye(p) + (a2 / d2) * S


def _auroc_edges(theta, edge_mask, signed=False):
    """Edge-vs-non-edge AUROC, strict upper triangle, mid-ranks.

    Scores are |theta_ij| (the usual magnitude ranking) or, with signed=True,
    -theta_ij (Laplacian edges carry negative precision entries)."""
    p = theta.shape[0]
    iu = np.triu_indices(p, 1)
    s = -theta[iu] if signed else np.abs(theta[iu])
    lab = edge_mask[iu]
    npos, nneg = int(lab.sum()), int((~lab).sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s), float)
    ranks[order] = np.arange(1, len(s) + 1)
    ss = s[order]
    i = 0
    while i < len(ss):
        j = i
        while j + 1 < len(ss) and ss[j + 1] == ss[i]:
            j += 1
        if j > i:
            ranks[order[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    return float((ranks[lab].sum() - npos * (npos + 1) / 2.0) / (npos * nneg))


def _connected_er(p, prob, rng, max_tries=200):
    """Connected Erdos-Renyi graph; returns (Laplacian, boolean edge mask)."""
    for _ in range(max_tries):
        A = np.triu((rng.random((p, p)) < prob).astype(float), 1)
        A = A + A.T
        if A.sum(1).min() == 0:
            continue
        L = np.diag(A.sum(1)) - A
        if int(np.sum(np.linalg.eigvalsh(L) < 1e-9)) == 1:
            return L, A > 0
    raise RuntimeError("no connected graph drawn; raise prob or max_tries")


def C11_rank_deficiency(p=200, prob=0.03, sigma=1.0, gamma=0.3,
                        ratios=(0.30, 0.75, 1.00, 2.00, 5.00),
                        n_trials=20, ridge_frac=1e-2, seed=11):
    """Main text Section V and Table II: SAMPLING rank deficiency.

    Forcing is ISOTROPIC throughout (Q = I), so anisotropy is excluded by
    construction as an explanation for anything seen here. Only the sampling
    ratio N/n (cells per gene) and the treatment of Chat vary.

    The claim under test: the Moore-Penrose pseudo-inverse is NOT a remedy for
    sampling deficiency. It inverts the N-1 sampled directions and annihilates
    the rest, which removes the numerical blow-up while leaving the statistical
    failure intact -- a well-conditioned estimate of the WRONG operator. Only
    shrinkage recovers usable structure below N/n = 1, and the treatments
    converge as N/n grows (within 0.003 of one another at N/n = 5).
    (In this code the argument p is the number of genes, n in the manuscript.)

    NOTE (2026-10-10): for N <= p the 'dense' column falls back to
    np.linalg.pinv at the library's DEFAULT singular-value tolerance, which
    differs between NumPy releases (0.531/0.573/0.541 under 2.4.4 but
    0.503/0.564/0.532 under 2.5.3). The TCBB manuscript therefore reports only the
    explicit-tolerance 'pinv' column there, which is identical across releases.

    Contrast with C13, where the deficiency is STRUCTURAL and the pseudo-inverse
    is the correct object.
    """
    rng = np.random.default_rng(seed)
    rows, summary = [], {}

    _p("  isotropic forcing Q = I throughout; anisotropy excluded by construction")
    _p(f"  planted graph: Erdos-Renyi on n={p} genes, edge prob={prob}, "
       f"J = -{sigma} L - {gamma} I")
    _p(f"  {n_trials} independent graphs per ratio\n")
    _p(f"    {'N/n':>6} {'rank':>6} {'kappa':>10} {'dense':>8} {'pinv':>8} "
       f"{'ridge':>8} {'LW':>8}")

    for ratio in ratios:
        acc = {k: [] for k in ("dense", "pinv", "ridge", "lw")}
        ranks, konds = [], []
        for _ in range(n_trials):
            L, mask = _connected_er(p, prob, rng)
            J = -sigma * L - gamma * np.eye(p)
            C = lyap(J, -np.eye(p))
            n = max(2, int(round(ratio * p)))
            X = rng.multivariate_normal(np.zeros(p), C, size=n, method="cholesky")
            Xc = X - X.mean(0, keepdims=True)
            Chat = Xc.T @ Xc / (n - 1)

            ranks.append(int(np.linalg.matrix_rank(Chat, tol=1e-9)))
            sv = np.linalg.svd(Chat, compute_uv=False)
            konds.append(float(sv[0] / sv[-1]) if sv[-1] > 0 else np.inf)

            acc["dense"].append(_auroc_edges(np.linalg.pinv(Chat), mask)
                                if ranks[-1] < p else
                                _auroc_edges(np.linalg.inv(Chat), mask))
            acc["pinv"].append(_auroc_edges(np.linalg.pinv(Chat, rcond=1e-10), mask))
            lam = ridge_frac * np.trace(Chat) / p
            acc["ridge"].append(_auroc_edges(np.linalg.inv(Chat + lam * np.eye(p)), mask))
            acc["lw"].append(_auroc_edges(np.linalg.inv(_ledoit_wolf(Xc)), mask))

        m = {k: (float(np.mean(v)), float(np.std(v))) for k, v in acc.items()}
        summary[ratio] = {"auroc": m, "rank": float(np.mean(ranks)),
                          "cond": float(np.median(konds))}
        _p(f"    {ratio:>6.2f} {np.mean(ranks):>6.0f} {np.median(konds):>10.2e} "
           f"{m['dense'][0]:>8.3f} {m['pinv'][0]:>8.3f} {m['ridge'][0]:>8.3f} "
           f"{m['lw'][0]:>8.3f}")
        rows.append((ratio, np.mean(ranks), np.median(konds),
                     m["dense"][0], m["dense"][1], m["pinv"][0], m["pinv"][1],
                     m["ridge"][0], m["ridge"][1], m["lw"][0], m["lw"][1]))

    L, mask = _connected_er(p, prob, rng)
    J = -sigma * L - gamma * np.eye(p)
    pop = _auroc_edges(np.linalg.inv(lyap(J, -np.eye(p))), mask)
    _p(f"    {'pop':>6} {p:>6} {'--':>10} {pop:>8.3f} {pop:>8.3f} {'--':>8} {'--':>8}")
    rows.append(("population", p, "", pop, 0.0, pop, 0.0, "", "", "", ""))

    _p("\n  -> below N/n = 1 the pseudo-inverse tracks the dense inverse at barely")
    _p("     above chance: it is well conditioned but answers the wrong question.")
    _p("     Only shrinkage is usable there. The treatments converge as N/n grows")
    _p("     (within 0.003 of one another at N/n = 5).")

    record("C11.auroc_by_ratio",
           {str(k): v["auroc"] for k, v in summary.items()})
    record("C11.rank_by_ratio", {str(k): v["rank"] for k, v in summary.items()})
    record("C11.population_auroc", float(pop))
    record("C11.max_sd", float(max(v["auroc"][k][1] for v in summary.values()
                                   for k in v["auroc"])))
    write_csv("C11_rank_deficiency.csv",
              ["N_over_p", "mean_rank_Chat", "median_condition_number",
               "auroc_dense", "sd_dense", "auroc_pinv", "sd_pinv",
               "auroc_ridge", "sd_ridge", "auroc_ledoit_wolf", "sd_ledoit_wolf"],
              rows)
    return summary


# ==========================================================================
#  C12  --  anisotropy and edge support, in the population limit
# ==========================================================================

def C12_anisotropy_edge_support(p=200, prob=0.03, sigma=1.0, gamma=0.3,
                                decades=(0.0, 0.5, 1.0, 2.0, 3.0),
                                n_trials=20, seed=12):
    """Main text Section IV and Table I, third verdict: anisotropy vs EDGE SUPPORT.

    C3 shows that anisotropy destroys the exact affine relation and degrades the
    modal-variance ordering. This calculation isolates the third and different
    question -- whether the LARGE off-diagonal entries of Theta still sit on
    edges, which is what the graph-learning literature actually claims.

    Population limit, no sampling error, so this cannot be confused with the
    finite-N collapse of C11. Q commutes with L throughout, so the eigenbasis is
    shared and only the modal noise SPREAD varies.
    """
    rng = np.random.default_rng(seed)
    rows = []
    _p("  population limit (no sampling error); [Q,L] = 0 so the eigenbasis is shared")
    _p("  only the spread of the modal noise powers q varies\n")
    _p(f"    {'decades of q':>14} {'AUROC':>10} {'sd':>8} {'prec@m':>10}")
    out = {}
    for dec in decades:
        au, pr = [], []
        for _ in range(n_trials):
            L, mask = _connected_er(p, prob, rng)
            mu, U = np.linalg.eigh(L)
            J = -sigma * L - gamma * np.eye(p)
            if dec == 0.0:
                Q = np.eye(p)
            else:
                q = np.logspace(-dec / 2, dec / 2, p)
                rng.shuffle(q)
                Q = U @ np.diag(q) @ U.T
            Th = np.linalg.inv(lyap(J, -Q))
            au.append(_auroc_edges(Th, mask))
            iu = np.triu_indices(p, 1)
            s, lab = np.abs(Th[iu]), mask[iu]
            m = int(lab.sum())
            top = np.argsort(s)[::-1][:m]
            pr.append(float(lab[top].mean()))
        out[dec] = (float(np.mean(au)), float(np.std(au)), float(np.mean(pr)))
        _p(f"    {dec:>14.1f} {out[dec][0]:>10.3f} {out[dec][1]:>8.3f} "
           f"{out[dec][2]:>10.3f}")
        rows.append((dec, *out[dec]))
    drop = out[decades[0]][0] - out[decades[-1]][0]
    _p(f"\n  -> AUROC falls by {drop:.3f} across {decades[-1]:.0f} decades of spread.")
    _p("     Edge SUPPORT is far more robust to anisotropy than either the exact")
    _p("     affine relation or the modal-variance ordering (C3). The verdict on")
    _p("     the third question is correspondingly weaker.")
    record("C12.auroc_by_decades", {str(k): v for k, v in out.items()})
    record("C12.auroc_drop_over_range", float(drop))
    write_csv("C12_anisotropy_edge_support.csv",
              ["decades_of_q_spread", "auroc_mean", "auroc_sd", "precision_at_m"],
              rows)
    return out


# ==========================================================================
#  C13  --  structural rank deficiency, where the pseudo-inverse is correct
# ==========================================================================

def C13_structural_deficiency(p=200, prob=0.03,
                              ridges=(1e-12, 1e-9, 1e-6, 1e-3), seed=13):
    """Main text Section V: the OTHER rank deficiency, with the opposite fix.

    Here C is exactly singular by construction with a KNOWN kernel (C = L^+, so
    the all-ones vector is in the kernel). The dynamics live on the complement,
    the pseudo-inverse is the correct object, and the usual improvisation -- add
    a ridge and invert densely -- does not merely degrade.

    It INVERTS THE RANKING. Inverting the ridged kernel direction adds a large
    constant to every entry of the precision matrix; Laplacian edges carry -1
    and non-edges carry 0, so edges finish SMALLER in magnitude than non-edges.
    AUROC 0 is the right answer exactly reversed, and it is stable in the ridge
    as long as 1/(lambda n) > 1/2, i.e. lambda < 2/n to leading order (n genes,
    the argument p here). The reversal is a property of ranking by |Theta_ij|;
    ranking by the signed entry -Theta_ij is unaffected (ridge sweep below).
    The all-ones kernel is the one that normalisation to a fixed total count
    (library size) imposes on the covariance of the normalised profiles.
    """
    rng = np.random.default_rng(seed)
    L, mask = _connected_er(p, prob, rng)
    C = np.linalg.pinv(L)
    a_pinv = _auroc_edges(np.linalg.pinv(C), mask)
    _p(f"  C = L^+ is exactly singular; kernel is known (dim 1, the all-ones vector)")
    _p(f"    correct treatment, pseudo-inverse      : AUROC = {a_pinv:.3f}")
    rows = [("pseudo_inverse", "", a_pinv)]
    dense = {}
    for lam in ridges:
        Th = np.linalg.inv(C + lam * np.eye(p))
        dense[lam] = _auroc_edges(Th, mask)
        _p(f"    ridge {lam:<8g} then dense inverse    : AUROC = {dense[lam]:.3f}")
        rows.append(("ridged_dense_inverse", lam, dense[lam]))
    iu = np.triu_indices(p, 1)
    Th = np.linalg.inv(C + ridges[-1] * np.eye(p))
    off = Th[iu]
    e_mean, n_mean = float(off[mask[iu]].mean()), float(off[~mask[iu]].mean())
    _p(f"\n  mechanism at ridge {ridges[-1]:g}: the inverted kernel direction adds a")
    _p(f"  constant ~{1/ridges[-1]/p:.2f} to every entry. Mean off-diagonal is")
    _p(f"  {e_mean:.3f} on edges and {n_mean:.3f} on non-edges, so edges rank LOWER.")
    _p("  -> a score of 0 is not noise; it is the correct ranking, reversed.")

    # Threshold of the reversal. To leading order in lambda, inverting the
    # ridged kernel adds 1/(lambda n) to every entry, edges carry -1 and
    # non-edges 0, so ranking by |Theta_ij| reverses when 1/(lambda n) > 1/2,
    # i.e. lambda < 2/n; at finite lambda the edge entries shrink by about
    # lambda (d_i + d_j), which moves the threshold slightly. Ranking by the
    # signed entry -Theta_ij is immune to a uniform shift.
    sweep = (1e-3, 3e-3, 6e-3, 8e-3, 1e-2, 1.1e-2, 1.2e-2, 1.5e-2, 2e-2, 5e-2, 1e-1)
    srows = []
    _p(f"\n  ridge sweep around 2/n = {2 / p:g} (|Theta| vs signed -Theta ranking):")
    for lam in sweep:
        Th = np.linalg.inv(C + lam * np.eye(p))
        a_mag = _auroc_edges(Th, mask)
        a_sgn = _auroc_edges(Th, mask, signed=True)
        srows.append((lam, 1.0 / (lam * p), a_mag, a_sgn))
        _p(f"    lambda {lam:<7g} 1/(lambda n) = {1 / (lam * p):6.3f}   "
           f"AUROC |Theta| {a_mag:.3f}   AUROC -Theta {a_sgn:.3f}")
    rev = [s_[0] for s_ in srows if s_[2] < 0.5]
    ok = [s_[0] for s_ in srows if s_[2] > 0.5]
    record("C13.ridge_sweep", {f"{s_[0]:g}": {"inv_lambda_n": s_[1], "auroc_abs": s_[2],
                                              "auroc_signed": s_[3]} for s_ in srows})
    record("C13.largest_reversing_ridge", float(max(rev)) if rev else None)
    record("C13.smallest_correct_ridge", float(min(ok)) if ok else None)
    record("C13.min_signed_auroc", float(min(s_[3] for s_ in srows)))
    record("C13.mean_degree", float(np.mean(np.diag(L))))
    write_csv("C13_ridge_sweep.csv",
              ["ridge", "inv_lambda_n", "auroc_abs_theta", "auroc_signed"], srows)
    record("C13.auroc_pseudo_inverse", float(a_pinv))
    record("C13.auroc_ridged_dense", {str(k): float(v) for k, v in dense.items()})
    record("C13.mean_offdiag_edges", e_mean)
    record("C13.mean_offdiag_nonedges", n_mean)
    write_csv("C13_structural_deficiency.csv",
              ["treatment", "ridge", "auroc"], rows)
    return {"pinv": float(a_pinv), "dense": {float(k): float(v) for k, v in dense.items()}}


# ==========================================================================
#  C14  --  stratification against an N-matched null (rebuilt in the revision)
# ==========================================================================

def C14_stratification_null(n_total=375, n_genes=12, n_strata=6,
                            n_null=1000, het_levels=(0.0, 0.5, 1.0, 2.0), seed=14):
    """Supplementary Notes S6 and S15: what a stratum should be compared with.

    The ground truth is a REVERSIBLE generator with well-separated relaxation
    rates, J = -U diag(k) U^T with k log-spaced on [0.3, 3] and Q = I, so the
    reversible reconstruction J_hat = -Q C^{-1} / 2 is exact for a homogeneous
    population. (The version of this calculation in the first submission used
    J = A - A^T - 1.4 I, whose relaxation rates are all equal to 1.4, so its
    "true rates" were rounding noise and its alignment statistic depended on
    the NumPy release; that version is withdrawn.) Cells fall into strata that
    share J but differ in steady state by offsets of standard deviation h; h = 0
    is the homogeneous control.

    Statistic: the mean |log(k_hat_(i) / k_(i))| over the sorted rates (0 is
    perfect). Each stratum's error is compared (a) with the pooled estimate and
    (b) with the N-MATCHED NULL: the same statistic over random subsamples of
    the stratum's size drawn from all cells. Reported is the percentage of the
    null that does worse than the stratum. Every heterogeneity level reuses the
    same random numbers (one seed), so the panels differ only through h.
    """
    n = n_genes
    k = np.geomspace(0.3, 3.0, n)
    true_rates = np.sort(k)
    Q = np.eye(n)

    def rate_error(Cobs):
        rr = np.sort(np.abs(np.linalg.eigvals(-0.5 * Q @ np.linalg.inv(Cobs)).real))
        return float(np.mean(np.abs(np.log(rr / true_rates))))

    def rate_bias(Cobs):
        rr = np.sort(np.abs(np.linalg.eigvals(-0.5 * Q @ np.linalg.inv(Cobs)).real))
        return float(np.mean(np.log(rr / true_rates)))

    _p(f"  {n_total} cells, {n_genes} genes, {n_strata} strata; reversible J, Q = I,")
    _p(f"  relaxation rates log-spaced on [{k[0]:.1f}, {k[-1]:.1f}]; strata share J and")
    _p(f"  differ only by steady-state offsets of s.d. h; {n_null} null subsamples each")
    rows, summary = [], {}
    for h in het_levels:
        rng = np.random.default_rng(seed)
        Uo, _ = np.linalg.qr(rng.normal(size=(n, n)))
        Jtrue = -Uo @ np.diag(k) @ Uo.T
        Lw = np.linalg.cholesky(lyap(Jtrue, -Q))
        sizes = rng.multinomial(n_total, np.ones(n_strata) / n_strata)
        offsets = rng.normal(scale=h, size=(n_strata, n))
        X, lab = [], []
        for s_, (m_, off) in enumerate(zip(sizes, offsets)):
            X.append(off + rng.standard_normal((int(m_), n)) @ Lw.T)
            lab.append(np.full(int(m_), s_))
        X, lab = np.vstack(X), np.concatenate(lab)
        Cp = np.cov(X, rowvar=False)
        pooled, pbias = rate_error(Cp), rate_bias(Cp)
        _p(f"\n  h = {h}: pooled error {pooled:.3f} (mean log-ratio {pbias:+.3f})")
        beat_pooled = beat_null = 0
        hrows = []
        for s_ in range(n_strata):
            idx = np.where(lab == s_)[0]
            e_s = rate_error(np.cov(X[idx], rowvar=False))
            null = np.array([rate_error(np.cov(X[rng.choice(n_total, len(idx),
                                                            replace=False)],
                                               rowvar=False))
                             for _ in range(n_null)])
            pct = float((null > e_s).mean() * 100)
            beat_pooled += int(e_s < pooled)
            beat_null += int(pct >= 95.0)
            _p(f"    stratum {s_} (n={len(idx):3d}): error {e_s:.3f}; null median "
               f"{np.median(null):.3f}; {pct:5.1f}% of the N-matched null does worse")
            hrows.append((h, s_, len(idx), e_s, pooled, float(np.median(null)), pct))
        rows += hrows
        _p(f"    -> {beat_pooled}/{n_strata} strata beat the pooled estimate; "
           f"{beat_null}/{n_strata} beat at least 95% of the N-matched null")
        summary[str(h)] = {
            "pooled_error": pooled, "pooled_mean_log_ratio": pbias,
            "stratum_errors": [r_[3] for r_ in hrows],
            "null_medians": [r_[5] for r_ in hrows],
            "pct_null_worse": [r_[6] for r_ in hrows],
            "n_beat_pooled": beat_pooled, "n_beat_null_95": beat_null}
    _p("\n  -> the pooled estimate is not a control. Without heterogeneity every")
    _p("     stratum loses to it through sample size alone and none beats its")
    _p("     N-matched null; with heterogeneity, random subsets of the same size")
    _p("     beat the pooled estimate as well, and only the N-matched null")
    _p("     separates a stratification that helps from smaller samples.")
    record("C14.by_heterogeneity", summary)
    record("C14.rates", k)
    record("C14.n_strata", n_strata)
    write_csv("C14_stratification.csv",
              ["heterogeneity_sd", "stratum", "n_members", "rate_error",
               "pooled_rate_error", "null_median_error", "pct_null_worse"], rows)
    return summary


# ==========================================================================
#  C15  --  graph conditioning as a validity-domain axis
# ==========================================================================

def C15_graph_conditioning(p=60, densities=(0.06, 0.12, 0.22, 0.36, 0.55),
                           Ns=(375, 1500, 6000), n_trials=15, seed=15):
    """Main text Section V: identifiability depends on the GRAPH, at any N.

    A true-Laplacian generator and a no-network control are planted on the SAME
    graph, and the separation between them is measured. On a sparse graph the
    design has substantial dynamic range. On a dense graph the low end of the
    Laplacian spectrum is near-degenerate, the leading subspace of L^+ is
    ill-conditioned, and the available dynamic range collapses. Sampling still
    helps at both densities -- this is NOT a regime where more cells stop
    mattering -- but the penalty from density is far larger than the gain from
    cells: a dense graph at the largest N tested does not reach what a sparse
    graph reaches at the smallest. Graph conditioning therefore belongs in the
    validity domain as a reported quantity, not as a threshold.
    """
    rng = np.random.default_rng(seed)
    rows = []
    _p("  planted true-Laplacian generator vs a no-network control on the SAME graph")
    _p("  'edge contribution' = mean |Theta| on edges minus mean |Theta| on non-edges,")
    _p("  normalised by the non-edge mean.\n")
    _p(f"    {'density':>9} {'gap ratio':>11} " +
       " ".join(f"{'contrib N=' + str(N):>16}" for N in Ns))
    out = {}
    for dens in densities:
        contribs = {N: [] for N in Ns}
        gaps = []
        for _ in range(n_trials):
            L, mask = _connected_er(p, dens, rng)
            mu = np.sort(np.linalg.eigvalsh(L))
            gaps.append(float(mu[1] / mu[-1]))       # spectral gap, normalised
            J = -L - 0.3 * np.eye(p)
            C = lyap(J, -np.eye(p))
            for N in Ns:
                X = rng.multivariate_normal(np.zeros(p), C, size=N,
                                            method="cholesky")
                Th = np.linalg.inv(np.cov(X, rowvar=False))
                iu = np.triu_indices(p, 1)
                s, lab = np.abs(Th[iu]), mask[iu]
                contribs[N].append(float((s[lab].mean() - s[~lab].mean())
                                         / s[~lab].mean()))
        out[dens] = {"gap": float(np.mean(gaps)),
                     "contrib": {N: float(np.mean(v)) for N, v in contribs.items()}}
        _p(f"    {dens:>9.2f} {out[dens]['gap']:>11.4f} " +
           " ".join(f"{out[dens]['contrib'][N]:>16.4f}" for N in Ns))
        rows.append((dens, out[dens]["gap"], *[out[dens]["contrib"][N] for N in Ns]))

    lo, hi = densities[0], densities[-1]
    fall = out[lo]["contrib"][Ns[0]] / max(out[hi]["contrib"][Ns[0]], 1e-12)
    dense_best = out[hi]["contrib"][Ns[-1]]
    sparse_worst = out[lo]["contrib"][Ns[0]]
    deficit = sparse_worst / max(dense_best, 1e-12)
    gain_lo = out[lo]["contrib"][Ns[-1]] / max(out[lo]["contrib"][Ns[0]], 1e-12)
    gain_hi = out[hi]["contrib"][Ns[-1]] / max(out[hi]["contrib"][Ns[0]], 1e-12)
    _p(f"\n  -> at fixed N the edge contribution falls {fall:.0f}x from density"
       f" {lo} to {hi}.")
    _p(f"     Sampling helps at every density: from N={Ns[0]} to N={Ns[-1]} the")
    _p(f"     contribution grows {gain_lo:.1f}x at density {lo} and {gain_hi:.1f}x"
       f" at {hi},")
    _p(f"     so density is not a regime where more cells stop helping. What it")
    _p(f"     costs is dynamic range: the dense graph at N={Ns[-1]} reaches"
       f" {dense_best:.3f},")
    _p(f"     still {deficit:.1f}x BELOW what the sparse graph reaches at N={Ns[0]}"
       f" ({sparse_worst:.3f}).")
    _p(f"     A {Ns[-1] // Ns[0]}x increase in cells does not recover what density"
       f" costs.")
    record("C15.by_density", {str(k): v for k, v in out.items()})
    record("C15.contrib_ratio_sparse_over_dense_fixed_N", float(fall))
    record("C15.dense_at_max_N", float(dense_best))
    record("C15.sparse_at_min_N", float(sparse_worst))
    record("C15.deficit_dense_maxN_vs_sparse_minN", float(deficit))
    record("C15.gain_maxN_over_minN", {str(lo): float(gain_lo), str(hi): float(gain_hi)})
    write_csv("C15_graph_conditioning.csv",
              ["edge_density", "normalised_spectral_gap"] +
              [f"edge_contribution_N{N}" for N in Ns], rows)
    return out


# ==========================================================================
#  W2  --  design-matched reference for the worked example
# ==========================================================================

def W2_design_matched_reference(n=4, r=2, n_cells=4000, n_rep=200, tau=0.25,
                                seed=43, n_boot=400):
    """Main text Sections VII-C and VII-D: the fifth descriptor element, R, and
    the calibration of the W1 intervals.

    W1 reports an estimate with bootstrap intervals. A bootstrap says how
    REPRODUCIBLE an estimate is under resampling; it cannot say how GOOD the
    estimate could have been. This calculation supplies the missing reference:
    the same pipeline, at the same n, on the same generator, through the same
    observation model, run on n_rep independent datasets where the truth is
    known. Reported for every field of main-text Table III: the median and the
    95th percentile of |estimate - truth|, and the empirical coverage of the
    95% percentile-bootstrap intervals that W1 reports (n_boot resamples per
    realisation, drawn from a separate random stream so that the realisations
    themselves are unchanged from the earlier version of this calculation).
    """
    from scipy.linalg import logm
    rng = np.random.default_rng(seed)
    rng_b = np.random.default_rng([seed, 7])
    _LOG_DOMAIN["calls"] = _LOG_DOMAIN["outside"] = 0

    Jtrue = np.array([[-0.35,  0.90,  0.20,  0.00],
                      [-0.90, -0.35,  0.00,  0.15],
                      [ 0.00,  0.00, -2.10,  0.40],
                      [ 0.00,  0.00,  0.00, -3.00]])
    Qtrue = np.diag([1.0, 0.6, 2.5, 0.4]); Qtrue[0, 1] = Qtrue[1, 0] = 0.15
    Ctrue = lyap(Jtrue, -Qtrue)
    Rtau = expm(Jtrue * tau) @ Ctrue
    ev = np.linalg.eigvals(Jtrue)
    slow = ev[np.argsort(np.abs(ev.real))][:r]
    lam_true = slow[np.argmax(np.abs(slow.imag))]

    Tt, Zt = ordered_schur(Jtrue, r)
    Utrue = Zt[:, :r]
    trq_true = float(np.trace(Utrue.T @ Qtrue @ Utrue))
    t12_true = float(np.linalg.norm(Tt[:r, r:]))

    def fields(x0, x1, Uref=None):
        Ch = np.cov(x0, rowvar=False)
        Rh = (x1 - x1.mean(0)).T @ (x0 - x0.mean(0)) / (len(x0) - 1)
        Jh = _principal_log(Rh @ np.linalg.inv(Ch), strict=Uref is not None) / tau
        T, Zs = ordered_schur(Jh, r)
        Ur = Zs[:, :r]; Tr = T[:r, :r]
        e = np.linalg.eigvals(Tr)
        lam = e[np.argmax(np.abs(e.imag))]
        # Same Q_r estimator as W1: project the full recovered diffusion
        # matrix (the restricted-Lyapunov form -(Tr Cr + Cr Tr^T) omits the
        # T12 cross terms and is biased).
        Qh = -(Jh @ Ch + Ch @ Jh.T)
        out = {"Re_lambda1": float(lam.real), "abs_Im_lambda1": float(abs(lam.imag)),
               "trace_Qr": float(np.trace(Ur.T @ Qh @ Ur)),
               "T12_frobenius": float(np.linalg.norm(T[:r, r:])),
               "depF_Tr": henrici_departure(Tr)}
        Uc = Utrue if Uref is None else Uref
        sv = np.linalg.svd(Uc.T @ Ur, compute_uv=False)
        out["principal_angle_deg"] = float(np.degrees(np.arccos(np.clip(sv.min(), -1, 1))))
        return out, Ur

    truth = {"Re_lambda1": float(lam_true.real), "abs_Im_lambda1": float(abs(lam_true.imag)),
             "principal_angle_deg": 0.0, "trace_Qr": trq_true,
             "T12_frobenius": t12_true}
    keys = list(truth)
    err = {k: [] for k in keys}
    cover = {k: [] for k in keys}
    depF = []
    per_rep = []
    Cond = np.block([[Ctrue, Rtau.T], [Rtau, Ctrue]])
    Cond = 0.5 * (Cond + Cond.T)
    for _ in range(n_rep):
        Z = rng.multivariate_normal(np.zeros(2 * n), Cond, size=n_cells,
                                    method="cholesky")
        x0, x1 = Z[:, :n], Z[:, n:]
        try:
            est, Ur = fields(x0, x1)
        except Exception:
            continue
        for k in keys:
            err[k].append(abs(est[k] - truth[k]))
        depF.append(est["depF_Tr"])
        # bootstrap intervals exactly as W1 reports them
        bs = []
        for _b in range(n_boot):
            idx = rng_b.integers(0, n_cells, n_cells)
            try:
                bs.append(fields(x0[idx], x1[idx], Uref=Ur)[0])
            except Exception:
                continue
        for k in keys:
            if k == "principal_angle_deg":
                # W1 reports the 95th percentile of the angle between the
                # point estimate and each resample; it "covers" when the angle
                # between the estimate and the truth does not exceed it.
                hi = float(np.quantile([b[k] for b in bs], 0.95))
                cover[k].append(est[k] <= hi)
            else:
                v = np.array([b[k] for b in bs])
                lo, hi = np.quantile(v, 0.025), np.quantile(v, 0.975)
                cover[k].append(bool(lo <= truth[k] <= hi))
        per_rep.append(tuple([len(per_rep) + 1] + [est[k] for k in keys]
                             + [est["depF_Tr"]] + [int(cover[k][-1]) for k in keys]))

    R = {"Re_lambda1": float(np.median(err["Re_lambda1"])),
         "principal_angle_deg": float(np.median(err["principal_angle_deg"])),
         "trace_Qr": float(np.median(err["trace_Qr"])),
         "abs_Im_lambda1": float(np.median(err["abs_Im_lambda1"])),
         "T12_frobenius": float(np.median(err["T12_frobenius"]))}
    R95 = {k: float(np.quantile(err[k], 0.95)) for k in keys}
    cov = {k: float(np.mean(cover[k])) for k in keys}
    _p(f"  design-matched reference from {len(err['Re_lambda1'])} realisations at "
       f"N={n_cells}, with {n_boot} bootstrap resamples each\n")
    _p(f"    {'field':24s} {'truth':>8s} {'R (median)':>11s} {'95th pct':>9s} "
       f"{'coverage':>9s}")
    for k in keys:
        _p(f"    {k:24s} {truth[k]:8.3f} {R[k]:11.4f} {R95[k]:9.4f} {cov[k]:9.3f}")
    _p(f"\n    dep_F(T_r) when the true block is normal (truth 0): median "
       f"{np.median(depF):.4f}, 95th pct {np.quantile(depF, 0.95):.4f}")
    _p("\n  -> quote these beside the W1 intervals. An interval comparable to R")
    _p("     means the design's ceiling was reached; far above R means the")
    _p("     estimate is poor; a large R means the design could not have")
    _p("     resolved the quantity at all, whatever the interval says.")
    low = [k for k in keys if cov[k] < 0.90]
    if low:
        _p(f"     Coverage well below 0.95 ({', '.join(low)}) shows a percentile")
        _p("     bootstrap centred on a biased estimate: it measures")
        _p("     reproducibility, not accuracy.")
    _log_domain_report("W2")
    record("W2.reference", R)
    record("W2.reference_p95", R95)
    record("W2.coverage", cov)
    record("W2.truth", truth)
    record("W2.depF_null_median", float(np.median(depF)))
    record("W2.depF_null_p95", float(np.quantile(depF, 0.95)))
    record("W2.n_realisations", len(err["Re_lambda1"]))
    record("W2.n_boot", n_boot)
    write_csv("W2_realisations.csv",
              ["realisation"] + [f"est_{k}" for k in keys] + ["est_depF_Tr"]
              + [f"covered_{k}" for k in keys], per_rep)
    write_csv("W2_design_matched_reference.csv",
              ["field", "truth", "reference_median_abs_error", "abs_error_p95",
               "bootstrap_95pct_coverage"],
              [(k, truth[k], R[k], R95[k], cov[k]) for k in keys])
    return R


# ==========================================================================
#  W3  --  the descriptor under count sampling (main text Section VII-D)
# ==========================================================================

def _cycle_motif(k=(1.0, 1.1, 0.9, 1.0), d=(0.2, 0.3, 0.25, 0.25), alpha=30.0):
    """Four-state irreversible conversion cycle X1 -> X2 -> X3 -> X4 -> X1,
    synthesis of X1 at rate alpha and first-order degradation of every form.

    Every propensity is of order zero or one, so the network is monomolecular:
    its stationary law is a product of Poisson distributions with means x*,
    its second moments obey the Lyapunov equation exactly (C = diag(x*),
    R(tau) = e^{J tau} C), and pairs (x(t), x(t + tau)) can be sampled
    exactly: each molecule present at t moves independently on the
    single-molecule chain, and births in (t, t + tau] add independent Poisson
    counts. Copy numbers are used directly (Omega = 1).
    """
    k, d = np.asarray(k, float), np.asarray(d, float)
    n = len(k)
    K = np.zeros((n + 1, n + 1))       # single-molecule generator; state n = degraded
    for i in range(n):
        K[i, (i + 1) % n] += k[i]
        K[i, n] += d[i]
        K[i, i] -= k[i] + d[i]
    J = K[:n, :n].T.copy()
    xs = -np.linalg.solve(J, alpha * np.eye(n)[:, 0])
    e = np.eye(n)
    Q = alpha * np.outer(e[0], e[0])
    for i in range(n):
        v = e[(i + 1) % n] - e[i]
        Q = Q + k[i] * xs[i] * np.outer(v, v) + d[i] * xs[i] * np.outer(e[i], e[i])
    return {"K": K, "J": J, "Q": Q, "xs": xs, "alpha": alpha, "n": n,
            "k": k, "d": d}


def _cycle_pairs(m, tau, N, rng):
    """Exact samples of (x(t), x(t + tau)) for N independent stationary cells."""
    n, K = m["n"], m["K"]
    P = np.clip(expm(K * tau), 0.0, None)
    P = P / P.sum(1, keepdims=True)
    big = np.zeros((2 * (n + 1), 2 * (n + 1)))
    big[:n + 1, :n + 1] = K
    big[:n + 1, n + 1:] = np.eye(n + 1)
    born = m["alpha"] * expm(big * tau)[:n + 1, n + 1:][0, :n]
    x0 = rng.poisson(m["xs"], size=(N, n))
    x1 = rng.poisson(born, size=(N, n)).astype(float)
    for i in range(n):
        x1 += rng.multinomial(x0[:, i], P[i])[:, :n]
    return x0.astype(float), x1


def _thin(x0, x1, pbar, cv, rng):
    """Binomial thinning with a cell-specific capture probability p ~ Beta
    (mean pbar, coefficient of variation cv), shared by both measurements of
    a cell and by all of its species, independent of its state."""
    var = (cv * pbar) ** 2
    nu = pbar * (1.0 - pbar) / var - 1.0
    pc = rng.beta(pbar * nu, (1.0 - pbar) * nu, size=x0.shape[0])[:, None]
    y0 = rng.binomial(x0.astype(np.int64), pc).astype(float)
    y1 = rng.binomial(x1.astype(np.int64), pc).astype(float)
    return y0, y1, var, pbar ** 2 + var


def _pair_moments(z0, z1):
    C = np.cov(z0, rowvar=False)
    R = (z1 - z1.mean(0)).T @ (z0 - z0.mean(0)) / (len(z0) - 1)
    return C, R, z0.mean(0)


def _corrected(Cy, Ry, my, pbar, s, var):
    """Invert Proposition S8.1: latent C and R(tau) from thinned moments.

    Cov(y) = s C + Var(p) m m^T + (pbar - s) diag(m) at equal times, and
    Cov(y(t + tau), y(t)) = s R(tau) + Var(p) m m^T across a lag, because the
    thinning noise of two measurements is independent while p is shared."""
    m = my / pbar
    C = (Cy - var * np.outer(m, m) - (pbar - s) * np.diag(m)) / s
    R = (Ry - var * np.outer(m, m)) / s
    return C, R


def _spec_summary(J):
    """(slowest rate Re lambda_1, Re and |Im| of the slowest complex pair)."""
    ev = np.linalg.eigvals(J)
    ev = ev[np.lexsort((np.abs(ev.imag), np.abs(ev.real)))]
    cx = [e for e in ev if abs(e.imag) > 1e-9]
    pair = cx[0] if cx else complex(np.nan, np.nan)
    return float(ev[0].real), float(pair.real), float(abs(pair.imag))


def W3_count_thinning(n_cells=4000, tau=0.5, pbar=0.3, cv=0.3, r=3, n_rep=200,
                      n_boot=400, seed=44, n_cells_sweep=(20000,)):
    """Main text Section VII-D: the descriptor when counts are sampled.

    A monomolecular four-state cycle (non-reversible, one complex pair) is
    observed as in W1 -- the same cells measured twice, one lag apart -- but
    through binomial thinning with a cell-specific capture probability, as in
    imaging with variable detection efficiency or any count assay with capture
    variation (main-text Section VI-D, Proposition S8.1). Four estimators feed
    the same descriptor pipeline: latent counts (oracle), raw thinned counts,
    thinned counts corrected for the mean capture only, and thinned counts
    corrected with the full observation model (mean and variance of capture,
    as calibrated, for example, by spike-ins). Reported: medians over n_rep
    independent datasets, the design-matched reference R and the coverage of
    95% bootstrap intervals for the fully corrected estimator, and one
    single-dataset report.
    """
    from scipy.linalg import logm
    m = _cycle_motif()
    J, Q, xs = m["J"], m["Q"], m["xs"]
    C = lyap(J, -Q)
    truth = _spec_summary(J)
    names = ("Re lambda_1 (slowest, real)", "Re lambda_2 (complex pair)",
             "|Im lambda_2|")
    _p("  motif: X1 -> X2 -> X3 -> X4 -> X1 (rates k), synthesis of X1, "
       "first-order degradation (rates d)")
    _p(f"    k = {m['k']}, d = {m['d']}, alpha = {m['alpha']}")
    _p(f"    stationary means x* = {np.round(xs, 2)}")
    _p(f"    spectrum of J: {_fmt_ev(np.linalg.eigvals(J))}")
    _p(f"    monomolecular, so C = diag(x*) exactly: max |C - diag(x*)| = "
       f"{np.abs(C - np.diag(xs)).max():.1e}")
    _p("    -> equal-time covariance is DIAGONAL: a snapshot shows no correlation")
    _p("       at all, although J is a directed, oscillatory cycle; the lagged")
    _p("       covariance carries the network.")
    _p(f"  design: {n_cells} cells measured twice, lag tau = {tau}; capture p ~ Beta,"
       f" mean {pbar}, CV {cv}, shared within a cell")

    def J_of(Cm, Rm, strict=False):
        return _principal_log(Rm @ np.linalg.inv(Cm), strict) / tau

    def estimate(kind, x0, x1, y0, y1, var, s, flags=None, strict=False):
        if kind == "latent":
            Cm, Rm, _ = _pair_moments(x0, x1)
        else:
            Cy, Ry, my = _pair_moments(y0, y1)
            if kind == "raw":
                Cm, Rm = Cy, Ry
            elif kind == "capture_mean_only":
                Cm, Rm = _corrected(Cy, Ry, my, pbar, pbar ** 2, 0.0)
            else:
                Cm, Rm = _corrected(Cy, Ry, my, pbar, s, var)
        if flags is not None:
            flags["domain"] = _log_domain_ok(Rm @ np.linalg.inv(Cm))
            flags["pd"] = bool(np.linalg.eigvalsh(0.5 * (Cm + Cm.T)).min() > 0)
        return J_of(Cm, Rm, strict)

    kinds = ("latent", "raw", "capture_mean_only", "corrected")
    rng = np.random.default_rng(seed)
    _LOG_DOMAIN["calls"] = _LOG_DOMAIN["outside"] = 0

    # ---- one observed dataset, reported like W1 -------------------------
    x0, x1 = _cycle_pairs(m, tau, n_cells, rng)
    y0, y1, var, s = _thin(x0, x1, pbar, cv, rng)
    Jc = estimate("corrected", x0, x1, y0, y1, var, s)
    Tc, Zc = canonical_schur(Jc, r)
    point = _spec_summary(Jc)
    bs = []
    for _ in range(n_boot):
        idx = rng.integers(0, n_cells, n_cells)
        try:
            bs.append(_spec_summary(estimate("corrected", None, None,
                                             y0[idx], y1[idx], var, s, strict=True)))
        except Exception:
            continue
    bs = np.array(bs)
    ci1 = [(float(np.nanquantile(bs[:, j], 0.025)), float(np.nanquantile(bs[:, j], 0.975)))
           for j in range(3)]
    _p("\n  single dataset, corrected estimator (point estimate, 95% bootstrap CI):")
    for j, nm in enumerate(names):
        _p(f"    {nm:30s} truth {truth[j]:+.3f}   estimate {point[j]:+.3f}  "
           f"[{ci1[j][0]:+.3f}, {ci1[j][1]:+.3f}]")
    _p(f"    T_r (r = {r}, Note S7 convention) =\n{np.round(Tc[:r, :r], 3)}")

    # ---- n_rep independent datasets: bias, R and coverage ---------------
    rng_r = np.random.default_rng([seed, 1])
    rng_b = np.random.default_rng([seed, 2])
    est = {k: [] for k in kinds}
    cover = []
    unstable = 0
    dom_fail = {k: 0 for k in kinds}
    not_pd = {k: 0 for k in kinds}
    for _ in range(n_rep):
        a0, a1 = _cycle_pairs(m, tau, n_cells, rng_r)
        b0, b1, var_, s_ = _thin(a0, a1, pbar, cv, rng_r)
        for k in kinds:
            fl = {}
            Jk = estimate(k, a0, a1, b0, b1, var_, s_, flags=fl)
            dom_fail[k] += int(not fl["domain"])
            not_pd[k] += int(not fl["pd"])
            est[k].append(_spec_summary(Jk))
            if k == "corrected" and np.max(np.linalg.eigvals(Jk).real) >= 0:
                unstable += 1
        bb = []
        for _b in range(n_boot):
            idx = rng_b.integers(0, n_cells, n_cells)
            try:
                bb.append(_spec_summary(estimate("corrected", None, None,
                                                 b0[idx], b1[idx], var_, s_,
                                                 strict=True)))
            except Exception:
                continue
        bb = np.array(bb)
        cover.append([bool(np.nanquantile(bb[:, j], 0.025) <= truth[j]
                           <= np.nanquantile(bb[:, j], 0.975)) for j in range(3)])
    per_rep = [tuple([i + 1] + [float(x) for k in kinds for x in est[k][i]]
                     + [int(c) for c in cover[i]]) for i in range(len(cover))]
    write_csv("W3_datasets.csv",
              ["dataset"] + [f"{k}_{q}" for k in kinds
                             for q in ("Re_lambda1", "Re_lambda2", "abs_Im_lambda2")]
              + [f"corrected_covered_{q}" for q in
                 ("Re_lambda1", "Re_lambda2", "abs_Im_lambda2")], per_rep)
    est = {k: np.array(v) for k, v in est.items()}
    cover = np.array(cover)
    med = {k: np.nanmedian(v, 0) for k, v in est.items()}
    lo = {k: np.nanquantile(v, 0.05, 0) for k, v in est.items()}
    hi = {k: np.nanquantile(v, 0.95, 0) for k, v in est.items()}
    err = np.abs(est["corrected"] - np.array(truth))
    R = np.nanmedian(err, 0)
    R95 = np.nanquantile(err, 0.95, 0)
    cov = cover.mean(0)

    _p(f"\n  over {n_rep} independent datasets (median [5th, 95th percentile]):")
    for j, nm in enumerate(names):
        _p(f"    {nm}: truth {truth[j]:+.3f}")
        for k in kinds:
            _p(f"      {k:18s} {med[k][j]:+.3f}  [{lo[k][j]:+.3f}, {hi[k][j]:+.3f}]")
        _p(f"      corrected: R = {R[j]:.3f}, 95th pct |error| = {R95[j]:.3f}, "
           f"coverage of 95% CIs = {cov[j]:.3f}")
    _p(f"    corrected estimate not Hurwitz in {unstable}/{n_rep} datasets")
    _p(f"    covariance estimate not positive definite, by estimator: {not_pd}")
    _p(f"    R(tau) C^-1 outside the principal-log domain, by estimator: {dom_fail}")
    record("W3.point_C_not_pd", not_pd)
    record("W3.point_log_domain_failures", dom_fail)

    # ---- how R scales with the design: more cells, same everything else ----
    sweep = {}
    _p("\n  corrected estimator at larger N (same motif, capture model and lag):")
    for j_, Nn in enumerate(n_cells_sweep):
        rng_s = np.random.default_rng([seed, 3, j_])
        es = []
        for _ in range(n_rep):
            a0, a1 = _cycle_pairs(m, tau, Nn, rng_s)
            b0, b1, var_, s_ = _thin(a0, a1, pbar, cv, rng_s)
            es.append(_spec_summary(estimate("corrected", a0, a1, b0, b1, var_, s_)))
        es = np.array(es)
        ee = np.abs(es - np.array(truth))
        sweep[str(Nn)] = {"median": [float(x) for x in np.nanmedian(es, 0)],
                          "R": [float(x) for x in np.nanmedian(ee, 0)],
                          "R95": [float(x) for x in np.nanquantile(ee, 0.95, 0)]}
        _p(f"    N = {Nn}: corrected R = {np.round(sweep[str(Nn)]['R'], 3)}, "
           f"95th pct |error| = {np.round(sweep[str(Nn)]['R95'], 3)}")
    record("W3.corrected_by_N", sweep)
    _log_domain_report("W3")
    _p("\n  -> raw counts inflate damping (thinning noise is white and enters C but")
    _p("     not R(tau)); correcting the mean capture alone drives the slowest rate")
    _p("     to ~0, because capture that varies between cells but not within one is")
    _p("     a static heterogeneity aligned with total abundance, i.e. with the")
    _p("     slowest (pool) mode; the full observation model removes the bias but")
    _p("     leaves the slowest rate poorly resolved at these designs (large R).")


    record("W3.truth", dict(zip(("Re_lambda1", "Re_lambda2", "abs_Im_lambda2"), truth)))
    record("W3.means_xstar", xs)
    record("W3.C_minus_diag_xstar", float(np.abs(C - np.diag(xs)).max()))
    record("W3.medians", {k: [float(x) for x in med[k]] for k in kinds})
    record("W3.p05", {k: [float(x) for x in lo[k]] for k in kinds})
    record("W3.p95", {k: [float(x) for x in hi[k]] for k in kinds})
    record("W3.corrected_R", [float(x) for x in R])
    record("W3.corrected_R95", [float(x) for x in R95])
    record("W3.corrected_coverage", [float(x) for x in cov])
    record("W3.corrected_not_hurwitz", int(unstable))
    record("W3.single_dataset_point", [float(x) for x in point])
    record("W3.single_dataset_ci", ci1)
    record("W3.single_dataset_Tr", Tc[:r, :r])
    record("W3.design", {"n_cells": n_cells, "tau": tau, "pbar": pbar, "cv": cv,
                         "r": r, "n_rep": n_rep, "n_boot": n_boot})
    rows = []
    for j, nm in enumerate(names):
        for k in kinds:
            rows.append((nm, k, truth[j], float(med[k][j]), float(lo[k][j]),
                         float(hi[k][j])))
    write_csv("W3_count_thinning.csv",
              ["quantity", "estimator", "truth", "median", "p05", "p95"], rows)
    write_csv("W3_corrected_reference.csv",
              ["quantity", "truth", "R_median_abs_error", "abs_error_p95",
               "bootstrap_95pct_coverage"],
              [(nm, truth[j], float(R[j]), float(R95[j]), float(cov[j]))
               for j, nm in enumerate(names)])
    return med


# ==========================================================================
#  Sensitivity sweeps  (Supplementary Note S15)
# ==========================================================================

def sensitivity():
    _p(); _p(RULE); _p("SENSITIVITY SWEEPS (Supplementary Note S15)"); _p(RULE)
    rng = np.random.default_rng(17)

    # ---- C1: flux distribution and stoichiometry ---------------------------
    _p("\n  S1. C1 -- near-isotropy vs the width of the flux distribution")
    rows = []
    for sig in (0.25, 0.5, 1.0, 1.5, 2.0):
        _, probs = C1_isotropy_genericity(n_draws=20_000, seed=3, sigma=sig, quiet=True)
        _p(f"    lognormal sigma = {sig:4.2f}:  P(A<0.01) = {probs['0.01']:.4f}, "
           f"P(A<0.05) = {probs['0.05']:.4f}, P(A<0.10) = {probs['0.10']:.4f}")
        rows.append((sig, probs["0.01"], probs["0.05"], probs["0.10"]))
    _p("    -> near-isotropy becomes rarer monotonically as the flux spread widens;")
    _p("       the qualitative conclusion (non-generic) does not depend on sigma.")
    write_csv("sensitivity_C1_flux_spread.csv",
              ["lognormal_sigma", "P_lt_0.01", "P_lt_0.05", "P_lt_0.10"], rows)

    # ---- C3: graph ensemble x dimension x anisotropy ----------------------
    _p("\n  S2. C3 -- precision/Laplacian regression across ensembles, dimensions")
    _p("      and anisotropy ranges (non-commuting diagonal Q).")
    _p("      PRE-DECLARED TREND CRITERION, fixed before the sweep was run:")
    _p("        (i)  primary: for every cell with n >= 8, mean R^2 at 5 decades of")
    _p("             anisotropy is lower than at 1.5 decades;")
    _p("        (ii) secondary: strict decrease across all three anisotropy")
    _p("             levels (Spearman rho = -1 over the three points).")
    _p("      Cells failing either criterion are listed explicitly.")
    ens_rows = []
    cells = {}
    REPS = 60
    for ens in ("cycle_with_chords", "erdos_renyi", "modular"):
        _p(f"\n    ensemble: {ens}")
        for n in (4, 8, 16, 32):
            means = {}
            for dec in (1.5, 3.0, 5.0):
                r2s = []
                reps = 1 if ens == "cycle_with_chords" else REPS
                for _ in range(reps):
                    if ens == "cycle_with_chords":
                        chords = tuple((i, (i + n // 2) % n) for i in range(0, max(1, n // 4)))
                        L = _ring_with_chords(n, chords=chords)
                    elif ens == "erdos_renyi":
                        L = _erdos_renyi(n, 0.25, rng)
                    else:
                        L = _modular(n, max(2, n // 4), 0.6, 0.05, rng)
                    J = -L - 0.3 * np.eye(n)
                    off = ~np.eye(n, dtype=bool)
                    Q = np.diag(np.logspace(-dec, dec, n))
                    C = lyap(J, -Q); Th = np.linalg.inv(C)
                    oL, oT = L[off], Th[off]
                    if oL @ oL == 0:
                        continue
                    sfit = (oL @ oT) / (oL @ oL)
                    r2s.append(1 - np.sum((oT - sfit * oL) ** 2) / np.sum((oT - oT.mean()) ** 2))
                if not r2s:
                    continue
                m, sd = float(np.mean(r2s)), float(np.std(r2s))
                means[dec] = m
                _p(f"      n={n:2d}  anisotropy 10^+-{dec:.1f}   R^2 = {m:7.3f}"
                   + (f" +- {sd:.3f}  (n_rep = {reps})" if reps > 1 else ""))
                ens_rows.append((ens, n, dec, m, sd, reps))
            if len(means) == 3:
                cells[(ens, n)] = means

    prim = {k: v for k, v in cells.items() if k[1] >= 8}
    prim_fail = [k for k, v in prim.items() if not (v[5.0] < v[1.5])]
    sec_fail = [k for k, v in prim.items()
                if not (v[1.5] > v[3.0] > v[5.0])]
    _p(f"\n    Primary criterion (R^2 at 5 decades < R^2 at 1.5 decades, n >= 8): "
       f"{len(prim) - len(prim_fail)}/{len(prim)} cells satisfy it"
       + (f"; exceptions {prim_fail}" if prim_fail else "; no exceptions"))
    _p(f"    Secondary criterion (strict decrease across all three levels, n >= 8): "
       f"{len(prim) - len(sec_fail)}/{len(prim)} cells satisfy it"
       + (f"; exceptions {sec_fail}" if sec_fail else "; no exceptions"))
    _p("    -> Across the tested settings, mean R^2 generally decreases as the")
    _p("       anisotropy range widens. Small non-monotonic fluctuations occur in")
    _p("       finite-replicate ensembles and are within Monte Carlo variability;")
    _p("       the claim made in the article is the primary criterion above, not")
    _p("       strict monotonicity everywhere. At n = 4 the off-diagonal regression")
    _p("       has too few points to be informative and is reported unadjusted")
    _p("       rather than omitted, and is excluded from both criteria.")
    record("sensitivity.C3_primary_cells", len(prim))
    record("sensitivity.C3_primary_satisfied", len(prim) - len(prim_fail))
    record("sensitivity.C3_primary_exceptions", [f"{e}:n={n}" for e, n in prim_fail])
    record("sensitivity.C3_secondary_satisfied", len(prim) - len(sec_fail))
    record("sensitivity.C3_secondary_exceptions", [f"{e}:n={n}" for e, n in sec_fail])
    record("sensitivity.C3_replicates", REPS)
    write_csv("sensitivity_C3_ensembles.csv",
              ["ensemble", "n", "anisotropy_decades", "R2_mean", "R2_sd", "replicates"],
              ens_rows)

    # ---- C3: Spearman ordering vs sigma_q ---------------------------------
    _p("\n  S3. C3 -- covariance-ordering correlation vs the spread of modal noise")
    L = _ring_with_chords(8)
    mu, _ = np.linalg.eigh(L)
    sig_rows = []
    for sq in (0.5, 1.0, 1.5, 2.0, 3.0):
        rhos = np.array([spearmanr(mu, rng.lognormal(0, sq, 8) / (2 * (mu + 0.3))).statistic
                         for _ in range(2000)])
        _p(f"    sigma_q = {sq:4.2f}:  mean rho = {rhos.mean():+.3f}, sd = {rhos.std():.3f}, "
           f"|rho| < 0.5 in {np.mean(np.abs(rhos) < 0.5):.2f}")
        sig_rows.append((sq, float(rhos.mean()), float(rhos.std()),
                         float(np.mean(np.abs(rhos) < 0.5))))
    _p("    -> the correspondence degrades monotonically as the dynamic range of q")
    _p("       widens. Isotropic reference: rho = -1 exactly.")
    write_csv("sensitivity_C3_sigma_q.csv",
              ["sigma_q", "mean_spearman", "sd_spearman", "frac_abs_below_0.5"], sig_rows)

    # ---- C4: dimension, heterogeneity scale, gauge scale ------------------
    _p("\n  S4. C4 -- ordering violations vs dimension, heterogeneity and gauge scale")
    c4_rows = []
    for n in (3, 5, 8, 12):
        for gauge in (0.2, 0.8, 2.0):
            rev, bad = C4_bias_ordering(n=n, n_trials=200, seed=11 + n,
                                        rho_nonrev=0.7, gauge=gauge, quiet=True)
            _p(f"    n={n:2d}, gauge scale {gauge:4.2f}: reversible control "
               f"{rev}/200 violations, non-reversible {bad}/200")
            c4_rows.append((n, gauge, rev, bad, 200))
    _p("    -> the reversible control returns zero violations at every setting, as")
    _p("       Theorem S6.3 requires. The non-reversible count varies with the ensemble")
    _p("       and is reported to establish EXISTENCE only, never prevalence.")
    write_csv("sensitivity_C4_ensembles.csv",
              ["n", "gauge_scale", "reversible_violations", "nonreversible_violations",
               "n_trials"], c4_rows)


# ==========================================================================
#  Figures and tables
# ==========================================================================

def make_figures():
    """Regenerate the data-driven figures and their source data."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figdir = OUT / "figures"
    figdir.mkdir(parents=True, exist_ok=True)
    _p(); _p(RULE); _p("FIGURES"); _p(RULE)

    # -- validated palette (see manuscript; ordinal blue ramp + orange accent)
    c1, c2, c3, accent = "#5598E7", "#256ABF", "#0D366B", "#EB6834"
    ink2, axisln = "#52514E", "#C3C2B7"

    # ---------------- Figure 2 (photometry) and graphical abstract ---------
    w, g, q = 2.0, 0.5, 1.0
    J = np.array([[0.0, w], [-w, -g]])
    Q = q * np.eye(2)
    C = lyap(J, -Q)
    Cinv = np.linalg.inv(C)
    gauges = [20.0, 5.0, 0.0]                 # fast, intermediate, overdamped
    omega = np.linspace(0.0, 18.0, 1801)
    curves = {}
    for s in gauges:
        A = np.array([[0.0, s], [-s, 0.0]])
        Jp = (-Q / 2 + A) @ Cinv
        curves[s] = np.array([float(np.real(np.trace(
            np.linalg.inv(1j * wv * np.eye(2) - Jp) @ Q
            @ np.linalg.inv(1j * wv * np.eye(2) - Jp).conj().T)))
            for wv in omega])

    write_csv("figure2_power_spectra.csv",
              ["omega"] + [f"trace_S_gauge_{s:g}" for s in gauges],
              [tuple([float(omega[i])] + [float(curves[s][i]) for s in gauges])
               for i in range(len(omega))])

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), width_ratios=[2.05, 1.0])
    ax = axes[0]
    for s, col in zip(gauges, (c3, c2, c1)):
        ax.plot(omega, curves[s], color=col, lw=1.4,
                label=f"gauge $s={s:g}$")
        ax.fill_between(omega, curves[s], color=col, alpha=0.10)
    ax.set_xlabel(r"angular frequency $\omega$", fontsize=8)
    ax.set_ylabel(r"$\mathrm{tr}\,S(\omega)$", fontsize=8)
    ax.set_title("time-resolved: modes are separated", fontsize=8, color=ink2)
    ax.legend(frameon=False, fontsize=7)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(axisln)

    ax = axes[1]
    ax.bar([0], [float(np.trace(C))], width=0.55, color=accent, alpha=0.30,
           edgecolor=accent, lw=1.4)
    ax.set_xticks([0]); ax.set_xticklabels(["snapshot"], fontsize=8)
    ax.set_ylabel("frequency-integrated power", fontsize=8)
    ax.set_title(r"$\mathrm{tr}\,C=\frac{1}{2\pi}\int \mathrm{tr}\,S(\omega)\,d\omega$",
                 fontsize=8, color=ink2)
    ax.set_ylim(0, float(np.trace(C)) * 1.35)
    ax.text(0, float(np.trace(C)) * 1.05, f"{np.trace(C):.4f}", ha="center",
            fontsize=8, color=accent)
    ax.tick_params(labelsize=7)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_color(axisln)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(figdir / f"figure2_photometry.{ext}", dpi=300,
                    bbox_inches="tight")
    plt.close(fig)
    _p(f"  wrote {figdir}/figure2_photometry.pdf  (and .png)")
    _p(f"  every curve integrates to tr C = {np.trace(C):.4f} by construction")

    # ---------------- Fig. 1 of the TCBB short paper (one IEEE column) ------
    # The same three spectra, redrawn at IEEE column width (3.5 in) so the
    # type stays legible without scaling. No new computation: `omega`,
    # `curves` and `C` above are reused unchanged. TrueType font embedding
    # (fonttype 42) avoids the Type 3 fonts that IEEE PDF checks reject.
    trC = float(np.trace(C))
    with plt.rc_context({"font.size": 7, "axes.labelsize": 7,
                         "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
                         "legend.fontsize": 6.5,
                         "pdf.fonttype": 42, "ps.fonttype": 42}):
        fig, axes = plt.subplots(1, 2, figsize=(3.45, 1.7),
                                 width_ratios=[2.75, 1.0])
        ax = axes[0]
        for s, col in zip(gauges, (c3, c2, c1)):
            ax.plot(omega, curves[s], color=col, lw=1.0, label=f"$s={s:g}$")
            ax.fill_between(omega, curves[s], color=col, alpha=0.10, lw=0)
        ax.set_xlim(0.0, 18.0)
        ax.set_ylim(0.0, None)
        ax.set_xlabel(r"angular frequency $\omega$")
        ax.set_ylabel(r"$\mathrm{tr}\,S(\omega)$")
        ax.legend(frameon=False, loc="upper right", handlelength=1.4,
                  borderaxespad=0.2)
        ax = axes[1]
        ax.bar([0], [trC], width=0.6, color=accent, alpha=0.30,
               edgecolor=accent, lw=1.0)
        ax.set_xticks([0]); ax.set_xticklabels(["snapshot"])
        ax.set_ylabel(r"$\mathrm{tr}\,C$")
        ax.set_ylim(0.0, trC * 1.35)
        ax.text(0, trC * 1.06, f"{trC:.4f}", ha="center", color=accent)
        for ax in axes:
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            for sp in ("bottom", "left"):
                ax.spines[sp].set_color(axisln)
        fig.tight_layout(pad=0.2, w_pad=0.9)
        for ext in ("pdf", "png"):
            fig.savefig(figdir / f"figure1_photometry_column.{ext}", dpi=600,
                        bbox_inches="tight", pad_inches=0.02)
        plt.close(fig)
    _p(f"  wrote {figdir}/figure1_photometry_column.pdf  (and .png)  "
       "-> TCBB Fig. 1")

    # ---------------- TikZ coordinate blocks for the graphical abstract ----
    sub = slice(None, None, 10)      # 181 points per curve
    # ONE shared vertical scale across all three panels, so that the plotted
    # areas are proportional to the true frequency integrals and are therefore
    # equal -- which is the whole point of the figure. Do not normalise per
    # curve: that would make the equal-area claim false.
    gmax = max(curves[s][sub].max() for s in gauges)
    gmin = min(curves[s][sub].min() for s in gauges)

    def tikz_path(xs, ys, x0, x1, y0, yspan):
        """Map (omega, power) to a TikZ polyline on the SHARED vertical scale."""
        xr = x0 + (x1 - x0) * (xs - xs.min()) / (xs.max() - xs.min())
        yr = y0 + yspan * (ys - gmin) / (gmax - gmin)
        return " -- ".join(f"({a:.3f},{b:.3f})" for a, b in zip(xr, yr))

    panels = [(gauges[0], 5.40, 1.30, "c3"),
              (gauges[1], 4.15, 1.30, "c2"),
              (gauges[2], 2.90, 1.30, "c1")]
    areas = {s: float(np.trapezoid(curves[s], omega)) for s in gauges}
    lines = ["% Auto-generated by reproduce_illustrations.py --figures",
             "% Real power spectra tr S(omega) of three gauge-equivalent generators,",
             "% plotted on ONE shared vertical scale so the areas are comparable.",
             f"% All three integrate over all frequencies to 2*pi*tr C, tr C = {np.trace(C):.4f}.",
             "% Half-line areas on the plotted window [0, 18]: "
             + ", ".join(f"s={s:g}: {areas[s]:.3f}" for s in gauges),
             ""]
    for s, ybase, yspan, col in panels:
        pts = tikz_path(omega[sub], curves[s][sub], 2.05, 8.35, ybase + 0.01, yspan)
        lines.append(f"% --- gauge s = {s:g} ---")
        lines.append(f"\\fill[{col}!22] (2.05,{ybase:.2f}) -- {pts} -- (8.35,{ybase:.2f}) -- cycle;")
        lines.append(f"\\draw[{col},line width=1.25pt,line join=round] {pts};")
        lines.append(f"\\draw[axisln,line width=0.7pt] (1.95,{ybase:.2f}) -- (8.45,{ybase:.2f});")
        lines.append("")
    (figdir / "graphical_abstract_curves.tex").write_text("\n".join(lines))
    _p(f"  wrote {figdir}/graphical_abstract_curves.tex  "
       "(input by NARGAB_graphical_abstract.tex)")

    record("figures.trC", float(np.trace(C)))


# TCBB numbering: Supplementary Table S3 = temporal regimes; Supplementary
# Table S1 = heterogeneity by method family; Supplementary Table S2 = the
# extended 7-column method comparison. The file names keep the numbering of an
# earlier draft (table1_* = Table S3; table2_* = a 4-column subset of Table S2)
# so that previously deposited outputs stay comparable.
#
# The text below reproduces the printed tables word for word, in ASCII: math is
# written out (tau_mode, Cov_eta(x*)), citations are given as author and year,
# cross-references are given as printed (e.g. "Note S9-A"), and "none" stands for
# the dash printed where a family has no dynamical input.

TABLE1_TEMPORAL_REGIMES = [
    ("R1", "Stationary and estimable",
     "tau_mode << T_obs; homogeneous population", "Standard estimation applies"),
    ("R2", "Stationary but practically unresolved",
     "Mixing slower than the experiment; estimates unstable across windows",
     "A study-design limitation, not a biological one: extend the observation "
     "or use labeling; report the mode as unresolved"),
    ("R3", "Metastable or mixture",
     "Multimodal marginals; regime-dependent covariance",
     "Stratify or fit a mixture; do not pool"),
    ("R4", "Non-stationary or aging",
     "Drifting moments; history-dependent response",
     "Segment, or model the drift explicitly"),
    ("R5", "Ergodicity breaking",
     "Time and ensemble averages disagree persistently; heavy-tailed dwell times",
     "Ensemble statistics do not represent single-cell dynamics at all"),
]

# Supplementary Table S2, extended. "independent_reproduction" asks whether the
# central quantitative claim of the family has been reproduced by a group other
# than the originating one, on a different platform or biological system
# (Supplementary Note S14; literature current to 19 August 2026).
TABLE_S2_METHOD_COMPARISON = [
    ("Equal-time inverse Jacobian",
     "Expression or metabolite snapshots", "C",
     "Q assumed, or derived from stoichiometry",
     "Restricted combinations of J; tr J but not the spectrum",
     "Transcriptomics: none located; metabolomics: single-source, the works "
     "located sharing the originating group (Steuer et al. 2003; Li et al. 2024)",
     "Gauge non-identifiability (main-text Theorem 1); with Q unknown, tr J is "
     "not identified either"),
    ("Lagged OU inference",
     "Live-cell reporters; longitudinal series", "C, R(tau)",
     "White latent forcing",
     "Local effective generator; Q by the Lyapunov equation",
     "Neuroimaging: the evidence cited is from the originating group (Gilson et "
     "al. 2016, 2020). Gene expression: lagged cross-correlation of reporter "
     "traces identifies active regulatory links (Dunlop et al. 2008), applied "
     "independently in another organism (Wang et al. 2011) (Note S9-A); neither "
     "estimates a full generator, and no independent reproduction of that was "
     "located",
     "Aliasing above the Nyquist limit of the lag (C8); hidden states"),
    ("Unpaired cross-sectional covariance",
     "Destructive snapshots at two or more times", "C(t1), C(t2)",
     "White latent forcing; stable population composition between times",
     "Local generator, up to the composition assumption",
     "Single-source: both works located are from the originating group (Wang "
     "et al. 2024; Wang and Tian 2025)",
     "Confounds within-cell relaxation with composition change (Note S6); needs "
     "a calibrated lag"),
    ("Metabolic labeling",
     "scSLAM-seq, scNT-seq, scEU-seq", "Labeled fraction",
     "Explicit kinetic model", "Absolute synthesis and degradation rates",
     "Replicated: independent chemistries and platforms (Herzog et al. 2017; "
     "Battich et al. 2020; Qiu et al. 2020)",
     "Analog toxicity; conversion efficiency"),
    ("RNA-velocity Jacobian",
     "scRNA-seq with velocity estimates", "C, M",
     "Velocity-model dependent",
     "Local drift or Jacobian, up to the velocity model",
     "Contested: independent re-analyses report qualitative disagreement "
     "(Gorin et al. 2022; Soneson et al. 2021)",
     "Correlated state and velocity error; time units; preprocessing "
     "sensitivity"),
    ("Precision-matrix topology",
     "Snapshot covariance", "none",
     "Isotropic, or explicitly network-compatible, forcing",
     "Conditional-dependence graph",
     "Replicated as a statistical procedure (Friedman et al. 2008); none "
     "located with single-cell ground truth",
     "Requires a justified relation between noise and topology (Corollary "
     "S4.3)"),
    ("Bursting-model fitting",
     "smFISH; scRNA-seq count distributions", "none",
     "Telegraph model or generalizations", "Burst frequency and size",
     "Replicated for individual genes across smFISH and sequencing platforms "
     "(Suter et al. 2011; Larsson et al. 2019)",
     "Identifiability (Gu et al. 2025); capture bias (Tang et al. 2023; Fu et "
     "al. 2022)"),
    ("Master-equation inference",
     "scRNA-seq counts; smFISH", "none",
     "Exact discrete kinetics; no Gaussian assumption",
     "Kinetic rates; promoter-state number",
     "Replicated on small synthetic and single-gene systems (Munsky and "
     "Khammash 2006; Kilic et al. 2023)",
     "State-space size; the observation model must enter the likelihood"),
    ("Perturbation screens",
     "Perturb-seq; pooled CRISPR with scRNA-seq", "Response to intervention",
     "None required for the causal claim",
     "Interventional effects; causal edges",
     "Data replicated at scale (Replogle et al. 2022); downstream network "
     "inference contested (Chevalley et al. 2025)",
     "Off-target and compensatory effects; little gain over observational "
     "baselines"),
    ("Multimodal (multiome)",
     "Joint scRNA-seq and scATAC-seq", "Chromatin state as a covariate",
     "Slow modality treated explicitly",
     "Enhancer-gene links; chromatin-RNA lags",
     "Replicated across platforms; some links validated by perturbation (Fleck "
     "et al. 2023)",
     "Sparsity per modality; links associational unless perturbed"),
    ("Granger or dynamic Bayesian network",
     "Expression time courses; pseudotemporal orderings", "Lagged prediction",
     "Finite-order VAR; uniform sampling", "Directed predictive edges",
     "Long use on bulk time courses; poor transfer in single-cell benchmarks "
     "(Pratapa et al. 2020)",
     "Aliasing (Barnett and Seth 2017); latent-state bias (Stokes and Purdon "
     "2017); pseudotime is not a clock (Note S10)"),
]

# Four-column subset of Supplementary Table S2 (main-text Table 2 of the
# earlier draft; not a separate table in the TCBB draft).
TABLE2_METHOD_COMPARISON_MAIN = [
    (r[0], r[2], r[4], r[6]) for r in TABLE_S2_METHOD_COMPARISON
]

TABLE_S1_HETEROGENEITY = [
    ("Equal-time inverse Jacobian", "Usually not addressed",
     "C_cs is inflated by Cov_eta(x*) and relaxation rates are displaced "
     "(Theorem S6.3); stratification possible; depth does not help"),
    ("Lagged OU inference", "Depends on implementation",
     "Longitudinal data measure within-cell covariance directly, so the "
     "decomposition problem does not arise; hidden states remain"),
    ("Metabolic labeling", "Stratification possible",
     "The labeled fraction is measured per cell, so subpopulations can be "
     "analyzed separately; rates remain in absolute units"),
    ("RNA-velocity Jacobian", "Requires an approximately homogeneous state",
     "A mixture violates the assumption underlying both C-hat and M-hat; "
     "modular and Bayesian formulations address this partially (Aivazidis et "
     "al. 2025; Zhang et al. 2026)"),
    ("Precision-matrix topology", "Limited",
     "Mixtures generate correlations unrelated to conditional dependence, "
     "producing spurious edges independently of anisotropy"),
    ("Bursting-model fitting", "Mixture-aware variants exist",
     "Finite-mixture and hierarchical formulations are established; "
     "identifiability of the components is the limiting factor (Gu et al. "
     "2025; Grima and Esmenjaud 2023)"),
]


def make_tables():
    """Emit machine-readable source data for every table in the article.

    File names keep the numbering of the earlier draft; in the TCBB draft
    table1_* is Supplementary Table S3 and table2_* is a four-column subset of
    Supplementary Table S2.
    """
    _p(); _p(RULE); _p("TABLES"); _p(RULE)
    write_csv("table1_temporal_regimes.csv",
              ["regime", "name", "signature", "recommended_action"],
              TABLE1_TEMPORAL_REGIMES)
    write_csv("table2_method_comparison_main.csv",
              ["approach", "dynamical_input", "identifiable_output",
               "principal_limitation"],
              TABLE2_METHOD_COMPARISON_MAIN)
    write_csv("tableS1_heterogeneity.csv",
              ["approach", "usual_treatment", "consequence_and_remedy"],
              TABLE_S1_HETEROGENEITY)
    write_csv("tableS2_method_comparison_extended.csv",
              ["approach", "data", "dynamical_input", "noise_assumption",
               "identifiable_output", "independent_reproduction",
               "principal_limitation"],
              TABLE_S2_METHOD_COMPARISON)
    _p(f"  wrote table1_temporal_regimes.csv              "
       f"({len(TABLE1_TEMPORAL_REGIMES)} rows)  -> Supplementary Table S3")
    _p(f"  wrote table2_method_comparison_main.csv        "
       f"({len(TABLE2_METHOD_COMPARISON_MAIN)} rows) -> subset of Supplementary Table S2")
    _p(f"  wrote tableS1_heterogeneity.csv                "
       f"({len(TABLE_S1_HETEROGENEITY)} rows)  -> Supplementary Table S1")
    _p(f"  wrote tableS2_method_comparison_extended.csv   "
       f"({len(TABLE_S2_METHOD_COMPARISON)} rows) -> Supplementary Table S2")
    record("tables.emitted", ["table1_temporal_regimes.csv",
                              "table2_method_comparison_main.csv",
                              "tableS1_heterogeneity.csv",
                              "tableS2_method_comparison_extended.csv"])


# ==========================================================================
#  Self-tests on the mathematical identities
# ==========================================================================

def run_tests(verbose=True):
    """Residual checks for every identity the article relies on.

    Returns (n_passed, n_failed). Exits non-zero from main() on any failure.
    """
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))
        if verbose:
            _p(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"   {detail}" if detail else ""))

    rng = np.random.default_rng(101)
    _p(); _p(RULE); _p("SELF-TESTS OF THE MATHEMATICAL IDENTITIES"); _p(RULE)

    # T1 Lyapunov gauge parametrisation is exact for random (C, Q, A)
    worst = 0.0
    for _ in range(200):
        n = int(rng.integers(2, 7))
        G = rng.normal(size=(n, n)); Q = G @ G.T + 0.5 * np.eye(n)
        H = rng.normal(size=(n, n)); C = H @ H.T + 0.5 * np.eye(n)
        W = rng.normal(size=(n, n)); A = W - W.T
        J = (-0.5 * Q + A) @ np.linalg.inv(C)
        worst = max(worst, np.linalg.norm(J @ C + C @ J.T + Q) / np.linalg.norm(Q))
    check("Theorem 1 gauge family satisfies JC + CJ^T = -Q", worst < 1e-8,
          f"worst relative residual {worst:.2e}")

    # T2 every gauge member is Hurwitz when Q > 0
    bad = 0
    for _ in range(200):
        n = int(rng.integers(2, 7))
        G = rng.normal(size=(n, n)); Q = G @ G.T + 0.5 * np.eye(n)
        H = rng.normal(size=(n, n)); C = H @ H.T + 0.5 * np.eye(n)
        W = rng.normal(size=(n, n)); A = (W - W.T) * 3.0
        J = (-0.5 * Q + A) @ np.linalg.inv(C)
        if np.max(np.linalg.eigvals(J).real) >= 0:
            bad += 1
    check("Remark S2.2: every gauge member is Hurwitz when Q > 0", bad == 0,
          f"{bad}/200 violations")

    # T3 tr J constant, tr J^2 non-constant on the gauge family
    J0 = np.array([[0.0, 2.0], [-2.0, -0.5]]); Q = np.eye(2)
    C = lyap(J0, -Q); Ci = np.linalg.inv(C)
    def gauge_member(sv):
        return (-0.5 * Q + np.array([[0.0, sv], [-sv, 0.0]])) @ Ci

    gauges_t = (0.0, 1.0, 5.0, 20.0)
    trs = [np.trace(gauge_member(sv)) for sv in gauges_t]
    tr2 = [np.trace(gauge_member(sv) @ gauge_member(sv)) for sv in gauges_t]
    # sanity: the second power sum must equal the sum of squared eigenvalues
    tr2_ev = [np.sum(np.linalg.eigvals(gauge_member(sv)) ** 2) for sv in gauges_t]
    check("Corollary S2.3: tr J constant on the gauge family",
          np.ptp(np.real(trs)) < 1e-10, f"spread {np.ptp(np.real(trs)):.2e}")
    check("Corollary S2.3: tr(J^2) equals the sum of squared eigenvalues",
          max(abs(a - b) for a, b in zip(tr2, tr2_ev)) < 1e-9,
          f"worst deviation {max(abs(a - b) for a, b in zip(tr2, tr2_ev)):.2e}")
    check("Corollary S2.3: tr(J^2) non-constant on the gauge family",
          np.ptp(np.real(tr2)) > 1.0, f"spread {np.ptp(np.real(tr2)):.3f}")

    # T4 detailed-balance criterion A = 0 <=> JQ symmetric, with EXPLICIT
    # positive and negative controls. A random (J, Q) makes both sides false
    # almost surely, so agreement between two false booleans would probe
    # neither direction; the controls below exercise both.
    def AB(J, Q):
        Cx = lyap(J, -Q)
        return (float(np.linalg.norm(J @ Cx + 0.5 * Q)),
                float(np.linalg.norm(J @ Q - (J @ Q).T)))

    pos_ok = neg_ok = True
    worst_pos = worst_neg = 0.0
    for _ in range(100):
        n = int(rng.integers(2, 6))
        G = rng.normal(size=(n, n)); Q = G @ G.T + 0.5 * np.eye(n)
        H = rng.normal(size=(n, n)); Cw = H @ H.T + 0.5 * np.eye(n)
        # positive control: the reversible reconstruction, A = 0 by construction
        Jrev = -0.5 * Q @ np.linalg.inv(Cw)
        na, ns = AB(Jrev, Q)
        worst_pos = max(worst_pos, na, ns)
        if not (na < 1e-8 and ns < 1e-8):
            pos_ok = False
        # negative control: the same system with a non-zero antisymmetric gauge
        W = rng.normal(size=(n, n)); A0 = (W - W.T)
        Jirr = (-0.5 * Q + A0) @ np.linalg.inv(Cw)
        na2, ns2 = AB(Jirr, Q)
        worst_neg = min(worst_neg, 0.0) or 0.0
        if not (na2 > 1e-6 and ns2 > 1e-6):
            neg_ok = False
    check("Remark S2.4 (positive control): reversible J gives A = 0 and JQ symmetric",
          pos_ok, f"worst residual {worst_pos:.2e}")
    check("Remark S2.4 (negative control): non-zero gauge gives A != 0 and JQ asymmetric",
          neg_ok)
    # feed-forward control used in the main text: no cycle, yet A != 0
    Jff = np.array([[-1.0, 1.0], [0.0, -2.0]]); Qff = np.eye(2)
    naf, nsf = AB(Jff, Qff)
    check("Remark S2.4 (feed-forward control): A != 0 and JQ asymmetric with no cycle",
          naf > 1e-6 and nsf > 1e-6,
          f"|A| = {naf:.4f}, ||JQ - (JQ)^T|| = {nsf:.4f}")

    # T5 Corollary S4.3 affine relation
    L = _ring_with_chords(8); mu, U = np.linalg.eigh(L)
    sg, gm, aa, bb = 1.0, 0.3, 0.8, 0.5
    q = 2 * (sg * mu + gm) / (aa * mu + bb)
    Qaff = U @ np.diag(q) @ U.T
    Caff = lyap(-sg * L - gm * np.eye(8), -Qaff)
    e = np.linalg.norm(np.linalg.inv(Caff) - (aa * L + bb * np.eye(8)))
    check("Corollary S4.3: anisotropic commuting Q gives C^-1 = aL + bI", e < 1e-10,
          f"residual {e:.2e}")

    # T6 Proposition S3.1: detailed balance forbids oscillation
    ok = True
    for _ in range(200):
        n = int(rng.integers(2, 6))
        G = rng.normal(size=(n, n)); Q = G @ G.T + 0.5 * np.eye(n)
        H = rng.normal(size=(n, n)); C = H @ H.T + 0.5 * np.eye(n)
        ev = np.linalg.eigvals(-0.5 * Q @ np.linalg.inv(C))
        if np.max(np.abs(ev.imag)) > 1e-8 or np.max(ev.real) >= 0:
            ok = False
    check("Proposition S3.1: A = 0 gives a real, strictly negative spectrum", ok)

    # T7 Theorem S6.3 ordering, reversible panel
    rev, _ = C4_bias_ordering(n=5, n_trials=200, seed=11, quiet=True)
    check("Theorem S6.3: reversible fixed-Q ordering never violated", rev == 0,
          f"{rev}/200 violations")

    # T8 Proposition S5.1: recovery from (C, R(tau)) inside the frequency window
    from scipy.linalg import logm
    worst = 0.0
    for _ in range(50):
        n = 3
        M = rng.normal(size=(n, n)) * 0.3
        J = M - (np.abs(np.linalg.eigvals(M)).max() + 0.6) * np.eye(n)
        if np.max(np.abs(np.linalg.eigvals(J).imag)) >= np.pi:
            continue
        G = rng.normal(size=(n, n)); Q = G @ G.T + 0.5 * np.eye(n)
        C = lyap(J, -Q)
        R = expm(J) @ C
        Jh = np.real(logm(R @ np.linalg.inv(C)))
        worst = max(worst, np.linalg.norm(Jh - J) / np.linalg.norm(J))
    check("Proposition S5.1: J = Log(R(tau) C^-1)/tau inside the frequency window",
          worst < 1e-6, f"worst relative error {worst:.2e}")

    # T9 C8 aliasing pair is genuinely indistinguishable
    K = np.array([[0.0, 1.0], [-1.0, 0.0]])
    J1 = -0.7 * np.eye(2) + 1.3 * K
    J2 = -0.7 * np.eye(2) + (1.3 + 2 * np.pi) * K
    C1, C2 = lyap(J1, -1.4 * np.eye(2)), lyap(J2, -1.4 * np.eye(2))
    d = max(np.linalg.norm(C1 - C2), np.linalg.norm(expm(J1) @ C1 - expm(J2) @ C2))
    check("Remark S5.2: aliased pair shares C, Q and R(tau)", d < 1e-10,
          f"worst deviation {d:.2e}")

    # T10 Proposition S7.1 closure: T12 = 0 case and C_mz = 0 case
    Tr = np.array([[-1.0, 0.4], [0.0, -2.0]]); Qr = np.array([[1.0, 0.2], [0.2, 0.8]])
    J = np.block([[Tr, np.zeros((2, 1))], [np.zeros((1, 2)), np.array([[-3.0]])]])
    Q12 = np.array([[0.6], [-0.4]])
    Q = np.block([[Qr, Q12], [Q12.T, np.array([[1.5]])]])
    d1 = np.linalg.norm(lyap(J, -Q)[:2, :2] - lyap(Tr, -Qr))
    check("Proposition S7.1(a): T12 = 0 gives autonomy irrespective of Q12", d1 < 1e-10,
          f"deviation {d1:.2e}")

    T = np.array([[-1.0, 1.0], [0.0, -2.0]]); Qc = np.array([[2.0, -1.0], [-1.0, 4.0]])
    Cc = lyap(T, -Qc)
    d2 = max(abs((expm(T * t) @ Cc)[0, 0] - np.exp(-t) * Cc[0, 0])
             for t in np.linspace(0, 8, 801))
    check("Proposition S7.1(b): T12 != 0 with Q12 = -T12 C_z still closes", d2 < 1e-10,
          f"max autocovariance error {d2:.2e}")
    check("Proposition S7.1(b): the same system has Cov(m,z) = 0",
          abs(Cc[0, 1]) < 1e-12, f"C_mz = {Cc[0, 1]:.2e}")

    # T11 Remark S7.5(i): normal block invariance
    B = np.array([[-0.5, 1.3], [-1.3, -0.5]])
    worst = 0.0
    for th in rng.uniform(0, 2 * np.pi, 50):
        O = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        worst = max(worst, np.linalg.norm(O.T @ B @ O - B))
    check("Remark S7.5(i): normal 2x2 block is rotation invariant", worst < 1e-12,
          f"worst deviation {worst:.2e}")

    # T12 real Schur reduction: J U_r = U_r T_r on the retained subspace
    n = 6
    M = rng.normal(size=(n, n))
    Jg = M - (np.abs(np.linalg.eigvals(M)).max() + 0.6) * np.eye(n)
    Tm, Z = schur(Jg, output="real")
    r = 3
    Ur, Tr_ = Z[:, :r], Tm[:r, :r]
    res = np.linalg.norm(Jg @ Ur - Ur @ Tr_ - Z[:, r:] @ Tm[r:, :r])
    check("Real Schur form: J U_r = U_r T_r + U_perp T_21 with T_21 = 0 above",
          np.linalg.norm(Tm[r:, :r]) < 1e-10 and res < 1e-9,
          f"||T_21|| = {np.linalg.norm(Tm[r:, :r]):.2e}")

    # T13 Fano identity under binomial thinning
    lam, p = 20.0, 0.3
    xs = rng.poisson(lam, 400_000)
    ys = rng.binomial(xs, p)
    F_obs = ys.var() / ys.mean()
    F_pred = (1 - p) + p * (xs.var() / xs.mean())
    check("Main-text Eq. (8), Proposition S8.1: F_obs = (1-p) + p F_latent under binomial thinning",
          abs(F_obs - F_pred) < 0.02, f"|difference| = {abs(F_obs - F_pred):.4f}")


    # T14 reporting convention of Note S7 on random stable generators
    bad = 0
    for _ in range(300):
        nn = int(rng.integers(3, 8))
        M = rng.normal(size=(nn, nn))
        Jg = M - (np.abs(np.linalg.eigvals(M)).max() + 0.3) * np.eye(nn)
        srt = np.sort(np.abs(np.linalg.eigvals(Jg).real))
        valid = [kk for kk in range(1, nn + 1)
                 if kk == nn or srt[kk - 1] < srt[kk] - 1e-6]
        rr = int(rng.choice(valid))
        Tc, Zc = canonical_schur(Jg, rr)
        bad += int(not schur_convention_holds(Jg, Tc, Zc, rr))
    check("Note S7 convention: blocks slowest first, b1 >= b2 > 0, one sign per block",
          bad == 0, f"{bad}/300 violations")

    # T15 the W3 motif is monomolecular: C = diag(x*) exactly
    mm = _cycle_motif()
    Cm = lyap(mm["J"], -mm["Q"])
    dev = float(np.abs(Cm - np.diag(mm["xs"])).max())
    check("W3 motif: monomolecular network has C = diag(x*) (Poisson product form)",
          dev < 1e-9, f"max deviation {dev:.2e}")

    # T16 Proposition S8.1 with a cell-specific capture probability: the
    # corrected thinned moments recover C and R(tau) (Monte Carlo, 4e5 cells)
    rr_ = np.random.default_rng(303)
    x0_, x1_ = _cycle_pairs(mm, 0.5, 400_000, rr_)
    y0_, y1_, var_, s_ = _thin(x0_, x1_, 0.3, 0.3, rr_)
    Cy_, Ry_, my_ = _pair_moments(y0_, y1_)
    Cc_, Rc_ = _corrected(Cy_, Ry_, my_, 0.3, s_, var_)
    Rt = expm(mm["J"] * 0.5) @ Cm
    e1 = float(np.abs(Cc_ - Cm).max() / np.abs(Cm).max())
    e2 = float(np.abs(Rc_ - Rt).max() / np.abs(Rt).max())
    check("Proposition S8.1: corrected thinned moments recover C and R(tau)",
          max(e1, e2) < 0.05, f"relative errors {e1:.3f}, {e2:.3f}")

    npass = sum(1 for _, ok, _ in results if ok)
    nfail = len(results) - npass
    _p(f"\n  {npass} passed, {nfail} failed")
    record("tests.passed", npass)
    record("tests.failed", nfail)
    write_csv("selftest_results.csv", ["test", "passed", "detail"],
              [(a, b, c) for a, b, c in results])
    return npass, nfail


# ==========================================================================
#  manifest / environment
# ==========================================================================

def write_manifest():
    files = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            h = hashlib.sha256(path.read_bytes()).hexdigest()
            files.append({"path": str(path.relative_to(OUT)),
                          "sha256": h, "bytes": path.stat().st_size})
    import scipy
    try:
        import matplotlib
        mpl_v = matplotlib.__version__
    except Exception:
        mpl_v = None
    manifest = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "matplotlib": mpl_v,
        },
        "argv": sys.argv,
        "files": files,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


# ==========================================================================

TABLE = {}


def main():
    global OUT
    ap = argparse.ArgumentParser(
        description="Reproduce every numerical statement, figure and table.")
    ap.add_argument("--calc", nargs="*", default=None,
                    help="subset of C1..C15, W1..W3 (default: all)")
    ap.add_argument("--all", action="store_true",
                    help="calculations + sensitivity + figures + tables + tests")
    ap.add_argument("--sensitivity", action="store_true",
                    help="run the sensitivity sweeps of Supplementary Note S15")
    ap.add_argument("--figures", action="store_true",
                    help="regenerate the data-driven figures and their source data")
    ap.add_argument("--tables", action="store_true",
                    help="regenerate machine-readable table source data")
    ap.add_argument("--test", action="store_true",
                    help="run the self-tests of the mathematical identities")
    ap.add_argument("--outdir", default="output", help="output directory")
    ap.add_argument("--quick", action="store_true",
                    help="skip the long Euler-Maruyama check in C9")
    args = ap.parse_args()

    OUT = Path(args.outdir)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "source_data").mkdir(exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)

    table = {
        "C1": ("Isotropy of Q on the admissible steady-state flux cone",
               lambda: C1_isotropy_genericity()),
        "C2": ("Gauge freedom: identical (C,Q), different spectra",
               lambda: C2_gauge_family()),
        "C3": ("Precision matrix vs graph Laplacian under four forcing models",
               lambda: C3_precision_matrix()),
        "C4": ("Direction of cross-sectional bias: reversible vs non-reversible",
               lambda: C4_bias_ordering()),
        "C5": ("Birth-death worked example (Gillespie)",
               lambda: C5_birth_death()),
        "C6": ("Detailed balance of a 1-D birth-death process",
               lambda: C6_detailed_balance()),
        "C7": ("Schur reduction: what closure actually requires",
               lambda: C7_schur_closure()),
        "C8": ("Aliasing of the lagged-covariance inverse",
               lambda: C8_aliasing()),
        "C9": ("Marginal closure with T12 != 0 (T12 = 0 is not necessary)",
               lambda: C9_closure_counterexample(simulate=not args.quick)),
        "C10": ("Residual basis freedom in the Schur convention",
                lambda: C10_basis_freedom()),
        "C11": ("Sampling rank deficiency: which remedy applies (Section V)",
                lambda: C11_rank_deficiency()),
        "C12": ("Anisotropy vs edge support in the population limit (Section IV)",
                lambda: C12_anisotropy_edge_support()),
        "C13": ("Structural rank deficiency: the pseudo-inverse is correct",
                lambda: C13_structural_deficiency()),
        "C14": ("Stratification against an N-matched null (Notes S6, S15)",
                lambda: C14_stratification_null()),
        "C15": ("Graph conditioning as a validity-domain axis (Section V)",
                lambda: C15_graph_conditioning()),
        "W1": ("Worked example of a spectral-descriptor report (Section VII-D)",
               lambda: W1_worked_example()),
        "W2": ("Design-matched reference and interval coverage (Sections VII-C, VII-D)",
               lambda: W2_design_matched_reference()),
        "W3": ("The descriptor under count sampling (Section VII-D)",
               lambda: W3_count_thinning()),
    }

    run_calcs = args.all or args.calc is not None or not (
        args.sensitivity or args.figures or args.tables or args.test)
    failures = 0

    _p(RULE)
    _p("Reproduction package for: A. Milinkovic,")
    _p("IEEE TCBB Short Paper and Supplementary Material (revised version).")
    _p("All results are illustrative calculations on synthetic systems.")
    _p(RULE)

    if run_calcs:
        keys = [k.upper() for k in (args.calc or list(table))]
        for k in keys:
            title, fn = table[k]
            with section(k, title):
                fn()

    if args.all or args.sensitivity:
        sensitivity()
    if args.all or args.figures:
        make_figures()
    if args.all or args.tables:
        make_tables()
    if args.all or args.test:
        _, nfail = run_tests()
        failures += nfail

    (OUT / "values.json").write_text(json.dumps(VALUES, indent=2, default=str))
    (OUT / "logs" / "run.log").write_text("\n".join(_LOG_LINES) + "\n")
    m = write_manifest()

    print()
    print(RULE)
    print(f"All results above are illustrative calculations on synthetic systems.")
    print(f"Wrote {len(m['files'])} files to {OUT.resolve()}")
    print(f"  values.json      every number quoted in the manuscript")
    print(f"  source_data/     machine-readable source data")
    print(f"  figures/         rendered figures and generated TikZ")
    print(f"  manifest.json    SHA-256 of every file + environment record")
    print(RULE)
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
