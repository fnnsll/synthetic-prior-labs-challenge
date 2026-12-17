# Numerical check of Lemma 1 in docs/theory-expanders.md (numpy only, ~10 s).
"""Check Lemma 1: for A with all row/column sums d and second singular value lam,
||W - (n/d) A∘W||_2 <= (n/d) lam sum_k s_k ||u_k||_inf ||v_k||_inf."""
import numpy as np
rng = np.random.default_rng(0)
n = 512
def regular(d):  # sum of d random permutation matrices: every row/col sums to d (multi-edges allowed)
    A = np.zeros((n, n))
    for _ in range(d):
        A[np.arange(n), rng.permutation(n)] += 1
    return A
U, _ = np.linalg.qr(rng.standard_normal((n, n))); V, _ = np.linalg.qr(rng.standard_normal((n, n)))
def lowrank(r):
    s = 1 / np.arange(1, r + 1)
    return (U[:, :r] * s) @ V[:, :r].T, s, U[:, :r], V[:, :r]
print(f"{'d':>4} {'lam':>6} {'2sqrt(d-1)':>10} | {'rank':>4} {'rel err':>8} {'bound/||W||':>11} | noise W rel err")
for d in (4, 8, 16, 32, 64, 128):
    A = regular(d); sv = np.linalg.svd(A, compute_uv=False); lam = sv[1]
    assert abs(sv[0] - d) < 1e-8
    for r in (1, 4):
        W, s, Ur, Vr = lowrank(r)
        err = np.linalg.norm(W - (n / d) * A * W, 2)
        bound = (n / d) * lam * sum(s[k] * np.abs(Ur[:, k]).max() * np.abs(Vr[:, k]).max() for k in range(r))
        assert err <= bound + 1e-9, (d, r, err, bound)
        Wn = rng.standard_normal((n, n)) / np.sqrt(n)  # noise-like, full rank, ||Wn|| ~ 2
        en = np.linalg.norm(Wn - (n / d) * A * Wn, 2) / np.linalg.norm(Wn, 2)
        print(f"{d:>4} {lam:6.2f} {2*np.sqrt(d-1):10.2f} | {r:>4} {err/np.linalg.norm(W,2):8.3f} {bound/np.linalg.norm(W,2):11.3f} | {en:6.2f}")
print("bound holds in all cases")
