"""Numerical check of the soft grouping operator.

Option S replaces the hard re-average with a differentiable one. There are two
obvious ways to write it and they are not equivalent, so this checks which is
well behaved before it goes into the design document.

Candidate 1 -- normalised edge weights
    w_ij = P(edge i-j is same-group)          (marginalised over the 15 classes)
    M_i  = sum_j w_ij F_j / sum_j w_ij        (sum over the window, j != i)

Candidate 2 -- posterior-weighted group mean
    M_i  = sum_S P(S) * mean_{j in S(i)} F_j  (the form in the paper draft)

Consistency requirements a re-averaging operator should satisfy:
  R1  if the partition is known and all four cells are one group, M_i must equal
      the plain mean of the four features
  R2  if the partition is known and every cell is its own group, M_i must equal F_i
      (nothing is mixed)
  R3  M_i must depend on the neighbours, not only on F_i
  R4  the operator must be differentiable in the class probabilities
  R5  with a uniform distribution over the 15 classes, no cell may be pulled
      disproportionately (all four get the same treatment)
"""
from __future__ import annotations

import itertools

import numpy as np

# the 15 set partitions of {0,1,2,3}, enumerated as block-index tuples
def partitions4():
    out = []
    for assign in itertools.product(range(4), repeat=4):
        # canonicalise: first occurrence order
        canon, seen = [], {}
        for a in assign:
            if a not in seen:
                seen[a] = len(canon)
                canon.append(a)
            else:
                pass
        # rebuild using canonical labels
        labels, nxt = [], 0
        for a in assign:
            if a not in seen:
                seen[a] = nxt
                nxt += 1
            labels.append(seen[a])
        t = tuple(labels)
        if t not in out:
            out.append(t)
    return out


PARTS = partitions4()
PAIRS = list(itertools.combinations(range(4), 2))


def same_block(p, i, j):
    return p[i] == p[j]


def edge_probs(P):
    """q[i][j] = sum of P over classes where i and j are in the same block."""
    q = np.zeros((4, 4))
    for idx, p in enumerate(PARTS):
        for i, j in PAIRS:
            if same_block(p, i, j):
                q[i, j] += P[idx]
                q[j, i] += P[idx]
    return q


def cand1(F, q):
    M = np.zeros_like(F)
    for i in range(4):
        num = np.zeros(F.shape[1])
        den = 0.0
        for j in range(4):
            if j == i:
                continue
            num += q[i, j] * F[j]
            den += q[i, j]
        M[i] = num / den if den > 1e-12 else F[i]
    return M


def cand2(F, P):
    M = np.zeros_like(F)
    for idx, p in enumerate(PARTS):
        blocks = {}
        for c in range(4):
            blocks.setdefault(p[c], []).append(c)
        for c in range(4):
            members = blocks[p[c]]
            M[c] += P[idx] * F[members].mean(axis=0)
    return M


def one_hot(part):
    P = np.zeros(len(PARTS))
    P[PARTS.index(part)] = 1.0
    return P


print("partitions found: %d (expected 15)" % len(PARTS))
assert len(PARTS) == 15

rng = np.random.default_rng(0)
F = rng.normal(size=(4, 3))

print()
print("=" * 74)
print("R1  all four cells in one group  ->  M_i must equal the plain mean")
all_one = (0, 0, 0, 0)
onehot_mean = F.mean(axis=0)
for name, fn in (("cand1", lambda: cand1(F, edge_probs(one_hot(all_one)))),
                 ("cand2", lambda: cand2(F, one_hot(all_one)))):
    M = fn()
    err = np.abs(M - onehot_mean).max()
    print("   %-6s max|M_i - mean| = %.3e   %s" % (name, err, "OK" if err < 1e-12 else "FAIL"))

print()
print("=" * 74)
print("R2  every cell its own group  ->  M_i must equal F_i")
all_sep = (0, 1, 2, 3)
for name, fn in (("cand1", lambda: cand1(F, edge_probs(one_hot(all_sep)))),
                 ("cand2", lambda: cand2(F, one_hot(all_sep)))):
    M = fn()
    err = np.abs(M - F).max()
    print("   %-6s max|M_i - F_i| = %.3e   %s" % (name, err, "OK" if err < 1e-12 else "FAIL"))

print()
print("=" * 74)
print("R3  dependence on neighbours (must be non-zero)")
for name, fn in (("cand1", lambda: cand1(F, edge_probs(one_hot(all_one)))),
                 ("cand2", lambda: cand2(F, one_hot(all_one)))):
    M = fn()
    dep = np.abs(M[0] - F[0]).max()
    print("   %-6s |M_0 - F_0| = %.4f   %s" % (name, dep, "OK" if dep > 1e-9 else "FAIL"))

print()
print("=" * 74)
print("R5  uniform class distribution -> all four cells treated alike")
unif = np.ones(len(PARTS)) / len(PARTS)
q_u = edge_probs(unif)
M1 = cand1(F, q_u)
M2 = cand2(F, unif)
spread1 = M1.std(axis=0).mean()
spread2 = M2.std(axis=0).mean()
print("   cand1: spread across cells = %.4f" % spread1)
print("   cand2: spread across cells = %.4f" % spread2)
print("   note: under a uniform posterior both should shrink toward the global mean;")
print("         the question is whether cand2 collapses further than cand1")

print()
print("=" * 74)
print("R4  differentiability (finite-difference check on a logit perturbation)")
eps = 1e-6


def loss_of(logits, mode):
    P = np.exp(logits - logits.max())
    P /= P.sum()
    Fx = rng.normal(size=(4, 3))
    M = cand1(Fx, edge_probs(P)) if mode == "cand1" else cand2(Fx, P)
    return float((M ** 2).sum())


logits0 = rng.normal(size=len(PARTS))
for mode in ("cand1", "cand2"):
    L0 = loss_of(logits0, mode)
    g = np.zeros(len(PARTS))
    for k in range(len(PARTS)):
        lp = logits0.copy(); lp[k] += eps
        lm = logits0.copy(); lm[k] -= eps
        g[k] = (loss_of(lp, mode) - loss_of(lm, mode)) / (2 * eps)
    print("   %-6s finite-difference gradient norm = %.6f   %s"
          % (mode, np.linalg.norm(g), "OK (non-zero)" if np.linalg.norm(g) > 1e-8 else "FAIL"))

print()
print("=" * 74)
print("summary")
