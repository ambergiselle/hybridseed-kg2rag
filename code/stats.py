"""Paired significance tests on per-question strict SAcc (0/1).

McNemar: exact two-sided binomial test on the discordant questions (arm correct only vs reference correct only).
TOST: equivalence of two configurations within +-margin, two one-sided paired t-tests on the per-question differences
(alpha 0.05; the 90% CI is the matching interval).
"""

import numpy as np


def mcnemar(arm, ref):
    """arm, ref: {qid: 0/1} over the same questions. Returns (arm only, ref only, p)."""
    from scipy.stats import binomtest

    ao = sum(arm[q] and not ref[q] for q in arm)
    ro = sum(ref[q] and not arm[q] for q in arm)
    return ao, ro, (binomtest(min(ao, ro), ao + ro, 0.5).pvalue if ao + ro else 1.0)


def tost(arm, ref, margin=0.03):
    """Returns (mean difference, SE, (90% CI), p for H0: diff <= -margin, p for H0: diff >= +margin); TOST p = max."""
    from scipy.stats import t as tdist

    d = np.array([arm[q] - ref[q] for q in arm], dtype=float)
    n = len(d)
    dm, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    p_lo, p_hi = (1 - tdist.cdf((dm + margin) / se, n - 1), tdist.cdf((dm - margin) / se, n - 1)) if se > 0 else (float("nan"),) * 2
    ci = (dm - tdist.ppf(0.95, n - 1) * se, dm + tdist.ppf(0.95, n - 1) * se)
    return dm, se, ci, p_lo, p_hi
