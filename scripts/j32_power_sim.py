"""J32 power check for H32b (equivalence, margin 0.10): pooled-sample TOST vs
draw-level paired TOST, using the between-draw spread of J25 pool-w90 paired
differences at alpha 0.25. Recorded in the J32 preregistration, 2026-12-18.

    uv run python scripts/j32_power_sim.py
"""
import numpy as np
from scipy import stats
# J25 @0.25 per-draw rates (gate-passing), pool_i and matched w90_i
pool = np.array([35/40, 16/39, 33/38, 36/38, 35/40, 35/40])
w90  = np.array([29/40, 23/40, 37/40, 34/39, 32/40, 28/40])
d = pool - w90
sd_obs = d.std(ddof=1)
binom = np.sqrt(2*0.8*0.2/40)
tau_hat = np.sqrt(max(sd_obs**2 - binom**2, 0))
print(f"J25 paired diffs mean {d.mean():+.3f} sd {sd_obs:.3f}; binomial part {binom:.3f}; between-draw tau {tau_hat:.3f}")

rng = np.random.default_rng(20261218)
M, N, base, margin = 20000, 190, 0.78, 0.10   # ~190 non-degenerate of 200
def sim(k, delta, tau):
    p_pool = np.clip(base + rng.normal(0, 0.05, (M, k)), 0.02, 0.98)
    p_w90 = np.clip(p_pool - delta + rng.normal(0, tau, (M, k)), 0.02, 0.98)
    xp, xw = rng.binomial(N, p_pool), rng.binomial(N, p_w90)
    # (a) pooled sample-level TOST, Wald 90% CI
    P, W = xp.sum(1)/(N*k), xw.sum(1)/(N*k)
    se = np.sqrt(P*(1-P)/(N*k) + W*(1-W)/(N*k))
    a = (np.abs(W-P) + 1.645*se < margin).mean()
    # (b) draw as unit: paired t TOST on per-draw differences
    dd = xw/N - xp/N
    m, s = dd.mean(1), dd.std(1, ddof=1)
    t = stats.t.ppf(0.95, k-1)
    b = (np.abs(m) + t*s/np.sqrt(k) < margin).mean()
    return a, b
print("k  delta  tau   pooled-TOST  draw-level-TOST   (margin 0.10)")
for k in (3, 4, 6):
    for delta in (0.0, 0.042):
        for tau in (0.05, round(tau_hat, 3)):
            a, b = sim(k, delta, tau)
            print(f"{k}  {delta:.3f}  {tau:.3f}   {a:6.3f}       {b:6.3f}")
# draw-level CI half-width at zero true difference, typical
for k in (4, 6):
    s = np.sqrt(tau_hat**2 + 2*base*(1-base)/N)
    print(f"draw-level 90% CI half-width, k={k}: {stats.t.ppf(0.95,k-1)*s/np.sqrt(k):.3f}")

# Lower dose (alpha 0.12 / 0.1158), added before the J32 commit: base rate unknown,
# ~185 non-degenerate per condition, pooled TOST at 90% (H32b second under Holm)
# and 95% (H32b first). Same seed sequence continues from above.
def sim_pooled(k, delta, tau, base, z, n=185):
    p_pool = np.clip(base + rng.normal(0, 0.05, (M, k)), 0.02, 0.98)
    p_w90 = np.clip(p_pool - delta + rng.normal(0, tau, (M, k)), 0.02, 0.98)
    xp, xw = rng.binomial(n, p_pool), rng.binomial(n, p_w90)
    P, W = xp.sum(1)/(n*k), xw.sum(1)/(n*k)
    se = np.sqrt(P*(1-P)/(n*k) + W*(1-W)/(n*k))
    return (np.abs(W-P) + z*se < margin).mean()
print("\nlower dose: k  base  delta  tau   pooled-TOST 90% CI / 95% CI")
for k in (3, 4):
    for base_ in (0.60, 0.78):
        for delta in (0.0, 0.042):
            for tau in (0.05, round(tau_hat, 3)):
                a90 = sim_pooled(k, delta, tau, base_, 1.645)
                a95 = sim_pooled(k, delta, tau, base_, 1.960)
                print(f"{k}  {base_:.2f}  {delta:.3f}  {tau:.3f}   {a90:.2f} / {a95:.2f}")
