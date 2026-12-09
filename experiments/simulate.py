"""Simulated protein data with a known event order, for RQ1.

Adapted from gen_data() in LEMING's examples/utils.py (Peter Wijeratne, MIT licence).
With one visit per person, gen_data() amounts to:
  - a random order over the features, one event each;
  - each person's stage drawn uniformly from 0..n (its Markov process only matters for
    follow-up visits; the first visit's stage comes from a uniform start);
  - features before the stage are abnormal, N(U(1.5, 2.5), sigma); the rest are N(0, sigma);
  - labels from the stage: 0 if stage < 0.2n, 1 if stage > 0.8n, otherwise 2.

Changes for proteins:
  1. Null proteins: a fraction of proteins never have an event.
  2. Direction: each protein's shift is up or down at random (gen_data: always up).
  3. Correlated noise: proteins come in modules that share a latent factor.
  4. Missing values completely at random, left as NaN (LEMING handles NaN).
  5. Stages and groups: a fraction frac_stage0 of people have no events yet (like
     amyloid-negative people); the rest are uniform over 0..n_events as in gen_data.
     Diagnosis comes from the stage as in gen_data (lowest stages CN, highest AD,
     MCI between), but group sizes are set directly and label_noise lets groups overlap.
     Why: with gen_data's rule and thousands of proteins almost no control is fully
     normal, so the earliest proteins' mixtures collapse (in a 200-protein test with
     run_sim.py's temperatures the earliest events came out reversed).
     frac_stage0=0, label_noise=0 and group_fracs=(0.2, 0.6, 0.2) give gen_data's rule
     (up to ties at the cut-off stages).
  6. Vectorised (no Markov process or Python loops), so 6,177 proteins take seconds.
Defaults are placeholders until the real data's summary statistics are in.
"""
import numpy as np


def gen_data_proteins(n_ppl, n_proteins, sigma_noise=1.0, mean_range=(1.5, 2.5),
                      frac_null=0.5, frac_down=0.5, corr=0.5, module_size=20,
                      frac_missing=0.02, group_fracs=(0.3, 0.5, 0.2), frac_stage0=0.2,
                      label_noise=0.1, seed=None):
    """Simulate n_ppl people x n_proteins proteins.

    group_fracs: fractions of CN, MCI and AD.
    Returns
      X       people x proteins, NaN = missing
      labels  0 = CN (control), 1 = AD (case), 2 = MCI (staged, not used to fit the mixtures)
      stages  true stage = number of events passed (0..n_events)
      truth   S (S[k] = protein at position k, eventful proteins only),
              event_pos (protein -> position, -1 = null), shift (0 = null), module
    """
    rng = np.random.default_rng(seed)

    # True order: which proteins have an event, and in what order
    n_events = int(round(n_proteins * (1 - frac_null)))
    if n_events < 2:
        raise ValueError("need at least 2 proteins with events")
    S = rng.permutation(n_proteins)[:n_events]
    event_pos = np.full(n_proteins, -1)
    event_pos[S] = np.arange(n_events)

    # Abnormal shift: gen_data's U(1.5, 2.5), up or down at random; nulls never shift
    shift = rng.uniform(*mean_range, n_proteins)
    shift[rng.random(n_proteins) < frac_down] *= -1
    shift[event_pos < 0] = 0.0

    # Stages: uniform over 0..n_events (gen_data), but frac_stage0 of people have no events
    stages = rng.integers(0, n_events + 1, n_ppl)
    stages[rng.random(n_ppl) < frac_stage0] = 0

    # Diagnosis from the stage plus label noise: lowest n_cn are CN, highest n_ad are AD
    n_cn = int(round(group_fracs[0] * n_ppl))
    n_ad = int(round(group_fracs[2] * n_ppl))
    rank = np.argsort(stages / n_events + rng.normal(0, label_noise, n_ppl))
    labels = np.full(n_ppl, 2)
    labels[rank[:n_cn]] = 0
    labels[rank[n_ppl - n_ad:]] = 1

    # A protein is abnormal once the person has passed its event
    abnormal = (event_pos >= 0) & (event_pos < stages[:, None])

    # Noise with SD sigma_noise; proteins in the same module correlate at `corr`
    module = rng.permutation(n_proteins) // module_size
    factors = rng.standard_normal((n_ppl, module.max() + 1))
    noise = (np.sqrt(corr) * factors[:, module]
             + np.sqrt(1 - corr) * rng.standard_normal((n_ppl, n_proteins)))
    X = abnormal * shift + sigma_noise * noise

    # Missing completely at random
    X[rng.random(X.shape) < frac_missing] = np.nan

    truth = dict(S=S, event_pos=event_pos, shift=shift, module=module)
    return X, labels, stages, truth


def cohens_d(X, labels):
    """Cohen's d per protein, AD (1) minus CN (0), pooled SD, ignoring NaN."""
    cn, ad = X[labels == 0], X[labels == 1]
    n0, n1 = (~np.isnan(cn)).sum(0), (~np.isnan(ad)).sum(0)
    pooled = np.sqrt(((n0 - 1) * np.nanvar(cn, 0, ddof=1) + (n1 - 1) * np.nanvar(ad, 0, ddof=1))
                     / (n0 + n1 - 2))
    return (np.nanmean(ad, 0) - np.nanmean(cn, 0)) / pooled


def median_best_abs_corr(X, block=500):
    """Median over proteins of the strongest |r| with any other protein.

    Same method as qc/noise_check_b_correlation.py (NaN filled with the median),
    so it compares directly with the real data's 0.618.
    """
    x = np.where(np.isnan(X), np.nanmedian(X, axis=0), X).astype(np.float32)
    z = (x - x.mean(0)) / x.std(0)
    n, p = z.shape
    best = np.empty(p)
    for i in range(0, p, block):
        c = np.abs(z[:, i:i + block].T @ z) / n
        c[np.arange(c.shape[0]), np.arange(i, i + c.shape[0])] = 0
        best[i:i + block] = c.max(axis=1)
    return float(np.median(best))


if __name__ == "__main__":
    # Quick look at one full-size dataset with the default settings
    X, labels, stages, truth = gen_data_proteins(735, 6177, seed=0)
    n_events = int((truth["event_pos"] >= 0).sum())
    print(f"{X.shape[0]} people x {X.shape[1]} proteins, {n_events} with events")
    for lab, name in [(0, "CN"), (2, "MCI"), (1, "AD")]:
        s = stages[labels == lab] / n_events
        print(f"{name}: n = {len(s)}, {np.mean(s == 0):.0%} at stage 0, "
              f"stage / n_events median {np.median(s):.2f} (range {s.min():.2f} to {s.max():.2f})")
    d = np.abs(cohens_d(X, labels))
    print(f"|Cohen's d| CN vs AD: median {np.median(d):.2f}, 90th percentile {np.percentile(d, 90):.2f}")
    print(f"Missing: {np.isnan(X).mean():.1%}")
    print(f"Median best |r| with another protein: {median_best_abs_corr(X):.3f} (real data 0.618)")
