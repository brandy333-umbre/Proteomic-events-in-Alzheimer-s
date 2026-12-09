# Based on examples/run_sim.py by Peter Wijeratne (p.wijeratne@sussex.ac.uk).
# CHANGED: simulates proteomics-like data, runs on the GPU, saves results instead of opening windows.
# Usage: python experiments/run_sim_proteomics.py [seed] [n_proteins] [n_people]
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # CHANGED: save plots to files (no windows in WSL)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy as sp
import torch

from leming import LEMING

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 42
n_fts = int(sys.argv[2]) if len(sys.argv) > 2 else 500   # CHANGED: proteins (real data: 6,177)
n_ppl = int(sys.argv[3]) if len(sys.argv) > 3 else 735   # CHANGED: people (real data: 735)
np.random.seed(seed)
torch.manual_seed(seed)
RESULTS = Path(__file__).resolve().parents[1] / "results" / "synthetic"
RESULTS.mkdir(parents=True, exist_ok=True)


def gen_protein_data(n_ppl, n_fts, rng, frac_null=0.3, n_factors=10, factor_sd=0.5, frac_missing=0.02):
    """CHANGED (replaces gen_data): proteomics-like data. Settings are placeholders until
    the real data's summary statistics are available.

    - 30% of proteins never change (null); the rest change once, in a random true order
    - effect sizes are mostly modest (Cohen's d from 0.2, median about 0.55), up or down
    - proteins share variation through latent factors, so they are correlated like real CSF proteins
    - 2% of values are missing at random (LEMING ignores missing values)
    """
    n_events = round(n_fts * (1 - frac_null))
    S_true = rng.choice(n_fts, n_events, replace=False)        # S_true[k] = protein whose event is k-th
    pos_true = np.full(n_fts, np.inf)
    pos_true[S_true] = np.arange(n_events)                     # each protein's event position (inf = never)
    d = np.zeros(n_fts)
    d[S_true] = (0.2 + rng.exponential(0.5, n_events)) * rng.choice([-1, 1], n_events)
    stages = rng.integers(0, n_events + 1, n_ppl)              # number of events each person has passed
    abnormal = pos_true[None, :] < stages[:, None]             # people x proteins: event already happened?
    shared = rng.normal(size=(n_ppl, n_factors)) @ rng.normal(0, factor_sd, (n_factors, n_fts))
    X = (shared + rng.normal(size=(n_ppl, n_fts))) / np.sqrt(1 + n_factors * factor_sd ** 2) + abnormal * d
    X[rng.random(X.shape) < frac_missing] = np.nan
    labels = np.full(n_ppl, 2)                                 # 2 = in between (MCI-like): staged, not used to fit
    labels[stages < round(0.2 * n_events)] = 0                 # controls (same rule as gen_data)
    labels[stages > round(0.8 * n_events)] = 1                 # cases
    return X, labels, stages, S_true


if __name__ == "__main__":

    # model parameters (unchanged)
    n_sinkhorn = 20
    temperature_start = 1E1
    temperature_end = 1E0
    temperature_prior = 1E0
    gumbel_scale = 0
    n_mc_samples = 100 if gumbel_scale > 0 else 1
    n_iters = 100
    step_size = 1E-1
    cuda = torch.cuda.is_available()  # CHANGED: use the GPU if there is one

    print('Generating simulated proteomics data...')
    X0, labels, stages_true, S_true = gen_protein_data(n_ppl, n_fts, np.random.default_rng(seed))
    print(f'n_ppl {n_ppl}, n_fts {n_fts} ({len(S_true)} with an event), controls {np.sum(labels == 0)}, '
          f'cases {np.sum(labels == 1)}, other {np.sum(labels == 2)}, device {"GPU" if cuda else "CPU"}')

    print("Training LEMING...")
    model = LEMING(X=X0,
                   labels=labels,
                   n_sinkhorn=n_sinkhorn,
                   temperature_start=temperature_start,
                   temperature_end=temperature_end,
                   temperature_prior=temperature_prior,
                   gumbel_scale=gumbel_scale,
                   n_mc_samples=n_mc_samples,
                   n_iters=n_iters,
                   step_size=step_size,
                   use_em=True,
                   cuda=cuda,
                   verbose=True)
    start = time.perf_counter()
    model.train()
    if cuda:
        torch.cuda.synchronize()
    runtime = time.perf_counter() - start

    # CHANGED: point estimates only. Sampling, soft staging and confusion matrices are very slow
    # with thousands of proteins, and soft staging / confusion_soft don't run on the GPU.
    S = model.get_sequence()
    stages_hard, _ = model.predict_stage(X0, hard_perm=True)

    # CHANGED: compare each protein's position (not the raw sequences), only proteins with a true event;
    # staging is compared with Spearman correlation, since exact matches are rare with hundreds of stages
    pos_est = np.argsort(S)                                    # protein -> estimated position
    tau = sp.stats.kendalltau(pos_est[S_true], np.arange(len(S_true)))[0]
    rho = sp.stats.spearmanr(stages_hard, stages_true)[0]
    elbo = -model.loss_trace[-1].item()
    print(f'Sequence Kendall tau (proteins with an event): {tau:.3f}')
    print(f'Staging Spearman rho: {rho:.3f}')
    print(f'Training time: {runtime:.1f} s on {"GPU" if cuda else "CPU"}, final ELBO {elbo:.1f}')

    # CHANGED: add one row per run to a results table
    row = dict(seed=seed, n_ppl=n_ppl, n_fts=n_fts, n_events=len(S_true), device="GPU" if cuda else "CPU",
               n_iters=n_iters, step_size=step_size, n_sinkhorn=n_sinkhorn, temperature_start=temperature_start,
               temperature_end=temperature_end, kendall_tau=tau, staging_spearman=rho, runtime_s=runtime,
               final_elbo=elbo)
    out = RESULTS / "run_sim_proteomics.csv"
    pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)

    # CHANGED: save plots instead of showing them
    tag = f"p{n_fts}_n{n_ppl}_s{seed}"
    model.plot_loss()
    plt.savefig(RESULTS / f"loss_{tag}.png", dpi=150)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.5))
    ax1.scatter(np.arange(len(S_true)), pos_est[S_true], s=4)
    ax1.set_xlabel("True position")
    ax1.set_ylabel("Estimated position")
    ax1.set_title(f"Event order (Kendall tau {tau:.2f})")
    ax2.scatter(stages_true, stages_hard, s=4, alpha=0.5)
    ax2.set_xlabel("True stage")
    ax2.set_ylabel("Estimated stage")
    ax2.set_title(f"Staging (Spearman rho {rho:.2f})")
    fig.tight_layout()
    fig.savefig(RESULTS / f"recovery_{tag}.png", dpi=150)
    print(f"Saved results and plots to {RESULTS}")
