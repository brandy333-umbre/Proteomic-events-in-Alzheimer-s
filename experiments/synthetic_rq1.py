"""RQ1: does LEMING recover a known protein order as the data scale up?

For every combination of the settings given on the command line: simulate data
(experiments/simulate.py), fit LEMING, compare with the truth, and append one row
to results/synthetic/rq1_results.csv.

  python experiments/synthetic_rq1.py                                         # small CPU test
  python experiments/synthetic_rq1.py --features 6177 --people 735 --cuda    # full-size timing
"""
import argparse
import itertools
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from leming import LEMING
from scipy.stats import kendalltau, spearmanr

from simulate import cohens_d, gen_data_proteins, median_best_abs_corr

# Paper settings (Pinnawala et al. 2026, section 5.6). The paper gives one temperature,
# so start = end. With Gumbel scale 0 every Monte Carlo sample is identical, so one
# sample gives the same objective (run_sim.py does the same).
LEMING_PARAMS = dict(n_iters=200, step_size=1e-1, n_sinkhorn=20,
                     temperature_start=1e3, temperature_end=1e3, temperature_prior=1e0,
                     gumbel_scale=0, n_mc_samples=1, use_em=True)
# Simulator settings kept fixed across the grid (placeholders until real summary statistics)
SIM_FIXED = dict(mean_range=(1.5, 2.5), frac_down=0.5, module_size=20,
                 group_fracs=(0.3, 0.5, 0.2), label_noise=0.1)
NOISE = {"low": 0.5, "medium": 1.0, "high": 2.0}   # sigma_noise
OUT = Path(__file__).resolve().parents[1] / "results" / "synthetic" / "rq1_results.csv"


def run_once(n_features, n_people, noise, frac_null, corr, missing, frac_stage0, seed, cuda):
    np.random.seed(seed)      # LEMING's own random draws
    torch.manual_seed(seed)
    X, labels, stages_true, truth = gen_data_proteins(
        n_people, n_features, sigma_noise=NOISE[noise], frac_null=frac_null, corr=corr,
        frac_missing=missing, frac_stage0=frac_stage0, seed=seed, **SIM_FIXED)

    model = LEMING(X=X, labels=labels, cuda=cuda, **LEMING_PARAMS)
    # Time LEMING's per-protein mixture fits on their own (they run on the CPU even
    # with cuda=True). This wraps LEMING's fit_gmms for this model; LEMING is unchanged.
    timing = {}
    fit_gmms = model.fit_gmms

    def timed_fit_gmms(*args, **kwargs):
        t = time.perf_counter()
        fit_gmms(*args, **kwargs)
        timing["gmm"] = time.perf_counter() - t

    model.fit_gmms = timed_fit_gmms

    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    model.train()
    if cuda:
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    with torch.no_grad():   # inference only, so no gradient bookkeeping
        S = model.get_sequence().astype(int)   # S[k] = protein at position k
        # Same temperature and Sinkhorn steps as get_sequence(), so the stages use the same order S
        stages_est, _ = model.predict_stage(X, temperature=model.temperature_end,
                                            n_sinkhorn=model.n_sinkhorn, hard_perm=True)
    t2 = time.perf_counter()

    # Kendall tau on positions, eventful proteins only. [0] because scipy 1.9 has no .statistic
    eventful = truth["event_pos"] >= 0
    pos_est = np.argsort(S)   # protein -> estimated position
    tau = kendalltau(pos_est[eventful], truth["event_pos"][eventful])[0]

    # LEMING's stage k means the first k proteins of S are abnormal. Count how many of those
    # really have events, so both stages are on the same 0..n_events scale (no nulls: unchanged).
    events_passed = np.concatenate([[0], np.cumsum(eventful[S])])
    stages_est_ev = events_passed[stages_est]
    n_events = int(eventful.sum())
    mae = float(np.mean(np.abs(stages_true - stages_est_ev)))

    return dict(
        timestamp=datetime.now().isoformat(timespec="seconds"), seed=seed,
        n_features=n_features, n_people=n_people, n_events=n_events,
        n_cn=int((labels == 0).sum()), n_mci=int((labels == 2).sum()), n_ad=int((labels == 1).sum()),
        noise=noise, sigma_noise=NOISE[noise],
        d_min=SIM_FIXED["mean_range"][0] / NOISE[noise], d_max=SIM_FIXED["mean_range"][1] / NOISE[noise],
        frac_null=frac_null, corr=corr, missing=missing, frac_stage0=frac_stage0, **SIM_FIXED,
        median_abs_d_cn_ad=float(np.nanmedian(np.abs(cohens_d(X, labels)))),
        median_best_abs_r=median_best_abs_corr(X),
        **LEMING_PARAMS,
        device=torch.cuda.get_device_name(0) if cuda else "cpu",
        kendall_tau=tau,
        stage_spearman=spearmanr(stages_true, stages_est_ev)[0],
        stage_mae=mae, stage_mae_frac=mae / n_events,
        final_elbo=-model.loss_trace[-1].item(),
        runtime_s=t2 - t0, gmm_s=timing["gmm"], train_s=t1 - t0, inference_s=t2 - t1,
        gpu_peak_gb=torch.cuda.max_memory_allocated() / 1e9 if cuda else np.nan,
    )


def append_row(row, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame([row])
    if path.exists() and pd.read_csv(path, nrows=0).columns.tolist() != df.columns.tolist():
        raise SystemExit(f"{path} has different columns; rename it or use --out")
    with np.errstate(invalid="ignore"):   # numpy 1.24 warns when pandas writes a NaN
        df.to_csv(path, mode="a", header=not path.exists(), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--features", type=int, nargs="+", default=[10, 50, 200])
    p.add_argument("--people", type=int, nargs="+", default=[100, 300, 735])
    p.add_argument("--noise", nargs="+", default=["medium"], choices=list(NOISE))
    p.add_argument("--frac-null", type=float, nargs="+", default=[0.5])
    p.add_argument("--corr", type=float, nargs="+", default=[0.5])
    p.add_argument("--missing", type=float, nargs="+", default=[0.02])
    p.add_argument("--frac-stage0", type=float, nargs="+", default=[0.2])
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--cuda", action="store_true")
    p.add_argument("--out", type=Path, default=OUT)
    args = p.parse_args()
    if args.cuda and not torch.cuda.is_available():
        raise SystemExit("--cuda given but torch can't see a GPU")

    grid = list(itertools.product(args.features, args.people, args.noise, args.frac_null,
                                  args.corr, args.missing, args.frac_stage0, args.seeds))
    for i, setting in enumerate(grid, 1):
        row = run_once(*setting, cuda=args.cuda)
        append_row(row, args.out)
        print(f"[{i}/{len(grid)}] {row['n_features']} proteins x {row['n_people']} people, "
              f"{row['noise']} noise, seed {row['seed']}: tau {row['kendall_tau']:.3f}, "
              f"stage rho {row['stage_spearman']:.3f}, {row['runtime_s']:.1f} s "
              f"(mixtures {row['gmm_s']:.1f} s)", flush=True)
    print(f"Results: {args.out}")
