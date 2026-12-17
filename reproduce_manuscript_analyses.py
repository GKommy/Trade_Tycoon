"""
Statistical Analysis Script for:
"Beyond Playing the Game: Social Interaction and Contextualisation in Simulation-Based Business Learning"

Input workbook (in the same directory):
  Trade_Tycoon_AnonymisedSurvey.xlsx
    - Sheet 'data_dictionary': variable descriptions, scales, and scoring rules
    - Sheet 'trade_tycoon_anonymised_n42': all N = 42 unique matched participants across 6 waves
      (primary verified-interval sample N = 33 excludes Waves 4 and 5 [n = 9]; full N = 42 retained
      for sensitivity analyses)
    - Sheet 'unmatched_pre_baseline_n16': n = 16 unique unmatched pre-game respondents

Computes and prints all manuscript statistical results derived from the public workbook
(Sections 3.2-3.4, Section 4, and Tables 3-8):
  - Sample demographics, 6 chronological waves, baseline attrition (N = 33 vs. n = 16),
    and invariant post-game responder diagnostics (11 of 33/42) (Section 3.2, Section 4.4)
  - Scale internal consistency (Cronbach's alpha and standardized one-factor principal-axis
    McDonald's omega), parallel analysis dimensionality checks, HTMT discriminant validity
    ratios with 5,000-resample bootstrap 95% CIs, and Harman's single-factor checks (Table 3, Section 3.3)
  - Descriptive statistics, skewness, ceiling proportions, and zero-order Pearson correlations
    for the primary N = 33 sample (Table 4)
  - Paired pre-post t tests, Wilcoxon signed-rank tests, 10,000-resample bootstrap 95% CIs for
    mean gains and Cohen's dz, and Holm-adjusted item-level paired tests for N = 33 (Table 5, Section 4.1)
  - Primary baseline-adjusted path models (Equations 1-3, N = 33) with HC3 standard errors,
    95% CIs, VIFs, Shapiro-Wilk residual tests, 10,000-resample bootstrap indirect and direct
    95% CIs, SI minus PGA direct slope contrast, and ANCOVA equivalence (Table 6, Section 4.2)
  - Exploratory domain-specific path models and same-participant cross-domain indirect
    difference bootstrap 95% CI for N = 33 (Table 7, Section 4.3)
  - Robustness and sensitivity specifications (Table 8, Section 4.4): demographic controls (N = 33),
    wave fixed effects (4 waves, N = 33), exact integer-sum rank regression (N = 33),
    excluding 11 invariant post-game responders (N = 22), excluding largest wave Wave 6 (N = 20),
    full matched sample including Waves 4-5 (N = 42), full matched sample excluding 11 invariant
    responders (N = 31), raw-gain models without baseline adjustment (N = 33 and N = 42), leave-one-wave-out
    (4 verified waves), leave-one-participant-out (33 refits), and precision/MDE diagnostics.

Usage:
    python reproduce_manuscript_analyses.py
    python reproduce_manuscript_analyses.py --save-json results.json
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

HERE = Path(__file__).resolve().parent
XLSX_PATH = HERE / "Trade_Tycoon_AnonymisedSurvey.xlsx"
SEED = 20260820


def z(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std(ddof=1)


def cronbach_alpha(X):
    X = np.asarray(X, float)
    k = X.shape[1]
    return float(k / (k - 1) * (1.0 - X.var(axis=0, ddof=1).sum() / X.sum(axis=1).var(ddof=1)))


def mcdonald_omega_fa(X):
    """One-factor McDonald's omega total via iterative principal-axis factoring on standardized items."""
    X = np.asarray(X, float)
    R = np.corrcoef(X, rowvar=False)
    h2 = np.clip(1.0 - 1.0 / np.diag(np.linalg.inv(R)), 0.01, 0.99)
    for _ in range(300):
        R_red = R.copy()
        np.fill_diagonal(R_red, h2)
        vals, vecs = np.linalg.eigh(R_red)
        lam = vecs[:, -1] * math.sqrt(max(float(vals[-1]), 0.0))
        if lam.sum() < 0:
            lam = -lam
        new_h2 = np.clip(lam ** 2, 0.0, 0.999)
        if np.max(np.abs(new_h2 - h2)) < 1e-10:
            break
        h2 = new_h2
    sum_lam_sq = float(lam.sum() ** 2)
    sum_err = float(np.sum(1.0 - lam ** 2))
    return sum_lam_sq / (sum_lam_sq + sum_err)


def parallel_analysis(X, draws=2000, percentile=95, seed=SEED):
    """Horn's parallel analysis comparing observed correlation eigenvalues against random normal eigenvalues."""
    X = np.asarray(X, float)
    n, k = X.shape
    obs_eigs = np.sort(np.linalg.eigvalsh(np.corrcoef(X, rowvar=False)))[::-1]
    rng = np.random.default_rng(seed)
    sim_eigs = np.empty((draws, k))
    for i in range(draws):
        Z_sim = rng.standard_normal((n, k))
        sim_eigs[i] = np.sort(np.linalg.eigvalsh(np.corrcoef(Z_sim, rowvar=False)))[::-1]
    thresholds = np.percentile(sim_eigs, percentile, axis=0)
    n_retained = int(np.sum(obs_eigs > thresholds))
    return {
        "n_retained": n_retained,
        "obs_eig_1": float(obs_eigs[0]),
        "thr_eig_1": float(thresholds[0]),
        "obs_eig_2": float(obs_eigs[1]),
        "thr_eig_2": float(thresholds[1]),
    }


def htmt(X, Y):
    C = np.corrcoef(np.column_stack([X, Y]), rowvar=False)
    ka, kb = X.shape[1], Y.shape[1]
    het = np.abs(C[:ka, ka:]).ravel()
    ma = np.abs(C[:ka, :ka][np.triu_indices(ka, 1)])
    mb = np.abs(C[ka:, ka:][np.triu_indices(kb, 1)])
    return float(np.mean(het) / math.sqrt(np.mean(ma) * np.mean(mb)))


def bootstrap_htmt(X, Y, draws=5000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(X)
    vals = []
    for _ in range(draws):
        idx = rng.integers(0, n, n)
        if np.any(X[idx].std(axis=0) == 0) or np.any(Y[idx].std(axis=0) == 0):
            continue
        v = htmt(X[idx], Y[idx])
        if np.isfinite(v):
            vals.append(v)
    return [float(q) for q in np.quantile(vals, [0.025, 0.975])], len(vals), draws


def ols_hc3(y, predictors, standardize=True):
    y_arr = z(y) if standardize else np.asarray(y, float)
    preds = [z(v) if standardize else np.asarray(v, float) for v in predictors]
    X = np.column_stack([np.ones(len(y_arr))] + preds)
    xtx_inv = np.linalg.inv(X.T @ X)
    beta = xtx_inv @ X.T @ y_arr
    resid = y_arr - X @ beta
    h = np.sum((X @ xtx_inv) * X, axis=1)
    meat = X.T @ ((resid / (1.0 - h))[:, None] ** 2 * X)
    cov = xtx_inv @ meat @ xtx_inv
    se = np.sqrt(np.diag(cov))
    p = np.array([math.erfc(abs(v) / math.sqrt(2.0)) for v in beta / se])
    r2 = 1.0 - np.sum(resid ** 2) / np.sum((y_arr - y_arr.mean()) ** 2)
    n, k = len(y_arr), len(predictors)
    adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1)
    sw_w, sw_p = stats.shapiro(resid)
    return {
        "beta": beta, "se": se, "cov": cov, "p": p,
        "ci_low": beta - 1.96 * se, "ci_high": beta + 1.96 * se,
        "r2": float(r2), "adj_r2": float(adj_r2), "resid": resid,
        "shapiro_w": float(sw_w), "shapiro_p": float(sw_p),
    }


def fit_std_coeff(y, predictors):
    y_arr = z(y)
    X = np.column_stack([np.ones(len(y_arr))] + [z(v) for v in predictors])
    return (np.linalg.inv(X.T @ X) @ X.T @ y_arr)[1:]


def bootstrap_indirect(ctx, y, cga, si, baseline, draws=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    res = np.full((draws, 2), np.nan)
    for i in range(draws):
        idx = rng.integers(0, n, n)
        if any(arr[idx].std() == 0 for arr in (ctx, y, cga, si, baseline)):
            continue
        a_p = fit_std_coeff(ctx[idx], [cga[idx], si[idx], baseline[idx]])
        b_p = fit_std_coeff(y[idx], [cga[idx], si[idx], ctx[idx], baseline[idx]])
        res[i] = [a_p[0] * b_p[2], a_p[1] * b_p[2]]
    valid_draws = int(np.sum(~np.isnan(res[:, 0])))
    return np.nanquantile(res, [0.025, 0.975], axis=0), valid_draws, draws


def bootstrap_direct_and_indirect(ctx, y, cga, si, baseline, draws=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    a_mat = np.full((draws, 2), np.nan)
    b_mat = np.full((draws, 3), np.nan)
    ind_mat = np.full((draws, 2), np.nan)
    for i in range(draws):
        idx = rng.integers(0, n, n)
        if any(arr[idx].std() == 0 for arr in (ctx, y, cga, si, baseline)):
            continue
        a_p = fit_std_coeff(ctx[idx], [cga[idx], si[idx], baseline[idx]])
        b_p = fit_std_coeff(y[idx], [cga[idx], si[idx], ctx[idx], baseline[idx]])
        a_mat[i] = a_p[:2]
        b_mat[i] = b_p[:3]
        ind_mat[i] = [a_p[0] * b_p[2], a_p[1] * b_p[2]]
    valid_draws = int(np.sum(~np.isnan(ind_mat[:, 0])))
    return {
        "a_pga_ci": [float(x) for x in np.nanquantile(a_mat[:, 0], [0.025, 0.975])],
        "a_si_ci": [float(x) for x in np.nanquantile(a_mat[:, 1], [0.025, 0.975])],
        "b_pga_ci": [float(x) for x in np.nanquantile(b_mat[:, 0], [0.025, 0.975])],
        "b_si_ci": [float(x) for x in np.nanquantile(b_mat[:, 1], [0.025, 0.975])],
        "b_ctx_ci": [float(x) for x in np.nanquantile(b_mat[:, 2], [0.025, 0.975])],
        "ind_pga_ci": [float(x) for x in np.nanquantile(ind_mat[:, 0], [0.025, 0.975])],
        "ind_si_ci": [float(x) for x in np.nanquantile(ind_mat[:, 1], [0.025, 0.975])],
        "valid_draws": valid_draws,
        "draws": draws,
    }


def compute_vifs(names, arrays):
    X = np.column_stack([z(v) for v in arrays])
    inv_r = np.linalg.inv(np.corrcoef(X, rowvar=False))
    return {nm: float(val) for nm, val in zip(names, np.diag(inv_r))}


def pack_eq(eq, names):
    out = {
        "r2": float(eq["r2"]),
        "adj_r2": float(eq["adj_r2"]),
        "shapiro_w": float(eq["shapiro_w"]),
        "shapiro_p": float(eq["shapiro_p"]),
        "paths": {},
    }
    for i, nm in enumerate(names, 1):
        out["paths"][nm] = {
            "beta": float(eq["beta"][i]),
            "se": float(eq["se"][i]),
            "ci_low": float(eq["ci_low"][i]),
            "ci_high": float(eq["ci_high"][i]),
            "p": float(eq["p"][i]),
        }
    return out


def pack_rob(m_fit, y_fit):
    return {
        "PGA_CTX": [float(m_fit["beta"][1]), float(m_fit["p"][1])],
        "SI_CTX": [float(m_fit["beta"][2]), float(m_fit["p"][2])],
        "PGA_GAIN": [float(y_fit["beta"][1]), float(y_fit["p"][1])],
        "SI_GAIN": [float(y_fit["beta"][2]), float(y_fit["p"][2])],
        "CTX_GAIN": [float(y_fit["beta"][3]), float(y_fit["p"][3])],
    }


def fmt_p(p):
    return "< .001" if p < 0.001 else f"{p:.3f}"


def run_all():
    df42 = pd.read_excel(XLSX_PATH, sheet_name="trade_tycoon_anonymised_n42")
    unmatched = pd.read_excel(XLSX_PATH, sheet_name="unmatched_pre_baseline_n16")
    df42["collection_date"] = pd.to_datetime(df42["collection_date"]).dt.strftime("%Y-%m-%d")

    pre10_cols = [f"pre_sc_{k}" for k in range(1, 6)] + [f"pre_fin_{k}" for k in range(1, 6)]
    post20_cols = (
        [f"pga_{k}" for k in range(1, 4)]
        + [f"si_{k}" for k in range(1, 5)]
        + [f"ctx_{k}" for k in range(1, 4)]
        + [f"post_sc_{k}" for k in range(1, 6)]
        + [f"post_fin_{k}" for k in range(1, 6)]
    )
    df42["is_invariant_post20"] = df42[post20_cols].nunique(axis=1) == 1
    df42["pre10_within_sd"] = df42[pre10_cols].std(axis=1, ddof=1)
    df42["pre10_nunique"] = df42[pre10_cols].nunique(axis=1)

    # Primary verified-interval analytic sample (N = 33; excludes short-interval Waves 4 & 5)
    df = df42[~df42["collection_wave"].isin(["Wave_4", "Wave_5"])].reset_index(drop=True)
    df22 = df[~df["is_invariant_post20"]].reset_index(drop=True)
    df31 = df42[~df42["is_invariant_post20"]].reset_index(drop=True)

    results = {}

    # 1. Sample, Waves, & Invariant Responder Screening (Section 3.2 & Section 4.4)
    waves_all = []
    for w, g in df42.groupby("collection_wave", sort=True):
        waves_all.append({
            "wave": w, "date": g["collection_date"].iloc[0], "n": int(len(g)),
            "in_primary_n33": w not in ("Wave_4", "Wave_5"),
            "mean_gain_int": float(g["gain_integrated"].mean()),
            "mean_gain_sc": float(g["gain_sc"].mean()),
            "mean_gain_fr": float(g["gain_fin"].mean()),
            "n_invariant_post20": int(g["is_invariant_post20"].sum()),
        })
    inv_df = df[df["is_invariant_post20"]]
    noninv_df = df[~df["is_invariant_post20"]]
    results["sample"] = {
        "n_primary": int(len(df)),
        "n_full_matched": int(len(df42)),
        "n_excluded_short_interval": int(len(df42) - len(df)),
        "n_unmatched_pre": int(len(unmatched)),
        "gender_counts_n33": df["gender"].value_counts().to_dict(),
        "exp_counts_n33": df["prior_board_game_experience"].value_counts().to_dict(),
        "waves_all": waves_all,
        "invariant_post20_diagnostics": {
            "n_invariant_in_n33": int(len(inv_df)),
            "n_all5": int((inv_df["post_integrated_mean"] == 5.0).sum()),
            "n_varied_on_pre10": int((inv_df["pre10_nunique"] >= 2).sum()),
            "inv_pre10_sd_mean": float(inv_df["pre10_within_sd"].mean()),
            "inv_pre10_sd_median": float(inv_df["pre10_within_sd"].median()),
            "noninv_n22_pre10_sd_mean": float(noninv_df["pre10_within_sd"].mean()),
            "noninv_n22_pre10_sd_median": float(noninv_df["pre10_within_sd"].median()),
        },
    }

    # 2. Item matrices & Measurement diagnostics for Primary N = 33 (Table 3 & Section 3.3.4)
    X_pga = df[[f"pga_{k}" for k in range(1, 4)]].to_numpy(float)
    X_si = df[[f"si_{k}" for k in range(1, 5)]].to_numpy(float)
    X_ctx = df[[f"ctx_{k}" for k in range(1, 4)]].to_numpy(float)
    X_pre_sc = df[[f"pre_sc_{k}" for k in range(1, 6)]].to_numpy(float)
    X_pre_fr = df[[f"pre_fin_{k}" for k in range(1, 6)]].to_numpy(float)
    X_post_sc = df[[f"post_sc_{k}" for k in range(1, 6)]].to_numpy(float)
    X_post_fr = df[[f"post_fin_{k}" for k in range(1, 6)]].to_numpy(float)
    X_pre_all = np.hstack([X_pre_sc, X_pre_fr])
    X_post_all = np.hstack([X_post_sc, X_post_fr])
    X_gain_sc = X_post_sc - X_pre_sc
    X_gain_fr = X_post_fr - X_pre_fr
    X_gain_all = X_post_all - X_pre_all

    reliab = {}
    for nm, X in [
        ("pga", X_pga), ("si", X_si), ("ctx", X_ctx),
        ("pre_sc", X_pre_sc), ("pre_fr", X_pre_fr), ("pre_integrated", X_pre_all),
        ("post_sc", X_post_sc), ("post_fr", X_post_fr), ("post_integrated", X_post_all),
        ("gain_sc", X_gain_sc), ("gain_fr", X_gain_fr), ("gain_integrated", X_gain_all),
    ]:
        pa = parallel_analysis(X, draws=2000, percentile=95, seed=SEED)
        reliab[nm] = {
            "items": int(X.shape[1]),
            "alpha": cronbach_alpha(X),
            "omega": mcdonald_omega_fa(X),
            "parallel_analysis": pa,
        }

    htmt_res = {}
    for nm, A, B in [
        ("PGA_SI", X_pga, X_si), ("PGA_CTX", X_pga, X_ctx), ("SI_CTX", X_si, X_ctx),
        ("CTX_GainIntegrated", X_ctx, X_gain_all), ("CTX_GainSC", X_ctx, X_gain_sc), ("CTX_GainFR", X_ctx, X_gain_fr),
        ("CTX_PostIntegrated", X_ctx, X_post_all), ("CTX_PostSC", X_ctx, X_post_sc), ("CTX_PostFR", X_ctx, X_post_fr),
        ("PreSC_PreFR", X_pre_sc, X_pre_fr), ("PostSC_PostFR", X_post_sc, X_post_fr), ("GainSC_GainFR", X_gain_sc, X_gain_fr),
    ]:
        ci_h, valid_h, draws_h = bootstrap_htmt(A, B, draws=5000)
        htmt_res[nm] = {"point": htmt(A, B), "boot_ci": ci_h, "valid_draws": valid_h, "draws": draws_h}

    eig20 = np.sort(np.linalg.eigvalsh(np.corrcoef(np.hstack([X_pga, X_si, X_ctx, X_post_all]), rowvar=False)))[::-1]
    eig10 = np.sort(np.linalg.eigvalsh(np.corrcoef(np.hstack([X_pga, X_si, X_ctx]), rowvar=False)))[::-1]
    results["measurement"] = {
        "reliability": reliab,
        "htmt": htmt_res,
        "harman_post_20_pct": float(eig20[0] / 20.0 * 100.0),
        "harman_process_10_pct": float(eig10[0] / 10.0 * 100.0),
    }

    # 3. Distributions & Correlations for Primary N = 33 (Table 4)
    var_cols = [
        "pga_mean", "si_mean", "ctx_mean", "post_sc_mean", "post_fin_mean",
        "pre_sc_mean", "gain_sc", "pre_fin_mean", "gain_fin",
        "pre_integrated_mean", "post_integrated_mean", "gain_integrated",
    ]
    dist = {}
    for c in var_cols:
        s = df[c]
        dist[c] = {
            "mean": float(s.mean()), "sd": float(s.std(ddof=1)),
            "median": float(s.median()), "skew": float(s.skew()),
            "n_at_5": int((s == 5.0).sum()), "pct_at_5": float((s == 5.0).mean() * 100),
            "n_ge_45": int((s >= 4.5).sum()), "pct_ge_45": float((s >= 4.5).mean() * 100),
        }
    corr_r, corr_p = {}, {}
    for c1 in var_cols:
        corr_r[c1], corr_p[c1] = {}, {}
        for c2 in var_cols:
            rv, pv = stats.pearsonr(df[c1], df[c2])
            corr_r[c1][c2] = float(rv)
            corr_p[c1][c2] = float(pv)
    results["distributions"] = dist
    results["correlations"] = {"r": corr_r, "p": corr_p}

    # 4. Paired Pre-Post Changes for Primary N = 33 (Table 5 & Section 4.1)
    paired = {}
    for nm, pre_c, post_c in [
        ("supply_chain", "pre_sc_mean", "post_sc_mean"),
        ("finance_risk", "pre_fin_mean", "post_fin_mean"),
        ("integrated", "pre_integrated_mean", "post_integrated_mean"),
    ]:
        pre_v, post_v = df[pre_c].values, df[post_c].values
        diff = post_v - pre_v
        t_v, p_v = stats.ttest_rel(post_v, pre_v)
        scale_k = 10 if nm == "integrated" else 5
        _, w_p = stats.wilcoxon(np.rint(diff * scale_k).astype(int))
        rng_m = np.random.default_rng(SEED)
        b_mean = np.array([diff[rng_m.integers(0, len(diff), len(diff))].mean() for _ in range(10000)])
        rng_d = np.random.default_rng(SEED)
        b_dz = np.empty(10000)
        for i in range(10000):
            s = diff[rng_d.integers(0, len(diff), len(diff))]
            b_dz[i] = s.mean() / s.std(ddof=1)
        paired[nm] = {
            "pre_mean": float(pre_v.mean()), "pre_sd": float(pre_v.std(ddof=1)),
            "post_mean": float(post_v.mean()), "post_sd": float(post_v.std(ddof=1)),
            "gain_mean": float(diff.mean()),
            "gain_ci": [float(x) for x in np.quantile(b_mean, [0.025, 0.975])],
            "t": float(t_v), "p": float(p_v), "wilcoxon_p": float(w_p),
            "dz": float(diff.mean() / diff.std(ddof=1)),
            "dz_ci": [float(x) for x in np.quantile(b_dz, [0.025, 0.975])],
        }
    results["paired"] = paired

    # Item-level Holm-adjusted paired tests (N = 33)
    item_specs = [
        ("SC1", "pre_sc_1", "post_sc_1", "Familiarity with supply chain & components"),
        ("SC2", "pre_sc_2", "post_sc_2", "Connections among production, transport & sales"),
        ("SC3", "pre_sc_3", "post_sc_3", "Role of inventory in operations"),
        ("SC4", "pre_sc_4", "post_sc_4", "Transport route cost-return implications"),
        ("SC5", "pre_sc_5", "post_sc_5", "Supply-chain & logistics uncertainties/risks"),
        ("FR1", "pre_fin_1", "post_fin_1", "Diversifying initial funds across products"),
        ("FR2", "pre_fin_2", "post_fin_2", "Keeping cash reserves for unexpected needs"),
        ("FR3", "pre_fin_3", "post_fin_3", "Weighing risk-return trade-offs before decisions"),
        ("FR4", "pre_fin_4", "post_fin_4", "Adjusting production/inventory to demand fluctuations"),
        ("FR5", "pre_fin_5", "post_fin_5", "Adjusting strategy to hedge against changing risk"),
    ]
    item_rows, raw_ps = [], []
    for code, cpre, cpost, desc in item_specs:
        d = df[cpost].values - df[cpre].values
        tv, pv = stats.ttest_rel(df[cpost].values, df[cpre].values)
        raw_ps.append(float(pv))
        item_rows.append({
            "item": code, "description": desc,
            "pre_mean": float(df[cpre].mean()), "pre_sd": float(df[cpre].std(ddof=1)),
            "post_mean": float(df[cpost].mean()), "post_sd": float(df[cpost].std(ddof=1)),
            "gain_mean": float(d.mean()), "dz": float(d.mean() / d.std(ddof=1)),
            "t": float(tv), "p_raw": float(pv),
            "post_pct_at_5": float((df[cpost] == 5).mean() * 100),
        })
    order = np.argsort(raw_ps)
    holm_p = np.empty(len(raw_ps))
    rmax = 0.0
    for rk, idx_i in enumerate(order):
        rmax = max(rmax, min(1.0, raw_ps[idx_i] * (len(raw_ps) - rk)))
        holm_p[idx_i] = rmax
    for i_r, hp in enumerate(holm_p):
        item_rows[i_r]["p_holm"] = float(hp)
    results["item_paired"] = item_rows

    # 5. Baseline Attrition Comparisons (Primary N = 33 vs. Unmatched Pre n = 16)
    def welch(x, y):
        tv, pv = stats.ttest_ind(x, y, equal_var=False)
        pooled = math.sqrt(((len(x) - 1) * np.var(x, ddof=1) + (len(y) - 1) * np.var(y, ddof=1)) / (len(x) + len(y) - 2))
        return {
            "matched_mean": float(np.mean(x)), "matched_sd": float(np.std(x, ddof=1)),
            "unmatched_mean": float(np.mean(y)), "unmatched_sd": float(np.std(y, ddof=1)),
            "welch_t": float(tv), "p": float(pv), "d": float((np.mean(x) - np.mean(y)) / pooled),
        }
    results["attrition"] = {
        "supply_chain": welch(df["pre_sc_mean"].values, unmatched["pre_sc_mean"].values),
        "finance_risk": welch(df["pre_fin_mean"].values, unmatched["pre_fin_mean"].values),
        "integrated": welch(df["pre_integrated_mean"].values, unmatched["pre_integrated_mean"].values),
    }

    # 6. Primary Path Model (Table 6 & Section 4.2, N = 33)
    pga, si, ctx = df["pga_mean"].values, df["si_mean"].values, df["ctx_mean"].values
    pre, post, gain = df["pre_integrated_mean"].values, df["post_integrated_mean"].values, df["gain_integrated"].values

    eq1 = ols_hc3(gain, [pga, si, pre])
    eq2 = ols_hc3(ctx, [pga, si, pre])
    eq3 = ols_hc3(gain, [pga, si, ctx, pre])
    boot_all = bootstrap_direct_and_indirect(ctx, gain, pga, si, pre, draws=10000)

    diff_si_pga = float(eq3["beta"][2] - eq3["beta"][1])
    se_diff = math.sqrt(float(eq3["cov"][2, 2] + eq3["cov"][1, 1] - 2.0 * eq3["cov"][1, 2]))
    p_diff = math.erfc(abs(diff_si_pga / se_diff) / math.sqrt(2.0))

    eq3_gain_raw = ols_hc3(gain, [pga, si, ctx, pre], standardize=False)
    eq3_post_raw = ols_hc3(post, [pga, si, ctx, pre], standardize=False)

    results["primary_path"] = {
        "eq1_total": pack_eq(eq1, ["PGA", "SI", "PRE"]),
        "eq2_mediator": pack_eq(eq2, ["PGA", "SI", "PRE"]),
        "eq3_direct": pack_eq(eq3, ["PGA", "SI", "CTX", "PRE"]),
        "indirect": {
            "SI_via_CTX": {"estimate": float(eq2["beta"][2] * eq3["beta"][3]), "boot_ci": boot_all["ind_si_ci"]},
            "PGA_via_CTX": {"estimate": float(eq2["beta"][1] * eq3["beta"][3]), "boot_ci": boot_all["ind_pga_ci"]},
        },
        "boot_direct_cis": boot_all,
        "direct_si_minus_pga": {
            "diff": diff_si_pga,
            "ci": [diff_si_pga - 1.96 * se_diff, diff_si_pga + 1.96 * se_diff],
            "p": p_diff,
        },
        "vif_eq2": compute_vifs(["PGA", "SI", "PRE"], [pga, si, pre]),
        "vif_eq3": compute_vifs(["PGA", "SI", "CTX", "PRE"], [pga, si, ctx, pre]),
        "ancova_max_coef_diff": float(np.max(np.abs(eq3_gain_raw["beta"][1:4] - eq3_post_raw["beta"][1:4]))),
    }

    # 7. Exploratory Domain-Specific Models & Cross-Domain Contrast (Table 7 & Section 4.3, N = 33)
    dom = {}
    for nm, pc, gc in [("supply_chain", "pre_sc_mean", "gain_sc"), ("finance_risk", "pre_fin_mean", "gain_fin")]:
        dp, dg = df[pc].values, df[gc].values
        d_tot = ols_hc3(dg, [pga, si, dp])
        d_m = ols_hc3(ctx, [pga, si, dp])
        d_y = ols_hc3(dg, [pga, si, ctx, dp])
        d_ci, d_valid, d_draws = bootstrap_indirect(ctx, dg, pga, si, dp, draws=10000)
        dom[nm] = {
            "total": pack_eq(d_tot, ["PGA", "SI", "PRE"]),
            "mediator": pack_eq(d_m, ["PGA", "SI", "PRE"]),
            "direct": pack_eq(d_y, ["PGA", "SI", "CTX", "PRE"]),
            "indirect_SI": {"estimate": float(d_m["beta"][2] * d_y["beta"][3]), "boot_ci": [float(x) for x in d_ci[:, 1]], "valid_draws": d_valid, "draws": d_draws},
            "indirect_PGA": {"estimate": float(d_m["beta"][1] * d_y["beta"][3]), "boot_ci": [float(x) for x in d_ci[:, 0]], "valid_draws": d_valid, "draws": d_draws},
        }
    rng_cd = np.random.default_rng(SEED)
    cd_diffs = np.full(10000, np.nan)
    pre_sc_v, gain_sc_v = df["pre_sc_mean"].values, df["gain_sc"].values
    pre_fr_v, gain_fr_v = df["pre_fin_mean"].values, df["gain_fin"].values
    for i in range(10000):
        idx = rng_cd.integers(0, len(df), len(df))
        if any(arr[idx].std() == 0 for arr in (ctx, pga, si, pre_sc_v, gain_sc_v, pre_fr_v, gain_fr_v)):
            continue
        asc = fit_std_coeff(ctx[idx], [pga[idx], si[idx], pre_sc_v[idx]])[1]
        bsc = fit_std_coeff(gain_sc_v[idx], [pga[idx], si[idx], ctx[idx], pre_sc_v[idx]])[2]
        afr = fit_std_coeff(ctx[idx], [pga[idx], si[idx], pre_fr_v[idx]])[1]
        bfr = fit_std_coeff(gain_fr_v[idx], [pga[idx], si[idx], ctx[idx], pre_fr_v[idx]])[2]
        cd_diffs[i] = asc * bsc - afr * bfr
    cd_pt_exact = (
        fit_std_coeff(ctx, [pga, si, pre_sc_v])[1] * fit_std_coeff(gain_sc_v, [pga, si, ctx, pre_sc_v])[2]
        - fit_std_coeff(ctx, [pga, si, pre_fr_v])[1] * fit_std_coeff(gain_fr_v, [pga, si, ctx, pre_fr_v])[2]
    )
    dom["cross_domain_si_indirect_diff"] = {
        "estimate": float(cd_pt_exact),
        "boot_ci": [float(x) for x in np.nanquantile(cd_diffs, [0.025, 0.975])],
        "valid_draws": int(np.sum(~np.isnan(cd_diffs))),
        "draws": 10000,
    }
    results["domain_specific"] = dom

    # 8. Robustness & Sensitivity Checks (Table 8 & Section 4.4)
    gender_num = (df["gender"] == "Female").astype(float).values
    exp_num = (df["prior_board_game_experience"] == "No").astype(float).values
    demo_m = ols_hc3(ctx, [pga, si, pre, gender_num, exp_num])
    demo_y = ols_hc3(gain, [pga, si, ctx, pre, gender_num, exp_num])

    w_dum = pd.get_dummies(df["collection_wave"], drop_first=True, dtype=float).to_numpy()
    w_cols = [w_dum[:, j] for j in range(w_dum.shape[1])]
    wave_m = ols_hc3(ctx, [pga, si, pre] + w_cols)
    wave_y = ols_hc3(gain, [pga, si, ctx, pre] + w_cols)

    def int_rank(arr):
        return pd.Series(np.rint(arr).astype(int)).rank(method="average").to_numpy(float)

    rk_pga = int_rank(X_pga.sum(axis=1))
    rk_si = int_rank(X_si.sum(axis=1))
    rk_ctx = int_rank(X_ctx.sum(axis=1))
    rk_pre = int_rank(X_pre_all.sum(axis=1))
    rk_gain = int_rank(X_post_all.sum(axis=1) - X_pre_all.sum(axis=1))
    rk_m = ols_hc3(rk_ctx, [rk_pga, rk_si, rk_pre])
    rk_y = ols_hc3(rk_gain, [rk_pga, rk_si, rk_ctx, rk_pre])

    # Excluding 11 invariant post-game responders from N = 33 (N = 22)
    p22, s22, c22, pr22, g22 = df22["pga_mean"].values, df22["si_mean"].values, df22["ctx_mean"].values, df22["pre_integrated_mean"].values, df22["gain_integrated"].values
    inv22_m = ols_hc3(c22, [p22, s22, pr22])
    inv22_y = ols_hc3(g22, [p22, s22, c22, pr22])
    inv22_ci, inv22_valid, inv22_draws = bootstrap_indirect(c22, g22, p22, s22, pr22, draws=10000)

    # Full matched sample sensitivity (N = 42, including Waves 4-5)
    p42, s42, c42, pr42, g42 = df42["pga_mean"].values, df42["si_mean"].values, df42["ctx_mean"].values, df42["pre_integrated_mean"].values, df42["gain_integrated"].values
    f42_m = ols_hc3(c42, [p42, s42, pr42])
    f42_y = ols_hc3(g42, [p42, s42, c42, pr42])
    f42_ci, f42_valid, f42_draws = bootstrap_indirect(c42, g42, p42, s42, pr42, draws=10000)

    # Full matched sample excluding 11 invariant post-game responders (N = 31)
    p31, s31, c31, pr31, g31 = df31["pga_mean"].values, df31["si_mean"].values, df31["ctx_mean"].values, df31["pre_integrated_mean"].values, df31["gain_integrated"].values
    inv31_m = ols_hc3(c31, [p31, s31, pr31])
    inv31_y = ols_hc3(g31, [p31, s31, c31, pr31])
    inv31_ci, inv31_valid, inv31_draws = bootstrap_indirect(c31, g31, p31, s31, pr31, draws=10000)

    # Leave-one-wave-out across the 4 verified waves in N = 33
    lowo = {}
    for w_drop in sorted(df["collection_wave"].unique()):
        mk = (df["collection_wave"] != w_drop).values
        wm = ols_hc3(ctx[mk], [pga[mk], si[mk], pre[mk]])
        wy = ols_hc3(gain[mk], [pga[mk], si[mk], ctx[mk], pre[mk]])
        wci, w_valid, w_draws = bootstrap_indirect(ctx[mk], gain[mk], pga[mk], si[mk], pre[mk], draws=10000)
        lowo[w_drop] = {
            "n": int(mk.sum()),
            **pack_rob(wm, wy),
            "SI_indirect": float(wm["beta"][2] * wy["beta"][3]),
            "SI_indirect_ci": [float(x) for x in wci[:, 1]],
            "valid_draws": w_valid,
            "draws": w_draws,
        }

    raw_m = ols_hc3(ctx, [pga, si])
    raw_y = ols_hc3(gain, [pga, si, ctx])
    raw42_m = ols_hc3(c42, [p42, s42])
    raw42_y = ols_hc3(g42, [p42, s42, c42])

    loo_si_ctx, loo_si_gain, loo_ctx_gain, loo_ind = [], [], [], []
    for drop_i in range(len(df)):
        mk = np.arange(len(df)) != drop_i
        lm = fit_std_coeff(ctx[mk], [pga[mk], si[mk], pre[mk]])
        ly = fit_std_coeff(gain[mk], [pga[mk], si[mk], ctx[mk], pre[mk]])
        loo_si_ctx.append(float(lm[1]))
        loo_si_gain.append(float(ly[1]))
        loo_ctx_gain.append(float(ly[2]))
        loo_ind.append(float(lm[1] * ly[2]))

    results["robustness"] = {
        "primary_n33": {
            "n": int(len(df)),
            **pack_rob(eq2, eq3),
            "SI_indirect": float(eq2["beta"][2] * eq3["beta"][3]),
            "SI_indirect_ci": boot_all["ind_si_ci"],
        },
        "demographic_controls_n33": pack_rob(demo_m, demo_y),
        "wave_fixed_effects_n33": pack_rob(wave_m, wave_y),
        "rank_regression_exact_n33": pack_rob(rk_m, rk_y),
        "exclude_invariant_n22": {
            "n": int(len(df22)),
            **pack_rob(inv22_m, inv22_y),
            "SI_indirect": float(inv22_m["beta"][2] * inv22_y["beta"][3]),
            "SI_indirect_ci": [float(x) for x in inv22_ci[:, 1]],
            "valid_draws": inv22_valid,
            "draws": inv22_draws,
        },
        "leave_one_wave_out_n33": lowo,
        "full_matched_n42": {
            "n": int(len(df42)),
            **pack_rob(f42_m, f42_y),
            "SI_indirect": float(f42_m["beta"][2] * f42_y["beta"][3]),
            "SI_indirect_ci": [float(x) for x in f42_ci[:, 1]],
            "valid_draws": f42_valid,
            "draws": f42_draws,
            "mean_gain_sc": float(df42["gain_sc"].mean()),
            "mean_gain_fr": float(df42["gain_fin"].mean()),
            "mean_gain_int": float(df42["gain_integrated"].mean()),
        },
        "full_matched_exclude_invariant_n31": {
            "n": int(len(df31)),
            **pack_rob(inv31_m, inv31_y),
            "SI_indirect": float(inv31_m["beta"][2] * inv31_y["beta"][3]),
            "SI_indirect_ci": [float(x) for x in inv31_ci[:, 1]],
            "valid_draws": inv31_valid,
            "draws": inv31_draws,
        },
        "raw_gain_no_baseline_n33": pack_rob(raw_m, raw_y),
        "raw_gain_no_baseline_n42": pack_rob(raw42_m, raw42_y),
        "leave_one_out_ranges_n33": {
            "SI_CTX": [min(loo_si_ctx), max(loo_si_ctx)],
            "SI_GAIN": [min(loo_si_gain), max(loo_si_gain)],
            "CTX_GAIN": [min(loo_ctx_gain), max(loo_ctx_gain)],
            "SI_indirect": [min(loo_ind), max(loo_ind)],
        },
    }

    # 9. Precision & Minimum Detectable Effect Diagnostics (Section 3.4, Primary N = 33)
    n_obs = len(df)
    df_resid = n_obs - 5  # Equation 3 has 4 predictors + intercept (df = 28)
    t_crit = stats.t.ppf(0.975, df_resid)
    z_80 = stats.norm.ppf(0.80)
    mde_f2_df = (t_crit + z_80) ** 2 / float(df_resid)
    mde_r_partial_df = math.sqrt(mde_f2_df / (1.0 + mde_f2_df))
    mde_dz = (stats.t.ppf(0.975, n_obs - 1) + z_80) / math.sqrt(float(n_obs))
    mde_r_biv = math.tanh((1.96 + z_80) / math.sqrt(float(n_obs - 3)))
    results["precision_mde"] = {
        "n_primary": n_obs,
        "df_resid": df_resid,
        "paired_mde_dz_80pct": float(mde_dz),
        "bivariate_mde_r_80pct": float(mde_r_biv),
        "eq3_partial_mde_f2_df28": float(mde_f2_df),
        "eq3_partial_mde_r_df28": float(mde_r_partial_df),
        "ci_half_widths_eq2": {"PGA": float(1.96 * eq2["se"][1]), "SI": float(1.96 * eq2["se"][2])},
        "ci_half_widths_eq3": {"PGA": float(1.96 * eq3["se"][1]), "SI": float(1.96 * eq3["se"][2]), "CTX": float(1.96 * eq3["se"][3])},
    }

    return results


def print_report(res):
    print("=" * 90)
    print("SECTION 3.2: SAMPLE, 6 WAVES, ATTRITION (N = 33 PRIMARY), AND INVARIANT RESPONDERS")
    print("=" * 90)
    s = res["sample"]
    print(f"Primary verified-interval sample: N = {s['n_primary']} | Full matched: N = {s['n_full_matched']} | Unmatched pre: n = {s['n_unmatched_pre']}")
    print(f"Gender (N=33): {s['gender_counts_n33']} | Prior board-game experience (N=33): {s['exp_counts_n33']}")
    for w in s["waves_all"]:
        tag = "PRIMARY" if w["in_primary_n33"] else "EXCL(short)"
        print(f"  {w['wave']} ({w['date']}): n={w['n']:2d} [{tag:11s}] | gain Int={w['mean_gain_int']:.2f}, SC={w['mean_gain_sc']:.2f}, FR={w['mean_gain_fr']:.2f} | inv20={w['n_invariant_post20']}")
    iv = s["invariant_post20_diagnostics"]
    print(f"\nInvariant post-20 responders: {iv['n_invariant_in_n33']}/33 ({iv['n_all5']} all-5s); "
          f"{iv['n_varied_on_pre10']}/{iv['n_invariant_in_n33']} varied on pre-game 10 items "
          f"(within-person pre SD mean={iv['inv_pre10_sd_mean']:.2f}, median={iv['inv_pre10_sd_median']:.2f} vs. "
          f"remaining 22 mean={iv['noninv_n22_pre10_sd_mean']:.2f}, median={iv['noninv_n22_pre10_sd_median']:.2f})")
    print("\nBaseline Attrition (Primary N = 33 vs. Unmatched Pre n = 16):")
    for nm, a in res["attrition"].items():
        print(f"  {nm:14s}: matched M={a['matched_mean']:.2f} ({a['matched_sd']:.2f}) vs. "
              f"unmatched M={a['unmatched_mean']:.2f} ({a['unmatched_sd']:.2f}), "
              f"Welch t = {a['welch_t']:.2f}, p = {fmt_p(a['p'])}, d = {a['d']:.2f}")

    print("\n" + "=" * 90)
    print("TABLE 3 & SECTION 3.3 (N = 33): RELIABILITY, PARALLEL ANALYSIS, HTMT, AND HARMAN")
    print("=" * 90)
    print(f"{'Construct':18s} {'Items':>5s} {'Alpha':>7s} {'Omega':>7s} {'PA Factors':>11s} {'Obs1/Thr1':>13s} {'Obs2/Thr2':>13s}")
    for nm, r in res["measurement"]["reliability"].items():
        pa = r["parallel_analysis"]
        print(f"{nm:18s} {r['items']:5d} {r['alpha']:7.3f} {r['omega']:7.3f} {pa['n_retained']:11d} "
              f"{pa['obs_eig_1']:5.2f}/{pa['thr_eig_1']:5.2f}   {pa['obs_eig_2']:5.2f}/{pa['thr_eig_2']:5.2f}")
    print("\nHTMT Discriminant Validity (N = 33; 5,000-resample bootstrap 95% CIs):")
    for nm, h in res["measurement"]["htmt"].items():
        print(f"  {nm:20s}: {h['point']:.3f} [{h['boot_ci'][0]:.3f}, {h['boot_ci'][1]:.3f}] (valid={h['valid_draws']}/{h['draws']})")
    print(f"\nHarman single-factor variance (N = 33): 20 post-game items = {res['measurement']['harman_post_20_pct']:.1f}% | "
          f"10 process items = {res['measurement']['harman_process_10_pct']:.1f}%")

    print("\n" + "=" * 90)
    print("TABLE 4 (N = 33): DESCRIPTIVES, CEILING PROPORTIONS, AND CORRELATIONS")
    print("=" * 90)
    t4_vars = [
        ("1. PGA", "pga_mean"),
        ("2. SI", "si_mean"),
        ("3. CTX", "ctx_mean"),
        ("4. Post SC", "post_sc_mean"),
        ("5. Post FR", "post_fin_mean"),
    ]
    print(f"{'Variable':14s} {'M (SD)':>12s} {'Skew':>7s} {'%=5 / >=4.5':>13s}  {'1':>7s} {'2':>7s} {'3':>7s} {'4':>7s}")
    for i, (lbl, col) in enumerate(t4_vars):
        d = res["distributions"][col]
        corrs = []
        for j in range(i):
            c_prev = t4_vars[j][1]
            rv = res["correlations"]["r"][col][c_prev]
            pv = res["correlations"]["p"][col][c_prev]
            star = "***" if pv < 0.001 else ("**" if pv < 0.01 else ("*" if pv < 0.05 else ""))
            corrs.append(f"{rv:.3f}{star}")
        corr_str = " ".join(f"{x:>7s}" for x in corrs)
        print(f"{lbl:14s} {d['mean']:4.2f} ({d['sd']:4.2f}) {d['skew']:7.2f} "
              f"{d['pct_at_5']:5.1f} / {d['pct_ge_45']:4.1f}  {corr_str}")

    print("\n" + "=" * 90)
    print("TABLE 5 (N = 33): WITHIN-PARTICIPANT PRE-POST CHANGES")
    print("=" * 90)
    for nm, p in res["paired"].items():
        print(f"  {nm:14s}: Pre {p['pre_mean']:.2f} ({p['pre_sd']:.2f}) -> Post {p['post_mean']:.2f} ({p['post_sd']:.2f}) | "
              f"Gain {p['gain_mean']:.2f} [{p['gain_ci'][0]:.2f}, {p['gain_ci'][1]:.2f}] | "
              f"t(32)={p['t']:.2f}, p={fmt_p(p['p'])}, Wilcoxon p={fmt_p(p['wilcoxon_p'])} | "
              f"dz={p['dz']:.2f} [{p['dz_ci'][0]:.2f}, {p['dz_ci'][1]:.2f}]")
    sig_items = sum(1 for r in res["item_paired"] if r["p_holm"] < 0.05)
    print(f"  Item-level Holm-adjusted paired tests (10 items): {sig_items}/10 significant (p_holm < .05)")
    for r in res["item_paired"]:
        print(f"    {r['item']:3s}: Pre {r['pre_mean']:.2f} -> Post {r['post_mean']:.2f} | Gain {r['gain_mean']:+.2f} | "
              f"t={r['t']:.2f}, p_raw={fmt_p(r['p_raw'])}, p_holm={r['p_holm']:.4f}")

    print("\n" + "=" * 90)
    print("TABLE 6 (N = 33): PRIMARY BASELINE-ADJUSTED PATH MODEL (EQUATIONS 1-3)")
    print("=" * 90)
    pp = res["primary_path"]
    for eq_lbl, eq_key in [("Equation 1 (Total -> Gain)", "eq1_total"),
                           ("Equation 2 (Mediator -> CTX)", "eq2_mediator"),
                           ("Equation 3 (Direct -> Gain)", "eq3_direct")]:
        eq = pp[eq_key]
        print(f"\n  {eq_lbl} | Shapiro-Wilk W = {eq['shapiro_w']:.3f}, p = {fmt_p(eq['shapiro_p'])}")
        for nm, st in eq["paths"].items():
            print(f"    {nm:5s}: beta = {st['beta']:+.3f}, 95% CI [{st['ci_low']:+.3f}, {st['ci_high']:+.3f}], p = {fmt_p(st['p'])}")
    ind_si = pp["indirect"]["SI_via_CTX"]
    ind_pga = pp["indirect"]["PGA_via_CTX"]
    bd = pp["boot_direct_cis"]
    print(f"\n  Primary N=33 percentile bootstrap 95% CIs (valid={bd['valid_draws']}/{bd['draws']}):")
    print(f"    PGA->CTX [{bd['a_pga_ci'][0]:+.3f}, {bd['a_pga_ci'][1]:+.3f}] | SI->CTX [{bd['a_si_ci'][0]:+.3f}, {bd['a_si_ci'][1]:+.3f}]")
    print(f"    PGA->gain [{bd['b_pga_ci'][0]:+.3f}, {bd['b_pga_ci'][1]:+.3f}] | SI->gain [{bd['b_si_ci'][0]:+.3f}, {bd['b_si_ci'][1]:+.3f}] | CTX->gain [{bd['b_ctx_ci'][0]:+.3f}, {bd['b_ctx_ci'][1]:+.3f}]")
    print(f"  Indirect SI  -> CTX -> Gain (H5): {ind_si['estimate']:+.3f}, 95% boot CI [{ind_si['boot_ci'][0]:+.3f}, {ind_si['boot_ci'][1]:+.3f}]")
    print(f"  Indirect PGA -> CTX -> Gain (H6): {ind_pga['estimate']:+.3f}, 95% boot CI [{ind_pga['boot_ci'][0]:+.3f}, {ind_pga['boot_ci'][1]:+.3f}]")
    c_sp = pp["direct_si_minus_pga"]
    print(f"  Direct slope contrast (SI - PGA): {c_sp['diff']:+.3f}, 95% CI [{c_sp['ci'][0]:+.3f}, {c_sp['ci'][1]:+.3f}], p = {fmt_p(c_sp['p'])}")
    print(f"  VIFs Eq2: { {k: round(v, 2) for k, v in pp['vif_eq2'].items()} } | "
          f"Eq3: { {k: round(v, 2) for k, v in pp['vif_eq3'].items()} }")
    print(f"  ANCOVA equivalence max |diff|: {pp['ancova_max_coef_diff']:.2e}")

    print("\n" + "=" * 90)
    print("TABLE 7 (N = 33): EXPLORATORY DOMAIN-SPECIFIC DECOMPOSITION")
    print("=" * 90)
    for nm in ("supply_chain", "finance_risk"):
        dm = res["domain_specific"][nm]
        ctx_p = dm["direct"]["paths"]["CTX"]
        si_p = dm["direct"]["paths"]["SI"]
        pga_p = dm["direct"]["paths"]["PGA"]
        si_tot = dm["total"]["paths"]["SI"]
        isi = dm["indirect_SI"]
        ipga = dm["indirect_PGA"]
        print(f"  {nm}:")
        print(f"    SI total : beta={si_tot['beta']:+.3f} [{si_tot['ci_low']:+.3f}, {si_tot['ci_high']:+.3f}] ({fmt_p(si_tot['p'])})")
        print(f"    CTX->gain: beta={ctx_p['beta']:+.3f} [{ctx_p['ci_low']:+.3f}, {ctx_p['ci_high']:+.3f}] ({fmt_p(ctx_p['p'])})")
        print(f"    SI direct: beta={si_p['beta']:+.3f} [{si_p['ci_low']:+.3f}, {si_p['ci_high']:+.3f}] ({fmt_p(si_p['p'])})")
        print(f"    PGA dir. : beta={pga_p['beta']:+.3f} [{pga_p['ci_low']:+.3f}, {pga_p['ci_high']:+.3f}] ({fmt_p(pga_p['p'])})")
        print(f"    SI  ind. : {isi['estimate']:+.3f} [{isi['boot_ci'][0]:+.3f}, {isi['boot_ci'][1]:+.3f}]")
        print(f"    PGA ind. : {ipga['estimate']:+.3f} [{ipga['boot_ci'][0]:+.3f}, {ipga['boot_ci'][1]:+.3f}]")
    cd = res["domain_specific"]["cross_domain_si_indirect_diff"]
    print(f"  Cross-domain SI indirect diff (SC - FR): {cd['estimate']:+.3f}, 95% boot CI [{cd['boot_ci'][0]:+.3f}, {cd['boot_ci'][1]:+.3f}]")

    print("\n" + "=" * 90)
    print("TABLE 8 & SECTION 4.4: ROBUSTNESS AND SENSITIVITY SPECIFICATIONS")
    print("=" * 90)
    rob = res["robustness"]
    rows_t8 = [
        ("Primary verified-interval (N=33)", rob["primary_n33"]),
        ("+ demographic controls (N=33)", rob["demographic_controls_n33"]),
        ("+ wave fixed effects (4 waves; N=33)", rob["wave_fixed_effects_n33"]),
        ("Integer-sum rank regression (N=33)", rob["rank_regression_exact_n33"]),
        ("Excl. 11 invariant responders (N=22)", rob["exclude_invariant_n22"]),
        ("Excl. largest wave, Wave 6 (N=20)", rob["leave_one_wave_out_n33"]["Wave_6"]),
        ("Full matched sample incl. W4-5 (N=42)", rob["full_matched_n42"]),
        ("Full sample excl. 11 invariant (N=31)", rob["full_matched_exclude_invariant_n31"]),
        ("Raw gain without baseline (N=33)", rob["raw_gain_no_baseline_n33"]),
        ("Raw gain without baseline (N=42)", rob["raw_gain_no_baseline_n42"]),
    ]
    print(f"{'Specification':38s} {'PGA->CTX':>14s} {'SI->CTX':>14s} {'PGA->gain':>14s} {'SI->gain':>14s} {'CTX->gain':>14s}")
    for lbl, r in rows_t8:
        cells = [f"{r[k][0]:+.3f} ({fmt_p(r[k][1])})" for k in ("PGA_CTX", "SI_CTX", "PGA_GAIN", "SI_GAIN", "CTX_GAIN")]
        print(f"{lbl:38s} " + " ".join(f"{c:>14s}" for c in cells))
    print(f"\n  SI indirect sensitivity CIs:")
    print(f"    Primary N=33        : {rob['primary_n33']['SI_indirect']:+.3f} [{rob['primary_n33']['SI_indirect_ci'][0]:+.3f}, {rob['primary_n33']['SI_indirect_ci'][1]:+.3f}]")
    print(f"    Excl. invariant N=22: {rob['exclude_invariant_n22']['SI_indirect']:+.3f} [{rob['exclude_invariant_n22']['SI_indirect_ci'][0]:+.3f}, {rob['exclude_invariant_n22']['SI_indirect_ci'][1]:+.3f}]")
    print(f"    Full matched N=42   : {rob['full_matched_n42']['SI_indirect']:+.3f} [{rob['full_matched_n42']['SI_indirect_ci'][0]:+.3f}, {rob['full_matched_n42']['SI_indirect_ci'][1]:+.3f}]")
    print(f"    Full excl. inv. N=31: {rob['full_matched_exclude_invariant_n31']['SI_indirect']:+.3f} [{rob['full_matched_exclude_invariant_n31']['SI_indirect_ci'][0]:+.3f}, {rob['full_matched_exclude_invariant_n31']['SI_indirect_ci'][1]:+.3f}]")
    print("  Leave-one-wave-out in N=33 (4 waves):")
    for wk, wv in rob["leave_one_wave_out_n33"].items():
        print(f"    Drop {wk} (N={wv['n']}): SI_ind = {wv['SI_indirect']:+.3f} [{wv['SI_indirect_ci'][0]:+.3f}, {wv['SI_indirect_ci'][1]:+.3f}] (valid={wv['valid_draws']}/{wv['draws']})")
    loo = rob["leave_one_out_ranges_n33"]
    print("  Leave-one-participant-out ranges (33 refits): " +
          ", ".join(f"{k}=[{v[0]:.3f}, {v[1]:.3f}]" for k, v in loo.items()))
    pm = res["precision_mde"]
    print(f"  Precision/MDE (N=33, df=28, 80% power, alpha=.05): paired dz >= {pm['paired_mde_dz_80pct']:.2f}, "
          f"r >= {pm['bivariate_mde_r_80pct']:.2f}, Eq3 partial f2 >= {pm['eq3_partial_mde_f2_df28']:.2f} "
          f"(partial r >= {pm['eq3_partial_mde_r_df28']:.2f})")
    print(f"  HC3 95% CI half-widths: Eq2 PGA=+/-{pm['ci_half_widths_eq2']['PGA']:.3f}, SI=+/-{pm['ci_half_widths_eq2']['SI']:.3f} | "
          f"Eq3 PGA=+/-{pm['ci_half_widths_eq3']['PGA']:.3f}, SI=+/-{pm['ci_half_widths_eq3']['SI']:.3f}, CTX=+/-{pm['ci_half_widths_eq3']['CTX']:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Run all manuscript statistical analyses on Trade_Tycoon_AnonymisedSurvey.xlsx.")
    parser.add_argument("--save-json", type=str, default=None, help="Optional path to save full unrounded results as JSON.")
    args = parser.parse_args()
    res = run_all()
    if args.save_json:
        Path(args.save_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print_report(res)


if __name__ == "__main__":
    main()
