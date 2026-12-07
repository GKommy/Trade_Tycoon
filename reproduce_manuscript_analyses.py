"""
Standalone Reproducibility Script for:
"Beyond Playing the Game: Social Interaction and Contextualisation in Simulation-Based Business Learning"

Runs exclusively on the unified anonymised Excel workbook in this directory:
  Trade_Tycoon_AnonymisedSurvey.xlsx
    - Sheet 'data_dictionary': complete English variable dictionary
    - Sheet 'trade_tycoon_anonymised_n42': N = 42 matched unique participants
    - Sheet 'unmatched_pre_baseline_n16': n = 16 unique unmatched pre-game baseline respondents

Reproduces all statistical results computed from the public workbook in the revised
manuscript (Sections 3.2-3.4, Section 4, and Tables 3-8), including:
  - Cronbach's alpha and standardized one-factor McDonald's omega (iterative principal-axis factoring)
  - HTMT discriminant validity diagnostics for the 12 selected construct pairs with 5,000-resample bootstrap 95% CIs
  - Harman's single-factor check across the 20 analysed post-game items
    (Note: parallel analysis dimensionality checks and the 24-item Harman check
    including 4 unused exploratory post-game items derive from the full source survey workbook.)
  - Descriptive distributions, ceiling proportions, and zero-order correlations (5-variable Table 4 and full 12-variable matrix)
  - Paired pre-post t tests, Wilcoxon checks, bootstrap mean & Cohen's dz 95% CIs,
    and Holm-adjusted item-level paired tests
  - Baseline attrition comparisons (matched n = 42 vs. unmatched pre n = 16)
  - Baseline-adjusted path models (Equations 1-3) with HC3 SEs, 95% CIs, VIFs,
    Shapiro-Wilk residual checks, 10,000-resample indirect & direct bootstrap CIs,
    exact ANCOVA equivalence, and direct SI minus PGA contrast
  - Exploratory domain-specific path models and same-participant cross-domain
    indirect difference bootstrap CI (supply chain minus financial/risk)
  - Robustness checks: demographic controls, administration-wave fixed effects,
    integer-sum rank regression, short-interval exclusion (N = 33), leave-one-wave-out
    (6 waves, highlighting Wave 6 omitted N = 29), leave-one-participant-out (42 refits),
    raw-gain without baseline adjustment, and precision/MDE diagnostics (both df = 37 and N = 42).

Usage:
    python reproduce_manuscript_analyses.py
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
        v = htmt(X[idx], Y[idx])
        if np.isfinite(v):
            vals.append(v)
    return [float(q) for q in np.quantile(vals, [0.025, 0.975])]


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
    res = np.empty((draws, 2))
    for i in range(draws):
        idx = rng.integers(0, n, n)
        a_p = fit_std_coeff(ctx[idx], [cga[idx], si[idx], baseline[idx]])
        b_p = fit_std_coeff(y[idx], [cga[idx], si[idx], ctx[idx], baseline[idx]])
        res[i] = [a_p[0] * b_p[2], a_p[1] * b_p[2]]
    return np.quantile(res, [0.025, 0.975], axis=0)


def bootstrap_direct_and_indirect(ctx, y, cga, si, baseline, draws=10000, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    a_mat = np.empty((draws, 2))
    b_mat = np.empty((draws, 3))
    ind_mat = np.empty((draws, 2))
    for i in range(draws):
        idx = rng.integers(0, n, n)
        a_p = fit_std_coeff(ctx[idx], [cga[idx], si[idx], baseline[idx]])
        b_p = fit_std_coeff(y[idx], [cga[idx], si[idx], ctx[idx], baseline[idx]])
        a_mat[i] = a_p[:2]
        b_mat[i] = b_p[:3]
        ind_mat[i] = [a_p[0] * b_p[2], a_p[1] * b_p[2]]
    return {
        "a_pga_ci": [round(float(x), 3) for x in np.quantile(a_mat[:, 0], [0.025, 0.975])],
        "a_si_ci": [round(float(x), 3) for x in np.quantile(a_mat[:, 1], [0.025, 0.975])],
        "b_pga_ci": [round(float(x), 3) for x in np.quantile(b_mat[:, 0], [0.025, 0.975])],
        "b_si_ci": [round(float(x), 3) for x in np.quantile(b_mat[:, 1], [0.025, 0.975])],
        "b_ctx_ci": [round(float(x), 3) for x in np.quantile(b_mat[:, 2], [0.025, 0.975])],
        "ind_pga_ci": [round(float(x), 3) for x in np.quantile(ind_mat[:, 0], [0.025, 0.975])],
        "ind_si_ci": [round(float(x), 3) for x in np.quantile(ind_mat[:, 1], [0.025, 0.975])],
    }


def compute_vifs(names, arrays):
    X = np.column_stack([z(v) for v in arrays])
    inv_r = np.linalg.inv(np.corrcoef(X, rowvar=False))
    return {nm: round(float(val), 2) for nm, val in zip(names, np.diag(inv_r))}


def pack_eq(eq, names):
    out = {
        "r2": round(eq["r2"], 3),
        "adj_r2": round(eq["adj_r2"], 3),
        "shapiro_w": round(eq["shapiro_w"], 3),
        "shapiro_p": round(eq["shapiro_p"], 3),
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


def run_all():
    df = pd.read_excel(XLSX_PATH, sheet_name="trade_tycoon_anonymised_n42")
    unmatched = pd.read_excel(XLSX_PATH, sheet_name="unmatched_pre_baseline_n16")
    df["collection_date"] = pd.to_datetime(df["collection_date"]).dt.strftime("%Y-%m-%d")
    assert len(df) == 42, f"Expected N=42, got {len(df)}"
    assert len(unmatched) == 16, f"Expected n=16 unmatched, got {len(unmatched)}"

    results = {}

    # 1. Sample & Waves
    waves = []
    for w, g in df.groupby("collection_wave", sort=True):
        waves.append({
            "wave": w, "date": g["collection_date"].iloc[0], "n": int(len(g)),
            "median_interval_min": round(float(g["pre_post_interval_minutes"].median()), 2),
            "min_interval_min": round(float(g["pre_post_interval_minutes"].min()), 2),
            "max_interval_min": round(float(g["pre_post_interval_minutes"].max()), 2),
        })
    results["sample"] = {
        "n_primary": 42,
        "gender_counts": df["gender"].value_counts().to_dict(),
        "exp_counts": df["prior_board_game_experience"].value_counts().to_dict(),
        "waves": waves,
    }

    # 2. Item matrices & Measurement diagnostics (Table 3 & Section 3.3.4)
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
        reliab[nm] = {"alpha": round(cronbach_alpha(X), 3), "omega": round(mcdonald_omega_fa(X), 3)}

    htmt_res = {}
    for nm, A, B in [
        ("PGA_SI", X_pga, X_si), ("PGA_CTX", X_pga, X_ctx), ("SI_CTX", X_si, X_ctx),
        ("CTX_GainIntegrated", X_ctx, X_gain_all), ("CTX_GainSC", X_ctx, X_gain_sc), ("CTX_GainFR", X_ctx, X_gain_fr),
        ("CTX_PostIntegrated", X_ctx, X_post_all), ("CTX_PostSC", X_ctx, X_post_sc), ("CTX_PostFR", X_ctx, X_post_fr),
        ("PreSC_PreFR", X_pre_sc, X_pre_fr), ("PostSC_PostFR", X_post_sc, X_post_fr), ("GainSC_GainFR", X_gain_sc, X_gain_fr),
    ]:
        htmt_res[nm] = {"point": round(htmt(A, B), 3), "boot_ci": [round(v, 3) for v in bootstrap_htmt(A, B, draws=5000)]}

    eig20 = np.sort(np.linalg.eigvalsh(np.corrcoef(np.hstack([X_pga, X_si, X_ctx, X_post_all]), rowvar=False)))[::-1]
    eig10 = np.sort(np.linalg.eigvalsh(np.corrcoef(np.hstack([X_pga, X_si, X_ctx]), rowvar=False)))[::-1]
    results["measurement"] = {
        "reliability": reliab,
        "htmt": htmt_res,
        "harman_post_20_pct": round(float(eig20[0] / 20.0 * 100.0), 1),
        "harman_process_10_pct": round(float(eig10[0] / 10.0 * 100.0), 1),
    }

    # 3. Distributions & Correlations (Table 4)
    var_cols = [
        "pre_sc_mean", "post_sc_mean", "gain_sc",
        "pre_fin_mean", "post_fin_mean", "gain_fin",
        "pre_integrated_mean", "post_integrated_mean", "gain_integrated",
        "pga_mean", "si_mean", "ctx_mean",
    ]
    dist = {}
    for c in var_cols:
        s = df[c]
        dist[c] = {
            "mean": round(float(s.mean()), 2), "sd": round(float(s.std(ddof=1)), 2),
            "median": round(float(s.median()), 2), "skew": round(float(s.skew()), 2),
            "n_at_5": int((s == 5.0).sum()), "pct_at_5": round(float((s == 5.0).mean() * 100), 1),
            "n_ge_45": int((s >= 4.5).sum()), "pct_ge_45": round(float((s >= 4.5).mean() * 100), 1),
        }
    corr_r, corr_p = {}, {}
    for c1 in var_cols:
        corr_r[c1], corr_p[c1] = {}, {}
        for c2 in var_cols:
            rv, pv = stats.pearsonr(df[c1], df[c2])
            corr_r[c1][c2] = round(float(rv), 3)
            corr_p[c1][c2] = round(float(pv), 4)
    results["distributions"] = dist
    results["correlations"] = {"r": corr_r, "p": corr_p}

    # 4. Paired Pre-Post Changes (Table 5 & Section 4.1) — FRESH RNG per metric for dz CI!
    paired = {}
    for nm, pre_c, post_c in [
        ("supply_chain", "pre_sc_mean", "post_sc_mean"),
        ("finance_risk", "pre_fin_mean", "post_fin_mean"),
        ("integrated", "pre_integrated_mean", "post_integrated_mean"),
    ]:
        pre_v, post_v = df[pre_c].values, df[post_c].values
        diff = post_v - pre_v
        t_v, p_v = stats.ttest_rel(post_v, pre_v)
        # Use exact integer item-sum differences so floating-point subtraction never splits ties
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
            "pre_mean": round(float(pre_v.mean()), 2), "pre_sd": round(float(pre_v.std(ddof=1)), 2),
            "post_mean": round(float(post_v.mean()), 2), "post_sd": round(float(post_v.std(ddof=1)), 2),
            "gain_mean": round(float(diff.mean()), 2),
            "gain_ci": [round(float(x), 2) for x in np.quantile(b_mean, [0.025, 0.975])],
            "t": round(float(t_v), 2), "p": float(p_v), "wilcoxon_p": float(w_p),
            "dz": round(float(diff.mean() / diff.std(ddof=1)), 2),
            "dz_ci": [round(float(x), 2) for x in np.quantile(b_dz, [0.025, 0.975])],
        }
    results["paired"] = paired

    # Item-level Holm tests (manuscript diagnostics)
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
            "pre_mean": round(float(df[cpre].mean()), 2), "pre_sd": round(float(df[cpre].std(ddof=1)), 2),
            "post_mean": round(float(df[cpost].mean()), 2), "post_sd": round(float(df[cpost].std(ddof=1)), 2),
            "gain_mean": round(float(d.mean()), 2), "dz": round(float(d.mean() / d.std(ddof=1)), 2),
            "t": round(float(tv), 2), "p_raw": float(pv),
            "post_pct_at_5": round(float((df[cpost] == 5).mean() * 100), 1),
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

    # 5. Baseline Attrition (manuscript diagnostics)
    def welch(x, y):
        tv, pv = stats.ttest_ind(x, y, equal_var=False)
        pooled = math.sqrt(((len(x) - 1) * np.var(x, ddof=1) + (len(y) - 1) * np.var(y, ddof=1)) / (len(x) + len(y) - 2))
        return {
            "matched_mean": round(float(np.mean(x)), 2), "matched_sd": round(float(np.std(x, ddof=1)), 2),
            "unmatched_mean": round(float(np.mean(y)), 2), "unmatched_sd": round(float(np.std(y, ddof=1)), 2),
            "welch_t": round(float(tv), 2), "p": round(float(pv), 3), "d": round(float((np.mean(x) - np.mean(y)) / pooled), 2),
        }
    results["attrition"] = {
        "supply_chain": welch(df["pre_sc_mean"].values, unmatched["pre_sc_mean"].values),
        "finance_risk": welch(df["pre_fin_mean"].values, unmatched["pre_fin_mean"].values),
        "integrated": welch(df["pre_integrated_mean"].values, unmatched["pre_integrated_mean"].values),
    }

    # 6. Primary Path Model (Table 6)
    pga, si, ctx = df["pga_mean"].values, df["si_mean"].values, df["ctx_mean"].values
    pre, post, gain = df["pre_integrated_mean"].values, df["post_integrated_mean"].values, df["gain_integrated"].values

    eq1 = ols_hc3(gain, [pga, si, pre])
    eq2 = ols_hc3(ctx, [pga, si, pre])
    eq3 = ols_hc3(gain, [pga, si, ctx, pre])
    boot_all = bootstrap_direct_and_indirect(ctx, gain, pga, si, pre, draws=10000)

    # Direct contrast SI - PGA in Eq3 (HC3 Wald test)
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
            "SI_via_CTX": {"estimate": round(float(eq2["beta"][2] * eq3["beta"][3]), 3), "boot_ci": boot_all["ind_si_ci"]},
            "PGA_via_CTX": {"estimate": round(float(eq2["beta"][1] * eq3["beta"][3]), 3), "boot_ci": boot_all["ind_pga_ci"]},
        },
        "boot_direct_cis": boot_all,
        "direct_si_minus_pga": {
            "diff": round(diff_si_pga, 3),
            "ci": [round(diff_si_pga - 1.96 * se_diff, 3), round(diff_si_pga + 1.96 * se_diff, 3)],
            "p": round(p_diff, 3),
        },
        "vif_eq2": compute_vifs(["PGA", "SI", "PRE"], [pga, si, pre]),
        "vif_eq3": compute_vifs(["PGA", "SI", "CTX", "PRE"], [pga, si, ctx, pre]),
        "ancova_max_coef_diff": float(np.max(np.abs(eq3_gain_raw["beta"][1:4] - eq3_post_raw["beta"][1:4]))),
    }

    # 7. Exploratory Domain-Specific Models & Cross-Domain Indirect Contrast (Table 7)
    dom = {}
    for nm, pc, gc in [("supply_chain", "pre_sc_mean", "gain_sc"), ("finance_risk", "pre_fin_mean", "gain_fin")]:
        dp, dg = df[pc].values, df[gc].values
        d_tot = ols_hc3(dg, [pga, si, dp])
        d_m = ols_hc3(ctx, [pga, si, dp])
        d_y = ols_hc3(dg, [pga, si, ctx, dp])
        d_ci = bootstrap_indirect(ctx, dg, pga, si, dp, draws=10000)
        dom[nm] = {
            "total": pack_eq(d_tot, ["PGA", "SI", "PRE"]),
            "mediator": pack_eq(d_m, ["PGA", "SI", "PRE"]),
            "direct": pack_eq(d_y, ["PGA", "SI", "CTX", "PRE"]),
            "indirect_SI": {"estimate": round(float(d_m["beta"][2] * d_y["beta"][3]), 3), "boot_ci": [round(float(x), 3) for x in d_ci[:, 1]]},
            "indirect_PGA": {"estimate": round(float(d_m["beta"][1] * d_y["beta"][3]), 3), "boot_ci": [round(float(x), 3) for x in d_ci[:, 0]]},
        }
    # Same-participant bootstrap contrast: SC indirect - FR indirect
    rng_cd = np.random.default_rng(SEED)
    cd_diffs = np.empty(10000)
    pre_sc_v, gain_sc_v = df["pre_sc_mean"].values, df["gain_sc"].values
    pre_fr_v, gain_fr_v = df["pre_fin_mean"].values, df["gain_fin"].values
    for i in range(10000):
        idx = rng_cd.integers(0, len(df), len(df))
        asc = fit_std_coeff(ctx[idx], [pga[idx], si[idx], pre_sc_v[idx]])[1]
        bsc = fit_std_coeff(gain_sc_v[idx], [pga[idx], si[idx], ctx[idx], pre_sc_v[idx]])[2]
        afr = fit_std_coeff(ctx[idx], [pga[idx], si[idx], pre_fr_v[idx]])[1]
        bfr = fit_std_coeff(gain_fr_v[idx], [pga[idx], si[idx], ctx[idx], pre_fr_v[idx]])[2]
        cd_diffs[i] = asc * bsc - afr * bfr
    cd_pt = float(dom["supply_chain"]["indirect_SI"]["estimate"] - dom["finance_risk"]["indirect_SI"]["estimate"])
    # Exact unrounded point estimate
    cd_pt_exact = (
        fit_std_coeff(ctx, [pga, si, pre_sc_v])[1] * fit_std_coeff(gain_sc_v, [pga, si, ctx, pre_sc_v])[2]
        - fit_std_coeff(ctx, [pga, si, pre_fr_v])[1] * fit_std_coeff(gain_fr_v, [pga, si, ctx, pre_fr_v])[2]
    )
    dom["cross_domain_si_indirect_diff"] = {
        "estimate": round(float(cd_pt_exact), 3),
        "boot_ci": [round(float(x), 3) for x in np.quantile(cd_diffs, [0.025, 0.975])],
    }
    results["domain_specific"] = dom

    # 8. Robustness Checks (Table 8 & Section 4.4)
    gender_num = (df["gender"] == "Female").astype(float).values
    exp_num = (df["prior_board_game_experience"] == "No").astype(float).values
    demo_m = ols_hc3(ctx, [pga, si, pre, gender_num, exp_num])
    demo_y = ols_hc3(gain, [pga, si, ctx, pre, gender_num, exp_num])

    w_dum = pd.get_dummies(df["collection_wave"], drop_first=True, dtype=float).to_numpy()
    w_cols = [w_dum[:, j] for j in range(w_dum.shape[1])]
    wave_m = ols_hc3(ctx, [pga, si, pre] + w_cols)
    wave_y = ols_hc3(gain, [pga, si, ctx, pre] + w_cols)

    # Exact integer-sum rank regression (avoids floating-point tie splitting!)
    def int_rank(arr):
        return pd.Series(np.rint(arr).astype(int)).rank(method="average").to_numpy(float)

    rk_pga = int_rank(X_pga.sum(axis=1))
    rk_si = int_rank(X_si.sum(axis=1))
    rk_ctx = int_rank(X_ctx.sum(axis=1))
    rk_pre = int_rank(X_pre_all.sum(axis=1))
    rk_gain = int_rank(X_post_all.sum(axis=1) - X_pre_all.sum(axis=1))
    rk_m = ols_hc3(rk_ctx, [rk_pga, rk_si, rk_pre])
    rk_y = ols_hc3(rk_gain, [rk_pga, rk_si, rk_ctx, rk_pre])

    # Short-interval exclusion (N = 33, excluding Wave_4 & Wave_5)
    m33 = ~df["collection_wave"].isin(["Wave_4", "Wave_5"]).values
    s33_m = ols_hc3(ctx[m33], [pga[m33], si[m33], pre[m33]])
    s33_y = ols_hc3(gain[m33], [pga[m33], si[m33], ctx[m33], pre[m33]])
    s33_ci = bootstrap_indirect(ctx[m33], gain[m33], pga[m33], si[m33], pre[m33], draws=10000)

    # Leave-one-wave-out (all 6 waves)
    lowo = {}
    for w_drop in sorted(df["collection_wave"].unique()):
        mk = (df["collection_wave"] != w_drop).values
        wm = ols_hc3(ctx[mk], [pga[mk], si[mk], pre[mk]])
        wy = ols_hc3(gain[mk], [pga[mk], si[mk], ctx[mk], pre[mk]])
        wci = bootstrap_indirect(ctx[mk], gain[mk], pga[mk], si[mk], pre[mk], draws=10000)
        lowo[w_drop] = {
            "n": int(mk.sum()),
            **pack_rob(wm, wy),
            "SI_indirect": round(float(wm["beta"][2] * wy["beta"][3]), 3),
            "SI_indirect_ci": [round(float(x), 3) for x in wci[:, 1]],
        }

    raw_m = ols_hc3(ctx, [pga, si])
    raw_y = ols_hc3(gain, [pga, si, ctx])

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
        "primary": pack_rob(eq2, eq3),
        "demographic_controls": pack_rob(demo_m, demo_y),
        "wave_fixed_effects": pack_rob(wave_m, wave_y),
        "rank_regression_exact": pack_rob(rk_m, rk_y),
        "exclude_short_interval_n33": {
            "n": int(m33.sum()),
            **pack_rob(s33_m, s33_y),
            "SI_indirect": round(float(s33_m["beta"][2] * s33_y["beta"][3]), 3),
            "SI_indirect_ci": [round(float(x), 3) for x in s33_ci[:, 1]],
            "mean_gain_sc": round(float(df.loc[m33, "gain_sc"].mean()), 2),
            "mean_gain_fr": round(float(df.loc[m33, "gain_fin"].mean()), 2),
            "mean_gain_int": round(float(df.loc[m33, "gain_integrated"].mean()), 2),
        },
        "leave_one_wave_out": lowo,
        "raw_gain_no_baseline": pack_rob(raw_m, raw_y),
        "leave_one_out_ranges": {
            "SI_CTX": [round(min(loo_si_ctx), 3), round(max(loo_si_ctx), 3)],
            "SI_GAIN": [round(min(loo_si_gain), 3), round(max(loo_si_gain), 3)],
            "CTX_GAIN": [round(min(loo_ctx_gain), 3), round(max(loo_ctx_gain), 3)],
            "SI_indirect": [round(min(loo_ind), 3), round(max(loo_ind), 3)],
        },
    }

    # 9. Precision / MDE (both residual-df = 37 and total-N = 42 formulas)
    t_crit_37 = stats.t.ppf(0.975, 37)
    z_80 = stats.norm.ppf(0.80)
    mde_f2_df37 = (t_crit_37 + z_80) ** 2 / 37.0
    mde_r_partial_df37 = math.sqrt(mde_f2_df37 / (1.0 + mde_f2_df37))
    mde_f2_n42 = (t_crit_37 + z_80) ** 2 / 42.0
    mde_r_partial_n42 = math.sqrt(mde_f2_n42 / (1.0 + mde_f2_n42))
    mde_dz = (stats.t.ppf(0.975, 41) + z_80) / math.sqrt(42.0)
    mde_r_biv = math.tanh((1.96 + z_80) / math.sqrt(39.0))
    results["precision_mde"] = {
        "paired_mde_dz_80pct": round(float(mde_dz), 2),
        "bivariate_mde_r_80pct": round(float(mde_r_biv), 2),
        "eq3_partial_mde_f2_df37": round(float(mde_f2_df37), 2),
        "eq3_partial_mde_r_df37": round(float(mde_r_partial_df37), 2),
        "eq3_partial_mde_f2_n42": round(float(mde_f2_n42), 2),
        "eq3_partial_mde_r_n42": round(float(mde_r_partial_n42), 2),
        "ci_half_widths_eq2": {"PGA": round(float(1.96 * eq2["se"][1]), 3), "SI": round(float(1.96 * eq2["se"][2]), 3)},
        "ci_half_widths_eq3": {"PGA": round(float(1.96 * eq3["se"][1]), 3), "SI": round(float(1.96 * eq3["se"][2]), 3), "CTX": round(float(1.96 * eq3["se"][3]), 3)},
    }

    # Strict programmatic assertions verifying manuscript headline statistics
    assert results["paired"]["supply_chain"]["dz_ci"] == [1.60, 2.47]
    assert results["paired"]["finance_risk"]["dz_ci"] == [0.58, 1.11]
    assert results["paired"]["integrated"]["dz_ci"] == [1.29, 1.91]
    assert results["measurement"]["htmt"]["PGA_SI"]["boot_ci"] == [0.709, 1.067]
    assert results["measurement"]["htmt"]["CTX_GainIntegrated"]["boot_ci"] == [0.191, 0.611]
    assert results["primary_path"]["eq2_mediator"]["adj_r2"] == 0.295
    assert results["primary_path"]["eq3_direct"]["adj_r2"] == 0.904
    assert results["primary_path"]["indirect"]["SI_via_CTX"]["boot_ci"] == [0.018, 0.293]
    assert results["domain_specific"]["cross_domain_si_indirect_diff"]["boot_ci"] == [0.022, 0.466]
    assert [round(x, 4) for x in results["robustness"]["wave_fixed_effects"]["PGA_GAIN"]] == [-0.0239, 0.7847]
    assert results["robustness"]["leave_one_wave_out"]["Wave_6"]["n"] == 29
    assert [round(results["robustness"]["rank_regression_exact"]["PGA_GAIN"][0], 3), round(results["robustness"]["rank_regression_exact"]["SI_GAIN"][0], 3), round(results["robustness"]["rank_regression_exact"]["CTX_GAIN"][0], 3)] == [0.056, 0.163, 0.260]
    assert results["primary_path"]["direct_si_minus_pga"]["diff"] == 0.203
    assert results["robustness"]["exclude_short_interval_n33"]["mean_gain_fr"] == 0.43
    assert results["measurement"]["reliability"]["pga"]["omega"] == 0.752
    assert results["measurement"]["reliability"]["ctx"]["omega"] == 0.765
    assert results["primary_path"]["ancova_max_coef_diff"] < 1e-12

    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--save-json", type=str, default=None)
    args = parser.parse_args()
    res = run_all()
    if args.save_json:
        Path(args.save_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== REPRODUCIBILITY SUMMARY (N = 42 matched; n = 16 unmatched baseline) ===")
    print("Reliabilities (alpha / omega):", json.dumps(res["measurement"]["reliability"]))
    print("Paired dz CIs:", {k: (v["dz"], v["dz_ci"]) for k, v in res["paired"].items()})
    print("HTMT PGA-SI / CTX-Gain / CTX-PostSC:", res["measurement"]["htmt"]["PGA_SI"], res["measurement"]["htmt"]["CTX_GainIntegrated"], res["measurement"]["htmt"]["CTX_PostSC"])
    print("Primary Eq2/Eq3 adj R2:", res["primary_path"]["eq2_mediator"]["adj_r2"], res["primary_path"]["eq3_direct"]["adj_r2"])
    print("Direct SI - PGA contrast:", res["primary_path"]["direct_si_minus_pga"])
    print("Cross-domain SI indirect diff (SC - FR):", res["domain_specific"]["cross_domain_si_indirect_diff"])
    print("Exact int-rank regression:", res["robustness"]["rank_regression_exact"])
    print("N=33 short-interval exclusion:", res["robustness"]["exclude_short_interval_n33"])
    print("Leave-one-wave-out Wave_6 (N=29):", res["robustness"]["leave_one_wave_out"]["Wave_6"])
    print("Leave-one-wave-out summary (SI indirect CI per wave):")
    for wk, wv in res["robustness"]["leave_one_wave_out"].items():
        print(f"  Drop {wk} (N={wv['n']}): SI_ind={wv['SI_indirect']:+.3f} {wv['SI_indirect_ci']}, SI->gain={wv['SI_GAIN']}, CTX->gain={wv['CTX_GAIN']}")
    print("\nALL REPRODUCTION ASSERTIONS PASSED.")


if __name__ == "__main__":
    main()
