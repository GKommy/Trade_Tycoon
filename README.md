# Open Data and Reproducible Analysis Package

## Study
**Title:** Beyond Playing the Game: Social Interaction and Contextualisation in Simulation-Based Business Learning  
**Journal:** *Acta Psychologica*

## Contents
1. `Trade_Tycoon_AnonymisedSurvey.xlsx` — Unified anonymised English Excel workbook containing three sheets:
   - `data_dictionary`: Complete English variable descriptions, measurement scales, and composite scoring rules.
   - `trade_tycoon_anonymised_n42`: Fully anonymised matched pre–post dataset across all six sessions (`N = 42` unique participants, 47 variables). Following editorial review, the primary analytic sample comprises the **`N = 33` verified-interval participants** (Waves 1, 2, 3, and 6), while Waves 4 and 5 (`n = 9`, short submission intervals) are excluded from the primary sample and retained in `trade_tycoon_anonymised_n42` solely to enable full-sample (`N = 42` and `N = 31`) sensitivity analyses reported in Table 8. All personal identifiers (student IDs and IP addresses) and individual-level submission-timestamp/interval fields were removed prior to public release.
   - `unmatched_pre_baseline_n16`: Fully anonymised pre-game baseline scores for the `n = 16` unique respondents without a matched post-game record, enabling direct reproduction of the baseline attrition comparisons reported in Section 3.2.
2. `reproduce_manuscript_analyses.py` — Standalone Python 3 analysis script (`numpy`, `pandas`, `scipy`, `openpyxl`) that reads directly from `Trade_Tycoon_AnonymisedSurvey.xlsx` and computes the quantitative statistical results reported in Sections 3.2–3.4, Section 4, and Tables 3–8 for the primary `N = 33` sample and all sensitivity models (excluding only the private free-text comments and four unused exploratory items omitted for privacy). Covered outputs include Cronbach's α, one-factor principal-axis McDonald's ω, parallel analysis, HTMT ratios with 5,000-resample bootstrap CIs and valid-draw counts, Harman's single-factor checks, Table 4 descriptives and correlations, Table 5 paired pre–post tests with 10,000-resample bootstrap CIs and individual Holm-adjusted item tests, Section 3.2 attrition and invariant-responder pre-game variance diagnostics, Table 6 primary baseline-adjusted path models with HC3 SEs, percentile bootstrap CIs, and CI half-widths, Table 7 exploratory domain-specific models, and Table 8 robustness checks including demographic controls, wave fixed effects, integer-sum rank regression, excluding 11 invariant post-game responders [`N = 22` and `N = 31`], full matched sample [`N = 42`], leave-one-wave-out, leave-one-participant-out, and unadjusted raw-gain models for both `N = 33` and `N = 42`. Running the script prints formatted console summary tables, and passing `--save-json` exports the full unrounded numerical output.

## Requirements and Usage
Install dependencies (if not already present):
```bash
pip install numpy pandas scipy openpyxl
```

Run all analyses and print formatted Tables 3–8 to the console:
```bash
python reproduce_manuscript_analyses.py
```

Optionally export full unrounded numerical results to JSON:
```bash
python reproduce_manuscript_analyses.py --save-json results.json
```

## Notes on Anonymisation and Ethics
- Research ethics approval was granted by the Xi'an Jiaotong-Liverpool University (XJTLU) Ethics Review Panel (Approval No. ER-LRR-11000184620251011113326; approved 23 October 2025), covering all six playtest sessions conducted on campus at XJTLU.
- Free-text open comments, four unused exploratory post-game items, individual-level submission-timestamp and interval fields, and all personal identifiers are excluded from the public workbook.
