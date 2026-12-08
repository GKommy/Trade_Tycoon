# Open Data and Reproducible Analysis Package

## Study
**Title:** Beyond Playing the Game: Social Interaction and Contextualisation in Simulation-Based Business Learning  
**Journal:** *Acta Psychologica*

## Contents
1. `Trade_Tycoon_AnonymisedSurvey.xlsx` — Unified anonymised English Excel workbook containing three sheets:
   - `data_dictionary`: Complete English variable descriptions, measurement scales, and composite scoring rules.
   - `trade_tycoon_anonymised_n42`: Fully anonymised matched pre–post dataset (`N = 42` unique first-year undergraduate participants, 47 variables). All personal identifiers (student IDs and IP addresses) and individual-level response-duration/submission-interval fields were removed prior to public release.
   - `unmatched_pre_baseline_n16`: Fully anonymised pre-game baseline scores for the `n = 16` unique respondents without a matched post-game record, enabling direct reproduction of the baseline attrition comparisons reported in Section 3.2.
2. `reproduce_manuscript_analyses.py` — Standalone Python 3 analysis script (`numpy`, `pandas`, `scipy`, `openpyxl`) that reads directly from `Trade_Tycoon_AnonymisedSurvey.xlsx` and computes and prints all statistical results reported in Sections 3.2–3.4, Section 4, and Tables 3–8 (including Cronbach's α, one-factor principal-axis McDonald's ω, parallel analysis, HTMT ratios with 5,000-resample bootstrap CIs, Harman's single-factor check across the 20 analysed post-game items, Table 4 descriptives and correlations, Table 5 paired pre–post tests with bootstrap mean and Cohen's *d*z CIs and Holm-adjusted item tests, Section 3.2 attrition comparisons, Table 6 baseline-adjusted path models with HC3 SEs and 10,000-resample bootstrap CIs, Table 7 domain-specific models and cross-domain indirect difference CI, and Table 8 robustness/sensitivity checks). The supplementary 24-item Harman check including four unused exploratory post-game items derives from the full source survey workbook.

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
- Research ethics approval was granted by the Xi'an Jiaotong-Liverpool University (XJTLU) Ethics Review Panel (Approval No. ER-LRR-11000184620251011113326; approved 23 October 2025).
- Free-text open comments, four unused exploratory post-game items, individual-level response-duration and submission-interval fields, and all personal identifiers are excluded from the public workbook.
