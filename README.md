# Open Data and Reproducible Analysis Package

## Study
**Title:** Beyond Playing the Game: Social Interaction and Contextualisation in Simulation-Based Business Learning  
**Journal:** *Acta Psychologica* (Manuscript Number: ACTPSY-D-26-13909)

## Contents
1. `Trade_Tycoon_AnonymisedSurvey.xlsx` — Unified anonymised English Excel workbook containing three sheets:
   - `data_dictionary`: Complete variable descriptions, measurement scales, and composite scoring rules.
   - `trade_tycoon_anonymised_n42`: Fully anonymised matched pre–post dataset (`N = 42` unique first-year undergraduate participants, 50 variables including chronological wave indicators and pre–post submission intervals). All personal identifiers (student IDs and IP addresses) were removed after matching.
   - `unmatched_pre_baseline_n16`: Fully anonymised pre-game baseline scores for the `n = 16` unique respondents without a matched post-game record, enabling direct reproduction of the baseline attrition comparisons reported in Section 3.2.
2. `reproduce_manuscript_analyses.py` — Standalone Python 3 script (`numpy`, `pandas`, `scipy`, `openpyxl`) that reads directly from `Trade_Tycoon_AnonymisedSurvey.xlsx` and reproduces all statistical results computed from the public workbook across Sections 3.2–3.4, Section 4, and Tables 3–8 (with programmatic assertions on key headline estimates), including Cronbach's α, one-factor principal-axis McDonald's ω, HTMT ratios with 5,000-resample bootstrap CIs, Harman's single-factor check across the 20 analysed post-game items, descriptive distributions and zero-order correlations (5-variable Table 4 and full 12-variable matrix), paired pre–post tests with bootstrap mean and Cohen's *d*z CIs, Holm-adjusted item-level paired tests, baseline attrition comparisons, baseline-adjusted path models (Equations 1–3) with HC3 SEs and VIF/Shapiro–Wilk diagnostics, exploratory domain-specific models and cross-domain indirect difference CI, integer-sum rank regression, wave fixed effects, short-interval exclusion (`N = 33`), leave-one-wave-out checks (all 6 waves), leave-one-participant-out ranges, and precision/MDE diagnostics. (Parallel analysis dimensionality checks and the 24-item Harman diagnostic including 4 unused exploratory post-game items derive from the full source survey workbook.)

## Reproduction Instructions
```bash
python reproduce_manuscript_analyses.py
```

## Notes on Anonymisation and Ethics
- Research ethics approval was granted by the Xi'an Jiaotong-Liverpool University (XJTLU) Ethics Review Panel (Approval No. ER-LRR-11000184620251011113326; approved 23 October 2025).
- Free-text open comments, 4 unused exploratory post-game items, and all personal identifiers are excluded from the public workbook.
