# CADENCE: online expert routing for glucose forecasting

Code and aggregated results for the article *CADENCE: Online Expert Routing for Glucose Forecasting under Population Shift from Diabetes to Pregnancy* (M. I. Hossain, M. S. Seyam, A. Rahman), a study of continuous glucose monitoring (CGM) forecasts 15, 30 and 60 minutes ahead when a model is used on a population it was not trained on. The study compares persistence, several learned forecasters, and five routers that mix persistence with N-BEATS.

Every input, feature and routing weight at forecast time *t* uses readings up to *t* only. `cadence/test_causality.py` checks this for the planned methods.

## Layout

| Path | Purpose |
|---|---|
| `EVALUATION_PLAN.md` | Evaluation plan and dated change log |
| `cadence/convert_data.py` | Public archives to one CSV per cohort |
| `cadence/describe_cohorts.py` | Cohort facts stated in the paper |
| `cadence/cadence_causal.py` | Splits, features, N-BEATS, gates, online router, metrics |
| `cadence/test_causality.py` | Leakage checks on synthetic series and, with the CSV folder as argument, on real series |
| `cadence/test_isolation.py` | Checks that data of the target cohort reach only the informed gate |
| `cadence/run_study.py` | One run: one source cohort, one seed. Also writes the exploratory analyses |
| `cadence/followup.py` | Exploratory variants: other settings, other rules that use feedback, other learned experts |
| `cadence/adaptive.py` | Exploratory baseline: a linear model updated for each person by recursive least squares |
| `cadence/extra.py` | Exploratory: simple weights, router on the adaptive linear model, late pregnancy, clinical limits and new events |
| `cadence/episodes.py` | Exploratory: low-glucose episodes with a warning in the hour before or exactly on time, and false warnings. A bootstrap resample without any episode in a cohort skips that cohort |
| `cadence/limits.py` | Exploratory: the same counts for other warning limits, and the share warned at the false-warning rate of N-BEATS |
| `cadence/level.py` | Exploratory: N-BEATS that also receives the last reading itself, not only differences from it |
| `cadence/landscape.py` | Graphical abstract only: error against a constant weight of persistence |
| `cadence/glam_late.py`, `cadence/glam_status.py` | Second GLAM window; counts by later gestational diabetes |
| `cadence/run_all.sh`, `cadence/release_tables.py` | Every step in order; aggregated files for numbers of the text |
| `cadence/treatment_share.py`, `cadence/prior_weight.py` | Share of readings after randomisation; weight of the prior in practice |
| `cadence/analyze.py`, `cadence/rq1_intervals.py` | Regret, mean error, bootstrap intervals |
| `cadence/secondary.py`, `cadence/tables.py` | Secondary outcomes and the tables of the paper |
| `cadence/analyze_followup.py`, `cadence/analyze_extra.py` | Summary of the exploratory analyses, added after the first results were known |
| `figures/` | Figures. `fig_overview.tex` needs XeLaTeX and Times New Roman |
| `results_summary/` | Aggregated results by cohort. No participant-level data, so `fig_results.py` and `fig_cohorts.py`, which read participant-level files, need a full run |

## Data

No participant data is stored here. Download each archive from its own source and follow its terms.

| Cohort | Source |
|---|---|
| Shanghai | Zhao et al., *Scientific Data* 2023, https://doi.org/10.1038/s41597-023-01940-7 |
| Replace-BG, FLAIR, DCLP3, DCLP5, IOBP2, GLAM | JAEB Center for Health Research, https://public.jaeb.org/datasets/diabetes |

Save each JAEB archive, still zipped, as `RAW/<Cohort>/<Cohort>.zip`. Unpack the Shanghai archive into `RAW/Shanghai/x/`.

The archives were downloaded in December 2026. Their SHA-256 sums begin with: Shanghai `59b5f5c4053a`, Replace-BG `6d4bb4e47e71`, FLAIR `b2dda9c998b0`, DCLP3 `6dbe8580fe38`, DCLP5 `cb92df40b968`, IOBP2 `f5e70d356c2a`, GLAM `a4a5650561ab`.

### Required attribution

The source of the data is the GLAM Study, but the analyses, content and conclusions presented herein are solely the responsibility of the authors and have not been reviewed or approved by the GLAM Study Leadership.

The source of the data is the Insulin Only Bionic Pancreas Pivotal Trial, but the analyses, content and conclusions presented herein are solely the responsibility of the authors and have not been reviewed or approved by the Bionic Pancreas Research Group or Beta Bionics.

## Run

Python 3.12 on a CPU is enough. The main run has 24 jobs: seven sources and one pooled job, three seeds each. The pooled job trains seven models, each on all cohorts except one. The later exploratory analyses train the N-BEATS models again. On a desktop computer with 12 threads the training steps took about three hours.

```bash
pip install -r requirements.txt
cd cadence
bash run_all.sh /absolute/path/to/RAW /absolute/path/to/WORK 3 4     # 3 jobs at a time, 4 threads each
```

`run_all.sh` lists every step in order, and each step can be run on its own. The tests need no data: `python test_causality.py` and `python test_isolation.py`. The overview figure is made with `xelatex fig_overview.tex` in `figures/`; `fig_graphical_abstract.py` draws the graphical abstract after `landscape.py`.

### Where the numbers of the article come from

| Article | File in `results_summary/` | Written by |
|---|---|---|
| Table 3 | `test_windows.csv`, `treatment_share.csv` for parts; the rest needs the data | `describe_cohorts.py`, `treatment_share.py` |
| Fig. 2, Fig. 4 | Not included, because they show participants | `fig_cohorts.py`, `fig_results.py` |
| Fig. 3 | `cells.csv`, `rq1_intervals.csv` | `analyze.py`, `rq1_intervals.py` |
| Fig. 5, Table 5 | `summary.csv`, `extra_summary.csv` | `analyze.py`, `analyze_extra.py` |
| Table 6 | `extra_where.csv`, from `pairs.csv` | `analyze_extra.py` |
| Table 7, warnings of low glucose | `secondary_all_sources.csv`, `episodes.csv`, `limits_curve.csv`, `limits_matched.csv` | `secondary.py`, `tables.py`, `episodes.py`, `limits.py`, `analyze_extra.py` |
| Table 8 | `extra_cells.csv`, `extra_late.csv` | `analyze_extra.py` |
| Detection when glucose was already low at the forecast origin, or not (not in the article) | `extra_detection.csv` | `analyze_extra.py` |
| Fig. 6, other learned experts, other rules that use feedback | `curve.csv`, `experts.csv`, `pooled.csv`, `summary_with_feedback.csv` | `analyze_followup.py`, `tables.py` |
| N-BEATS with the last reading as input | `level_cells.csv`, `level_summary.csv` | `level.py` |
| Settings and seeds | `sensitivity.csv`, `seed_range.csv`, `seeds_shanghai.csv`, `single_seed_worst_case.csv`, `prior_weight.csv` | `analyze_followup.py`, `secondary.py`, `release_tables.py`, `prior_weight.py` |
| Participants, windows, weeks of gestation | `test_windows.csv`, `origins.csv`, `treatment_share.csv`, `glam_weeks.csv`, `glam_status.csv` | `secondary.py`, `release_tables.py`, `treatment_share.py`, `glam_status.py` |
| Individuals and mean weights | `individuals.csv`, `better_expert_counts.csv`, `weights.csv` | `release_tables.py` |
| Pooled N-BEATS in the reference of the regret | `regret_three_forecasters.csv` | `release_tables.py` |
| Graphical abstract, curves and symbols | `landscape.csv`, `landscape_router.csv` | `landscape.py` |
| First run, before the audit | `first_run_worst_case.csv` | `release_tables.py` with a third argument. The data and code of that run are not part of the release, so this file cannot be made again. The check on the size of the last mini-batch (Section 3.6) used the data of that run; its values are in the log |

Small numerical differences between machines and library versions are expected. `results_summary/` is a copy of the aggregated files in `WORK/analysis` and holds the numbers used in the paper.

## Not a medical device

This is research code, written with the help of a generative AI assistant (Claude, Anthropic) under the direction of the authors. Do not use it for treatment decisions.

## Licence

The code is released under the MIT licence. The datasets keep their own terms.
