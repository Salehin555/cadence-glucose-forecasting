# Evaluation plan

Written on 2026-12-24, before any forecast was computed on real data. Later changes go in the log at the end, with the reason.

## Question

When one forecaster must serve populations it was not trained on, does routing between persistence and a learned forecaster lower the worst-case loss, and how much information about the target population does it need?

## Data

- Cohorts: Shanghai, FLAIR, DCLP3, DCLP5, Replace-BG, IOBP2, GLAM. AZT1D and OhioT1DM are added only if obtained.
- 15-minute grid holding the last reading at or before each grid point. No interpolation.
- At most 28 consecutive days per participant, chosen by data availability only (rule in `convert_data.py`).
- Participant-level split by hash: 60% train, 20% development, 20% test.
- First forecast after 24 hours of observed readings.

## Forecasts

- Horizons: 15, 30, 60 minutes. Context: 16 samples (4 hours).
- Every input, feature, and routing weight at origin t uses readings up to t only.

## Methods

1. Persistence
2. N-BEATS trained on the source cohort
3. Other learned baselines trained on the same source windows
4. Fixed blend tuned on source development participants
5. Gate, source cohort only
6. Gate, all development cohorts except the target (target unseen)
7. Gate, including target development participants (target-informed)
8. Online router using the participant's own realised errors

The online router's half-life (4 days) and prior strength (50) are fixed now, not tuned on test participants.

## Outcomes

- Primary: participant-averaged MAE at each horizon.
- Primary summary: worst-case regret, the largest excess MAE over the better of persistence and N-BEATS across target cohorts.
- Secondary: RMSE, MARD, Clarke zone A, low-glucose sensitivity and positive predictive value.
- Uncertainty: 95% intervals from 1,000 bootstrap resamples of participants, paired by participant.
- Main table uses Shanghai as source, as in the original paper. Every cohort is then used as source.

## Reporting rules

- All methods, sources, and horizons are reported, including losses.
- If routing does not beat the fixed blend, the paper says so.
- Synthetic-data output is never reported as a result.

## Change log

- 2026-12-24, before the main run and before any real-data score was opened: fixed the run settings, which the plan had left out. Seeds 0, 1, 2. Ten epochs for every network and gate. At most 200,000 training windows per source. Development windows use every second origin, at most 60,000 per cohort. Test windows use every origin.
- 2026-12-24: a one-epoch timing run (Shanghai source; Shanghai, FLAIR and DCLP5 only) wrote score files to a temporary folder. They were not opened and are not used.
- 2026-12-24: added an N-BEATS model pooled over all cohorts except the target, as a further baseline.
- 2026-12-24, before any real-data score was opened: `analyze.py` fixes how summaries are computed. Errors are averaged over seeds within participant. Mean and worst-case regret use the target cohorts other than the source; the source cohort is shown separately. The better expert is chosen again inside every bootstrap resample. The main claim is judged by worst-case regret of each router minus that of the fixed blend, with its 95% interval.
- 2026-12-24, after the main results were opened: added follow-up analyses in `run_followup.py`. They are exploratory and the paper labels them so. (a) Pooled N-BEATS as the learned expert, with its fixed blend tuned on the development participants of the non-target cohorts, and the online router on top. Reason: pooled N-BEATS had the lowest mean error in the main run. (b) Sensitivity of the online router to prior strength (10, 50, 250), half-life (1, 2, 4, 8 days, no forgetting) and prior (0.5 instead of the tuned blend). (c) A simpler rule, "follow the leader", which uses only the expert with the lower past error of that participant. (d) Error by time since the first forecast. The planned online router settings are unchanged and remain the reported method.
- 2026-12-24, after the main results were opened: an independent audit of the code found the following. All were corrected and every run was repeated from the converted data onwards. The planned methods, settings, outcomes and main comparison are unchanged. The first results are not reported; they led to the same conclusions.
  1. Data error in DCLP5. One of its two device files stores out-of-range readings as 0 and marks them as high or low in a separate column, which `convert_data.py` did not read, so these readings were lost. They are now set to 401 or 39, as in the other cohorts.
  2. In Shanghai, 72 readings above 401 were dropped. They are now set to 401.
  3. The online router learned only from origins whose 15, 30 and 60 min outcomes had all been observed. Its 15 min weight could therefore depend on whether a later reading existed. It now uses every origin whose outcome at the lead time in question has been observed.
  4. Positive predictive value was recorded as 0 when a method gave no low forecast. It is now undefined and left out of averages.
  5. `test_causality.py` used one synthetic series and one cut point. It now uses many cut points, random gaps, removed endings, real series and every learner.
- 2026-12-24, before the repeated run: the exploratory analyses moved from a separate script to `followup.py`, which reuses the models of the main run. Two were added. (e) N-BEATS with one output per lead time, to see whether the results depend on recursive forecasting. (f) The online router with each of the other learners as the learned expert.
- 2026-12-24, before any file of the repeated run was written: one more comparison was added to the exploratory analyses. (g) Weights inversely proportional to each expert's sum of past squared errors, the rule proposed for glucose forecasting by Wang et al. (2013), found in the literature search for the related work. The run was stopped after four minutes, with no output, and started again with this rule included.
- 2026-12-24, while the repeated run was in progress and before any of its scores was opened: a reader of the draft pointed out that only the online router received feedback. A further exploratory baseline was added in `adaptive.py`. (h) A linear autoregression that starts from the coefficients of the source cohort and is updated for each participant by recursive least squares with exponential forgetting, after every observed 15 min outcome. Prior strength (50, 500 or 5,000 source windows) and half-life (4 days or no forgetting) are chosen on the development participants of the source cohort. The result is reported whichever way it falls.
- 2026-12-24, after the repeated run was opened: a correction to the entry on the audit above, which said that the first results led to the same conclusions. The answers to the four questions are the same, but the models trained on Shanghai changed clearly. In the first run N-BEATS and PatchTST trained on Shanghai were unstable (60 min MAE in Shanghai 35.0 and 42.9, persistence 20.8); in the repeated run they are not (18.2 and 20.5). The first run had 55,299 Shanghai training windows, so the last mini-batch of every epoch held 3 windows; the corrected data have 55,416 and the last mini-batch holds 120. A check on development data confirmed the cause: with the first data, leaving out the incomplete mini-batch lowered the 60 min error from 28.1 and 31.2 to 19.8 and 18.9 (seeds 0 and 1). With the corrected data, leaving it out makes little difference. No mini-batch of any network or gate in the repeated run holds fewer than 96 windows. The training code was not changed.
- 2026-12-24, after the repeated run was opened: `secondary.py` now skips the direct N-BEATS model, which belongs to the exploratory analyses and is not in its list of methods. No number changed.
- 2026-12-24, after the repeated run was opened and before any score of the following was computed: critical readers of the draft asked for more checks. They are exploratory, are run by `extra.py`, and are reported whichever way they fall. The planned methods and settings do not change. `extra.py` trains the N-BEATS models and gates again with the same seeds and must reproduce the errors of the repeated run.
  - (i) Clinical limits. Sensitivity and positive predictive value for readings below 63 and above 140 mg/dL (the limits of the consensus target in pregnancy) and below 70 and above 180 mg/dL. Each is also computed only over origins at which the current reading is not yet beyond the limit, because only those forecasts can warn in advance.
  - (j) Later pregnancy. The GLAM windows used so far end at a median of 18 weeks of gestation. The same trained models are applied to a second window of the GLAM test participants, chosen by the same rule from readings between 28 weeks 0 days and 36 weeks 6 days. Nothing is trained or tuned on it.
  - (k) Simple weights without feedback: equal weights (0.5); one constant tuned on the development participants of all cohorts except the target; and "persistence if the glucose SD so far is below a limit, otherwise N-BEATS", with the limit tuned on the source alone or on all cohorts except the target.
  - (l) The online router with the adaptive linear model of entry (h) as the learned expert, with its fixed blend tuned on source development participants.
  - (m) Bootstrap intervals for the methods of entries (c), (g), (h), (k) and (l), with the resampling of the main analysis.
  - (n) The comparison of persistence with N-BEATS in the GLAM test participants who were later diagnosed with gestational diabetes, taken from the outcome table of the study, in the window of the main analysis and in the later window. The group is small, so only counts are given.
- 2026-12-24, after the repeated run was opened: two breakdowns of the main results had been computed without an entry here, and are exploratory as well. They are the error saved by N-BEATS against each participant's glucose variability, with the number of participants for whom persistence was the better expert, and the distribution over participants of the excess error of the online router and the fixed blend.
- 2026-12-24, after the analyses of entries (i) to (n) were run: they are produced by `extra.py`, `glam_late.py`, `analyze_extra.py` and `glam_status.py`. `extra.py` reproduced the errors of the repeated run for every shared method (largest difference 3e-7 mg/dL, from rounding in the stored files). `rq1_intervals.py` writes the intervals of the comparison of persistence with N-BEATS for every source and target. `test_isolation.py` was added; it replaces the training and development data of the target cohort and confirms that only the informed gate changes. The script `run_followup.py` named above was replaced by `followup.py` and is not part of the release.
- 2026-12-24, after the analyses above were known and before any score of the following was computed: a critical reader pointed out that detection was counted over forecast origins, so that one spell of low glucose is counted several times. (o) `episodes.py` counts episodes instead. An episode starts at the first of two consecutive grid readings below the limit (15 min or longer) after an observed reading at or above it, and ends when two consecutive readings are at or above it or when readings are missing. It counts as announced at lead time h if the forecast issued h earlier, when glucose was not yet below the limit, was below the limit. A run of consecutive forecasts below the limit, issued while glucose was not below it, is one warning; the warning is false if no reading below the limit was observed from its start until 15 min after the last time it refers to. Limits: 70 and 54 mg/dL in every cohort, and 63 mg/dL. Methods: persistence, N-BEATS, pooled N-BEATS, fixed blend, online router. Intervals come from 1,000 bootstrap resamples of participants. Reported whichever way it falls.
- 2026-12-24: notes for readers of this log. The audit, the "reader" and the "critical readers" named above were separate instances of the AI assistant whose use the article declares, not outside persons. "The original paper" means an earlier, unpublished version of this work, which used another pipeline and had no online router. All entries were made on one day, so the sequence of events rests on the order of the entries and has not been verified by a third party.
- 2026-12-24, descriptive additions that involve no choice between methods: `treatment_share.py` gives the share of the readings used that were recorded after randomisation in each trial, and `prior_weight.py` expresses the prior of the online router in typical forecasts. The settings of the router did not change.
- 2026-12-24: one more breakdown had been computed without an entry here and is exploratory as well: the change in error by kind of source and target (`extra_where.csv`). `release_tables.py` was added; it writes aggregated files for numbers of the article that could not be checked from the release, a comparison with pooled N-BEATS added to the reference of the regret, and the worst-case regret of the first run, before the audit. AZT1D and OhioT1DM, named under Data, were not obtained.
- 2026-12-24, after all analyses above were known and before any score of the following two was computed: a critical reader (again an instance of the AI assistant) raised two points. Both analyses are exploratory and are reported whichever way they fall.
  - (p) The episode count of entry (o) asks for a warning exactly h minutes before the start, which is stricter than the usual count with a time window. `episodes.py` now also counts an episode as warned if at least one forecast for lead time h, issued at any of the four grid points 60 to 15 min before the start while glucose was not yet below the limit, was below the limit. The episodes in the denominator are the same as in entry (o). Nothing else in the count changes.
  - (q) Every learned forecaster of this study subtracts the last reading and so does not see the absolute glucose level. `level.py` trains N-BEATS again with the last reading as an additional input of every block. Everything else (training windows, seeds, epochs, loss, recursive forecasting) is as in the main run. It is compared with persistence in every target cohort, alone, with a fixed blend tuned on the source, and with the online router.
- 2026-12-24: three notes that a reader of the release asked for. The regret with pooled N-BEATS as a third reference (`regret_three_forecasters.csv`) was computed before it was entered here and is exploratory. The plan named Shanghai as the source of the main table but did not say over which sources the secondary outcomes are averaged; they are averaged over all seven. In entry (o), a warning whose outcome is missing counts as false unless a reading below the limit was observed in its period.
- 2026-12-24, after all analyses above were known and before any score of the following was computed: a critical reader (again an instance of the AI assistant) noted that entries (o) and (p) compare the methods at one warning limit, equal to the limit that defines the episode, so that persistence can never warn and the methods differ in both warnings and false warnings. Exploratory, reported whichever way it falls.
  - (r) `limits.py` repeats the count of entry (p) for episodes below 70 mg/dL with warning limits from 70 to 110 mg/dL in steps of 2.5, applied to the stored forecasts of persistence, N-BEATS, the fixed blend and the online router. Main comparison: the share of episodes warned at the rate of false warnings that N-BEATS has with a limit of 70 mg/dL in the same group and lead time (linear interpolation between limits). Groups: diabetes cohorts, GLAM and late GLAM as in entry (o), and in addition the diabetes cohorts with only the other type 1 diabetes trials as sources. Intervals from 1,000 bootstrap resamples of participants.
- 2026-12-24: `rq1_intervals.py` now uses 10,000 bootstrap resamples instead of 1,000, because one interval (Shanghai to Replace-BG, 60 min) had its lower limit so close to zero that its side depended on the random seed. All other intervals still use 1,000. The pooled model was added to entry (r) after the first scores of that entry were seen, so that the table of secondary outcomes is complete. It has more false warnings than N-BEATS in the diabetes cohorts, so the limits now start at 60 mg/dL.
- 2026-12-24, after all analyses above were known: `landscape.py` computes, from the stored forecasts, the mean absolute error of a mixture of persistence and N-BEATS for every constant weight between 0 and 1, with the five type 1 diabetes trials as sources. It serves the graphical abstract only; no statement of the article rests on it.
