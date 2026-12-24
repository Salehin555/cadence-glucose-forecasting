#!/usr/bin/env bash
# Runs the whole study. Usage: bash run_all.sh RAW WORK [PARALLEL_JOBS] [THREADS_PER_JOB]
# RAW holds the downloaded archives (see README.md); everything else is written below WORK.
set -euo pipefail
RAW=$1; W=$2; J=${3:-3}; T=${4:-4}; CSV=$W/csv; LATE=$W/csv_late; RES=$W/results; ANA=$W/analysis; TAB=$W/tables; FIG=$W/figures
mkdir -p "$CSV" "$LATE" "$RES" "$ANA" "$TAB" "$FIG"; SRC="Shanghai Replace-BG FLAIR DCLP3 DCLP5 IOBP2 GLAM"
python convert_data.py "$RAW" "$CSV" $SRC
python describe_cohorts.py "$RAW" "$CSV"
python glam_late.py "$RAW" "$LATE/GLAM.csv"
python test_causality.py "$CSV"
python test_isolation.py
cells() { for s in 0 1 2; do for c in $SRC POOLED; do echo "$c $s"; done; done; }
cells | xargs -P "$J" -L 1 sh -c 'python run_study.py --data "$0" --out "$1" --source "$3" --seed "$4" --threads "$2"' "$CSV" "$RES" "$T"
for c in $SRC; do python adaptive.py --data "$CSV" --out "$RES" --source "$c" --seeds 0,1,2; done
for s in 0 1 2; do for c in $SRC; do echo "$c $s"; done; done | xargs -P "$J" -L 1 sh -c 'python level.py --data "$0" --out "$1" --source "$3" --seed "$4" --threads "$2"' "$CSV" "$RES" "$T"
cells | xargs -P "$J" -L 1 sh -c 'python extra.py --data "$0" --late "$1" --out "$2" --source "$4" --seed "$5" --threads "$3"' "$CSV" "$LATE" "$RES" "$T"
cells | xargs -P "$J" -L 1 sh -c 'python episodes.py --data "$0" --late "$1" --out "$2" --forecasts "$4" --source "$5" --seed "$6" --threads "$3"' "$CSV" "$LATE" "$RES" "$T" "$W/forecasts"
cells | xargs -P "$J" -L 1 sh -c 'python limits.py --data "$0" --late "$1" --out "$2" --forecasts "$3" --source "$4" --seed "$5"' "$CSV" "$LATE" "$RES" "$W/forecasts"
python analyze.py "$RES" "$ANA"
python rq1_intervals.py "$ANA"
python secondary.py "$RES" "$ANA"
python tables.py "$ANA" "$RES" "$TAB"
python analyze_followup.py "$RES/followup" "$ANA" "$TAB"
python episodes.py --summary "$RES" "$ANA"
python limits.py --summary "$RES" "$ANA"
python level.py --summary "$RES" "$ANA"
python analyze_extra.py "$RES" "$ANA" "$TAB"          # replaces tab_main, tab_mae and tab_secondary of tables.py
python glam_status.py "$RAW" "$CSV" "$RES" "$ANA" "$ANA/glam_status.csv"
python treatment_share.py "$RAW" "$CSV" "$ANA/treatment_share.csv"
python prior_weight.py "$CSV" "$ANA/prior_weight.csv"
python release_tables.py "$RES" "$ANA"
python landscape.py --data "$CSV" --forecasts "$W/forecasts" --results "$RES" --analysis "$ANA"
cd ../figures
python fig_cohorts.py "$CSV" "$FIG/fig_cohorts.pdf"
python fig_results.py "$ANA" "$FIG"
python fig_graphical_abstract.py "$ANA" "$RES" "$FIG/Graphical_Abstract.pdf"
