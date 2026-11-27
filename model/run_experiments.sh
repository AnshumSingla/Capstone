#!/bin/bash
# Research experiments (PROJECT_LOG entries 10-11). Resumable: skips runs whose cv_report.json exists.
cd "$(dirname "$0")"
PY="../data collection/.venv/Scripts/python.exe"
C="--arms real+syn --repeats 2 --folds 5 --workers 0"
A=../dataset_builder/data/ablation
run() { out=checkpoints_research/$1; shift
  [ -f "$out/cv_report.json" ] && { echo "skip $out"; return; }
  echo "=== $out $(date +%H:%M)"; "$PY" src/cv_multisite.py $C "$@" --out "$out" > "$out.log" 2>&1
  grep -E "feet_only|Error" "$out.log" | tail -2; }
mkdir -p checkpoints_research
# 4 calibration: main configuration again, now saving inner-validation predictions
run main_calib
# 2a age-adversarial image embedding (main all-site synthetic)
run adv_age --adv-age 1.0
# 1b generator ablation (feet-only synthetic, 1000 subjects each)
for v in full no_pattern no_asym none no_mean no_severity; do run gen_$v --syn-csv $A/$v/patients.csv; done
# 1a amount of synthetic data (feet-only full generator; 0 = real-only arm of entry 8)
for n in 250 500 1000 2000; do run amount_$n --syn-csv $A/full_n2000/patients.csv --n-syn $n; done
echo ALL DONE
