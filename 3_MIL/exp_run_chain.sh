#!/bin/bash
# 실험 순차 실행: 각 실험 fold 0 -> (실패/OOM이면 즉시 중단) -> fold 1~4 -> 결과 갱신
PY=../../.venv/Scripts/python.exe
set -o pipefail
run() {  # run <폴더> <folds> <옵션...>
  d=$1; f=$2; shift 2; mkdir -p $d
  $PY -u mil_train_exp.py mil_cache.pt $d --folds $f "$@" > $d/run_folds${f// /}.log 2>&1 || { echo "FAIL $d folds $f"; exit 1; }
  echo "done $d folds $f: $(grep -h '최대 GPU' $d/run_folds${f// /}.log | tr '\n' ' ')"
}
step() { d=$1; shift
  [ -f $d/oof_fold0.npz ] || run $d "0" "$@"
  run $d "1 2 3 4" "$@"
  $PY exp_report.py
}
for e in "$@"; do
  case $e in
    no_seg)    step exp_mil/no_seg --w_seg 0 ;;
    no_hw)     step exp_mil/no_hw --zero_hw ;;
    noise_aug) step exp_mil/noise_aug --noise_p 0.5 --noise_snr 15 ;;
    attn)      step exp_mil/attn --save_model --save_attn; $PY exp_attn.py exp_mil/attn > exp_mil/attn/attn_run.log 2>&1; $PY exp_report.py ;;
  esac
done
echo ALL_DONE
