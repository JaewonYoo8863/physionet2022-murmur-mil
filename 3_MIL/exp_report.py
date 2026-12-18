#!/usr/bin/env python
# exp_results.md 갱신: exp_eval.py 표 + attention 분석 + 실험별 시간/메모리(로그에서) + exp_notes.md(손으로 쓴 설명)
import os, re, glob, subprocess, sys

subprocess.run([sys.executable, 'exp_eval.py'], check=True, stdout=subprocess.DEVNULL)
DIRS = [('1-1 구간 보조학습 제거 (`--w_seg 0`)', 'exp_mil/no_seg'), ('1-2 키·몸무게 제거 (`--zero_hw`)', 'exp_mil/no_hw'),
        ('1-3 잡음 증강 추가 (`--noise_p 0.5 --noise_snr 15`)', 'exp_mil/noise_aug'),
        ('2 재학습 + attention 저장 (`--save_model --save_attn`)', 'exp_mil/attn')]


def timing(d):
    rows = []
    for f in sorted(glob.glob(os.path.join(d, 'log_fold*.txt'))):
        m = re.search(r'fold (\d).*시간 ([\d.]+)분\s+최대 GPU 메모리 (\d+)MiB', open(f, encoding='utf-8').read())
        if m:
            rows.append((int(m[1]), float(m[2]), int(m[3])))
    if not rows:
        return '아직 실행 안 됨'
    tot = sum(r[1] for r in rows)
    return (f'완료 fold {len(rows)}/5, 합계 {tot:.0f}분 (' + ', '.join(f'fold{k} {t:.0f}분' for k, t, _ in rows) +
            f'), 최대 GPU 메모리(PyTorch 할당) {max(r[2] for r in rows)}MiB')


L = ['# MIL 개선 근거 실험 결과', '',
     '자동 생성: `python exp_report.py` (표는 `exp_eval.py`, attention은 `exp_attn.py`). 해석·특이사항은 `exp_notes.md`.', '',
     '평가: fold k 모델 → fold k 검증 환자만 예측, 환자 단위 argmax 판정, 공식 `evaluate_model.py`의 '
     '`compute_weighted_accuracy` / `compute_f_measure`. 분할 StratifiedKFold(5, shuffle=True, random_state=2022), seed 0. '
     '값은 fold 평균 ± 표준편차(ddof=1). A→P 오탐·Unknown 정답은 5 fold 합계. '
     '기준은 기존 `mil_out/seed0` (기존 `mil_out/scores_summary.csv`의 seed0 WA 0.8177과 같은 값으로 재계산됨). '
     '검증 fold로 고른 것 없음 (60 epoch 고정 + EMA, 판정은 argmax).', '',
     '## 1. 실험별 요약 표 / 2. fold별 짝 비교', '', open('exp_mil/table.md', encoding='utf-8').read(), '',
     'p값은 fold 5개 대응표본 t검정(자유도 4) — 표본이 작아 검정력이 낮음.', '',
     '## 3. attention 분석 (실험 2)', '']
a = 'exp_mil/attn/attn_analysis.md'
if os.path.exists(a):
    L += [open(a, encoding='utf-8').read(), '',
          '그림: `exp_mil/attn/fig_attn_box.png` (가중치 분포), `exp_mil/attn/fig_attn_patients.png` (대표 환자 3명). '
          '녹음별 원자료: `exp_mil/attn/attn_all.csv`.']
else:
    L.append('아직 실행 안 됨')
L += ['', '## 4. 실험별 시간·메모리 (로그에서 자동 집계)', '']
for name, d in DIRS:
    L.append(f'- {name} → `{d}/`: {timing(d)}')
if os.path.exists('exp_notes.md'):
    L += ['', open('exp_notes.md', encoding='utf-8').read()]
open('exp_results.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n')
print('exp_results.md 갱신')
