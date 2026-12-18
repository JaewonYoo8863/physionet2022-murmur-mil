#!/usr/bin/env python
# 실험 결과 평가 (대회 방식): fold k 모델의 fold k 검증 환자 확률 -> argmax로 환자 판정 -> 공식 채점 함수
#   python exp_eval.py                 # 기준(mil_out/seed0) + exp_mil/* 중 5 fold가 다 있는 것
# 출력: exp_mil/scores_per_fold.csv, exp_mil/scores_summary.csv, exp_mil/scores_confusion.txt, exp_mil/table.md
import os, glob, numpy as np, pandas as pd
from scipy.stats import ttest_rel
from evaluate_model import compute_weighted_accuracy, compute_f_measure

CLASSES = ['Present', 'Unknown', 'Absent']
BASE = ('기준 (mil_out/seed0)', 'mil_out/seed0')
EXPS = [('1-1 구간 보조학습 제거', 'exp_mil/no_seg'), ('1-2 키·몸무게 제거', 'exp_mil/no_hw'),
        ('1-3 잡음 증강 추가', 'exp_mil/noise_aug'), ('2 재학습 (attention용)', 'exp_mil/attn')]


def onehot(v):
    m = np.zeros((len(v), 3), bool); m[np.arange(len(v)), v] = 1; return m


def fold_metrics(y, h):
    wa = compute_weighted_accuracy(onehot(y), onehot(h), CLASSES)
    mf1, f1 = compute_f_measure(onehot(y), onehot(h))
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, h):
        cm[a, b] += 1                                     # 행=정답, 열=예측
    return {'WA': wa, 'MacroF1': mf1, 'F1_P': f1[0], 'F1_U': f1[1], 'F1_A': f1[2],
            'Recall_P': cm[0, 0] / cm[0].sum(), 'A_to_P': cm[2, 0], 'U_correct': cm[1, 1], 'n': len(y)}, cm


def load(d):
    fs = sorted(glob.glob(os.path.join(d, 'oof_fold*.npz')))
    if len(fs) < 5:
        return None
    rows, cms = [], []
    for f in fs:
        z = np.load(f); k = int(f[-5])
        r, cm = fold_metrics(z['y'], z['prob'].argmax(1)); r['fold'] = k
        rows.append(r); cms.append(cm)
    return pd.DataFrame(rows), sum(cms)


def main():
    res = {}
    for name, d in [BASE] + EXPS:
        r = load(d)
        if r is not None:
            res[name] = r
    per, summ = [], []
    base_df = res[BASE[0]][0]
    for name, (df, cm) in res.items():
        per += [{'model': name, **row} for row in df.to_dict('records')]
        s = {'model': name}
        for c in ['WA', 'MacroF1', 'F1_P', 'F1_U', 'F1_A', 'Recall_P']:
            s[c + '_mean'], s[c + '_std'] = df[c].mean(), df[c].std(ddof=1)
        s['A_to_P_total'], s['U_correct_total'] = int(df['A_to_P'].sum()), int(df['U_correct'].sum())
        s['WA_folds'] = ' / '.join(f'{v:.3f}' for v in df['WA'])
        if name != BASE[0]:
            for c in ['WA', 'MacroF1']:
                diff = df[c].values - base_df[c].values
                s[c + '_up_folds'] = int((diff > 0).sum())
                s[c + '_diff_mean'] = diff.mean()
                s[c + '_p'] = ttest_rel(df[c].values, base_df[c].values).pvalue
        summ.append(s)
    os.makedirs('exp_mil', exist_ok=True)
    pd.DataFrame(per).round(4).to_csv('exp_mil/scores_per_fold.csv', index=False, encoding='utf-8-sig')
    S = pd.DataFrame(summ); S.round(4).to_csv('exp_mil/scores_summary.csv', index=False, encoding='utf-8-sig')
    with open('exp_mil/scores_confusion.txt', 'w', encoding='utf-8') as f:
        f.write('argmax 판정, 5-fold 검증 환자 합계 (행=정답, 열=예측)\n')
        for name, (_, cm) in res.items():
            f.write(f'\n[{name}]\n{"":9s}' + ''.join(f'{c:>9s}' for c in CLASSES) + '\n')
            for i, c in enumerate(CLASSES):
                f.write(f'{c:9s}' + ''.join(f'{x:9d}' for x in cm[i]) + '\n')
    # 마크다운 표
    L = ['| 실험 | WA | Macro F1 | F1 P | F1 U | F1 A | Present 재현율 | A→P 오탐 | Unknown 정답 | fold별 WA |',
         '|---|---|---|---|---|---|---|---|---|---|']
    pm = lambda s, c: f"{s[c + '_mean']:.3f} ± {s[c + '_std']:.3f}"
    for s in summ:
        L.append(f"| {s['model']} | {pm(s, 'WA')} | {pm(s, 'MacroF1')} | {pm(s, 'F1_P')} | {pm(s, 'F1_U')} | "
                 f"{pm(s, 'F1_A')} | {pm(s, 'Recall_P')} | {s['A_to_P_total']} | {s['U_correct_total']} | {s['WA_folds']} |")
    L += ['', '| 실험 | ΔWA (평균) | WA 오른 fold | p (WA) | ΔMacro F1 (평균) | Macro F1 오른 fold | p (Macro F1) |',
          '|---|---|---|---|---|---|---|']
    for s in summ[1:]:
        L.append(f"| {s['model']} | {s['WA_diff_mean']:+.4f} | {s['WA_up_folds']}/5 | {s['WA_p']:.3f} | "
                 f"{s['MacroF1_diff_mean']:+.4f} | {s['MacroF1_up_folds']}/5 | {s['MacroF1_p']:.3f} |")
    L += ['', '혼동행렬 (5 fold 합계, argmax, 행=정답 / 열=예측 P·U·A)', '']
    for name, (_, cm) in res.items():
        L.append(f"- {name}: P [{' '.join(map(str, cm[0]))}], U [{' '.join(map(str, cm[1]))}], A [{' '.join(map(str, cm[2]))}]")
    L += ['', 'fold별 상세는 `exp_mil/scores_per_fold.csv`']
    open('exp_mil/table.md', 'w', encoding='utf-8').write('\n'.join(L))
    print('\n'.join(L))


if __name__ == '__main__':
    main()
