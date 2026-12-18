#!/usr/bin/env python
# mil_train.py OOF 결과 평가.  python mil_eval.py mil_out/seed0 [mil_out/seed1 ...]   (여러 개면 확률 평균 앙상블)
#
# 판정 규칙: pP >= tP 이면 Present / 아니면 pU >= tU 이면 Unknown / 아니면 Absent
#   (tP, tU)는 평가하는 fold를 뺀 나머지 4 fold의 OOF로만 정함 -> 검증 fold 정보가 새지 않음
import sys, glob, os, numpy as np
from sklearn.metrics import roc_auc_score
from evaluate_model import compute_weighted_accuracy, compute_f_measure

CLASSES = ['Present', 'Unknown', 'Absent']
GRID = np.linspace(0.02, 0.98, 49)


def onehot(v):
    m = np.zeros((len(v), 3), bool); m[np.arange(len(v)), v] = 1; return m


W = np.array([5.0, 3.0, 1.0])


def wa(y, h):
    # 대회 murmur 가중 정확도와 같은 값 (정답 클래스별 가중치 5/3/1) — 그리드 탐색용 빠른 버전
    return np.sum(W[y] * (y == h)) / np.sum(W[y])


def rule(P, tP, tU):
    return np.where(P[:, 0] >= tP, 0, np.where(P[:, 1] >= tU, 1, 2))


def fit(P, y):
    best = (-1, 0.5, 0.5)
    for tP in GRID:
        for tU in GRID:
            s = wa(y, rule(P, tP, tU))
            if s > best[0]:
                best = (s, tP, tU)
    return best


def load(dirs):
    out = {}
    for d in dirs:
        for f in sorted(glob.glob(os.path.join(d, 'oof_fold*.npz'))):
            k = int(f[-5]); z = np.load(f)
            if k in out:
                out[k]['prob'].append(z['prob'])
            else:
                out[k] = {'y': z['y'], 'prob': [z['prob']]}
    return {k: (v['y'], np.mean(v['prob'], 0), len(v['prob'])) for k, v in sorted(out.items())}


def main(dirs):
    F = load(dirs)
    print(f'fold: {list(F)}  (fold별 모델 수 {[v[2] for v in F.values()]})')
    rows = []
    for k, (y, P, _) in F.items():
        others = [kk for kk in F if kk != k]
        if others:
            Po = np.concatenate([F[kk][1] for kk in others]); yo = np.concatenate([F[kk][0] for kk in others])
            _, tP, tU = fit(Po, yo)
        else:
            tP, tU = 0.5, 0.5
        h = rule(P, tP, tU)
        mf1, f1c = compute_f_measure(onehot(y), onehot(h))
        auc = [roc_auc_score(y == c, P[:, c]) for c in range(3)]
        rows.append([wa(y, h), mf1, *f1c, wa(y, P.argmax(1)), *auc, tP, tU])
        print(f' fold {k}: WA {rows[-1][0]:.3f}  MacroF1 {mf1:.3f}  F1(P/U/A) {f1c[0]:.2f}/{f1c[1]:.2f}/{f1c[2]:.2f}'
              f'  | argmax WA {rows[-1][5]:.3f} | AUC(P/U/A) {auc[0]:.3f}/{auc[1]:.3f}/{auc[2]:.3f}  t=({tP:.2f},{tU:.2f})')
    r = np.mean(rows, 0)
    print(f'\n평균: WA {r[0]:.3f}  MacroF1 {r[1]:.3f}  F1(P/U/A) {r[2]:.3f}/{r[3]:.3f}/{r[4]:.3f}  '
          f'argmax WA {r[5]:.3f}  AUC(P/U/A) {r[6]:.3f}/{r[7]:.3f}/{r[8]:.3f}')
    y = np.concatenate([v[0] for v in F.values()])
    h = np.concatenate([rule(v[1], rows[i][9], rows[i][10]) for i, v in enumerate(F.values())])
    cm = np.zeros((3, 3), int)
    for a, b in zip(y, h):
        cm[a, b] += 1
    print('\n혼동행렬 (행=정답, 열=예측)\n' + f'{"":9s}' + ''.join(f'{c:>9s}' for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f'{c:9s}' + ''.join(f'{x:9d}' for x in cm[i]))

    # argmax 기준 fold별 지표 (기본 판정 방식)
    am = []
    for k, (y, P, _) in F.items():
        h = P.argmax(1); mf1, f1c = compute_f_measure(onehot(y), onehot(h))
        am.append([wa(y, h), mf1, *f1c, *[np.mean(h[y == c] == c) for c in range(3)]])
    cma = np.zeros((3, 3), int)
    for y, P, _ in F.values():
        for a, b in zip(y, P.argmax(1)):
            cma[a, b] += 1
    cols = ['WA_threshold', 'MacroF1_threshold', 'F1_P_threshold', 'F1_U_threshold', 'F1_A_threshold',
            'WA_argmax', 'AUC_P', 'AUC_U', 'AUC_A', 'tP', 'tU',
            'WA', 'MacroF1', 'F1_P', 'F1_U', 'F1_A', 'Recall_P', 'Recall_U', 'Recall_A']
    tab = [dict(zip(cols, r + a)) for r, a in zip(rows, am)]
    for t, k in zip(tab, F):
        t['fold'] = k
    return tab, cma


def save(tabs, path):
    # tabs: {이름: (fold별 지표, 혼동행렬)} -> fold별 CSV + 요약 CSV + 혼동행렬 텍스트
    import pandas as pd
    allrows, summ = [], []
    for name, (tab, cm) in tabs.items():
        for t in tab:
            allrows.append({'model': name, **t})
        d = pd.DataFrame(tab).drop(columns='fold')
        summ.append({'model': name, **d.mean().round(4).to_dict(),
                     'n_correct_P': cm[0, 0], 'n_correct_U': cm[1, 1], 'n_correct_A': cm[2, 2]})
    first = ['model', 'WA', 'MacroF1', 'F1_P', 'F1_U', 'F1_A', 'Recall_P', 'Recall_U', 'Recall_A', 'AUC_P', 'AUC_U', 'AUC_A']
    s = pd.DataFrame(summ); s = s[first + [c for c in s.columns if c not in first]]
    s.to_csv(path + '_summary.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(allrows).round(4).to_csv(path + '_per_fold.csv', index=False, encoding='utf-8-sig')
    with open(path + '_confusion.txt', 'w', encoding='utf-8') as f:
        f.write('argmax 판정, 5-fold 검증 환자 합계 (행=정답, 열=예측)\n')
        for name, (_, cm) in tabs.items():
            f.write(f'\n[{name}]\n{"":9s}' + ''.join(f'{c:>9s}' for c in CLASSES) + '\n')
            for i, c in enumerate(CLASSES):
                f.write(f'{c:9s}' + ''.join(f'{x:9d}' for x in cm[i]) + '\n')
    print(f'\n저장: {path}_summary.csv, {path}_per_fold.csv, {path}_confusion.txt')


if __name__ == '__main__':
    # python mil_eval.py dir1 [dir2 ...] [-o 저장경로접두어]
    args = sys.argv[1:]
    o = None
    if '-o' in args:
        i = args.index('-o'); o = args[i + 1]; args = args[:i] + args[i + 2:]
    r = main(args)
    if o:
        save({'+'.join(os.path.basename(d) for d in args): r}, o)
