#!/usr/bin/env python
# svdd_train.py 결과 평가 (재학습 없음, 몇 초면 끝남)
# 사용법: python svdd_eval.py svdd_out
#
# - svdd_out/fold*/patients.csv 를 있는 만큼 읽음 (fold 0만 돌렸으면 fold 0만 평가)
# - R(경계 반지름) = 그 fold 학습 환자(P/A) 점수의 q 백분위수 (q = 90, 95, 97.5, 99, 100)
#   -> 검증 환자로는 R을 고르지 않음 (검증 환자 정보가 새지 않게)
# - 판정 규칙 2가지
#   U우선: 점수 > R 이면 Unknown / 아니면 Present 녹음 하나라도 있으면 Present / 아니면 Absent
#   P우선: Present 녹음 하나라도 있으면 Present / 아니면 점수 > R 이면 Unknown / 아니면 Absent
# - 지표: Unknown 구분 AUC(R 없이), WA, Macro F1, 클래스별 F1, Present 재현율
# - 그림: svdd_score_violin.png (클래스별 점수/R95), svdd_tsne_fold{k}.png

import os, sys, glob
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from evaluate_model import compute_weighted_accuracy, compute_f_measure

CLASSES = ['Present', 'Unknown', 'Absent']
QS = [90, 95, 97.5, 99, 100]


def metrics(y, yhat):
    n = len(y)
    L = np.zeros((n, 3), bool); L[np.arange(n), y] = 1
    P = np.zeros((n, 3), bool); P[np.arange(n), yhat] = 1
    mf1, f1c = compute_f_measure(L, P)
    return {'WA': compute_weighted_accuracy(L, P, CLASSES), 'MacroF1': mf1,
            'F1_P': f1c[0], 'F1_U': f1c[1], 'F1_A': f1c[2], 'Recall_P': np.mean(yhat[y == 0] == 0)}


def predict(v, R, col, order):
    isP = v.n_rec_P.values > 0
    far = v[col].values > R
    if order == 'U우선':
        return np.where(far, 1, np.where(isP, 0, 2))
    return np.where(isP, 0, np.where(far, 1, 2))


def main(out_folder):
    files = sorted(glob.glob(os.path.join(out_folder, 'fold*', 'patients.csv')))
    if not files:
        raise SystemExit(f'{out_folder}/fold*/patients.csv 없음 -> svdd_train.py 먼저 실행')
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    folds = sorted(df.fold.unique())
    print(f'평가 fold: {folds}')

    # 1) Unknown 구분 AUC (R 없이, 점수 순위만으로)
    print('\n=== Unknown vs Present+Absent 구분 AUC (검증 환자) ===')
    for col, nm in [('score_mean', '평균 거리'), ('score_max', '최대 거리')]:
        a = [roc_auc_score(g.label == 'Unknown', g[col]) for _, g in df[df.split == 'val'].groupby('fold')]
        print(f'  {nm:8s} ' + '  '.join(f'f{k}={x:.3f}' for k, x in zip(folds, a)) + f'  | 평균 {np.mean(a):.3f}')

    # 2) R 기준별 3클래스 결과
    keys = ['WA', 'MacroF1', 'F1_P', 'F1_U', 'F1_A', 'Recall_P']
    lines, cms = [], {}
    print('\n=== R 기준별 결과 (fold 평균, 검증 환자) ===')
    print(f'{"점수":12s}{"규칙":7s}{"R":>8s}' + ''.join(f'{k:>10s}' for k in keys))
    for col in ['score_mean', 'score_max']:
        for order in ['U우선', 'P우선']:
            for q in QS:
                pf, ys, hs = [], [], []
                for k in folds:
                    t = df[(df.fold == k) & (df.split == 'train')]; v = df[(df.fold == k) & (df.split == 'val')]
                    R = np.percentile(t[col], q)
                    y = v.label.map(CLASSES.index).values; h = predict(v, R, col, order)
                    pf.append(metrics(y, h)); ys.extend(y); hs.extend(h)
                m = {kk: np.nanmean([f[kk] for f in pf]) for kk in keys}
                print(f'{col:12s}{order:7s}{"q" + str(q):>8s}' + ''.join(f'{m[kk]:10.3f}' for kk in keys))
                lines.append({'score': col, 'rule': order, 'q': q, **m})
                cm = np.zeros((3, 3), int)
                for a_, b_ in zip(ys, hs):
                    cm[a_, b_] += 1
                cms[(col, order, q)] = cm
        print()
    # 비교용: Unknown을 아예 안 내는 경우 (P/A 분류기만)
    pf = []
    for k in folds:
        v = df[(df.fold == k) & (df.split == 'val')]
        pf.append(metrics(v.label.map(CLASSES.index).values, np.where(v.n_rec_P.values > 0, 0, 2)))
    m = {kk: np.nanmean([f[kk] for f in pf]) for kk in keys}
    print(f'{"(비교) Unknown 판정 없음":27s}' + ''.join(f'{m[kk]:10.3f}' for kk in keys))
    lines.append({'score': '-', 'rule': 'Unknown없음', 'q': np.nan, **m})
    pd.DataFrame(lines).to_csv(os.path.join(out_folder, 'svdd_summary.csv'), index=False, encoding='utf-8-sig')

    best = max(lines[:-1], key=lambda r: r['WA'])
    cm = cms[(best['score'], best['rule'], best['q'])]
    print(f'\n=== 혼동행렬: WA 최고 설정 ({best["score"]}, {best["rule"]}, q{best["q"]}) 행=정답/열=예측 ===')
    print('  (주의: 이 설정은 검증 결과 보고 고른 것 -> 최종 성능 아님, 방향 확인용)')
    print(f'{"":10s}' + ''.join(f'{c:>9s}' for c in CLASSES))
    for i, c in enumerate(CLASSES):
        print(f'{c:10s}' + ''.join(f'{x:9d}' for x in cm[i]))

    # 3) 그림
    import matplotlib, logging; matplotlib.use('Agg'); logging.getLogger('matplotlib.font_manager').setLevel(logging.ERROR)
    import warnings; warnings.filterwarnings('ignore')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    v = df[df.split == 'val'].copy()
    v['rel'] = [s / np.percentile(df[(df.fold == k) & (df.split == 'train')].score_mean, 95)
                for s, k in zip(v.score_mean, v.fold)]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    data = [np.log10(v.rel[v.label == c]) for c in CLASSES]
    ax.violinplot([d for d in data if len(d)], showmedians=True)
    ax.axhline(0, color='k', ls='--', lw=1, label='R (학습 환자 95%)')
    ax.set_xticks(range(1, 4)); ax.set_xticklabels([f'{c}\n(n={len(d)})' for c, d in zip(CLASSES, data)])
    ax.set_ylabel('log10(환자 점수 / R)  — 0보다 크면 경계 밖'); ax.legend()
    ax.set_title('검증 환자 중심 거리 (클래스별)')
    plt.tight_layout(); plt.savefig(os.path.join(out_folder, 'svdd_score_violin.png'), dpi=150); plt.close()

    from sklearn.manifold import TSNE
    col = {'Present': 'tab:red', 'Unknown': 'tab:orange', 'Absent': 'tab:blue'}
    for k in folds:
        e = np.load(os.path.join(out_folder, f'fold{k}', 'val_emb.npz'))
        Z, lab = e['z'], e['label']
        E = TSNE(2, perplexity=min(30, len(Z) - 1), init='pca', random_state=0).fit_transform(Z)
        plt.figure(figsize=(6, 5))
        for c in ['Absent', 'Present', 'Unknown']:
            m = lab == c
            plt.scatter(E[m, 0], E[m, 1], s=40 if c == 'Unknown' else 20, c=col[c], alpha=0.75,
                        edgecolors='k' if c == 'Unknown' else 'none', linewidths=0.5, label=f'{c} (n={m.sum()})')
        plt.legend(); plt.xticks([]); plt.yticks([])
        plt.title(f'fold {k} 검증 환자 64차원 임베딩 t-SNE')
        plt.tight_layout(); plt.savefig(os.path.join(out_folder, f'svdd_tsne_fold{k}.png'), dpi=150); plt.close()
    print(f'\n저장: {out_folder}/svdd_summary.csv, svdd_score_violin.png, svdd_tsne_fold*.png')


if __name__ == '__main__':
    if len(sys.argv) != 2:
        raise SystemExit('사용법: python svdd_eval.py svdd_out')
    main(sys.argv[1])
