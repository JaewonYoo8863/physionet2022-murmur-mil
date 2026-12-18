#!/usr/bin/env python
# 실험 2: 환자 attention이 심잡음 위치 녹음을 보는지 분석.  python exp_attn.py exp_mil/attn
# 입력: <dir>/attn_fold*.csv (mil_train_exp.py --save_attn)  출력: <dir>/attn_analysis.md, 그림 2개, attn_all.csv
import sys, os, glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['font.family'] = 'Malgun Gothic'; plt.rcParams['axes.unicode_minus'] = False
C_MUR, C_NON, INK, MUTED = '#eb6834', '#2a78d6', '#0b0b0b', '#52514e'


def analyse(g):
    # g: 분석 대상 환자들의 녹음 행
    top1, expect, wm, wn, diff, wm_rel, wn_rel = [], [], [], [], [], [], []
    for _, p in g.groupby('pid'):
        n, k = len(p), p['murmur_loc'].sum()
        top1.append(bool(p.loc[p['weight'].idxmax(), 'murmur_loc'])); expect.append(k / n)
        a, b = p.loc[p['murmur_loc'], 'weight'].mean(), p.loc[~p['murmur_loc'], 'weight'].mean()
        wm.append(a); wn.append(b); diff.append(a - b); wm_rel.append(a * n); wn_rel.append(b * n)
    diff = np.array(diff)
    pw = wilcoxon(diff).pvalue if len(diff) >= 5 and np.any(diff != 0) else float('nan')
    return {'환자 수': len(top1), '최고 가중치 녹음이 심잡음 위치인 비율': np.mean(top1),
            '무작위 기대값 (평균 k/n)': np.mean(expect),
            '심잡음 위치 녹음 평균 가중치': np.mean(wm), '비위치 녹음 평균 가중치': np.mean(wn),
            '심잡음 위치 평균 (균등=1 기준, w×n)': np.mean(wm_rel), '비위치 평균 (균등=1 기준, w×n)': np.mean(wn_rel),
            '환자별 차이(위치-비위치) 평균': diff.mean(), '차이>0 환자 비율': np.mean(diff > 0),
            'Wilcoxon p (환자별 차이)': pw}


def main(d):
    df = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(d, 'attn_fold*.csv')))])
    df['murmur_loc'] = df['murmur_loc'].astype(bool)
    df.to_csv(os.path.join(d, 'attn_all.csv'), index=False, encoding='utf-8-sig')
    pres = df[df['label'] == 'Present']
    k = pres.groupby('pid')['murmur_loc'].agg(['sum', 'size'])
    partial = k[(k['sum'] > 0) & (k['sum'] < k['size'])].index
    g = pres[pres['pid'].isin(partial)].copy()
    n_all, n_none, n_full = k.shape[0], int((k['sum'] == 0).sum()), int((k['sum'] == k['size']).sum())
    res = {'전체 (부분 위치 Present)': analyse(g),
           'Present 맞힘': analyse(g[g['pred'] == 'Present']),
           'Present 놓침': analyse(g[g['pred'] != 'Present'])}
    T = pd.DataFrame(res)
    L = [f'Present 환자 {n_all}명 중 분석 대상(심잡음이 일부 위치에서만) {len(partial)}명 '
         f'(모든 녹음 위치가 심잡음 위치 {n_full}명, 녹음 위치와 Murmur locations가 겹치지 않음 {n_none}명 제외)', '',
         '| 항목 | ' + ' | '.join(T.columns) + ' |', '|---|' + '---|' * len(T.columns)]
    for idx, row in T.iterrows():
        L.append(f'| {idx} | ' + ' | '.join(f'{v:.0f}' if idx == '환자 수' else f'{v:.3f}' for v in row) + ' |')
    open(os.path.join(d, 'attn_analysis.md'), 'w', encoding='utf-8').write('\n'.join(L))
    print('\n'.join(L))

    # 그림 1: 가중치 분포 (원래 가중치 / 균등 대비 w×n)
    g['n'] = g.groupby('pid')['weight'].transform('size'); g['rel'] = g['weight'] * g['n']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, col, yl in [(axes[0], 'weight', 'attention 가중치 (softmax, 환자별 합 1)'),
                        (axes[1], 'rel', '가중치 × 녹음 수 (균등 = 1)')]:
        data = [g.loc[g['murmur_loc'], col], g.loc[~g['murmur_loc'], col]]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=False, medianprops={'color': INK})
        for patch, c in zip(bp['boxes'], [C_MUR, C_NON]):
            patch.set_facecolor(c); patch.set_alpha(0.35); patch.set_edgecolor(c)
        rng = np.random.default_rng(0)
        for i, (vals, c) in enumerate(zip(data, [C_MUR, C_NON])):
            ax.scatter(i + 1 + rng.uniform(-0.15, 0.15, len(vals)), vals, s=10, color=c, alpha=0.6, lw=0)
        ax.set_xticks([1, 2]); ax.set_xticklabels([f'심잡음 위치 녹음\n(n={len(data[0])})', f'비위치 녹음\n(n={len(data[1])})'])
        ax.set_ylabel(yl, color=MUTED); ax.grid(axis='y', color='#e5e4e0', lw=0.8); ax.set_axisbelow(True)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
        if col == 'rel':
            ax.axhline(1, color=MUTED, ls='--', lw=1)
    fig.suptitle(f'심잡음이 일부 위치에서만 들리는 Present 환자 {len(partial)}명: 녹음별 attention 가중치', fontsize=12)
    fig.tight_layout(); fig.savefig(os.path.join(d, 'fig_attn_box.png'), dpi=150); plt.close(fig)

    # 그림 2: 대표 환자 3명 (선정 규칙: 녹음 4개 이상인 대상 환자 중
    #   (a) Present 맞힘 + 최고 가중치가 심잡음 위치, pP 최댓값  (b) Present 맞힘 + 최고 가중치가 비위치, pP 최댓값
    #   (c) Present 놓침, pP 최솟값)  -- 해당 경우가 없으면 건너뜀
    info = []
    for pid, p in g.groupby('pid'):
        info.append({'pid': pid, 'n': len(p), 'hit': bool(p.loc[p['weight'].idxmax(), 'murmur_loc']),
                     'ok': p['pred'].iloc[0] == 'Present', 'pP': p['pP'].iloc[0]})
    I = pd.DataFrame(info); I = I[I['n'] >= 4]
    picks = []
    for cond, asc, title in [((I['ok']) & (I['hit']), False, 'Present 맞힘, 최고 가중치 = 심잡음 위치'),
                             ((I['ok']) & (~I['hit']), False, 'Present 맞힘, 최고 가중치 = 비위치'),
                             (~I['ok'], True, 'Present 놓침')]:
        s = I[cond].sort_values('pP', ascending=asc)
        if len(s):
            picks.append((s.iloc[0]['pid'], title))
    fig, axes = plt.subplots(1, len(picks), figsize=(4.2 * len(picks), 3.8), squeeze=False)
    for ax, (pid, title) in zip(axes[0], picks):
        p = g[g['pid'] == pid].reset_index(drop=True)
        cols = [C_MUR if m else C_NON for m in p['murmur_loc']]
        ax.bar(range(len(p)), p['weight'], color=cols, width=0.6, edgecolor='white', lw=2)
        ax.axhline(1 / len(p), color=MUTED, ls='--', lw=1)
        for i, w in enumerate(p['weight']):
            ax.text(i, w, f'{w:.2f}', ha='center', va='bottom', fontsize=8, color=INK)
        ax.set_xticks(range(len(p))); ax.set_xticklabels(p['loc'])
        ax.set_title(f'환자 {pid} ({title})\n예측 {p["pred"][0]}, p(Present)={p["pP"][0]:.2f}', fontsize=9)
        ax.set_ylim(0, max(p['weight']) * 1.2); ax.set_ylabel('attention 가중치', color=MUTED)
        for s in ['top', 'right']:
            ax.spines[s].set_visible(False)
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    fig.legend(handles=[Patch(color=C_MUR, label='심잡음 위치 녹음'), Patch(color=C_NON, label='비위치 녹음'),
                        Line2D([], [], color=MUTED, ls='--', label='균등 가중치 1/n')],
               loc='lower center', ncol=3, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1)); fig.savefig(os.path.join(d, 'fig_attn_patients.png'), dpi=150); plt.close(fig)
    print('대표 환자:', picks)


if __name__ == '__main__':
    main(sys.argv[1])
