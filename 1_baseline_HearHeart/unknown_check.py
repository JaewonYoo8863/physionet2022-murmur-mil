#!/usr/bin/env python
# Deep SVDD 적용 가능성 사전 확인 (재학습 없음)
# 사용법: python unknown_check.py training_data model
#
# 질문: 학습된 베이스라인 모델의 특징 공간에서 Unknown 환자가 Present/Absent보다
#       "바깥(중심에서 먼 곳)"에 있는가?  -> 그렇다면 Deep SVDD(거리 기반 이상탐지)가 유망
#
# 방법 (fold별, 학습에 안 쓴 검증 환자로만 평가):
#   1) model_best_i 에서 분류층 직전 84차원 특징(CNN 64 + 부가특징 20)을 추출
#      녹음 -> patch 평균, 환자 -> 전체 녹음 평균 (run_model과 같은 입력)
#   2) fold i 학습 환자 중 Present/Absent로 표준화 + 중심 계산
#   3) 검증 환자마다 이상 점수 3가지 계산
#      - dist_global : P+A 전체 중심까지 거리 (Deep SVDD와 같은 형태)
#      - dist_class  : Present 중심 / Absent 중심 중 가까운 쪽까지 거리
#      - msp         : 1 - max softmax 확률 (분류기 불확실도, 비교용 기준)
#   4) "Unknown vs Present+Absent" 구분 AUROC 계산
#      0.5 = 구분 못함 / 0.7 이상 = 해볼 만함 / 0.8 이상 = 유망

import os, sys, random
import numpy as np, torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from helper_code import find_patient_files, load_patient_data, load_recordings, get_murmur
from team_code import get_features_mod
from dataset import SoundDS_valPatch
from base_model import AudioClassifier
import utils

CLASSES = ['Present', 'Unknown', 'Absent']


def patient_feature(model, data, recordings, device):
    ds = SoundDS_valPatch(recordings, get_features_mod(data))
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)
    feats, probs = [], []
    with torch.no_grad():
        for sgrams, wides in loader:
            f_rec, p_rec = [], []
            for s, w in zip(sgrams, wides):
                x = model.ap(model.conv(s.to(device))).flatten(1)
                f = torch.cat((x, model.wide(w.to(device))), dim=1)      # 84차원
                f_rec.append(f.cpu().numpy()[0])
                p_rec.append(torch.softmax(model.lin(f), dim=1).cpu().numpy()[0])
            feats.append(np.mean(f_rec, axis=0)); probs.append(np.mean(p_rec, axis=0))
    return np.mean(feats, axis=0), np.mean(probs, axis=0)


def main(data_folder, model_folder):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    files = find_patient_files(data_folder)
    datas = [load_patient_data(f) for f in files]
    labels = np.asarray([CLASSES.index(get_murmur(d)) for d in datas])
    pIDs = [d.split('\n')[0].split(' ')[0] for d in datas]

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2022)
    res, rows, plot_data = [], [], None
    for i, (tr_idx, va_idx) in enumerate(kf.split(pIDs, labels)):
        print(f'Fold {i}: 특징 추출 중 (학습 {len(tr_idx)}명 + 검증 {len(va_idx)}명)...', flush=True)
        model = utils.load_checkpoint(os.path.join(model_folder, f'model_best_{i}.pth.tar'),
                                      AudioClassifier().to(device))
        model.eval()
        F, P = {}, {}
        for j in np.concatenate([tr_idx, va_idx]):
            F[j], P[j] = patient_feature(model, datas[j], load_recordings(data_folder, datas[j]), device)

        # 학습 환자 중 Present/Absent 로 기준 공간 만들기
        ref = [j for j in tr_idx if labels[j] != 1]
        Xr = np.stack([F[j] for j in ref])
        mu, sd = Xr.mean(0), Xr.std(0) + 1e-6
        z = lambda v: (v - mu) / sd
        c_all = z(Xr).mean(0)
        c_p = np.mean([z(F[j]) for j in ref if labels[j] == 0], axis=0)
        c_a = np.mean([z(F[j]) for j in ref if labels[j] == 2], axis=0)

        y_unk, s_g, s_c, s_m = [], [], [], []
        for j in va_idx:
            v = z(F[j])
            dg = np.linalg.norm(v - c_all)
            dc = min(np.linalg.norm(v - c_p), np.linalg.norm(v - c_a))
            msp = 1 - P[j].max()
            y_unk.append(int(labels[j] == 1)); s_g.append(dg); s_c.append(dc); s_m.append(msp)
            rows.append((i, pIDs[j], CLASSES[labels[j]], dg, dc, msp))
        y_unk = np.asarray(y_unk)
        a = [roc_auc_score(y_unk, s) for s in (s_g, s_c, s_m)]
        res.append(a)
        print(f'  AUROC(Unknown 구분)  dist_global={a[0]:.3f}  dist_class={a[1]:.3f}  msp={a[2]:.3f}')

        if i == 0:
            plot_data = (np.stack([z(F[j]) for j in va_idx]), labels[va_idx])

    res = np.asarray(res)
    print('\n=== 5-fold 평균 ± SD : Unknown vs Present+Absent 구분 AUROC ===')
    for k, nm in enumerate(['dist_global (Deep SVDD 형태)', 'dist_class (클래스 중심 거리)', 'msp (분류기 불확실도)']):
        print(f'{nm:32s} {res[:, k].mean():.3f} ± {res[:, k].std():.3f}')

    rows_np = np.asarray([(r[2], r[3], r[4], r[5]) for r in rows], dtype=object)
    print(f'\n=== 클래스별 점수 중앙값 (검증 환자 {len(rows)}명) ===')
    print(f'{"":10s}{"dist_global":>13s}{"dist_class":>12s}{"msp":>8s}')
    for c in CLASSES:
        m = rows_np[rows_np[:, 0] == c]
        print(f'{c:10s}{np.median(m[:, 1].astype(float)):13.2f}{np.median(m[:, 2].astype(float)):12.2f}'
              f'{np.median(m[:, 3].astype(float)):8.3f}')

    with open('unknown_check.csv', 'w', encoding='utf-8') as f:
        f.write('fold,patient_id,label,dist_global,dist_class,msp\n')
        for r in rows:
            f.write(f'{r[0]},{r[1]},{r[2]},{r[3]:.4f},{r[4]:.4f},{r[5]:.4f}\n')
    print('\n저장: unknown_check.csv')

    try:
        import matplotlib; matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from sklearn.decomposition import PCA
        X, y = plot_data
        Z = PCA(n_components=2).fit_transform(X)
        plt.figure(figsize=(6, 5))
        for k, (c, col) in enumerate(zip(CLASSES, ['tab:red', 'tab:orange', 'tab:blue'])):
            plt.scatter(Z[y == k, 0], Z[y == k, 1], s=14, alpha=0.7, label=f'{c} (n={np.sum(y == k)})', c=col)
        plt.legend(); plt.title('Fold 0 validation patients - feature space (PCA)')
        plt.xlabel('PC1'); plt.ylabel('PC2'); plt.tight_layout()
        plt.savefig('unknown_check_pca.png', dpi=150)
        print('저장: unknown_check_pca.png (fold 0 특징 공간 2D 시각화)')
    except ImportError:
        print('matplotlib 없음 -> 그림 생략 (pip install matplotlib 후 다시 실행하면 그림도 저장됨)')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('사용법: python unknown_check.py training_data model')
    main(sys.argv[1], sys.argv[2])
