#!/usr/bin/env python
# 특징 공간 t-SNE 시각화 (재학습 없음)
# 사용법: python tsne_check.py training_data model [fold번호, 기본 0]
#
# - fold i 모델(model_best_i)로 환자별 84차원 특징을 뽑음 (unknown_check.py와 같은 방식)
# - 표준화·중심점은 fold i 학습 환자 중 Present/Absent로 계산
# - 중심 거리(dist_global)는 84차원 공간에서 계산함 (그림 위의 거리가 아님)
# - t-SNE는 fold i 검증 환자(모델이 학습 안 한 환자)만 2차원으로 줄여 그림
#     왼쪽: 클래스별 색 / 오른쪽: 84차원에서 계산한 중심 거리로 색칠
# - t-SNE는 가까운 점끼리의 관계만 보존하고, 먼 거리나 중심까지의 거리는 보존하지 않음

import os, sys, random
import numpy as np, torch
from sklearn.model_selection import StratifiedKFold
from sklearn.manifold import TSNE
from helper_code import find_patient_files, load_patient_data, load_recordings, get_murmur
from team_code import get_features_mod
from dataset import SoundDS_valPatch
from base_model import AudioClassifier
import utils

CLASSES = ['Present', 'Unknown', 'Absent']
COLORS = {'Present': 'tab:red', 'Unknown': 'tab:orange', 'Absent': 'tab:blue'}


def patient_feature(model, data, recordings, device):
    loader = torch.utils.data.DataLoader(SoundDS_valPatch(recordings, get_features_mod(data)),
                                         batch_size=1, shuffle=False)
    feats = []
    with torch.no_grad():
        for sgrams, wides in loader:
            f_rec = []
            for s, w in zip(sgrams, wides):
                x = model.ap(model.conv(s.to(device))).flatten(1)
                f_rec.append(torch.cat((x, model.wide(w.to(device))), dim=1).cpu().numpy()[0])
            feats.append(np.mean(f_rec, axis=0))
    return np.mean(feats, axis=0)


def main(data_folder, model_folder, k):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    files = find_patient_files(data_folder)
    datas = [load_patient_data(f) for f in files]
    labels = np.asarray([CLASSES.index(get_murmur(d)) for d in datas])
    pIDs = [d.split('\n')[0].split(' ')[0] for d in datas]
    tr_idx, va_idx = list(StratifiedKFold(5, shuffle=True, random_state=2022).split(pIDs, labels))[k]

    model = utils.load_checkpoint(os.path.join(model_folder, f'model_best_{k}.pth.tar'), AudioClassifier().to(device))
    model.eval()
    ref = [j for j in tr_idx if labels[j] != 1]
    print(f'Fold {k}: 특징 추출 중 (기준용 학습 환자 {len(ref)}명 + 검증 환자 {len(va_idx)}명)...', flush=True)
    F = {j: patient_feature(model, datas[j], load_recordings(data_folder, datas[j]), device)
         for j in list(ref) + list(va_idx)}

    Xr = np.stack([F[j] for j in ref])
    mu, sd = Xr.mean(0), Xr.std(0) + 1e-6
    c = ((Xr - mu) / sd).mean(0)
    Z = np.stack([(F[j] - mu) / sd for j in va_idx])
    dist = np.linalg.norm(Z - c, axis=1)                     # 84차원에서의 중심 거리
    y = np.asarray([CLASSES[labels[j]] for j in va_idx])

    E = TSNE(n_components=2, perplexity=min(30, len(Z) - 1), init='pca', random_state=0).fit_transform(Z)

    with open(f'tsne_fold{k}.csv', 'w', encoding='utf-8') as f:
        f.write('patient_id,label,tsne_x,tsne_y,dist_global\n')
        for j, (ex, ey), d, lab in zip(va_idx, E, dist, y):
            f.write(f'{pIDs[j]},{lab},{ex:.4f},{ey:.4f},{d:.4f}\n')

    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.family'] = ['Malgun Gothic', 'AppleGothic', 'NanumGothic', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.5))
    for cl in ['Absent', 'Present', 'Unknown']:
        m = y == cl
        ax[0].scatter(E[m, 0], E[m, 1], s=22 if cl != 'Unknown' else 40, alpha=0.75,
                      c=COLORS[cl], label=f'{cl} (n={m.sum()})',
                      edgecolors='k' if cl == 'Unknown' else 'none', linewidths=0.5)
    ax[0].set_title(f'클래스별 (fold {k} 검증 환자)'); ax[0].legend()
    sc = ax[1].scatter(E[:, 0], E[:, 1], c=dist, cmap='viridis', s=22, alpha=0.85)
    mu_ = y == 'Unknown'
    ax[1].scatter(E[mu_, 0], E[mu_, 1], s=60, facecolors='none', edgecolors='tab:orange', linewidths=1.5, label='Unknown')
    fig.colorbar(sc, ax=ax[1], label='84차원 공간에서의 중심 거리')
    ax[1].set_title('색 = 중심 거리 (주황 테두리 = Unknown)'); ax[1].legend()
    for a in ax:
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle('t-SNE: 가까운 점끼리의 관계만 보존 (그림 위 거리 ≠ 실제 중심 거리)', fontsize=10)
    plt.tight_layout(); plt.savefig(f'tsne_fold{k}.png', dpi=150)

    print('\n클래스별 중심 거리 중간값 (84차원):')
    for cl in CLASSES:
        print(f'  {cl:8s} {np.median(dist[y == cl]):.2f}  (n={np.sum(y == cl)})')
    print(f'\n저장: tsne_fold{k}.png, tsne_fold{k}.csv')


if __name__ == '__main__':
    if len(sys.argv) not in (3, 4):
        raise SystemExit('사용법: python tsne_check.py training_data model [fold번호]')
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) == 4 else 0)
