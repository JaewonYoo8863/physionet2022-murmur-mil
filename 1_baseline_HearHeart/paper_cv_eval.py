#!/usr/bin/env python
# HearHeart 논문(Lu et al., CinC 2022) Table과 같은 방식의 5-fold CV 결과 재계산
# 사용법: python paper_cv_eval.py training_data model
# - 학습 때와 같은 검증셋(team_code.train_challenge_model의 df_val)과
#   같은 검증 함수(validate.evaluate_patch)를 model_best_i에 다시 적용
# - 새로 만든 계산은 없음: 분할/데이터셋/검증/채점 모두 원본 코드 그대로 호출

import sys
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.model_selection import StratifiedKFold
from helper_code import find_patient_files, load_patient_data, get_murmur
from team_code import get_corr_recordings, get_features_mod
from dataset import SoundDS_Patch
from base_model import AudioClassifier
import utils, validate

data_folder, model_folder = sys.argv[1], sys.argv[2]
classes = ['Present', 'Unknown', 'Absent']
device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(0); np.random.seed(0)
import random; random.seed(0)

# --- team_code.train_challenge_model 의 데이터 구성 부분과 동일 ---
pIDs, labels, rec_tr, lab_tr, pid_tr, wide_tr = [], [], [], [], [], []
for f in find_patient_files(data_folder):
    d = load_patient_data(f)
    label = get_murmur(d)
    recs = get_corr_recordings(d, label)
    labels.append(classes.index(label))
    pID = d.split('\n')[0].split(' ')[0]
    pIDs.append(pID)
    w = get_features_mod(d)
    for r in recs:
        rec_tr.append(r); lab_tr.append(labels[-1]); pid_tr.append(pID); wide_tr.append(w)
df = pd.DataFrame({'pID': pid_tr, 'relative_path': rec_tr, 'label': lab_tr})
df_wide = pd.DataFrame(wide_tr)
loss_fn = nn.CrossEntropyLoss(weight=torch.FloatTensor([5, 3, 1]).to(device))

rows = []
kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2022)
for i, (_, val_idx) in enumerate(kf.split(pIDs, labels)):
    pID_val = np.asarray(pIDs)[val_idx]
    df_val = df.loc[df['pID'].isin(pID_val), df.columns]
    df_wide_val = df_wide.loc[df['pID'].isin(pID_val), df_wide.columns]
    loader = torch.utils.data.DataLoader(SoundDS_Patch(df_val, data_path=data_folder, df_wide=df_wide_val),
                                         batch_size=1, shuffle=False)
    model = utils.load_checkpoint(f'{model_folder}/model_best_{i}.pth.tar', AudioClassifier().to(device))
    _, _, score, _, _, _ = validate.evaluate_patch(model, device, loader, loss_fn)
    # score = (classes, auroc, auprc, auroc_cls, auprc_cls, f1, f1_cls, acc, acc_cls, weighted_acc)
    f1c, accc, wa = score[6], score[8], score[9]
    rows.append([i + 1, f1c[0], accc[0], f1c[1], accc[1], f1c[2], accc[2], wa])

t = pd.DataFrame(rows, columns=['Fold', 'Present_F1', 'Present_Acc', 'Unknown_F1', 'Unknown_Acc',
                                'Absent_F1', 'Absent_Acc', 'Murmur_score'])
mean, std = t.iloc[:, 1:].mean(), t.iloc[:, 1:].std(ddof=0)
print(t.round(3).to_string(index=False))
print('Mean±SD ' + '  '.join(f'{c}={mean[c]:.3f}±{std[c]:.3f}' for c in t.columns[1:]))
t.to_csv('paper_cv_table.csv', index=False)
print('저장: paper_cv_table.csv')
