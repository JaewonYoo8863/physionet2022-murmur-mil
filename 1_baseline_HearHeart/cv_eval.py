#!/usr/bin/env python
# 5-fold CV 환자 단위 평가 (HearHeart 베이스라인)
# 사용법: python cv_eval.py training_data model
# - train_model.py와 동일한 fold 분할(StratifiedKFold, random_state=2022)을 재현
# - fold i 모델(model_best_i)로 fold i 검증 환자만 예측 -> 학습에 안 쓴 환자만 평가
# - 환자 판정 규칙은 team_code.run_challenge_model과 동일
#   (녹음 중 하나라도 Present -> Present / 전부 Absent -> Absent / 나머지 Unknown)

import os, sys, random
import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold

from helper_code import find_patient_files, load_patient_data, load_recordings, get_murmur
from team_code import get_features_mod
from dataset import SoundDS_valPatch
from base_model import AudioClassifier
import utils
from evaluate_model import compute_weighted_accuracy, compute_f_measure, compute_auc

CLASSES = ['Present', 'Unknown', 'Absent']


def predict_patient(model, data, recordings, device):
    ds = SoundDS_valPatch(recordings, get_features_mod(data))
    loader = torch.utils.data.DataLoader(ds, batch_size=1, shuffle=False)
    pred_all, prob_all = [], []
    with torch.no_grad():
        for sgrams, wides in loader:
            prob = []
            for s, w in zip(sgrams, wides):
                out = model(s.to(device), w.to(device))
                prob.extend(torch.softmax(out, dim=1).cpu().numpy())
            p = np.mean(np.asarray(prob), axis=0)
            prob_all.append(p)
            pred_all.append(int(np.argmax(p)))
    prob_all, pred_all = np.asarray(prob_all), np.asarray(pred_all)
    if np.all(pred_all == 2):
        return 2, prob_all.mean(axis=0)
    if np.any(pred_all == 0):
        return 0, prob_all[pred_all == 0].mean(axis=0)
    return 1, prob_all.mean(axis=0)


def scores(y_true, y_pred, y_prob):
    n = len(y_true)
    L = np.zeros((n, 3), dtype=bool); L[np.arange(n), y_true] = 1
    P = np.zeros((n, 3), dtype=bool); P[np.arange(n), y_pred] = 1
    wa = compute_weighted_accuracy(L, P, CLASSES)
    f_macro, f_cls = compute_f_measure(L, P)
    auroc, _, _, _ = compute_auc(L, np.asarray(y_prob))
    present = y_true == 0
    rec_present = (y_pred[present] == 0).mean() if present.any() else float('nan')
    return wa, f_macro, f_cls, rec_present, auroc


def confusion(y_true, y_pred):
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def main(data_folder, model_folder):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    files = find_patient_files(data_folder)
    pIDs, labels = [], []
    for f in files:
        d = load_patient_data(f)
        labels.append(CLASSES.index(get_murmur(d)))
        pIDs.append(d.split('\n')[0].split(' ')[0])
    labels = np.asarray(labels)

    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2022)
    all_t, all_p, all_prob, rows, fold_res = [], [], [], [], []

    for i, (_, val_idx) in enumerate(kf.split(pIDs, labels)):
        model = AudioClassifier().to(device)
        model = utils.load_checkpoint(os.path.join(model_folder, f'model_best_{i}.pth.tar'), model)
        model.eval()
        t_, p_, pr_ = [], [], []
        for j in val_idx:
            d = load_patient_data(files[j])
            pred, prob = predict_patient(model, d, load_recordings(data_folder, d), device)
            t_.append(labels[j]); p_.append(pred); pr_.append(prob)
            rows.append((i, pIDs[j], CLASSES[labels[j]], CLASSES[pred], *prob))
        t_, p_ = np.asarray(t_), np.asarray(p_)
        r = scores(t_, p_, pr_)
        fold_res.append(r)
        print(f'Fold {i}: n={len(t_)}  WA={r[0]:.3f}  MacroF1={r[1]:.3f}  '
              f'F1(P/U/A)={r[2][0]:.3f}/{r[2][1]:.3f}/{r[2][2]:.3f}  PresentRecall={r[3]:.3f}  AUROC={r[4]:.3f}')
        all_t.extend(t_); all_p.extend(p_); all_prob.extend(pr_)

    fr = np.asarray([[r[0], r[1], r[2][0], r[2][1], r[2][2], r[3], r[4]] for r in fold_res])
    m, s = fr.mean(axis=0), fr.std(axis=0)
    names = ['Weighted Acc', 'Macro F1', 'F1 Present', 'F1 Unknown', 'F1 Absent', 'Present Recall', 'Macro AUROC']
    print('\n=== 5-fold 평균 ± 표준편차 (환자 단위) ===')
    for k, nm in enumerate(names):
        print(f'{nm:15s} {m[k]:.3f} ± {s[k]:.3f}')

    all_t, all_p = np.asarray(all_t), np.asarray(all_p)
    cm = confusion(all_t, all_p)
    print(f'\n=== 혼동행렬 ({len(all_t)}명 전체, 행=정답 / 열=예측) ===')
    print(f'{"":10s}' + ''.join(f'{c:>9s}' for c in CLASSES))
    for k, c in enumerate(CLASSES):
        print(f'{c:10s}' + ''.join(f'{v:9d}' for v in cm[k]))

    with open('cv_predictions.csv', 'w', encoding='utf-8') as f:
        f.write('fold,patient_id,label,pred,prob_present,prob_unknown,prob_absent\n')
        for r in rows:
            f.write(','.join(str(x) for x in r) + '\n')
    with open('cv_summary.csv', 'w', encoding='utf-8') as f:
        f.write('metric,mean,std,' + ','.join(f'fold{i}' for i in range(5)) + '\n')
        for k, nm in enumerate(names):
            f.write(f'{nm},{m[k]:.4f},{s[k]:.4f},' + ','.join(f'{fr[i, k]:.4f}' for i in range(5)) + '\n')
    print('\n저장: cv_predictions.csv (환자별 예측), cv_summary.csv (지표 요약)')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('사용법: python cv_eval.py training_data model')
    main(sys.argv[1], sys.argv[2])
