#!/usr/bin/env python
# 환자 판정 규칙 / 임계값 조정 평가 (재학습 없음)
# 사용법: python postprocess_eval.py training_data model
#
# 베이스라인 약점: Absent -> Present 오탐 95명, Unknown 68명 중 14명만 맞힘
# 원본 판정 규칙: 녹음 하나라도 Present면 Present / 전부 Absent면 Absent / 나머지 Unknown
#
# 비교하는 규칙
#   R0  원본 규칙 (cv_eval.py와 같은 결과가 나와야 정상)
#   R1  Present 녹음이 2개 이상일 때만 Present
#   R2  확률 임계값 (WA 기준 튜닝)
#   R3  확률 임계값 (Macro F1 기준 튜닝)
#       - Present 점수 = 녹음별 Present 확률의 최댓값  -> t_P 이상이면 Present
#       - 아니면 불확실도 = 1 - max(녹음 평균 확률)   -> t_U 이상이면 Unknown, 아니면 Absent
#
# 공정성: 임계값은 "평가할 fold를 뺀 나머지 4개 fold"의 예측으로만 고르고(nested),
#         고른 값을 평가 fold에 적용. 각 예측은 그 환자를 학습하지 않은 fold 모델에서 나옴.

import os, sys, random, pickle
import numpy as np, torch
from sklearn.model_selection import StratifiedKFold
from helper_code import find_patient_files, load_patient_data, load_recordings, get_murmur
from team_code import get_features_mod
from dataset import SoundDS_valPatch
from base_model import AudioClassifier
import utils
from evaluate_model import compute_weighted_accuracy, compute_f_measure

CLASSES = ['Present', 'Unknown', 'Absent']
CACHE = 'oof_recording_probs.pkl'
T_P = np.round(np.arange(0.20, 0.901, 0.05), 3)
T_U = np.round(np.arange(0.20, 0.701, 0.025), 3)


# ---------- 1. fold별 모델로 검증 환자의 녹음별 확률 추출 (캐시) ----------
def recording_probs(model, data, recordings, device):
    loader = torch.utils.data.DataLoader(SoundDS_valPatch(recordings, get_features_mod(data)),
                                         batch_size=1, shuffle=False)
    out = []
    with torch.no_grad():
        for sgrams, wides in loader:
            p = [torch.softmax(model(s.to(device), w.to(device)), dim=1).cpu().numpy()[0]
                 for s, w in zip(sgrams, wides)]
            out.append(np.mean(p, axis=0))
    return np.asarray(out)          # (녹음 수, 3)


def build_cache(data_folder, model_folder):
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    files = find_patient_files(data_folder)
    datas = [load_patient_data(f) for f in files]
    labels = np.asarray([CLASSES.index(get_murmur(d)) for d in datas])
    pIDs = [d.split('\n')[0].split(' ')[0] for d in datas]
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=2022)
    pats = []
    for i, (_, va) in enumerate(kf.split(pIDs, labels)):
        print(f'Fold {i}: 검증 환자 {len(va)}명 예측 중...', flush=True)
        model = utils.load_checkpoint(os.path.join(model_folder, f'model_best_{i}.pth.tar'),
                                      AudioClassifier().to(device))
        model.eval()
        for j in va:
            pats.append({'fold': i, 'pid': pIDs[j], 'y': int(labels[j]),
                         'p': recording_probs(model, datas[j], load_recordings(data_folder, datas[j]), device)})
    with open(CACHE, 'wb') as f:
        pickle.dump(pats, f)
    return pats


# ---------- 2. 판정 규칙 ----------
def rule_original(p, k=1):
    pred = p.argmax(1)
    if np.sum(pred == 0) >= k:
        return 0
    rest = pred[pred != 0] if k > 1 else pred
    if len(rest) == 0 or np.all(rest == 2):
        return 2
    return 1


def rule_soft(p, t_p, t_u):
    if p[:, 0].max() >= t_p:
        return 0
    return 1 if 1 - p.mean(0).max() >= t_u else 2


# ---------- 3. 지표 ----------
def metrics(y, yhat):
    n = len(y)
    L = np.zeros((n, 3), bool); L[np.arange(n), y] = 1
    P = np.zeros((n, 3), bool); P[np.arange(n), yhat] = 1
    wa = compute_weighted_accuracy(L, P, CLASSES)
    mf1, f1c = compute_f_measure(L, P)
    rec_p = np.mean(yhat[y == 0] == 0)
    prec_p = np.mean(y[yhat == 0] == 0) if np.any(yhat == 0) else np.nan
    return {'WA': wa, 'MacroF1': mf1, 'F1_P': f1c[0], 'F1_U': f1c[1], 'F1_A': f1c[2],
            'Recall_P': rec_p, 'Prec_P': prec_p}


def tune(pats, objective):
    y = np.asarray([q['y'] for q in pats])
    best, arg = -1, None
    for tp in T_P:
        for tu in T_U:
            yhat = np.asarray([rule_soft(q['p'], tp, tu) for q in pats])
            s = metrics(y, yhat)[objective]
            if s > best:
                best, arg = s, (tp, tu)
    return arg


def evaluate(pats, method):
    per_fold, all_y, all_hat, chosen = [], [], [], []
    for k in range(5):
        test = [q for q in pats if q['fold'] == k]
        y = np.asarray([q['y'] for q in test])
        if method == 'R0':
            yhat = [rule_original(q['p'], 1) for q in test]
        elif method == 'R1':
            yhat = [rule_original(q['p'], 2) for q in test]
        else:
            tp, tu = tune([q for q in pats if q['fold'] != k], 'WA' if method == 'R2' else 'MacroF1')
            chosen.append((tp, tu))
            yhat = [rule_soft(q['p'], tp, tu) for q in test]
        yhat = np.asarray(yhat)
        per_fold.append(metrics(y, yhat)); all_y.extend(y); all_hat.extend(yhat)
    return per_fold, np.asarray(all_y), np.asarray(all_hat), chosen


def main(data_folder, model_folder):
    if os.path.exists(CACHE):
        print(f'캐시 사용: {CACHE} (모델을 바꿨으면 이 파일을 지우고 다시 실행)')
        with open(CACHE, 'rb') as f:
            pats = pickle.load(f)
    else:
        pats = build_cache(data_folder, model_folder)

    names = {'R0': '원본 규칙', 'R1': 'Present 녹음 2개 이상', 'R2': '확률 임계값 (WA 튜닝)',
             'R3': '확률 임계값 (Macro F1 튜닝)'}
    keys = ['WA', 'MacroF1', 'F1_P', 'F1_U', 'F1_A', 'Recall_P', 'Prec_P']
    lines = ['method,' + ','.join(f'{k}_mean,{k}_std' for k in keys)]
    print('\n=== 5-fold 평균 ± SD (환자 단위, 임계값은 nested로 선택) ===')
    print(f'{"":28s}' + ''.join(f'{k:>15s}' for k in keys))
    cms = {}
    for m in ['R0', 'R1', 'R2', 'R3']:
        pf, y, yhat, chosen = evaluate(pats, m)
        arr = np.asarray([[f[k] for k in keys] for f in pf])
        mean, sd = np.nanmean(arr, 0), np.nanstd(arr, 0)
        print(f'{m} {names[m]:24s}' + ''.join(f'{a:9.3f}±{b:.3f}' for a, b in zip(mean, sd)))
        if chosen:
            print(f'{"":28s}fold별 선택된 (t_P, t_U): ' + ', '.join(f'({a:.2f}, {b:.3f})' for a, b in chosen))
        lines.append(m + ',' + ','.join(f'{a:.4f},{b:.4f}' for a, b in zip(mean, sd)))
        cm = np.zeros((3, 3), int)
        for t, h in zip(y, yhat):
            cm[t, h] += 1
        cms[m] = cm

    print(f'\n=== 혼동행렬 ({len(pats)}명, 행=정답 / 열=예측) ===')
    for m in ['R0', 'R1', 'R2', 'R3']:
        print(f'[{m}] {names[m]}')
        print(f'{"":10s}' + ''.join(f'{c:>9s}' for c in CLASSES))
        for k, c in enumerate(CLASSES):
            print(f'{c:10s}' + ''.join(f'{v:9d}' for v in cms[m][k]))
    with open('postprocess_summary.csv', 'w', encoding='utf-8') as f:
        f.write('\n'.join(lines) + '\n')
    print('\n저장: postprocess_summary.csv, oof_recording_probs.pkl(캐시)')


if __name__ == '__main__':
    if len(sys.argv) != 3:
        raise SystemExit('사용법: python postprocess_eval.py training_data model')
    main(sys.argv[1], sys.argv[2])
