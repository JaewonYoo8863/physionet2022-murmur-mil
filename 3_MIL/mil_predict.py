#!/usr/bin/env python
# 저장된 최종 모델로 새 데이터 예측: python mil_predict.py mil_model/full_seed0/model.pt 데이터폴더 결과.csv
# 입력은 대회 형식(.txt + .wav). tsv(심음 구간)는 필요 없음.
import sys, numpy as np, pandas as pd, torch
from helper_code import find_patient_files, load_patient_data, load_recordings
from mil_prep import parse_patient
from mil_train import Net, predict, CLASSES


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    m = Net().to(device); m.load_state_dict(ck['model']); m.eval()
    return m, ck['stats']


def main(model_path, folder, out_csv):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model, stats = load_model(model_path, device)
    rows = []
    for f in find_patient_files(folder):
        data = load_patient_data(f)
        p = parse_patient(data, recordings=load_recordings(folder, data))   # run_challenge_model과 같은 입력
        prob = predict(model, [p], stats, device)[0][0]
        rows.append({'patient_id': p['pid'], 'pred': CLASSES[prob.argmax()],
                     **{f'p_{c}': round(float(x), 4) for c, x in zip(CLASSES, prob)}})
    pd.DataFrame(rows).to_csv(out_csv, index=False, encoding='utf-8-sig')
    print(f'환자 {len(rows)}명 예측 -> {out_csv}')


if __name__ == '__main__':
    main(*sys.argv[1:4])
