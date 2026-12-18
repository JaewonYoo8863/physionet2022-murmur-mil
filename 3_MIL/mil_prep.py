#!/usr/bin/env python
# 학습용 캐시 만들기 (한 번만 실행): 모든 녹음의 log-mel + 심음 구간(S1/수축기/S2/이완기) 프레임 라벨
# 사용법: python mil_prep.py training_data mil_cache.pt
import os, sys, numpy as np, torch, torchaudio
from scipy.io import wavfile
from helper_code import (find_patient_files, load_patient_data, get_patient_id, get_num_locations, get_age,
                         get_sex, get_height, get_weight, get_pregnancy_status, get_murmur)

SR, HOP, WIN, NFFT, NMEL = 4000, 80, 200, 512, 64          # 20ms hop -> 50 프레임/초
LOCS = ['AV', 'PV', 'TV', 'MV', 'Phc']
AGES = ['Neonate', 'Infant', 'Child', 'Adolescent', 'Young Adult']
MEL = torchaudio.transforms.MelSpectrogram(SR, n_fft=NFFT, win_length=WIN, hop_length=HOP, n_mels=NMEL,
                                           f_min=25, f_max=2000, power=2.0)


def logmel(x):
    return (10 * torch.log10(MEL(torch.from_numpy(x).float()) + 1e-10)).half()   # [NMEL, T] dB (정규화는 학습 때)


def wide_features(data):
    # 나이 one-hot(+결측) 6, 성별 1, 키/몸무게(정규화, 결측 0) 2, 결측 플래그 2, 임신 1 = 12
    age = get_age(data); f = np.zeros(6, np.float32)
    f[AGES.index(age) if age in AGES else 5] = 1
    h, w = get_height(data), get_weight(data)
    hn, wn = (0.0 if np.isnan(h) else (h - 110) / 30), (0.0 if np.isnan(w) else (w - 23) / 15)
    return np.concatenate([f, [float(get_sex(data) == 'Female'), hn, wn, float(np.isnan(h)), float(np.isnan(w)),
                               float(get_pregnancy_status(data))]]).astype(np.float32)


def parse_patient(data, folder=None, recordings=None):
    """폴더에서 읽거나(학습), run_challenge_model처럼 recordings 배열을 받아(추론) 같은 형식으로 만듦"""
    n = get_num_locations(data)
    lines = data.split('\n')[1:n + 1]
    murmur_locs = []
    for l in data.split('\n'):
        if l.startswith('#Murmur locations:'):
            murmur_locs = [s for s in l.split(': ')[1].strip().split('+') if s and s != 'nan']
    recs = []
    for i, line in enumerate(lines):
        e = line.split(' ')
        loc = e[0]
        if recordings is not None:
            raw = np.asarray(recordings[i])
            x = raw.astype(np.float32)
            if np.issubdtype(raw.dtype, np.integer) or np.abs(x).max() > 2:   # helper_code는 int16 그대로 줌
                x = x / 32768.0
            seg = None
        else:
            sr, x = wavfile.read(os.path.join(folder, e[2])); assert sr == SR
            x = x.astype(np.float32) / 32768.0
            seg = None
            tsv = os.path.join(folder, e[3]) if len(e) > 3 else None
            if tsv and os.path.exists(tsv):
                t = np.loadtxt(tsv, ndmin=2)
                T = 1 + len(x) // HOP
                c = (np.arange(T) * HOP) / SR
                seg = np.zeros(T, np.int8)
                for a, b, s in t:
                    seg[(c >= a) & (c < b)] = int(s)
        recs.append({'loc': LOCS.index(loc) if loc in LOCS else 4, 'locname': loc, 'mel': logmel(x),
                     'seg': None if seg is None else torch.from_numpy(seg), 'murmur_loc': loc in murmur_locs})
    return {'pid': get_patient_id(data), 'wide': wide_features(data), 'recs': recs}


def main(folder, out):
    files = find_patient_files(folder)
    pats = []
    for k, f in enumerate(files):
        d = load_patient_data(f)
        p = parse_patient(d, folder)
        p['murmur'] = get_murmur(d)
        pats.append(p)
        if (k + 1) % 100 == 0:
            print(f'{k + 1}/{len(files)}', flush=True)
    allmel = torch.cat([r['mel'].float() for p in pats for r in p['recs']], 1)
    stats = {'mean': allmel.mean(1, keepdim=True), 'std': allmel.std(1, keepdim=True)}   # 라벨 안 쓰는 통계
    torch.save({'patients': pats, 'stats': stats}, out)
    print(f'저장 {out}: 환자 {len(pats)}, 녹음 {sum(len(p["recs"]) for p in pats)}, 프레임 {allmel.shape[1]}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
