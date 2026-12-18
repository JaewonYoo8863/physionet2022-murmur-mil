#!/usr/bin/env python
# mil_train.py 구성 요소 제거/추가 실험용 (원본 mil_train.py는 수정하지 않고 import해서 씀)
#
#   python mil_train_exp.py mil_cache.pt exp_mil/no_seg    --w_seg 0
#   python mil_train_exp.py mil_cache.pt exp_mil/no_hw     --zero_hw
#   python mil_train_exp.py mil_cache.pt exp_mil/noise_aug --noise_p 0.5 --noise_snr 15
#   python mil_train_exp.py mil_cache.pt exp_mil/attn      --save_model --save_attn
#   --folds 0  /  --folds 1 2 3 4   로 fold를 나눠 돌릴 수 있음 (결과는 out/ 아래에 바로 저장)
#
# 바꾸지 않은 것: 모델 구조, 학습 설정(epoch 60, batch 16, lr, EMA ...), 분할(StratifiedKFold(5, shuffle, 2022)),
#               fold별 seed(seed*100+k), 검증 fold로 아무것도 고르지 않음
import os, argparse, random, json, time
import numpy as np, torch, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
import mil_train as M
from mil_prep import MEL, HOP            # 캐시를 만들 때 쓴 것과 같은 MelSpectrogram 설정

CLASSES = M.CLASSES
HW_IDX = [7, 8, 9, 10]                   # wide 특징: 키, 몸무게, 키 결측, 몸무게 결측 (mil_prep.wide_features 순서)


# ---------------- 실험 1-3: 스펙트로그램 단계 잡음 증강 ----------------
class NoisyPatientDS(M.PatientDS):
    """mil_train.PatientDS와 같고, 표준화 전에 (확률 p) 8초 조각의 Mel 파워에 백색잡음 Mel 파워를 더함.
    1) dB 조각을 crop (원본과 같은 crop 함수, 같은 위치 선택 규칙)
    2) 확률 p로: S = 10^(dB/10) (Mel 파워),  N1 = MEL(randn(len)) (분산 1 백색잡음의 Mel 파워, 같은 설정)
       P_sig = 조각의 유효 프레임 평균 Mel 파워,  N = N1 * (P_sig / 10^(snr/10)) / mean(N1)
       dB = 10 log10(S + N + 1e-10)
    3) 원본과 같은 표준화 (mel - mean) / std, 이후 처리(게인, SpecAugment)는 원본 그대로"""
    noise_p, snr = 0.5, 15.0

    def __getitem__(self, i):
        p = self.p[i]; out = []
        for r in p['recs']:
            mel_db = r['mel'].float()
            m, g, v = M.crop(mel_db, r['seg'], self.T, self.train)
            if self.train and random.random() < self.noise_p:
                n_valid = int(v.sum())
                S = 10 ** (m[:, :n_valid] / 10)
                N1 = MEL(torch.randn((n_valid - 1) * HOP))[:, :n_valid]     # center=True -> 프레임 수 n_valid
                p_sig = S.mean()
                N = N1 * (p_sig / 10 ** (self.snr / 10)) / N1.mean()
                m = m.clone(); m[:, :n_valid] = 10 * torch.log10(S + N + 1e-10)
            m = (m - self.mu) / self.sd                   # 원본과 같은 표준화 (crop 뒤에 해도 열별 affine이라 동일)
            m = m * v
            if self.train:
                m = m + 0.3 * torch.randn(1)
                for _ in range(2):
                    f0 = random.randint(0, 63 - 6); m[f0:f0 + random.randint(0, 6)] = 0
                    t0 = random.randint(0, self.T - 25); m[:, t0:t0 + random.randint(0, 25)] = 0
            seg = torch.full((self.T,), -1, dtype=torch.long) if g is None else g.long()
            seg[~v] = -1
            seg[seg == 0] = -1
            out.append((m, seg - 1, v, r['loc'], M.rec_label(p, r)))
        return out, torch.from_numpy(p['wide']), CLASSES.index(p['murmur'])


# ---------------- 실험 2: 환자 attention 가중치 꺼내기 ----------------
def patient_att(model, e, loc, rmask):
    # Net.patient와 같은 계산에서 softmax 후 녹음별 가중치만 반환
    e = e + model.loc(loc)
    a = model.att_w(torch.tanh(model.att_v(e)) * torch.sigmoid(model.att_u(e))).squeeze(-1)
    return a.masked_fill(~rmask, -1e4).softmax(1)


@torch.no_grad()
def predict_att(model, pats, stats, device, win=8, hop=4):
    # mil_train.predict와 같은 창 나누기로 녹음 임베딩을 만든 뒤 attention만 추가로 계산
    model.eval(); W, H = win * M.FPS, hop * M.FPS
    mu, sd = stats['mean'].to(device), stats['std'].to(device)
    A = []
    for p in pats:
        es = []
        for r in p['recs']:
            mel = (r['mel'].to(device).float() - mu) / sd
            L = mel.shape[1]; xs, vs = [], []
            for s in range(0, max(L - W, 0) + 1, H):
                m = mel[:, s:s + W]; vs.append(torch.arange(W, device=device) < m.shape[1])
                xs.append(F.pad(m, (0, W - m.shape[1])))
            with torch.autocast(mel.device.type, dtype=torch.float16, enabled=mel.device.type == 'cuda'):
                _, e = model.encode(torch.stack(xs), torch.stack(vs))
            es.append(e.float().mean(0))
        e = torch.stack(es).unsqueeze(0)
        loc = torch.tensor([[r['loc'] for r in p['recs']]], device=device)
        rmask = torch.ones(1, len(p['recs']), dtype=torch.bool, device=device)
        A.append(patient_att(model, e, loc, rmask)[0].cpu().numpy())
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cache'); ap.add_argument('out')
    ap.add_argument('--folds', type=int, nargs='+', default=[0, 1, 2, 3, 4]); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--crop', type=int, default=8)
    ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--cw', type=float, nargs=3, default=[3.0, 3.0, 1.0])
    ap.add_argument('--w_rec', type=float, default=0.5); ap.add_argument('--w_seg', type=float, default=0.3)
    ap.add_argument('--ema', type=float, default=0.995); ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--save_model', action='store_true')
    # 실험용 옵션 (기본값이면 mil_train.py와 같은 동작)
    ap.add_argument('--zero_hw', action='store_true', help='wide의 키/몸무게/결측표시 4개를 0으로 (학습+예측)')
    ap.add_argument('--noise_p', type=float, default=0.0, help='스펙트로그램 단계 백색잡음 증강 확률')
    ap.add_argument('--noise_snr', type=float, default=15.0)
    ap.add_argument('--save_attn', action='store_true', help='검증 환자 녹음별 attention 저장')
    a = ap.parse_args()
    device = torch.device('cuda:0')
    D = torch.load(a.cache, weights_only=False)
    pats, stats = D['patients'], D['stats']
    if a.zero_hw:
        for p in pats:
            p['wide'] = p['wide'].copy(); p['wide'][HW_IDX] = 0.0
    if a.noise_p > 0:
        NoisyPatientDS.noise_p, NoisyPatientDS.snr = a.noise_p, a.noise_snr
        M.PatientDS = NoisyPatientDS          # train_fold가 쓰는 데이터셋만 교체 (예측은 증강 없음)
    labels = np.array([CLASSES.index(p['murmur']) for p in pats])
    pids = [p['pid'] for p in pats]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=2022).split(pids, labels))
    os.makedirs(a.out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(a.out, f'args_folds{"".join(map(str, a.folds))}.json'), 'w'), indent=2)
    for k in a.folds:
        random.seed(a.seed * 100 + k); np.random.seed(a.seed * 100 + k); torch.manual_seed(a.seed * 100 + k)
        tr, va = folds[k]
        print(f'===== seed {a.seed} fold {k}: 학습 환자 {len(tr)}, 검증 환자 {len(va)} =====', flush=True)
        log = []; t0 = time.time(); torch.cuda.reset_peak_memory_stats()
        model = M.train_fold([pats[i] for i in tr], stats, a, device, log)
        vp = [pats[i] for i in va]
        P, _ = M.predict(model, vp, stats, device)
        np.savez(os.path.join(a.out, f'oof_fold{k}.npz'), idx=va, pid=np.array(pids)[va], y=labels[va], prob=P)
        if a.save_model:
            torch.save({'model': model.state_dict(), 'stats': stats}, os.path.join(a.out, f'model_fold{k}.pt'))
        if a.save_attn:
            att = predict_att(model, vp, stats, device)
            rows = []
            for p, w, prob in zip(vp, att, P):
                for r, wi in zip(p['recs'], w):
                    rows.append({'fold': k, 'pid': p['pid'], 'loc': r['locname'], 'weight': float(wi),
                                 'murmur_loc': bool(r['murmur_loc']), 'label': p['murmur'],
                                 'pred': CLASSES[int(prob.argmax())], 'pP': float(prob[0]),
                                 'pU': float(prob[1]), 'pA': float(prob[2])})
            import pandas as pd
            pd.DataFrame(rows).to_csv(os.path.join(a.out, f'attn_fold{k}.csv'), index=False, encoding='utf-8-sig')
        el = time.time() - t0; mem = torch.cuda.max_memory_allocated() / 2 ** 20
        msg = f'fold {k} 검증 argmax 정확도 {(P.argmax(1) == labels[va]).mean():.3f}  시간 {el / 60:.1f}분  최대 GPU 메모리 {mem:.0f}MiB'
        print(msg, flush=True); log.append(msg)
        open(os.path.join(a.out, f'log_fold{k}.txt'), 'w', encoding='utf-8').write('\n'.join(log))


if __name__ == '__main__':
    main()
