#!/usr/bin/env python
# 교수님 방식(MT-Former) 적용: HearHeart CNN 구조는 그대로, 학습 방식만 변경
#
# 사용법 (PCG_submit 폴더에서)
#   python svdd_train.py training_data svdd_out              # fold 0만 (파일럿)
#   python svdd_train.py training_data svdd_out --fold all   # 5개 fold 전부
#   옵션: --batch 24 --workers 4 --ep1 30 --ep2 100 --patience 20 --gamma 0 --lam 1
#
# 흐름 (fold마다)
#   0) 학습 데이터: Present 환자의 잡음 위치 녹음(라벨 P) + Absent 환자 전체 녹음(라벨 A)
#      Unknown 환자는 학습에서 완전히 뺌
#   1) 1단계 (--ep1 epoch): 복원 + 분류
#      - 인코더 = HearHeart CNN(conv) -> 평균 풀링 -> 64차원 임베딩
#      - 디코더: CNN 출력(64x32x150)에서 원래 스펙트로그램(128x601)을 다시 그림
#      - 입력은 잡음·마스킹 넣은 스펙트로그램, 정답은 깨끗한 스펙트로그램 (잡음 제거 복원)
#      - 손실 = 복원 오차(MSE) + 분류 손실(P:A = 5:1 가중)
#   2) 중심 c = 학습 녹음 임베딩 평균 (1단계 끝난 모델로 계산, 이후 고정)
#   3) 2단계 (최대 --ep2 epoch): SVDD + 분류
#      - 손실 = lam * 평균 ||z - c||^2 + 분류 손실 (디코더는 안 씀)
#      - 검증 환자의 P/A 녹음 분류 점수로 early stopping (Unknown은 모델 선택에 안 씀)
#   4) 학습/검증 환자 전원의 환자 점수 저장 -> svdd_eval.py에서 R 정하고 평가
#      - 녹음 점수 = patch별 ||z - c||^2 평균 / 환자 점수 = 녹음 점수 평균(또는 최대)

import os, sys, argparse, random, time, json
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
from helper_code import find_patient_files, load_patient_data, load_recordings, get_murmur
from team_code import get_features_mod, get_corr_recordings
from dataset import AudioUtil, hand_fea, SoundDS, SoundDS_Patch, SoundDS_valPatch
from base_model import AudioClassifier

CLASSES = ['Present', 'Unknown', 'Absent']
LAB = {'Present': 0, 'Absent': 1, 'Unknown': 2}      # 학습 라벨: 0=P, 1=A (2=Unknown은 모니터링만)
MEL = dict(n_mels=128, n_fft=512, win_len=50, hop_len=25)


# ---------------- 모델: 원본 CNN 재사용 + 2클래스 분류층 + 디코더 ----------------
class SVDDNet(nn.Module):
    def __init__(self):
        super().__init__()
        base = AudioClassifier()            # 원본 구조와 초기화 그대로
        self.conv, self.ap, self.wide = base.conv, base.ap, base.wide
        self.lin = nn.Linear(84, 2)         # 64(CNN) + 20(부가특징) -> Present / Absent
        self.dec = nn.Sequential(           # 64x32x150 -> 1x128x600 -> (보간) 128x601
            nn.ConvTranspose2d(64, 32, 3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(32), nn.ReLU(),
            nn.ConvTranspose2d(32, 16, 3, stride=2, padding=1, output_padding=1), nn.BatchNorm2d(16), nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1), nn.Tanh())

    def forward(self, x, w, recon=False):
        h = self.conv(x)
        z = self.ap(h).flatten(1)                       # 64차원 임베딩 (SVDD 공간)
        logit = self.lin(torch.cat((z, self.wide(w)), 1))
        if not recon:
            return z, logit
        r = F.interpolate(self.dec(h), size=x.shape[-2:], mode='bilinear', align_corners=False)
        return z, logit, r


def to_target(s):
    # dB 스펙트로그램(최댓값-80 ~ 최댓값)을 Tanh 범위 [-1, 1]로
    return ((s - s.amax(dim=(-2, -1), keepdim=True)) / 40 + 1).clamp(-1, 1)


# ---------------- 학습 데이터셋: 원본 SoundDS와 같은 전처리 + 깨끗한 정답 추가 ----------------
class TrainDS(SoundDS):
    def __getitem__(self, idx):
        aud = AudioUtil.resample(AudioUtil.open(os.path.join(self.data_path, self.df.iloc[idx, 1])), self.sr)
        clean = AudioUtil.pad_trunc(aud, self.duration)                 # 15초 랜덤 자르기/채우기
        noisy = AudioUtil.add_noise_snr(clean, self.snr, p=0.5)         # 원본과 같은 잡음 증강
        fea = hand_fea(aud) if aud[0].shape[1] < self.dur * self.sr else hand_fea(noisy)
        wide = torch.Tensor(np.append(self.df_wide.iloc[idx, :].values, fea))
        s_in = AudioUtil.spectro_augment(AudioUtil.spectro_gram(noisy, **MEL),
                                         max_mask_pct=0.1, n_freq_masks=2, n_time_masks=2, p=0.5)
        target = to_target(AudioUtil.spectro_gram(clean, **MEL))
        return s_in, wide, int(self.df.iloc[idx, 2]), target


def cls_loss(logit, y, gamma, weight):
    # gamma=0이면 원본과 같은 가중 CE, gamma>0이면 focal loss
    ce = F.cross_entropy(logit, y, weight=weight, reduction='none')
    if gamma > 0:
        pt = torch.exp(-F.cross_entropy(logit, y, reduction='none'))
        ce = (1 - pt) ** gamma * ce
    return ce.sum() / weight[y].sum()


# ---------------- 녹음 단위 추론 (patch 평균) ----------------
@torch.no_grad()
def infer_records(model, loader, device, c=None):
    model.eval()
    out = []
    for batch in loader:
        sgrams, wides = batch[0], batch[1]
        zs, ps = [], []
        for s, w in zip(sgrams, wides):
            z, logit = model(s.to(device), w.to(device))
            zs.append(z); ps.append(torch.softmax(logit, 1))
        z = torch.cat(zs); p = torch.cat(ps).mean(0).cpu().numpy()
        d = float(((z - c) ** 2).sum(1).mean()) if c is not None else np.nan
        y = int(batch[2]) if len(batch) > 2 else -1
        out.append((y, p, d, z.mean(0).cpu().numpy()))
    return out


def val_score(recs):
    # 검증 P/A 녹음 분류 점수: (5*Present 맞힘 + Absent 맞힘) / (5*Present 수 + Absent 수)
    y = np.asarray([r[0] for r in recs]); pred = np.asarray([r[1].argmax() for r in recs])
    m = y != 2
    y, pred = y[m], pred[m]
    return (5 * np.sum((y == 0) & (pred == 0)) + np.sum((y == 1) & (pred == 1))) / max(5 * np.sum(y == 0) + np.sum(y == 1), 1)


def dist_report(recs):
    y = np.asarray([r[0] for r in recs]); d = np.asarray([r[2] for r in recs])
    txt = '  '.join(f'{n}={np.median(d[y == k]):.3f}' for k, n in ((0, 'P'), (1, 'A'), (2, 'U')) if np.any(y == k))
    auc = roc_auc_score(y == 2, d) if 0 < np.sum(y == 2) < len(y) else np.nan
    return txt, auc


# ---------------- 환자 단위 점수 (run_model과 같은 입력: 환자의 모든 녹음, patch 평균) ----------------
@torch.no_grad()
def patient_rows(model, data_folder, datas, idx, labels, pIDs, split, c, device):
    rows, embs = [], []
    for j in idx:
        recs = load_recordings(data_folder, datas[j])
        loader = torch.utils.data.DataLoader(SoundDS_valPatch(recs, get_features_mod(datas[j])), batch_size=1)
        r = infer_records(model, loader, device, c)
        d = np.asarray([x[2] for x in r]); p = np.stack([x[1] for x in r])
        rows.append({'split': split, 'patient_id': pIDs[j], 'label': CLASSES[labels[j]], 'n_rec': len(r),
                     'score_mean': d.mean(), 'score_max': d.max(),
                     'n_rec_P': int(np.sum(p.argmax(1) == 0)), 'pP_max': p[:, 0].max(), 'pP_mean': p[:, 0].mean()})
        embs.append(np.mean([x[3] for x in r], 0))
    return rows, np.stack(embs)


def run_fold(k, tr_idx, va_idx, df, df_wide, datas, labels, pIDs, a, device):
    out = os.path.join(a.out_folder, f'fold{k}')
    os.makedirs(out, exist_ok=True)
    seed = 2022 + k
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    tr_ids, va_ids = set(np.asarray(pIDs)[tr_idx]), set(np.asarray(pIDs)[va_idx])
    m_tr = df.pID.isin(tr_ids) & (df.label != 2)          # 학습: P/A만 (Unknown 제외)
    m_va = df.pID.isin(va_ids)                            # 검증: P/A (+Unknown은 모니터링만)
    df_tr, df_va = df[m_tr].reset_index(drop=True), df[m_va].reset_index(drop=True)
    w_tr, w_va = df_wide[m_tr].reset_index(drop=True), df_wide[m_va].reset_index(drop=True)
    print(f'\n===== Fold {k} | 학습 녹음 {len(df_tr)} (P {np.sum(df_tr.label == 0)}, A {np.sum(df_tr.label == 1)})'
          f' | 검증 녹음 {len(df_va)} =====', flush=True)

    kw = dict(num_workers=a.workers, persistent_workers=a.workers > 0, pin_memory=device.type == 'cuda')
    tr_loader = torch.utils.data.DataLoader(TrainDS(df_tr, a.data_folder, 'train', w_tr),
                                            batch_size=a.batch, shuffle=True, drop_last=True, **kw)
    va_loader = torch.utils.data.DataLoader(SoundDS_Patch(df_va, a.data_folder, w_va), batch_size=1, **kw)
    c_loader = torch.utils.data.DataLoader(SoundDS_Patch(df_tr, a.data_folder, w_tr), batch_size=1,
                                           num_workers=a.workers)      # 한 번만 씀

    model = SVDDNet().to(device)
    wt = torch.tensor([5.0, 1.0], device=device)          # Present : Absent = 5 : 1 (대회 점수 가중치)
    log = []

    # ---------- 1단계: 복원 + 분류 ----------
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    for ep in range(a.ep1):
        model.train(); t0 = time.time(); s_rec = s_cls = n = 0
        for x, w, y, tgt in tr_loader:
            x, w, y, tgt = x.to(device), w.to(device), y.to(device), tgt.to(device)
            _, logit, r = model(x, w, recon=True)
            l_rec = F.mse_loss(r, tgt); l_cls = cls_loss(logit, y, a.gamma, wt)
            opt.zero_grad(); (l_rec + l_cls).backward(); opt.step()
            s_rec += l_rec.item(); s_cls += l_cls.item(); n += 1
        msg = f'[1단계] ep {ep + 1}/{a.ep1}  복원 {s_rec / n:.4f}  분류 {s_cls / n:.4f}  ({time.time() - t0:.0f}s)'
        if (ep + 1) % 5 == 0 or ep + 1 == a.ep1:
            msg += f'  | 검증 P/A 점수 {val_score(infer_records(model, va_loader, device)):.3f}'
        print(msg, flush=True)
        log.append({'stage': 1, 'epoch': ep + 1, 'rec': s_rec / n, 'cls': s_cls / n})

    # ---------- 중심 c: 학습 녹음 임베딩 평균 (이후 고정) ----------
    zs = np.stack([r[3] for r in infer_records(model, c_loader, device)])
    c = torch.tensor(zs.mean(0), device=device, dtype=torch.float32)
    c[(c.abs() < a.eps) & (c < 0)] = -a.eps               # 0에 너무 가까운 축은 eps로 (Deep SVDD 원 논문 방식)
    c[(c.abs() < a.eps) & (c >= 0)] = a.eps
    print(f'중심 c 계산 완료: 학습 녹음 {len(zs)}개 평균, ||c|| = {c.norm():.3f}', flush=True)

    # ---------- 2단계: SVDD + 분류 ----------
    opt = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sch = torch.optim.lr_scheduler.MultiStepLR(opt, [30, 50, 80], gamma=0.1)   # 원본과 같은 lr 감소
    best, best_ep, wait = -1, 0, 0
    for ep in range(a.ep2):
        model.train(); t0 = time.time(); s_sv = s_cls = n = 0
        for x, w, y, _ in tr_loader:
            x, w, y = x.to(device), w.to(device), y.to(device)
            z, logit = model(x, w)
            l_sv = ((z - c) ** 2).sum(1).mean(); l_cls = cls_loss(logit, y, a.gamma, wt)
            opt.zero_grad(); (a.lam * l_sv + l_cls).backward(); opt.step()
            s_sv += l_sv.item(); s_cls += l_cls.item(); n += 1
        sch.step()
        recs = infer_records(model, va_loader, device, c)
        vs = val_score(recs); dtxt, auc = dist_report(recs)
        better = vs > best
        if better:
            best, best_ep, wait = vs, ep + 1, 0
            torch.save({'model': model.state_dict(), 'c': c.cpu(), 'epoch': ep + 1, 'args': vars(a)},
                       os.path.join(out, 'model.pt'))
        else:
            wait += 1
        print(f'[2단계] ep {ep + 1}/{a.ep2}  SVDD {s_sv / n:.4f}  분류 {s_cls / n:.4f}  ({time.time() - t0:.0f}s)'
              f'  | 검증 P/A 점수 {vs:.3f}{" *" if better else ""}  거리 중간값 {dtxt}  U구분AUC(참고) {auc:.3f}', flush=True)
        log.append({'stage': 2, 'epoch': ep + 1, 'svdd': s_sv / n, 'cls': s_cls / n, 'val_score': vs, 'auc_rec_ref': auc})
        if s_sv / n < 1e-4:
            print('  경고: 학습 SVDD 거리가 거의 0 -> 모든 점이 중심으로 붕괴했을 수 있음', flush=True)
        if wait >= a.patience:
            print('Early stopping', flush=True)
            break
    pd.DataFrame(log).to_csv(os.path.join(out, 'train_log.csv'), index=False)

    # ---------- 최고 모델로 환자 점수 계산 ----------
    ck = torch.load(os.path.join(out, 'model.pt'), map_location=device)
    model.load_state_dict(ck['model'])
    print(f'최고 epoch {best_ep} (검증 P/A 점수 {best:.3f}) 모델로 환자 점수 계산 중...', flush=True)
    ref = [j for j in tr_idx if labels[j] != 1]           # R 계산용: 학습 환자 중 P/A
    rows_tr, _ = patient_rows(model, a.data_folder, datas, ref, labels, pIDs, 'train', c, device)
    rows_va, emb = patient_rows(model, a.data_folder, datas, va_idx, labels, pIDs, 'val', c, device)
    res = pd.DataFrame(rows_tr + rows_va); res.insert(0, 'fold', k)
    res.to_csv(os.path.join(out, 'patients.csv'), index=False)
    np.savez(os.path.join(out, 'val_emb.npz'), pid=np.asarray(pIDs)[va_idx],
             label=np.asarray([CLASSES[labels[j]] for j in va_idx]), z=emb, c=c.cpu().numpy())
    v = res[res.split == 'val']
    y_u = (v.label == 'Unknown').values
    if 0 < y_u.sum() < len(y_u):
        print(f'Fold {k} 검증 환자 Unknown 구분 AUC: 평균거리 {roc_auc_score(y_u, v.score_mean):.3f}'
              f' / 최대거리 {roc_auc_score(y_u, v.score_max):.3f}', flush=True)
    print(f'저장: {out}/model.pt, patients.csv, val_emb.npz, train_log.csv', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data_folder'); ap.add_argument('out_folder')
    ap.add_argument('--fold', default='0', help="0~4 또는 all")
    ap.add_argument('--batch', type=int, default=24)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--ep1', type=int, default=30, help='1단계(복원+분류) epoch')
    ap.add_argument('--ep2', type=int, default=100, help='2단계(SVDD+분류) 최대 epoch')
    ap.add_argument('--patience', type=int, default=20)
    ap.add_argument('--lr', type=float, default=1e-3)
    ap.add_argument('--wd', type=float, default=5e-4, help='교수님 논문 값')
    ap.add_argument('--gamma', type=float, default=0.0, help='focal loss gamma (0이면 원본과 같은 가중 CE)')
    ap.add_argument('--lam', type=float, default=1.0, help='SVDD 손실 가중치')
    ap.add_argument('--eps', type=float, default=0.1)
    a = ap.parse_args()

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print('device:', device)
    files = find_patient_files(a.data_folder)
    datas = [load_patient_data(f) for f in files]
    labels = np.asarray([CLASSES.index(get_murmur(d)) for d in datas])
    pIDs = [d.split('\n')[0].split(' ')[0] for d in datas]

    # 녹음 목록: 원본 train_challenge_model과 같은 방식 (Present는 잡음 위치 녹음만)
    rows, wide = [], []
    for d, pid in zip(datas, pIDs):
        lab = get_murmur(d); wf = get_features_mod(d)
        for rf in get_corr_recordings(d, lab):
            rows.append((pid, rf, LAB[lab])); wide.append(wf)
    df = pd.DataFrame(rows, columns=['pID', 'relative_path', 'label'])
    df_wide = pd.DataFrame(wide)

    folds = list(StratifiedKFold(5, shuffle=True, random_state=2022).split(pIDs, labels))   # 베이스라인과 같은 fold
    ks = range(5) if a.fold == 'all' else [int(a.fold)]
    os.makedirs(a.out_folder, exist_ok=True)
    with open(os.path.join(a.out_folder, 'args.json'), 'w') as f:
        json.dump(vars(a), f, indent=2)
    for k in ks:
        run_fold(k, folds[k][0], folds[k][1], df, df_wide, datas, labels, pIDs, a, device)


if __name__ == '__main__':
    main()
