#!/usr/bin/env python
# 환자 단위 3클래스(Present/Unknown/Absent) 지도학습 + Multiple Instance Learning
#
#   python mil_train.py mil_cache.pt mil_out --seed 0            # 5-fold 전부, OOF 확률 저장
#   python mil_train.py mil_cache.pt mil_out --seed 0 --fold 0   # 한 fold만
#
# 구조
#   녹음 인코더 : log-mel(64x T) -> CNN 4블록 -> 주파수 풀링 -> BiGRU -> 프레임 특징
#     - 보조 과제1: 프레임마다 심음 구간(S1/수축기/S2/이완기) 맞히기 (tsv 라벨, 학습 때만 사용)
#     - 보조 과제2: 녹음 단위 3클래스 (Present 환자는 잡음 위치 녹음만 P, 나머지 위치는 라벨 없음)
#     - 시간축 attention pooling -> 녹음 임베딩 + 청진 위치 임베딩
#   환자 헤드   : 녹음 임베딩들을 gated attention MIL로 묶고 + 나이/성별/키/몸무게 -> 3클래스
#   잡음 증강 없음 (Unknown의 단서인 녹음 품질 정보를 지우지 않으려고)
#   모델 선택에 검증 fold를 쓰지 않음: 정해진 epoch 학습 후 EMA 가중치 사용
import os, sys, argparse, random, time, json, copy
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold

CLASSES = ['Present', 'Unknown', 'Absent']
FPS = 50


# ---------------- 데이터 ----------------
def rec_label(p, r):
    if p['murmur'] == 'Present':
        return 0 if r['murmur_loc'] else -1
    return CLASSES.index(p['murmur'])


def crop(mel, seg, T, train):
    L = mel.shape[1]
    if L >= T:
        s = random.randint(0, L - T) if train else (L - T) // 2
        m, g, valid = mel[:, s:s + T], (None if seg is None else seg[s:s + T]), torch.ones(T, dtype=torch.bool)
    else:
        m = F.pad(mel, (0, T - L)); valid = torch.arange(T) < L
        g = None if seg is None else F.pad(seg.long(), (0, T - L))
    return m, g, valid


class PatientDS(torch.utils.data.Dataset):
    def __init__(self, pats, stats, T, train):
        self.p, self.T, self.train = pats, T, train
        self.mu, self.sd = stats['mean'], stats['std']

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        p = self.p[i]; out = []
        for r in p['recs']:
            mel = (r['mel'].float() - self.mu) / self.sd
            m, g, v = crop(mel, r['seg'], self.T, self.train)
            m = m * v                                     # 패딩 구간은 0
            if self.train:
                m = m + 0.3 * torch.randn(1)              # 작은 게인 변화 (dB 이동)
                for _ in range(2):                        # SpecAugment (약하게)
                    f0 = random.randint(0, 63 - 6); m[f0:f0 + random.randint(0, 6)] = 0
                    t0 = random.randint(0, self.T - 25); m[:, t0:t0 + random.randint(0, 25)] = 0
            seg = torch.full((self.T,), -1, dtype=torch.long) if g is None else g.long()
            seg[~v] = -1
            seg[seg == 0] = -1                            # 0 = 라벨 없음
            out.append((m, seg - 1, v, r['loc'], rec_label(p, r)))   # 구간 1~4 -> 0~3
        return out, torch.from_numpy(p['wide']), CLASSES.index(p['murmur'])


def collate(batch):
    R = max(len(b[0]) for b in batch); B = len(batch)
    T = batch[0][0][0][0].shape[1]
    x = torch.zeros(B, R, 64, T); seg = torch.full((B, R, T), -2, dtype=torch.long)
    valid = torch.zeros(B, R, T, dtype=torch.bool); loc = torch.zeros(B, R, dtype=torch.long)
    rl = torch.full((B, R), -1, dtype=torch.long); rmask = torch.zeros(B, R, dtype=torch.bool)
    for i, (recs, _, _) in enumerate(batch):
        for j, (m, s, v, l, y) in enumerate(recs):
            x[i, j], seg[i, j], valid[i, j], loc[i, j], rl[i, j], rmask[i, j] = m, s, v, l, y, True
    seg[seg < 0] = -100
    wide = torch.stack([b[1] for b in batch]); y = torch.tensor([b[2] for b in batch])
    return x, seg, valid, loc, rl, rmask, wide, y


# ---------------- 모델 ----------------
def block(ci, co, pool):
    return nn.Sequential(nn.Conv2d(ci, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                         nn.Conv2d(co, co, 3, padding=1, bias=False), nn.BatchNorm2d(co), nn.ReLU(inplace=True),
                         nn.MaxPool2d(pool), nn.Dropout(0.1))


class Net(nn.Module):
    def __init__(self, d=128, nwide=12):
        super().__init__()
        self.cnn = nn.Sequential(block(1, 32, (2, 2)), block(32, 64, (2, 2)), block(64, 128, (2, 1)),
                                 block(128, 128, (2, 1)))          # F 64->4, T /4 (12.5 프레임/초)
        self.gru = nn.GRU(128, d // 2, batch_first=True, bidirectional=True)
        self.seg_head = nn.Linear(d, 4)
        self.att_t = nn.Linear(d, 1)
        self.loc = nn.Embedding(5, d)
        self.rec_head = nn.Linear(d, 3)
        self.att_v, self.att_u, self.att_w = nn.Linear(d, d), nn.Linear(d, d), nn.Linear(d, 1)
        self.wide = nn.Sequential(nn.Linear(nwide, 32), nn.ReLU())
        self.pat_head = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * d + 32, 64), nn.ReLU(), nn.Linear(64, 3))

    def encode(self, x, valid):
        # x [N, 64, T], valid [N, T] -> 프레임 특징 [N, T/4, d], 녹음 임베딩 [N, d]
        h = self.cnn(x.unsqueeze(1))                       # [N, C, 4, T/4]
        h = (h.mean(2) + h.amax(2)).transpose(1, 2)        # [N, T/4, C]
        h, _ = self.gru(h)
        v = valid[:, ::4][:, :h.shape[1]]
        a = self.att_t(h).squeeze(-1).masked_fill(~v, -1e4).softmax(1)
        return h, (a.unsqueeze(-1) * h).sum(1)

    def patient(self, e, loc, rmask, wide):
        # e [B, R, d]
        e = e + self.loc(loc)
        a = self.att_w(torch.tanh(self.att_v(e)) * torch.sigmoid(self.att_u(e))).squeeze(-1)
        a = a.masked_fill(~rmask, -1e4).softmax(1)
        pooled = (a.unsqueeze(-1) * e).sum(1)
        mx = e.masked_fill(~rmask.unsqueeze(-1), -1e4).amax(1)
        return self.pat_head(torch.cat([pooled, mx, self.wide(wide)], 1)), self.rec_head(e)

    def forward(self, x, valid, loc, rmask, wide):
        B, R, Fq, T = x.shape
        flat = rmask.view(-1)
        h, e = self.encode(x.view(B * R, Fq, T)[flat], valid.view(B * R, T)[flat])
        E = torch.zeros(B * R, e.shape[1], device=x.device, dtype=e.dtype); E[flat] = e
        pl, rl = self.patient(E.view(B, R, -1), loc, rmask, wide)
        return pl, rl, self.seg_head(h), flat


# ---------------- 학습 / 추론 ----------------
def train_fold(tr, stats, a, device, log):
    model = Net().to(device)
    ema = copy.deepcopy(model).eval()
    for q in ema.parameters():
        q.requires_grad_(False)
    dl = torch.utils.data.DataLoader(PatientDS(tr, stats, a.crop * FPS, True), batch_size=a.batch, shuffle=True,
                                     drop_last=True, collate_fn=collate, num_workers=a.workers,
                                     persistent_workers=a.workers > 0)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps = a.epochs * len(dl)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    cw = torch.tensor(a.cw, device=device)
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); acc = np.zeros(3); n = 0
        for x, seg, valid, loc, rlab, rmask, wide, y in dl:
            x, seg, valid, loc, rlab, rmask, wide, y = [t.to(device, non_blocking=True) for t in
                                                        (x, seg, valid, loc, rlab, rmask, wide, y)]
            with torch.autocast(x.device.type, dtype=torch.float16, enabled=x.device.type == 'cuda'):
                pl, rl, sl, flat = model(x, valid, loc, rmask, wide)
            pl, rl, sl = pl.float(), rl.float(), sl.float()
            l_p = F.cross_entropy(pl, y, weight=cw, label_smoothing=0.05)
            l_r = F.cross_entropy(rl.view(-1, 3), rlab.view(-1), weight=cw, ignore_index=-1)
            s_t = seg.view(-1, seg.shape[-1])[flat][:, ::4][:, :sl.shape[1]]
            l_s = F.cross_entropy(sl.reshape(-1, 4), s_t.reshape(-1), ignore_index=-100)
            loss = l_p + a.w_rec * l_r + a.w_seg * l_s
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt); scaler.update(); sch.step()
            with torch.no_grad():
                dcy = min(a.ema, (1 + n + ep * len(dl)) / (10 + n + ep * len(dl)))
                for pe, pm in zip(ema.state_dict().values(), model.state_dict().values()):
                    if pe.dtype.is_floating_point:
                        pe.mul_(dcy).add_(pm.detach(), alpha=1 - dcy)
                    else:
                        pe.copy_(pm)
            acc += [l_p.item(), l_r.item(), l_s.item()]; n += 1
        msg = f'  ep {ep + 1}/{a.epochs}  환자 {acc[0] / n:.3f}  녹음 {acc[1] / n:.3f}  구간 {acc[2] / n:.3f}  ({time.time() - t0:.0f}s)'
        print(msg, flush=True); log.append(msg)
    return ema


@torch.no_grad()
def predict(model, pats, stats, device, win=8, hop=4):
    # 녹음을 win초 창(hop초 간격)으로 나눠 임베딩 평균 -> 학습 때(한 창 = 한 녹음 임베딩)와 맞춤
    model.eval(); W, H = win * FPS, hop * FPS
    mu, sd = stats['mean'].to(device), stats['std'].to(device)
    P, Rp = [], []
    for p in pats:
        es = []
        for r in p['recs']:
            mel = (r['mel'].to(device).float() - mu) / sd
            L = mel.shape[1]
            starts = list(range(0, max(L - W, 0) + 1, H))
            xs, vs = [], []
            for s in starts:
                m = mel[:, s:s + W]; v = torch.arange(W, device=device) < m.shape[1]
                xs.append(F.pad(m, (0, W - m.shape[1]))); vs.append(v)
            with torch.autocast(mel.device.type, dtype=torch.float16, enabled=mel.device.type == 'cuda'):
                _, e = model.encode(torch.stack(xs), torch.stack(vs))
            es.append(e.float().mean(0))
        e = torch.stack(es).unsqueeze(0)
        loc = torch.tensor([[r['loc'] for r in p['recs']]], device=device)
        rmask = torch.ones(1, len(p['recs']), dtype=torch.bool, device=device)
        pl, rl = model.patient(e, loc, rmask, torch.from_numpy(p['wide']).to(device).unsqueeze(0))
        P.append(pl.softmax(1)[0].cpu().numpy()); Rp.append(rl.softmax(-1)[0].cpu().numpy())
    return np.stack(P), Rp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cache'); ap.add_argument('out')
    ap.add_argument('--fold', default='all'); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=60); ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--crop', type=int, default=8, help='학습 crop 길이(초)')
    ap.add_argument('--lr', type=float, default=2e-3); ap.add_argument('--wd', type=float, default=1e-2)
    ap.add_argument('--cw', type=float, nargs=3, default=[3.0, 3.0, 1.0], help='P U A 손실 가중치')
    ap.add_argument('--w_rec', type=float, default=0.5); ap.add_argument('--w_seg', type=float, default=0.3)
    ap.add_argument('--ema', type=float, default=0.995); ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--save_model', action='store_true')
    a = ap.parse_args()
    device = torch.device('cuda:0')
    D = torch.load(a.cache, weights_only=False)
    pats, stats = D['patients'], D['stats']
    labels = np.array([CLASSES.index(p['murmur']) for p in pats])
    pids = [p['pid'] for p in pats]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=2022).split(pids, labels))  # 기존 실험과 같은 fold
    if a.fold == 'full':
        # 제출용 최종 모델: 환자 942명 전체로 학습 (검증 없음, 설정은 5-fold에서 검증한 그대로)
        out = os.path.join(a.out, f'full_seed{a.seed}'); os.makedirs(out, exist_ok=True)
        json.dump(vars(a), open(os.path.join(out, 'args.json'), 'w'), indent=2)
        random.seed(a.seed * 100 + 99); np.random.seed(a.seed * 100 + 99); torch.manual_seed(a.seed * 100 + 99)
        print(f'===== seed {a.seed} 전체 데이터: 학습 환자 {len(pats)} =====', flush=True)
        log = []
        model = train_fold(pats, stats, a, device, log)
        torch.save({'model': model.state_dict(), 'stats': stats, 'classes': CLASSES, 'args': vars(a)},
                   os.path.join(out, 'model.pt'))
        open(os.path.join(out, 'log.txt'), 'w', encoding='utf-8').write('\n'.join(log))
        print(f'저장: {out}/model.pt', flush=True)
        return
    out = os.path.join(a.out, f'seed{a.seed}'); os.makedirs(out, exist_ok=True)
    json.dump(vars(a), open(os.path.join(out, 'args.json'), 'w'), indent=2)
    ks = range(5) if a.fold == 'all' else [int(a.fold)]
    for k in ks:
        random.seed(a.seed * 100 + k); np.random.seed(a.seed * 100 + k); torch.manual_seed(a.seed * 100 + k)
        tr, va = folds[k]
        print(f'===== seed {a.seed} fold {k}: 학습 환자 {len(tr)}, 검증 환자 {len(va)} =====', flush=True)
        log = []
        model = train_fold([pats[i] for i in tr], stats, a, device, log)
        P, Rp = predict(model, [pats[i] for i in va], stats, device)
        np.savez(os.path.join(out, f'oof_fold{k}.npz'), idx=va, pid=np.array(pids)[va], y=labels[va], prob=P)
        if a.save_model:
            torch.save({'model': model.state_dict(), 'stats': stats}, os.path.join(out, f'model_fold{k}.pt'))
        acc = (P.argmax(1) == labels[va]).mean()
        print(f'fold {k} 검증 argmax 정확도 {acc:.3f}', flush=True)
        open(os.path.join(out, f'log_fold{k}.txt'), 'w', encoding='utf-8').write('\n'.join(log))


if __name__ == '__main__':
    main()
