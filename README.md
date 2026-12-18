# 소아 심잡음 분류 (PhysioNet Challenge 2022 Task 1) — 6조 코드·모델

딥러닝프로그래밍 6조 (이선형, 이태오, 유재원). 공개 학습 데이터 942명으로 Present / Unknown / Absent 를 환자 단위로 분류.
세 폴더는 진행 순서대로 **베이스라인 재현 → SVDD 시도(실패) → MIL 개선 모델**이다.

## 결과 요약 (공개 942명, 환자 단위 5-fold, 분할 StratifiedKFold(5, shuffle=True, random_state=2022))

| 모델 | WA | Macro F1 | Absent→Present 오탐 | Unknown 맞힘 (68명 중) | Present 맞힘 (179명 중) |
|---|---|---|---|---|---|
| 1. HearHeart 재현 (베이스라인) | 0.792 | 0.615 | 95 | 14 | 160 |
| 2. Deep SVDD (fold 0만) | Unknown 구분 AUC 0.469 (무작위 수준) | | | | |
| 3. MIL (seed 3개 확률 평균) | 0.812 | 0.700 | 22 | 23 | 150 |

WA = 대회 공식 가중 정확도 (Present ×5, Unknown ×3, Absent ×1). 판정은 argmax, 검증 fold로 고른 값 없음.

## 폴더 구조

```
1_baseline_HearHeart/   챌린지 1위 HearHeart 원본 코드를 그대로 재현 (원본 폴더명 PCG_submit)
2_SVDD_attempt/         Unknown을 이상탐지(Deep SVDD)로 풀려던 시도. 실패해서 접음
3_MIL/                  최종 개선 모델 (환자 단위 MIL + 심음 구간 보조학습) + 추가 실험
training_data/          (저장소에는 없음) 공개 학습 데이터 942명을 받아서 여기에 둔다
```
원래 작업 폴더 이름이 PCG_submit_svdd 였지만, SVDD 시도 후 같은 폴더에서 MIL을 만들어서 이름과 내용이 달랐다. 여기서는 단계별로 나눴다.
데이터는 용량(573MB) 때문에 저장소에 넣지 않았다. [PhysioNet 2022 Challenge 데이터](https://physionet.org/content/circor-heart-sound/1.0.3/)(CirCor DigiScope v1.0.3)의 `training_data` 폴더를 받아 저장소 맨 위에 `training_data/`로 두고, 각 폴더 안에서 실행할 때 데이터 경로를 `../training_data`로 주면 된다.

---

## 1_baseline_HearHeart — 베이스라인 재현

HearHeart(Lu et al., CinC 2022) 공개 코드. **원본에서 바꾼 것은 requirements.txt에 librosa==0.9.1 등 버전 고정뿐**이고, 모델·학습·판정 코드는 원본 그대로다.

| 파일 | 내용 |
|---|---|
| `team_code.py`, `base_model.py`, `dataset.py`, `utils.py`, `validate.py`, `evaluation.py` | HearHeart 원본 (녹음 15초 조각 → CNN → 녹음별 판정 → "하나라도 Present면 Present" 규칙) |
| `train_model.py`, `run_model.py`, `evaluate_model.py`, `helper_code.py`, `Dockerfile`, `LICENSE` | 챌린지 공식 틀 (수정 금지 파일) |
| `README_challenge_template.md` | 챌린지 예제 README 원문 (우리 설명 아님) |
| `model/model_best_{0-4}.pth.tar` | fold별 검증 성능이 가장 좋았던 심잡음 모델 5개 |
| `model/last{0-4}.pth.tar` | fold별 마지막 epoch 모델 5개 |
| `model/outcome_model_{0-4}.sav` | Task 2(임상 결과) RandomForest 5개 — 이번 과제 범위 밖 |
| `cv_eval.py` → `cv_summary.csv`, `cv_predictions.csv` | 대회 방식(환자 단위) 5-fold 평가. **WA 0.792** |
| `paper_cv_eval.py` → `paper_cv_table.csv` | 논문 Table과 같은 녹음 단위 채점 재계산 (평균 0.813, 논문 0.793 ± 0.03 범위 안 → 재현 확인) |
| `postprocess_eval.py` → `postprocess_summary.csv`, `oof_recording_probs.pkl` | 재학습 없이 판정 규칙만 바꿔본 비교 (R0 = 원래 규칙) |
| `unknown_check.py`, `tsne_check.py` (+ csv, png) | SVDD 시도 전 사전 확인: 베이스라인 특징 공간에서 Unknown이 바깥에 있는지 (PCA, t-SNE) |

실행 (이 폴더 안에서): `python train_model.py ../training_data model` → `python cv_eval.py ../training_data model`

## 2_SVDD_attempt — Deep SVDD 시도 (실패)

Present·Absent만 학습하고, 그 분포에서 멀리 있는 환자를 Unknown으로 판정하려던 시도. HearHeart CNN 구조에 복원(디코더) + SVDD 학습을 붙임. 파일럿(fold 0)에서 **Unknown 구분 AUC 0.469**로 무작위 수준이라 중단.
결론: Unknown은 낯선 소리가 아니라 Absent 바로 옆의 애매한 환자 → 이후 MIL에서 Unknown을 정답 클래스로 직접 학습.

| 파일 | 내용 |
|---|---|
| `svdd_train.py` | SVDD 학습 (1단계 복원+분류, 2단계 SVDD) |
| `svdd_eval.py` | 평가 (경계 R 선택, WA·AUC, 그림) |
| `svdd_out/fold0/model.pt` | fold 0 파일럿 모델 |
| `svdd_out/svdd_summary.csv`, `svdd_score_violin.png`, `svdd_tsne_fold0.png` | 결과 |
| 나머지 .py | 당시 사용한 HearHeart 모듈 (`team_code.py`는 HearHeart 원본) |

## 3_MIL — 최종 개선 모델

환자 1명의 녹음 1~6개를 한 묶음(bag)으로 넣고 환자를 P/U/A로 직접 판정.
구조: 녹음별 log-Mel(64밴드, 8초) → CNN 4블록 → BiGRU → 시간 attention → 청진 위치 임베딩 → gated attention MIL + max pooling + 인적정보(12차원) → 3클래스.
학습 때만 보조 과제 2개: 프레임별 심음 구간(S1/수축기/S2/이완기, .tsv 라벨), 녹음별 판정(심잡음 위치 녹음만 Present).
손실 = 환자 CE(클래스 가중치 3:3:1, label smoothing 0.05) + 0.5 × 녹음 CE + 0.3 × 구간 CE. AdamW + OneCycle, 60 epoch 고정, EMA(0.995), batch 16.

### 코드

| 파일 | 내용 |
|---|---|
| `mil_prep.py` | 전처리: 녹음 → log-Mel, 구간 라벨, 인적정보 → `mil_cache.pt` |
| `mil_train.py` | 모델 정의와 학습. `--fold all`(5-fold OOF) 또는 `--fold full`(942명 전체) |
| `mil_eval.py` | 5-fold OOF 평가. seed 여러 개를 주면 확률 평균 앙상블 |
| `mil_predict.py` | 저장된 모델로 새 데이터 예측 (.tsv 불필요) |
| `team_code.py` (+ `train_model.py`, `run_model.py` 등) | 챌린지 제출 형식으로 MIL을 감싼 것. Task 2는 HearHeart RandomForest 그대로 |
| `mil_train_exp.py` | 구성 요소 제거/추가 실험용 (mil_train.py를 import, 원본 수정 없음) |
| `exp_eval.py`, `exp_attn.py`, `exp_report.py`, `exp_run_chain.sh` | 실험 평가, attention 분석, 결과 문서 생성, 순차 실행 |
| `exp_results.md`, `exp_notes.md` | 추가 실험 결과 정리와 구현 설명 |

### 데이터 캐시
`mil_cache.pt` (448MB)는 GitHub 파일 크기 제한 때문에 저장소에 없다. `python mil_prep.py ../training_data mil_cache.pt`로 한 번 만들면 된다.

### 모델 파일 — 무엇이 다른가

| 파일 | 학습 데이터 | 용도 |
|---|---|---|
| `model_mil/murmur_mil.pt` | 942명 전체, seed 0 | **최종 모델.** 챌린지 형식 `run_model.py`로 바로 예측 (같은 폴더 `outcome_model_*.sav`는 Task 2 RandomForest) |
| `mil_model/full_seed0/model.pt` | 942명 전체, seed 0 | 같은 설정의 최종 모델을 `mil_train.py --fold full`로 따로 저장한 것. `mil_predict.py`용 |
| `exp_mil/attn/model_fold{0-4}.pt` | fold k를 뺀 4 fold, seed 0 | 5-fold 교차검증 모델. fold k 모델로 fold k 환자를 예측하면 seed 0 결과(WA 0.818)와 attention 분석이 재현됨 |

- 발표의 0.812는 seed 0·1·2 각각의 5-fold 예측 확률(`mil_out/seed*/oof_fold*.npz`)을 평균한 앙상블 결과다. seed 1·2는 예측 결과만 저장했고 모델 파일은 없다.
- 최종 모델 두 개는 학습 데이터 전체로 학습했으므로 성능 평가에는 쓰지 않는다.

### 결과 파일

| 위치 | 내용 |
|---|---|
| `mil_out/seed{0,1,2}/` | seed별 5-fold 검증 예측(oof_fold*.npz)과 학습 로그 |
| `mil_out/scores_summary.csv` | seed별·앙상블 점수 (WA, Macro F1, 클래스별 F1 등) |
| `mil_seed*.log`, `mil_full_seed0.log` | 학습 콘솔 로그 |
| `exp_mil/no_seg/` | 심음 구간 보조학습 제거 → WA 0.786 (5/5 fold 하락, p=0.004) |
| `exp_mil/no_hw/` | 키·몸무게 제거 → 0.815 (차이 없음) |
| `exp_mil/noise_aug/` | 잡음 증강 추가 → 0.806 (차이 없음) |
| `exp_mil/attn/` | 기준 재학습 + attention 저장. `attn_analysis.md`, `fig_attn_box.png`, `fig_attn_patients.png` |
| `exp_mil/scores_*.csv`, `table.md` | 실험 비교표 |

### 실행 예시
```
python mil_prep.py ../training_data mil_cache.pt        # 전처리 캐시 생성 (처음 한 번)
python mil_train.py mil_cache.pt mil_out --seed 0       # 5-fold, OOF 저장
python mil_eval.py mil_out/seed0 mil_out/seed1 mil_out/seed2
python mil_train.py mil_cache.pt mil_model --fold full --seed 0
python mil_predict.py mil_model/full_seed0/model.pt 데이터폴더 결과.csv
```
환경: Python 3.12, PyTorch 2.x (CUDA), torchaudio. 4GB GPU 노트북에서 fold당 14~19분, GPU 메모리 최대 약 1.2GB.
`requirements.txt`는 챌린지 틀 기준이라 MIL에 필요한 torch 버전은 따로 맞춰야 한다.

## 알려진 한계
- 공개 데이터 942명 교차검증만 했고 외부 데이터 검증은 없다.
- 두 캠페인(2014, 2015)에 모두 참여한 같은 아이 57쌍이 다른 fold로 나뉘어 있고, 스펙트로그램 표준화 통계를 라벨 없이 942명 전체로 계산했다. 베이스라인도 같은 분할이라 비교는 공정하지만 두 점수 모두 약간 높게 나왔을 수 있다.

## 출처
- 베이스라인: HearHeart (Lu et al., CinC 2022) 공개 코드
- 챌린지 틀(`helper_code.py`, `evaluate_model.py`, `train_model.py`, `run_model.py` 등): PhysioNet Challenge 2022 예제 코드 (BSD 2-Clause, 각 폴더 `LICENSE`)
- 데이터: CirCor DigiScope Phonocardiogram Dataset (Oliveira et al., 2022), PhysioNet
