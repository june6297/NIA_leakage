# ICCE 2027: matched 10,000-update follow-up protocol

설계일: 2026-09-12 KST. Suite ID prefix: `icce-long10k-` (identity hash 결속).
실행 root: `icce_2027/long_budget_36/`.

이 비교는 ICCE v4의 2,000-update 결과를 확인한 뒤 계획한 **후속 학습 예산·스케줄 민감도 분석**이다.
기존 결과에 대해 사전 등록되었던 confirmatory 실험으로 소급해서 설명하지 않는다.
사용자는 이 36회 설계·코드·수동 학습 명령 준비를 요청했으며, 장시간 학습은 사용자가 직접 시작한다.
새 결과를 보기 전에 이 문서, 설정, 실행 matrix 및 소스·데이터 결속을 준비 단계에서 동결한다.

## 질문과 실행 matrix

동일 평가자료와 매칭된 학습 풀을 유지하면서, 실행당 처리 예제 예산을 5배로 늘렸을 때
A/E1000/X의 대응 차이가 어떻게 나타나는지 확인한다.

| 조건 | 실행 selector | 학습자료 구성 | 실행 수 |
| --- | --- | --- | ---: |
| A | `adjacent` | 평가 W의 인접 TS 학습 노출 허용 | 12 |
| E1000 | `embargo_1000ms` | 평가 프레임 전후 1,000 ms 이내 같은 W·날짜 TS 제외 | 12 |
| X | `w_excluded` | 평가 W의 TS 전체 제외, 고정된 같은 설계 셀 짝 W 대체 | 12 |

총 **3조건 × folds 0/1/2/3 × seeds 17/29/41 = 36회**다.
seed 17/29/41과 기존 C3 풀 반복 0/1/2의 대응을 유지한다. E100/E500, natural pool,
추가 architecture, RGB 이외 입력 또는 새로운 평가 support는 이 suite에 포함하지 않는다.

## 유지하는 비교 조건

- 공개 68,844 paired candidates 모집단의 기존 eligibility, 영구 개발 12 W 제외 및 평가 48 W를 유지한다.
- 기존 P1T matched manifests와 fold별 동일 public VS 평가 프레임 총 6,060개를 재사용하며 재분할하지 않는다.
- fold별 후보 풀 크기 37,929 / 35,973 / 37,092 / 38,331, 공통 기반 집합 및 노출 슬롯 대체 규칙을 유지한다.
- 기존 condition-independent A2 sampler namespace와 fold/seed binding을 유지한다. epoch 내 비복원
  순열과 다음 epoch 진행 규칙도 유지한다. 동일 fold·seed 안에서 공통 기반 인덱스와 슬롯 소유 W가 정렬된다.
- RGB 640×480, RGB-view distance-defined background/normal/abnormal 및 ignore 255 규약을 유지한다.
  W는 공정 그룹이며 독립 session으로 부르지 않는다.
- DeepLabV3–ResNet50, 동일 hash의 ImageNet-1K V1 백본 가중치와 새 segmentation head 초기화를 사용한다.
  같은 fold·seed의 조건들은 초기 상태를 맞추되, 매 실행은 update 0에서 새로 시작한다.
- batch 16, AdamW, 초기 learning rate 1e-4, weight decay 1e-4, polynomial power 0.9,
  BF16, gradient clip 1.0, 균일 CE+foreground Dice 및 기존 augmentation/evaluation 구현을 유지한다.

## 새로 고정하는 예산과 checkpoint

- **optimizer_updates = 10,000; scheduler_horizon_updates = 10,000**으로 함께 고정한다.
- 실행당 처리 예제 수는 160,000개다. 36회 전체는 360,000 updates / 5,760,000 처리 예제다.
  fold 후보 풀 크기로 나눈 명목 순회량은 약 4.17–4.45회이며, 배치 경계의 drop-last 규칙은 유지한다.
- **10,000-update terminal checkpoint만 평가**한다. best-checkpoint 선택, early stopping,
  중간 평가에 따른 budget 변경을 하지 않는다. 기존 terminal-only development monitor 규칙을 유지한다.
- 기존 2,000-update checkpoint의 resume/warm-start를 하지 않는다. 기존 학습은 scheduler horizon
  2,000에서 종료됐고 새 horizon은 10,000이므로, 같은 update 수에서도 learning-rate trajectory가 다르다.
  따라서 이는 순수한 추가 업데이트 수만의 실험이 아니라 **예산과 decay horizon을 함께 늘린 비교**다.
  새 학습의 2,000-update 지점을 기존 2,000-update terminal 결과와 동일하게 취급하지 않는다.
- 10,000 updates를 수렴의 증거로 정하지 않는다. 고정된 5배 예산 점검이며 결과에 따라 예산이나
  조건·seed·fold를 골라 다시 실행하지 않는다.

## 평가변수와 분석 계획

주 지표는 기존과 동일한 **reference-positive W의 W-macro pooled RGB distance-abnormal IoU**다.
W·seed마다 평가 프레임의 valid-pixel confusion을 합산해 abnormal IoU를 계산하고, W 안에서
3 seeds를 평균한 뒤 정답 양성 **45 W** 사이에서 평균한다. 나머지 정답 음성 3 W는 인위적 IoU를
부여하지 않고 false-positive burden을 별도 기술한다. prediction-dependent support 교체는 금지한다.

새 suite 결과에 대해 다음 세 대응 대비를 모두 보고한다.

1. **A − X**: 인접 노출 허용과 짝 W 대체의 총 차이.
2. **A − E1000**: 같은 W 노출을 유지한 시간적 제외의 차이.
3. **E1000 − X**: 1초를 초과해 떨어진 같은 W 노출과 짝 W 대체의 차이.

기존 통계 규칙의 seed-first W 평균, paired W bootstrap 10,000회 및 sign-flip permutation
100,000회를 유지한다. 기존 seed binding(bootstrap 20260804, permutation 20260805)을 유지한다.
세 대비를 **이 새 suite의 Holm family**로 결과 확인 전에 지정하며, 보정 전·후 p값을 함께 보고한다.
각 대비의 95% bootstrap CI는 개별 구간이며 동시 신뢰구간으로 부르지 않는다. 기존 v4의 2,000-update
Holm 분석이 사후 분석이라는 사실은 바뀌지 않는다. 설계 셀 cluster sensitivity는 보완 분석이며
주 45 W 분석을 대체하지 않는다. 프레임·seed·fold는 독립적인 표본 수가 아니다.

기존 2,000-update 결과와 새 10,000-update 결과·대비는 별도 열/표에서 완전하게 보고하고,
방향, 크기 및 조건부 불확실성을 비교한다. 기존 checkpoint, v4 표, 매칭/자연 풀 결과는 덮어쓰거나
새 결과와 합쳐 표본 수를 늘리지 않는다. 두 예산 사이의 차이는 명시적 대응 상호작용 분석을 별도로
정의·검증하지 않는 한 기술적 비교로만 해석한다.

SESOI 또는 equivalence margin은 새로 도입하지 않는다. 비유의성/작은 점추정치는 동등성이나
시간적 노출의 무영향을 증명하지 않으며, 큰 예산에서의 같은 부호도 모든 budget에서의 안정성 또는
수렴을 입증하지 않는다. 구간은 학습된 모델과 배정된 fold에 조건부이며, 새 분할·재학습·외부 데이터의
불확실성을 포함하지 않는다. 음수/무효과 결과와 실패 identity도 숨기지 않는다.

## 실행·기록·실패 처리

- 사용자가 foreground 또는 nohup 직접 Python 명령으로 한 identity씩 시작한다.
  물리 GPU, 실행 순서와 동시 실행 수는 사용자 결정이며 자동 스케줄러를 두지 않는다.
- config, manifest, pretrained weights, sampler, source snapshot, runtime와 checkpoint provenance는
  runner가 자동 검증·저장한다. GPU 숫자와 수동 명령 worklist는 과학적 설정 동결에서 제외한다.
- 원본 데이터, 기존 실행 중인 프로세스, `leakage_72` 및 다른 extension 결과를 수정하지 않는다.
- 출력은 `runs/{condition}/fold{fold}/seed{seed}/attempts/attempt_0001`에서 시작하며 append-only다.
  학습 identity basename은 `long10k_{condition}_fold{fold}_seed{seed}`다.
- 기존 lifecycle을 유지한다. 첫 optimizer step 전 실패는 새 attempt로 실행할 수 있다.
  첫 step 후 실패는 자동 retry/resume하거나 동일 identity 결과를 대체하지 않는다.
  NaN/Inf/data 오류를 무시하거나 batch를 조용히 건너뛰지 않는다.
- 사용자 실행 명령은 terminal 학습 뒤 기존 per-run 평가까지 수행한다. suite 전체의 결과 집계·해석은
  별도 요청 시 수행한다. 준비 단계에서는 학습/실데이터 추론/결과 집계를 시작하지 않는다.
