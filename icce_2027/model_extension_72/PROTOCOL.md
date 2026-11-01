# ICCE 2027: 두 RGB 모델의 매칭 비교 72회

설계일: 2026-09-27 KST. 실행 root: `icce_2027/model_extension_72/`.

이 suite는 기존 DeepLabV3–ResNet50의 2,000/10,000-update 결과를 관찰한 뒤 계획한
**모델 확장 후속 연구**다. 기존 연구 전체가 처음부터 세 모델로 사전 등록되었다고 설명하지 않는다.
새 두 모델의 결과를 보기 전에 이 프로토콜, 설정, matrix, 소스와 데이터 결속을 동결한다.
사용자가 구현과 실행 명령 준비를 요청했으며, 실제 장시간 학습은 사용자가 직접 시작한다.

## 연구 질문과 모델

동일한 평가 프레임과 매칭된 학습 풀에서 관찰된 A/E1000/X의 대응 차이가
DeepLabV3–ResNet50 이외의 RGB segmentation 모델에서도 나타나는지 확인한다.

| 모델 | 역할 | 이번 새 실행 |
| --- | --- | ---: |
| DeepLabV3–ResNet50 | 기존 10,000-update 기준 블록; 결과와 provenance 보존 | 0 |
| SegFormer-B0 | 계층형 Transformer encoder와 SegFormer decoder | 36 |
| U-Net–ResNet50 | ResNet50 encoder와 skip-connection decoder | 36 |

새 실행은 **2모델 × 3조건 × folds 0/1/2/3 × seeds 17/29/41 = 72회**다.
기존 DeepLab 36회와 나란히 보고하면 10,000-update 비교는 총 3모델 108회다.
이는 108개의 독립 통계 표본을 뜻하지 않는다. 기존 2,000-update matched/natural 결과는 별도 블록으로 유지한다.

SegFormer-B0는 고정된 ImageNet encoder 가중치와 새 decoder를 사용한다.
다른 segmentation 데이터셋에서 fine-tuning된 decoder/checkpoint를 가져오지 않는다.
U-Net–ResNet50는 기존 DeepLab과 동일한 ImageNet-1K V1 ResNet50 가중치 원본을 사용하되,
encoder stride 및 decoder 구조가 다르다. 각 모델의 정확한 구현과 자산 hash를 provenance에 기록한다.
legacy `case3/` 모델의 학습 checkpoint나 결과를 재사용하지 않는다.

이 실험의 목적은 **각 모델 안에서 평가 조건에 따른 차이를 재검증**하는 것이다.
모델마다 최적 hyperparameter를 탐색하거나 모델 순위를 최대화하는 benchmark가 아니다.
모델 간 구조, 사전학습 자산, parameter 수와 계산량이 모두 같다고 주장하지 않는다.
같은 update 수는 같은 FLOPs·벽시계 시간이나 각 모델의 수렴을 뜻하지 않는다.

## 비교 조건과 데이터

| 조건 | selector | 학습자료 구성 | 모델당 실행 수 |
| --- | --- | --- | ---: |
| A | `adjacent` | 평가 W의 같은 날짜 인접 TS 노출 허용 | 12 |
| E1000 | `embargo_1000ms` | 모든 평가 프레임으로부터 같은 W·날짜의 간격이 1,000 ms를 초과하는 TS | 12 |
| X | `w_excluded` | 평가 W의 TS 전체 제외, 고정된 같은 설계 셀 twin W로 슬롯 대체 | 12 |

- 공개 68,844 RGB–IR paired candidates의 기존 RGB eligibility와 permanent-development 12 W 제외를 유지한다.
- 평가 48 W, public VS 6,060프레임과 기존 4-fold 배정을 변경하지 않는다.
- 기존 matched pool, common-base/exposure-slot 및 twin-W 교체 규칙을 재사용한다.
  fold별 학습 풀 크기는 37,929 / 35,973 / 37,092 / 38,331이다.
- seed 17/29/41과 C3 pool replicate 0/1/2 대응을 유지한다. seed 반복을 순수한 optimizer 변동으로만 해석하지 않는다.
- 같은 fold·seed에서 모델과 조건에 걸쳐 기존 A2 sampler namespace와 sample-position schedule을 유지한다.
  epoch 내 비복원 순열, drop-last와 epoch 이월 규칙도 유지한다.
- W는 공정 그룹이다. 독립 촬영 session이나 외부 공장이라고 부르지 않는다.
- RGB 입력 640×480, RGB-view distance-defined background/normal/abnormal과 ignore 255를 유지한다.
  IR·metadata를 입력하지 않으며 sensor-specific label을 섞지 않는다.
- 기존 RGB augmentation과 joint image/mask geometry, nearest-neighbor mask resize를 유지한다.

학습 풀 크기와 평가 support를 통제해도 twin replacement에 따른 배경·취득 조건·정답 비율의
변화까지 제거되는 것은 아니다. A−E1000과 E1000−X를 순수한 시간·identity 인과효과로 분해하지 않는다.

## 학습·평가 예산

- **10,000 optimizer updates, batch 16, 처리 예제 160,000개/실행**으로 고정한다.
  새 72회는 720,000 updates / 11,520,000 처리 예제다.
- AdamW, 초기 learning rate 1e-4, weight decay 1e-4, polynomial power 0.9,
  scheduler horizon 10,000, BF16, gradient clip 1.0, 균일 CE+foreground Dice를 유지한다.
- 같은 모델·fold·seed의 A/E1000/X는 동일한 전체 초기 상태를 사용한다. 다른 모델끼리 동일한
  초기 tensor를 가졌다고 주장하지 않는다. 각 실행은 update 0에서 독립적으로 시작한다.
- **10,000-update terminal checkpoint만 평가**한다. best checkpoint, early stopping,
  외부 평가 성능에 따른 모델 선택·예산 연장·조건 변경을 하지 않는다.
- permanent-development monitor는 기존 terminal-only 규칙을 유지한다.
  주 IoU는 threshold-free argmax 결과이며, 보조 frame-event threshold는 기존 규칙대로
  permanent-development monitor에서만 정한다.
- 준비 검증의 합성 입력 forward/backward는 계산·메모리·수치 유효성 확인용이다.
  실제 데이터의 learning curve, 모델별 최적화 또는 수렴 증거로 사용하지 않는다.
- global conda 환경을 바꾸지 않는다. 로컬 모델 코드와 고정 자산을 사용하고 runtime 버전을 기록한다.
  각 모델 블록 안에서 runtime 차이가 발견되면 무시하지 않고 드러내어 검토한다.

기존 DeepLab 블록과 새 모델 블록의 절대 점수 차이는 기술적으로 보고한다.
서로 다른 실행 시점의 runtime 차이 등을 통제한 architecture-only 인과효과나 SOTA 우위로 주장하지 않는다.
기존 2,000/10,000-update 결과 사이의 runtime 차이 공개도 유지한다.

## 주 지표와 다중 비교

주 지표는 **reference-positive W의 W-macro pooled RGB distance-abnormal IoU**다.
W·seed마다 모든 평가 프레임의 valid-pixel confusion을 합산하고 abnormal IoU를 구한다.
각 W에서 seeds 17/29/41을 평균한 후 정답 양성 **45 W** 사이에서 평균한다.
정답 음성 3 W의 false-positive burden은 별도로 보고한다.

새 두 모델에 대해 다음 세 대비를 각각 계산한다.

1. A−X: `adjacent_minus_w_excluded`
2. A−E1000: `adjacent_minus_embargo_1000ms`
3. E1000−X: `embargo_1000ms_minus_w_excluded`

**새 두 모델의 총 6개 대비를 하나의 Holm family로 사전 고정**한다.
machine-readable 이름은 `{model_name}:{contrast_name}`이다.
보정 전 p값과 Holm 보정 p값을 모두 보고한다. 모델마다 세 대비만 따로 보정해
추가 모델 선택에 따른 다중성을 축소하지 않는다. 기존 DeepLab 분석의 family와 결과는 그대로 보존하며,
기존 결과와 새 결과를 합쳐 9개 대비의 사전 계획으로 소급해서 설명하지 않는다.

각 대비에 W-level paired percentile bootstrap 10,000회(seed 20260804)와
two-sided paired sign-flip permutation 100,000회(seed 20260805)를 사용한다.
각 95% CI는 개별 구간이며 동시 신뢰구간이 아니다. design-cell cluster sensitivity는 보조로 보고한다.
W는 학습 모델을 공유하고 fold의 학습 자료는 겹친다. 따라서 이 구간은 학습된 모델과 고정된 fold에
조건부이며, 독립 재학습·새 분할·외부 공장에 대한 전체 불확실성을 포괄하지 않는다.

모델 간 대비 차이는 기술적으로 비교한다. 이 설계는 모델×조건 interaction test나 모델 간
대응 우월성 검정을 사전 고정하지 않는다. 효과 방향이 다르거나 무효과·음수인 경우도 모두 보고한다.
SESOI/equivalence margin을 사후 도입하지 않으며, A−E1000의 비유의성은 동등성 또는 시간적 노출의
무영향을 입증하지 않는다. 프레임·seed·fold·총 실행 수를 독립 통계 표본 수로 사용하지 않는다.
보조 component/frame 지표는 기존 endpoint 정의를 유지하되 이 여섯 주 대비의 family에 섞지 않고
탐색적으로 명시한다.

## 기록과 운영

- 사용자가 직접 foreground/nohup Python 명령을 한 줄씩 실행한다.
  GPU 번호·실행 순서·동시 실행 수는 사용자 결정이며 자동 스케줄러를 두지 않는다.
- config·manifest·pretrained weights·초기 상태·sampler·source snapshot·runtime·terminal checkpoint
  provenance를 자동으로 검증·저장한다. 사용자에게 별도의 authorization/hash 명령을 요구하지 않는다.
- GPU 숫자와 편집용 명령 목록의 행 순서는 과학적 설정 동결에서 제외한다.
- 결과는 `runs/{model_name}/{condition}/fold{fold}/seed{seed}/attempts/attempt_0001/`부터 append-only로 기록한다.
  로그 identity는 `rgb10k_{model_name}_{condition}_fold{fold}_seed{seed}`다.
- 원자료, 기존 학습 프로세스, `long_budget_36`, v4/v5 및 다른 suite 결과를 수정하지 않는다.
- 첫 optimizer step 전 실패는 제외 사유를 보존한 새 attempt로 다시 시작할 수 있다.
  첫 step 이후 실패는 자동 retry/resume하거나 동일 identity의 결과를 다른 실행으로 대체하지 않는다.
  NaN/Inf/data 오류는 fail-fast로 처리하며 batch를 조용히 skip하지 않는다.
- 개별 명령은 학습과 terminal 평가까지 수행한다. 전체 결과의 집계·해석과 원고 반영은
  사용자가 별도로 요청한 뒤 진행한다. 준비 단계에서는 장시간 학습이나 실데이터 추론을 시작하지 않는다.
