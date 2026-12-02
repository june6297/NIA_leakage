# IEEE Access 사후 분석 계획서 (T1)

작성일: 2026-12-01
상태: **고정 — 2026-12-01 사용자 승인.** 이 파일의 SHA-256과 고정 시각을 `00_JOURNAL_OUTLINE_KO.md` §13에 적어 고정한다. 이 폴더는 공개 저장소 `NIA_leakage`의 whitelist 밖이므로 git commit은 하지 않는다. A1–A3 계산은 고정 이후에만 시작한다. 분석 스크립트는 시작할 때 이 파일의 해시가 기록값과 같은지 확인하고, 다르면 멈춘다.
대상: `00_JOURNAL_OUTLINE_KO.md` §7.1의 T2(frame 경보), T3(공정 조건 subgroup), T5 중 global-pooled 재계산, T4(연산 비용 보충)

---

## 0. 지위와 열람 경계

### 0.1 지위

- 이 계획서의 분석 A1–A4는 모두 **사후(post hoc)** 분석이다. 재학습, 재추론, checkpoint 접근은 없다.
- confirmatory endpoint(W-macro pooled abnormal IoU), 세 Holm family, 기존 표·구간은 바꾸지 않는다.
- 보고하는 것은 기술 통계와 W-bootstrap 구간뿐이다. p 값, Holm 보정, "유의" 표현을 쓰지 않는다.
- 결과 방향과 상관없이 §7에 정한 표와 그림을 모두 보고한다. 결과를 본 뒤 정의를 바꾸면 §9 변경 기록에 날짜, 이유, 결과 열람 전후 여부를 남기고, 원고에도 사후 변경임을 밝힌다.

### 0.2 이 계획서를 쓰며 열람한 것

- 소스 코드: `leakage_72/src/metrics.py`, `leakage_72/src/statistics.py`, `icce_2027/evidence/reaggregate_icce.py`, `icce_2027/revision_analysis_20261019/model_complexity.py`
- 출력 파일의 이름과 열 이름(스키마). 실행 디렉터리 구조와 실행 수.
- 성능을 담지 않는 manifest: W 역할, design cell, 공정 코드, 정답 양성 여부(`upstream/manifests/`)

### 0.3 열람하지 않은 것

- per_frame의 점수·판정 값, per_w.csv의 성능 열, `frame_event_threshold.json`의 임계값과 목적함수 값, metrics.json의 요약값

### 0.4 이 계획 전에 이미 보고된 관련 수치 (투명성 기록)

- DeepLab의 frame PR-AUC, centroid F1, component overlap recall (2k, 10k). P2의 PR-AUC 보조 지표.
- reference-zero W의 예측 component 수. 오차 분해(miss/FP).
- P1T matched A/X의 global-pooled IoU(38.12/36.54), Core222 전체의 global-pooled 격차 범위(6.8–10.8 pp).

**임계값 판정 기반 경보율과 놓친 프레임 비율, 공정 조건별 분해는 어떤 모델에 대해서도 계산된 적이 없다.**

---

## 1. 입력과 사전 점검

### 1.1 입력 블록 (330회, 모두 `attempts/attempt_0001`)

| 블록 | 경로 | 조건 디렉터리 | 실행 수 | 사용 분석 |
|---|---|---|---|---|
| 2k P1T matched | `leakage_72/runs/leakage/` | adjacent, embargo_1000ms, w_excluded | 36 | A1 보충, A3 |
| 2k P1T matched | `experiment_extension_v2/runs/p1t_matched/` | embargo_100ms, embargo_500ms | 24 | A1 보충, A3 |
| 2k P1T natural | `experiment_extension_v2/runs/p1t_natural/` | 5개 조건 | 60 | A3 |
| P2 DeepLab | `leakage_72/runs/corrected/` | rgb, rgb_meta5, rgb_global_ir | 36 | A1 본문, A2, A3 |
| P2 SegFormer-B3 | `experiment_extension_v2/runs/p2_second_family/` | 위와 같음 | 36 | A1 본문, A2, A3 |
| P2S | `experiment_extension_v2/runs/p2s/` | DeepLab, SegFormer-B3 RGB | 24 | A3 |
| P0 | `experiment_extension_v2/runs/p0/` | DeepLab, SegFormer-B3 RGB | 6 | A3 |
| 10k DeepLab | `icce_2027/long_budget_36/runs/` | adjacent, embargo_1000ms, w_excluded | 36 | A1 본문, A2, A3 |
| 10k SegFormer-B0·U-Net | `icce_2027/model_extension_72/runs/` | 모델 × 3개 조건 | 72 | A1 본문, A2, A3 |

조건 이름 대응: adjacent = A, embargo_100ms = E100, embargo_500ms = E500, embargo_1000ms = E1000, w_excluded = X.

실행별로 읽는 파일:
- `evaluation/per_frame.jsonl.gz`, `evaluation/per_w.csv`
- `validation/per_frame.jsonl.gz`, `validation/per_w.csv`, `validation/frame_event_threshold.json`
- `complete.json`, `output_sha256.csv`, `split_lineage.json`

라벨 전용 입력:
- `upstream/manifests/v2_confirmatory_work_groups.csv` (공정 코드, design cell)
- `upstream/manifests/v2_c2_reference_positive.csv` (정답 양성 W)
- `upstream/manifests/v2_development_work_groups.csv` (development 12 W)
- 공정 코드의 의미: `upstream/configs/metadata_contract.yaml`

### 1.2 사전 점검 (하나라도 실패하면 분석 중단)

1. 블록별 실행 수가 §1.1과 같고 합계가 330이다. 실행마다 `complete.json`이 있고 attempt는 하나다.
2. 읽는 파일의 SHA-256이 각 실행의 `output_sha256.csv`와 일치한다.
3. P0을 제외한 324회의 `frame_event_threshold.json`이 다음을 만족한다.
   - `fit_partition = permanent_development_monitor_only`, `work_group_count = 12`
   - `comparison = score_greater_than_or_equal_to_threshold`, `tie_breaker = higher_threshold`
4. P0을 제외한 실행의 `evaluation/per_w.csv`에서 `frame_event_decision = validation_fitted_score_threshold`이고, 임계값이 같은 실행의 json과 일치한다.
5. `validation/per_w.csv`의 W 집합이 development 12 W와 같다.
6. per_frame에서 다시 센 W별 값이 `evaluation/per_w.csv`와 일치한다.
   - 정확히 일치: `reference_abnormal_frames`, `abnormal_frame_tp/fp/fn`, `frame_count`
   - 차이 1e-12 이하: `abnormal_frame_pr_auc`
7. 같은 대비에 쓰는 조건들 사이에서 fold별 평가 프레임 집합(`pair_key`)이 같다.
   - P1T: 조건 사이
   - P2: 입력 사이
8. 324회 모두 development W가 학습 집합에 없다.
   - P1T common base는 계획 작성 때 manifest로 확인했다 (48 W, development 0).
   - 나머지 실행은 `split_lineage.json`의 train 정의로 확인한다.

---

## 2. 공통 규칙

- **통계 단위는 W다.**
  - 지표를 (W, seed)마다 계산하고, W 안에서 seed 3개를 평균한 뒤, W 집합 위에서 평균한다(W-macro).
  - 프레임, fold, seed는 독립 관측으로 세지 않는다.
- **(W, seed) 안의 비율:** 해당 W의 평가 프레임 전체에서 센 frame 수로 계산한다.
- **대비:** seed 평균 후 W별 쌍대 차이를 만들고 W-macro 평균을 낸다.
  - 구간: W 재표집 10,000회의 percentile 95% 구간, 난수 seed 20261201
  - 함께 보고: 양수/음수/0인 W 수
  - 구간은 pointwise이며 다중성을 보정하지 않는다.
- **정의되지 않는 지표:**
  - 분모가 0인 W는 그 지표에서 빼고, 뺀 W 수를 보고한다.
  - 분모는 정답 라벨에만 의존하므로 비교하는 조건 사이에서 W 집합이 같다.
- **반올림:** 1000프레임당 비율은 소수 1자리, 백분율은 소수 2자리.
- **실행 환경:** conda `nia`, CPU만 사용. 산출물에 Python·numpy 버전을 기록한다.

---

## 3. A1 — Frame 수준 경보 (T2)

### 3.1 Frame 정의 (코드 기준, 원고 IV-D와 같음)

- **정답 양성 프레임:** 유효 픽셀 안에 abnormal 정답 픽셀이 하나라도 있다.
- **프레임 점수:** 유효 픽셀에 대한 abnormal class softmax 확률의 최댓값 $s$
- **주 판정 R1:** $s \ge \tau_r$.
  - $\tau_r$는 실행 $r$마다 development 12 W에서 맞춘 값이다.
  - 맞춤 기준: 각 W의 총 가중치가 1이 되도록 프레임에 1/(W의 프레임 수)를 준 F1을 최대화. 동점이면 높은 임계값.
  - 평가 W의 점수는 임계값 선택에 쓰이지 않았다.
- **보충 판정 R2:** argmax 예측에 abnormal 픽셀이 하나라도 있으면 경보. 임계값이 없다. per_frame의 `predicted_abnormal_frame`이 이것이다.
- **P0 제외:** P0은 임계값이 0.5로 고정되어 있고 원고에서 임계값 판정 결과를 보고하지 않으므로 A1에서 뺀다.

### 3.2 W별 지표

| 기호 | 정의 | W 집합 |
|---|---|---|
| FAR | 1000 × (경보가 난 정답 음성 프레임 수) / (정답 음성 프레임 수) | 정답 음성 프레임이 1장 이상인 평가 W (reference-zero W 포함) |
| MISS | (경보가 나지 않은 정답 양성 프레임 수) / (정답 양성 프레임 수) × 100 | $\mathcal{W}_+$ |
| PR-AUC | 저장된 W별 non-interpolated average precision (`abnormal_frame_pr_auc`) | $\mathcal{W}_+$ |
| τ 요약 | 모델 × 조건별 12개 실행의 τ 중앙값과 범위 | — |

평가 W 구성:
- P1T: 48 W ($\mathcal{W}_+$ 45, reference-zero W 3개: W013, W045, W055)
- P2: 48 W ($\mathcal{W}_+$ 47, reference-zero W 1개: W013)
- reference-zero W는 모두 레이저 용접이다.

reference-zero W의 FAR(이 W에서는 모든 경보가 오경보)은 W마다 따로 나열하고 평균하지 않는다. 기존 component 기반 FP 부담과 나란히 둔다.

### 3.3 비교

**본문 (R1)**

- **10k P1T** (DeepLab, SegFormer-B0, U-Net × A/E1000/X, 108회)
  - 조건별 FAR·MISS·PR-AUC: W-macro 평균, 중앙값, IQR, FAR = 0인 W 수
  - 대비: A−X, E1000−X, A−E1000의 FAR·MISS 차이와 구간
- **P2** (DeepLab, SegFormer-B3 × RGB/META5/IR, 72회)
  - 입력별 FAR·MISS·PR-AUC
  - 대비: 모델별 META5−RGB, IR−RGB의 FAR·MISS 차이와 구간

**보충**

- 2k P1T matched 5개 조건(60회)에 같은 지표
- R2 판정 기준의 같은 표
- development W에서의 R1 비율 (§3.4)

### 3.4 해석 범위

- **τ도 함께 달라진다.** τ는 실행마다 따로 맞췄다. 그래서 A와 X의 FAR 차이에는 점수 분포의 변화와 τ의 변화가 함께 들어 있다. 운영자가 독립 group에서 운영점을 정하는 상황을 그대로 따른 것이므로 이를 분리하지 않고, τ 요약을 함께 보고한다.
- **development W 값은 in-sample이다.** development W는 324회 모두에서 학습에 쓰이지 않았지만(§1.2 점검 8), τ를 바로 그 프레임에서 맞췄다. 따라서 development W 비율은 τ에 대해 낙관적이다. 또 W 구성이 평가 W와 다르므로 평가 W와 형식적으로 비교하지 않는다.
- **권고 5(VI-D)에 대해 이 데이터가 보여줄 수 있는 것:**
  - 보여줄 수 있는 것: 독립 group에서 정한 임계값을 쓸 때, 학습에 들어 있던 group(A)과 새 group(X)에서 측정한 오경보율의 차이
  - 보여줄 수 없는 것: "익숙한 group에서 고른 임계값"의 효과. 모든 조건에서 임계값을 학습 밖 development W에서 골랐기 때문이다.
  - 원고 문구는 §8 규칙을 따른다.
- **수치 해상도:** FAR의 분모(W당 정답 음성 프레임 수)가 작아서 W별 FAR의 해상도가 낮다. W별 분모의 분포를 보충자료에 싣는다.

---

## 4. A2 — 공정 조건 subgroup (T3)

### 4.1 변수

`v2_confirmatory_work_groups.csv`의 다음 세 변수를 쓴다.
- `work_method`: 1 MIG, 2 arc, 3 레이저 용접, 4 산소 절단
- `work_location`: 1 실내, 2 실외
- `material_type`: 1 금속, 2 비금속

### 4.2 표본 구조 (manifest로 계산, 성능 미포함)

$\mathcal{W}_+$의 W 수(design cell 수):

| 구분 | P1T (45 W) | P2 (47 W) |
|---|---|---|
| MIG | 10 (5) — 모두 실내 | 10 (5) |
| arc | 18 (9) — 실내 8 (4), 실외 10 (5) | 같음 |
| 레이저 용접 | 7 (5) — 실내 3 (2), 실외 4 (3) | 9 (5) — 실내 3 (2), 실외 6 (3) |
| 산소 절단 | 10 (5) — 실내 6 (3), 실외 4 (2) | 같음 |
| 재질 | MIG 금속 6 (3) / 비금속 4 (2); arc 금속 8 (4) / 비금속 10 (5); 레이저·산소는 모두 금속 | 레이저 금속 9 (5), 나머지 같음 |

세 변수는 서로 얽혀 있다.
- MIG는 모두 실내다.
- 비금속은 MIG와 arc에만 있다.
- 레이저 용접과 산소 절단은 모두 금속이다.
- reference-zero W는 모두 레이저 용접이다.

따라서 다음과 같이 보고한다.
- **주 표:** 작업 방법별 일원 요약
- **작업 장소:** 작업 방법 안에서만 비교한다 (arc, 레이저 용접, 산소 절단). MIG는 실외 W가 없어 비교하지 않는다.
- **재질:** 작업 방법 안에서만 비교한다 (MIG, arc).
- 장소나 재질로만 나눈 표는 작업 방법과 섞이므로 보고하지 않는다.

### 4.3 W별 측정값

1. **10k P1T** (3개 모델)
   - A와 X의 abnormal IoU (seed 평균)
   - A−X 차이
   - X의 FAR (A1)
2. **P2 RGB** (DeepLab, SegFormer-B3)
   - abnormal IoU
   - FAR (A1)
3. **정답 support:** 평가 프레임의 abnormal 정답 픽셀 합. 라벨 전용 값이고, 지표를 해석할 때 support 차이를 같이 보기 위해 넣는다.

FAR은 §3.2의 W 집합을 쓰므로 레이저 용접에는 reference-zero W가 포함된다. P1T는 10 W, P2는 10 W다.

### 4.4 요약 방식

- subgroup마다 W 수, design cell 수, 평균, 중앙값, 최솟값–최댓값을 보고한다.
- **구간과 검정은 넣지 않는다.**
  - 방법별 design cell이 5–9개뿐이다.
  - twin W는 공정 설정이 같아서 실질 표본은 cell 단위다.
  - 세 변수가 얽혀 있다.
- subgroup 사이의 순위나 "어떤 공정이 더 어렵다"는 주장은 쓰지 않는다. W별 값은 Fig. 7에 모두 표시한다.
- 실내/실외는 조명의 대리 변수일 뿐이다. 조도는 측정되지 않았다.

### 4.5 Fig. 7 사양

- x축: W별 정답 support (log10 픽셀)
- y축: W별 abnormal IoU (seed 평균, 10k)
- 패널: DeepLab, SegFormer-B0, U-Net
- 한 W의 A 점과 X 점을 선으로 잇는다.
- 색은 작업 방법, 표지는 작업 장소(채운 표지 = 실내, 빈 표지 = 실외).
- reference-zero W 3개는 IoU가 정의되지 않으므로 빠진다는 점을 캡션에 적는다.

---

## 5. A3 — Global-pooled 재계산 (T5 일부)

### 5.1 정의

`icce_2027/evidence/reaggregate_icce.py`의 방식과 같다.
- 조건마다 abnormal TP, FP, FN을 모든 평가 W(reference-zero W 포함), fold, seed에 걸쳐 합한다.
- global-pooled IoU = TP / (TP + FP + FN)
- 격차 = global-pooled − W-macro (pp)

### 5.2 범위

- 2k core 블록 20개 cell: P1T matched 5, natural 5, P2 6, P2S 2, P0 2
- 10k 블록 9개 cell
- 두 묶음의 격차 범위를 따로 보고한다. 원고의 "6.8–10.8 pp"는 재계산 값으로 바꾼다. 값이 달라져도 그대로 바꾼다.

### 5.3 재현 점검

- P1T matched A와 X의 값이 `icce_2027/evidence/reaggregation_output.txt`의 38.12%와 36.54%와 소수 둘째 자리까지 같아야 한다.
- 다르면 원인을 기록하고, 정의를 바꾸지 않은 채 차이를 보고한다.

---

## 6. A4 — 연산 비용 보충 (T4)

성능 열람이 아니라 측정이다. 사용자가 `nvidia-smi`로 빈 H100을 확인한 뒤 직접 실행한다.

- **지연 측정**
  - 대상: SegFormer-B0, U-Net–ResNet50 (RGB)
  - 방식: 기존 `leakage_72/src/efficiency.py` 프로토콜과 같다. 합성 입력 640 × 480, batch 1, BF16, warm-up 100회, 측정 1,000회, 반복마다 동기화, p50/p95와 peak memory.
  - 결과는 `core222_analysis/results/efficiency.csv`와 같은 열 구조로 새 파일에 기록하고 `evidence_source`를 구분한다.
  - PyTorch, CUDA, 드라이버 버전을 기록한다.
- **SegFormer-B3 FLOPs 재계산**
  - `icce_2027/revision_analysis_20261019/model_complexity.py`와 같은 `FlopCounterMode` 방식(attention 포함)으로 세 입력의 FLOPs를 다시 센다.
  - 기존 166.9 G는 Conv/Linear만 센 값이라고 보충자료에 적는다.
- **T4b (Jetson)** 는 이 계획서 범위 밖이다. 하게 되면 측정 프로토콜을 따로 고정한다.

---

## 7. 산출물

위치: `IEEE Access/analysis/posthoc/`

| 파일 | 내용 |
|---|---|
| `posthoc_analysis.py` | A1–A3 단일 스크립트. 읽기 전용이며 입력 디렉터리에 쓰지 않는다 |
| `integrity_audit.json` | §1.2 점검 결과 |
| `frame_alarm_per_W.csv` | 실행 × W의 FAR·MISS·PR-AUC (R1, R2) |
| `frame_alarm_estimates.csv`, `frame_alarm_contrasts.csv` | §3.3 수준과 대비 |
| `frame_alarm_thresholds.csv` | τ 요약 |
| `frame_alarm_reference_zero_W.csv` | reference-zero W 개별 값 |
| `subgroup_per_W.csv`, `subgroup_summary.csv` | §4.3–4.4 |
| `global_pooled.csv` | §5 |
| `analysis_manifest.json` | 입력 파일 해시, 스크립트 해시, 계획서 해시(§13 기록값과 대조), 난수 seed, 소프트웨어 버전 |

Fig. 7과 표는 T5 그림 스크립트에서 위 CSV를 읽어 만든다.

---

## 8. 원고 반영 규칙

- **V-D**
  - [T2] 자리를 §3.3 본문 결과로 채운다.
  - Table VI에 A−X, E1000−X의 ΔFAR, ΔMISS 열을 더한다.
  - 자리 표시에 있던 "development W에서 held-out W로의 변화"는 §3.4 때문에 본문 비교에서 빼고 보충자료로 옮긴다.
- **V-G:** [T3] 자리를 §4 결과와 Fig. 7로 채운다. [T5] 범위를 §5 값으로 바꾼다.
- **V-H, Table VII:** [T4] 자리를 §6 값으로 채운다.
- **I절 기여 4와 VI-D 권고 5의 문구** (결과 보기 전에 정해 둔다)
  - X의 FAR이 A보다 높고 구간이 0을 포함하지 않으면: 학습에 들어 있던 group에서 측정한 오경보율이 새 group보다 낮았다고 쓴다.
  - 구간이 0을 포함하면: 이 자료로는 차이가 판별되지 않았다고 쓴다.
  - 어느 경우든 "익숙한 group에서 고른 임계값"에 대한 주장은 하지 않고, 권고 5는 "새 group에서 오경보를 다시 추정한다"로 제한한다.
- **IV-D, IV-E의 [T1]:** 날짜 없이 "These analyses were defined in a written plan before any of them was computed."로 확정한다.
- **금지:** subgroup 결과를 인과·공정 효과로 쓰기, 실내/실외를 조명 효과라고 쓰기, A1–A3에 p 값이나 유의성 표현 쓰기.
- 각 절을 고친 뒤 ICCE 최종본과의 6-gram 중복 점검을 한다.

---

## 9. 변경 기록

| 날짜 | 변경 | 이유 | 결과 열람 전/후 |
|---|---|---|---|
| 2026-12-01 | **A4 범위 변경.** (1) 지연은 한 세션에서 8행을 모두 잰다: DeepLab과 SegFormer-B3 각 3개 입력, SegFormer-B0·U-Net RGB. Table VII 본문 값은 이 같은 세션 측정으로 하고, 기존 torch 2.9.1 측정값은 보충자료로 옮긴다. (2) FLOPs는 8행 모두 `FlopCounterMode`로 센다. (3) META5 metadata 차원은 실제 실행과 같은 13으로 한다. 가중치는 무작위 초기화(`pretrained=False`), 입력은 0 텐서다 | 기존 DeepLab·B3 지연은 torch 2.9.1+cu128에서 쟀는데 현재 `nia` 환경은 2.5.1+cu121이다. B0·U-Net만 새로 재면 Table VII 안에서 소프트웨어 스택이 섞인다. 또 기존 B3 META5 행은 metadata 차원 9로 측정되어 실제 실행(13)과 파라미터가 512개 다르다 | 지연 측정 전. A1–A3 결과도 열람 전 (무결성 점검만 수행) |
| 2026-12-02 | **A4 지연 측정 품질 기준 추가.** (1) 1차 세션(`t4_latency.json`/`.csv`)은 보존하되 원고 본문에 쓰지 않는다. (2) 시작 조건: 1분 load average가 논리 CPU 수의 0.5배 이하일 때만 측정을 시작한다. (3) 합격 기준: 8행 모두 p95/p50 ≤ 1.10. 측정 전, 각 행 뒤, 측정 후의 load average를 기록한다. (4) Table VII 본문은 합격 기준을 만족한 첫 세션의 값으로 한다. 불합격 세션도 파일로 보존하고, 보충자료에 시도한 세션 수를 적는다. 세션마다 출력 파일 이름을 따로 둔다(`t4_latency_session<N>`) | 1차 세션 중 호스트 CPU 과부하(다른 사용자 작업, load average 약 330, 논리 CPU 128)로 p95/p50이 약 2.3배였고(기존 측정은 1.02배), B3 META5와 RGB의 p50이 역전됐다. batch 1 eager 추론은 CPU의 kernel launch 속도에 좌우되므로 GPU가 비어 있어도 측정이 흔들린다 | 1차 세션 결과 열람 후, 2차 세션 전. A1–A3 결과는 이미 열람했으나 A1–A3 정의는 바꾸지 않음 |
