# Leakage SCI 논문 설계 — 공개 배포본 기준

> 설계 동결일: 2026-08-15 KST  
> 상태: 데이터·protocol 설계 완료, confirmatory training 미승인  
> 적용 범위: 이 문서는 기존 59,885-pair / `session-disjoint` 설계와 충돌하는 데이터 모집단,
> 용어, target, split 및 prior-checkpoint 재사용 결정을 대체한다.

## 1. 논문의 한 문장 목적

AI Hub `용접·용단 불티 비산 데이터`의 공개 Training/Validation 배포본에서 관찰되는
work-group overlap과 millisecond-scale temporal exposure가 평가값과 modality 결론을 얼마나
낙관적으로 만드는지 정량화하고, 재현 가능한 W/work-process-group-disjoint benchmark를 제시한다.

권장 제목:

> Leakage-Aware Evaluation of RGB–Thermal–Process Data for Sensor-Defined
> Spatter Segmentation in Welding and Cutting Operations

이 논문은 AI Hub 원자료나 annotation 전체가 잘못됐다고 주장하는 논문이 아니다. 감사 대상은
배포 allocation과 이를 소비하는 평가 protocol이며, 기여는 post-release benchmark refinement다.

## 2. 데이터 모집단과 계보

### D-public — 주 연구 모집단

- 위치: `/ssd1/choi/nia_paper/dataset`
- 공개 archive: TS/VS image 8개 + TL/VL label 8개 = 16 ZIP
- Training: 122,688 modality PNG/JSON = 61,344 paired observations
- Validation: 15,000 modality PNG/JSON = 7,500 paired observations
- 공개 합계: 137,688 PNG + 137,688 JSON = 68,844 exact-timestamp RGB–IR pair candidates
- W001–W060: 60 documented `공정번호` / work-process groups

활용 가이드는 전체 152,688 modality items를 Training 122,688 / Validation 15,000 /
Test 15,000으로 기술한다. 2026년 7월 다운로드 화면에서 제공된 모든 package를 받은 local
snapshot에는 Training과 Validation만 있고 Test 역할 archive는 없다.

허용 문구:

> The public download comprised the guide-defined training and validation
> allocations; the additional 15,000-item test allocation documented in the
> guide was not present in the download interface accessed in July 2026.

`withheld`, `hidden intentionally`, `official test leakage`라고 표현하지 않는다. 본 논문의 test는
AI Hub official test가 아니라 연구자가 만든 outer held-out fold다.

### D-archive — OptionC forensic 자료

- 위치: `/ssd1/choi/NIA/dataset`, `/home/choi/nia_project2/OptionC_NIA`
- 규모: 59,885 pairs, train/val/test 44,526/7,859/7,500
- 용도: 실제 OptionC split 생성·소비 방식과 leakage 경로의 historical audit
- 금지: D-archive 성능과 D-public corrected 성능의 직접 차분

D-archive와 D-public은 공통 basename 40,642쌍뿐인 서로 다른 snapshot이다. 논문의 성능
contrast는 반드시 D-public 하나에서 동일 code와 budget으로 새로 생성한다.

데이터 계보의 선행 감사 근거는 다음을 read-only source로 사용한다.

- `/ssd1/choi/nia_paper/docs/DATA_PROVENANCE.md`
- `/ssd1/choi/nia_paper/manifests/g0_sources.csv`
- `/ssd1/choi/nia_paper/artifacts/audit/g0_g1_audit.md`

## 3. 확인된 평가 비독립성

공개 TS와 VS는 모두 W001–W060 전체를 포함하며 60/60 W에서 같은 capture date를 공유한다.
VS RGB 7,500장의 nearest same-W/date TS RGB gap은 median 32 ms이고, 76.84%가 100 ms,
97.85%가 1 s 이내다.

용어를 구분한다.

- RGB: cross-allocation exact-content duplicate 0 — `exact RGB leakage`라고 하지 않는다.
- IR: cross-allocation exact-content duplicate group 239 — hard/exact exposure로 별도 보고한다.
- 공통 핵심: near-duplicate temporal exposure, temporally correlated split contamination,
  same-W/context exposure, evaluation non-independence
- `leakage-aware`는 논문 전체 umbrella term으로만 사용한다.

W는 공식 문서상 공정번호이며 independent session ID가 아니다. 동일 W의 모든 날짜와 관측 가능한
continuous clip을 같은 corrected fold에 묶되, 원본 120 video/run ID를 공개 파일명에서 복원할 수
없다는 한계를 보고한다. `session-disjoint` 대신 `W/work-process-group-disjoint`를 사용한다.

## 4. 연구 질문과 사전 가설

### RQ1 — Forensic exposure

OptionC와 공개 TS/VS allocation에는 어떤 group, exact-content, temporal exposure가 존재하는가?

### RQ2 — Leakage inflation

동일 evaluation support와 학습 예산에서 same-W adjacent training exposure를 허용할 때와 제거할 때
W-macro RGB distance-abnormal IoU가 얼마나 달라지는가?

- H1: adjacent-allowed가 1-s embargo보다 낙관적일 것이다.
- H2: adjacent-allowed가 W-excluded보다 낙관적일 것이다.
- 100/500 ms는 단조성을 강제하지 않는 dose-response secondary analysis다.

### RQ3 — Conclusion stability

exposure protocol이 architecture ranking과 thermal/process metadata의 증분 기여 결론을 바꾸는가?

- H3: modality gain 또는 ranking 일부가 confirmatory output 전에 외부·운영 근거로 동결한 practical
  margin 이상 변할 것이다.

### RQ4 — Corrected generalization

W-disjoint 및 design-cell-disjoint 조건에서 공개 corpus 내부의 unseen-W / unseen process-condition
generalization은 어느 정도인가?

## 5. Population freeze

공개 test가 없고 prior 연구가 all-W frame split을 이미 관찰했으므로 model selection과 inference를
분리한다.

- permanent development: 6 complete process-design cells = 12 W
- confirmatory population: 나머지 24 cells = 48 W
- confirmatory folds: 4 folds, fold당 12 test W, seeds 17/29/41
- development W는 모든 confirmatory point estimate와 CI에서 제외
- confirmatory W는 data-blind가 아니다. 과거 all-W legacy/exploratory output이 존재했음을 공개하고,
  정확한 경계는 **동결된 D-public confirmatory pipeline의 output을 analysis lock 전에 검사하지 않음**으로
  기술한다.
- fold와 development partition은 기존 V2 manifest를 hash 검증한 뒤 이 workspace에 명시적으로
  이관하거나 canonical execution repository를 하나로 고정한다.

## 6. 비교 protocol

### A0-OPT-ARCHIVE — historical forensic case

OptionC의 59,885-pair manifest, code, checkpoint와 score 계보를 감사한다. 실제 leakage 발생 사례와
split mechanism을 보여 주지만 새 performance contrast나 confirmatory evidence로 사용하지 않는다.

### P0-RELEASED — 공개 TS→VS 재현

- public TS로 학습하고 public VS로 평가
- same-W frame-interleaved apparent performance를 기록
- all-60-W, non-confirmatory descriptive condition
- VS로 model, hyperparameter, epoch, threshold 또는 checkpoint를 선택하지 않음
- OptionC와 같은 leakage mechanism의 공개본 재현이지만 `exact OptionC algorithm`이라고 부르지 않음
- all 60 W를 평가해 confirmatory 48 W의 output도 생성하므로 결과 공개 순서를 사전 동결한다. 최소한
  P0/P1T/P2/P2S 전체 matrix와 분석 코드를 잠근 뒤 실행하며, P0 metric은 confirmatory 분석이 잠긴 뒤
  마지막에 검토한다. 더 강한 선택으로는 네 protocol batch 완료 전 어떤 metric도 검토하지 않는다.

### P1T — 주 leakage contrast

confirmatory 48 W의 4-fold에서 각 fold의 12 test W가 가진 eligible public VS frame을 모든 조건의
동일 test support로 고정한다. 같은 model initial state, seed, optimizer update, batch, augmentation,
loss와 evaluation code를 사용하고 training exposure만 바꾼다.

| 조건 | training exposure |
|---|---|
| A | same-W adjacent TS 허용 |
| E100 | test frame ±100 ms same-W TS 제거 |
| E500 | test frame ±500 ms same-W TS 제거 |
| E1000 | test frame ±1 s same-W TS 제거 |
| W | test W의 모든 TS 제거 |

주 대비:

- `A − W`: total split-dependence
- `A − E1000`: local temporal-redundancy contrast
- `E1000 − W`: residual same-W/context contrast

이를 순수 인과적 temporal/identity effect라고 부르지 않는다. matched-pool을 primary로 사용해 unique
training count, process-condition support와 optimizer update를 맞춘다. W-excluded에서 제거된 test-W
slot은 같은 design-cell twin W의 eligible frame으로 deterministic하게 대체한다. natural-pool은
sensitivity다.

OptionC의 exact test manifest는 60 W 전체를 포함하므로 그 test support를 그대로 두고 W-disjoint train을
만들면 train W가 0개가 된다. 따라서 `old OptionC score − new W-disjoint score`가 아니라 위의
same-support P1T가 사용자가 원하는 leaky-versus-corrected 비교의 주효과다.

### P2 — main corrected benchmark

- confirmatory 48 W의 eligible public TS+VS를 합침
- 4-fold W/work-group-disjoint OOF CV × seeds 17/29/41
- 한 W의 모든 date/clip은 한 outer role에만 존재
- 모든 confirmatory W가 정확히 한 번 outer test로 평가됨
- estimand: 같은 process-design combination의 twin W가 train에 있을 수 있는 unseen-W 성능

### P2S — stronger sensitivity

- confirmatory 24 design cells를 4 folds로 분할
- 같은 cell의 두 W를 같은 fold에 배치
- estimand: unseen five-factor process-design combination
- 유효 cluster 24개이므로 non-significance를 equivalence로 해석하지 않음

## 7. Sensor-specific target contract

RGB와 IR의 `spatter_type=2`는 같은 물리적 endpoint가 아니다.

### Primary

RGB-view distance-defined 3-class segmentation:

- 0 background
- 1 distance-normal spatter
- 2 distance-abnormal spatter
- 255 weld-zone / explicit exclusion ignore

### Key secondary

IR-view temperature-defined 3-class segmentation을 별도 target으로 평가한다. IR abnormal을
`long-range`라고 부르지 않고 RGB와 IR mask를 합치지 않는다. 00/10/01/11 paired phenotype은
cross-sensor label-discordance analysis로만 사용한다.

mask priority는 `ignore 255 > abnormal 2 > normal 1 > background`다. raw `spatter_type`을
authoritative label로 유지하고 invalid polygon, 400-px boundary conflict와 identity conflict는 raw JSON을
고치지 않고 exclusion/sensitivity manifest에 기록한다. `weld_progress`는 target과 model input에서 제외한다.

## 8. Endpoint와 통계

Primary endpoint:

> W-macro pooled RGB distance-abnormal IoU on reference-positive W

각 W에서 valid-pixel confusion을 먼저 합산해 IoU를 계산한 뒤 reference-positive W 사이에서
macro-average한다. zero-positive W는 primary 평균에 억지로 넣거나 empty union을 IoU=1로 처리하지 않고
false-positive pixel/component/frame burden을 별도 보고한다.

Secondary:

- W-macro normal IoU, foreground mIoU, 3-class mIoU, Dice
- component recall, centroid-matched F1, size-stratified recall
- frame-level abnormal PR-AUC, recall, precision, FP/missed frames per W
- global pooled metrics는 supplementary only
- Params, FLOPs/MACs, peak VRAM, batch-1 latency p50/p95와 throughput

Inference:

- 3 seeds의 W별 metric을 먼저 평균; seed와 fold를 독립 표본 수로 세지 않음
- W-cluster bootstrap 10,000회 95% CI
- 동일 W의 paired difference와 paired sign/permutation analysis
- design-cell clustered bootstrap을 stronger-dependence sensitivity로 병기
- 사전 지정 secondary family에 Holm correction
- effect size와 CI가 중심이다. practical-equivalence margin/SESOI는 외부 문헌·운영 의미 또는 결과와
  무관한 투명한 일반 규칙으로 confirmatory output 전에 정당화·동결한다. 단일 모델 development
  learning curve의 관측 효과로 유리한 margin을 정하지 않으며, development 변동성은 계산 가능성과
  정밀도·예산 feasibility 판단에만 사용한다.

## 9. Model과 modality matrix

leakage magnitude를 추정하는 P1T에는 한 canonical CNN을 사용하고, split-dependent conclusion stability는
최소 CNN과 transformer 두 family로 확인한다. OptionC/TriFusion은 공통 framework에서 segmentation-only로
다시 구현한 reference model 하나로만 포함할 수 있으며 `ours`가 아니다.

RGB–IR spatial registration이 입증되기 전에는 pixel/feature-map 위치를 직접 맞대는 early spatial fusion을
주 비교로 쓰지 않는다.

Primary RGB target 입력 비교:

1. RGB
2. RGB + allowed process metadata
3. RGB + global/late thermal context
4. 필요 시 RGB + global thermal context + metadata

IR secondary는 IR / IR+metadata / IR+global RGB context로 별도 수행한다. cross-sensor context는
true paired, same-W different-segment shuffled, cross-W same-design-cell matched, parameter-matched null/noise,
target-sensor-only control을 사용한다.

Metadata에서 work_id, filename/path, datetime/timestamp, weld_progress, weld_zone, annotation-derived
distance/temperature/caption을 금지한다. `pm2_5`와 `input_current`는 단위·의미 문제가 해결되기 전까지
입력하지 않는다. 모든 scaler/imputer/category vocabulary는 fold-train-only로 fit한다.

## 10. nia_v0 결과 재사용 결정

`nia_v0`의 M1–M6 3-seed sweep은 KCI fixed legacy condition으로 끝까지 보존하되 leakage SCI의
confirmatory 수치, warm-start 또는 checkpoint로 사용하지 않는다.

이유:

- D-archive 59,885 pairs를 사용해 D-public과 population이 다름
- all-W frame split을 학습해 public W-disjoint test W와 동일 frame/W를 이미 봄
- label-wins-over-ignore이고 모든 modality가 RGB mask를 target으로 사용
- M4–M6 metadata fixed-range saturation과 금지 field 포함
- segmentation 0.6 + weld_progress auxiliary loss 0.4
- pooled foreground mIoU checkpoint, NaN skip, joint augmentation 부재
- source/split/pretrained hash와 Git commit이 run provenance에 완전히 결속되지 않음

허용:

- KCI 원고의 historical/reference result
- OptionC architecture의 설계 계보 설명
- compute/VRAM 추정과 engineering pilot 참고
- 수정 후 공통 runner로 옮길 architecture motif

금지:

- v0 score와 P2 score를 빼서 leakage effect 계산
- v0 checkpoint로 confirmatory fold warm-start
- v0 metadata gain을 public corpus의 modality 결론으로 전사
- v0와 leakage benchmark의 M-ID 혼용

새 SCI 학습은 같은 ImageNet initialization source/hash를 사용하되 매 fold·condition에서 fresh initialization으로
시작한다. 처음부터 M1–M6 전체를 반복하지 않고, canonical RGB model의 P1T를 먼저 통과한 뒤 필요한 최소
reference/model modality matrix만 확장한다.

모델별 direct-use 판정은 0/6이다.

| v0 model | 현 artifact의 허용 용도 | leakage SCI 포함 조건 |
|---|---|---|
| V0-M1 RGB | KCI/legacy reference, runtime 참고 | public P1T/P2 fresh training |
| V0-M2 IR | RGB-target cross-view historical result | IR target contract로 fresh training |
| V0-M3 gated RGB+IR | architecture motif only | registration-safe context model로 재구현 |
| V0-M4 RGB+meta | metadata diagnostic only | allowlist + fold-train-only transform 후 재학습 |
| V0-M5 naive trimodal | diagnostic only | label/registration/metadata 교정 후 재학습 |
| V0-M6 gated trimodal | reference architecture only | segmentation-only common runner에서 재학습 |

KCI 자체를 계속 작성한다면 현재 sweep은 삭제하지 않고 `v0-legacy-3seed`로 보존한다. 다만 M4–M6의
metadata 유효성 주장은 현 normalization으로 확정할 수 없으므로 수정 후 재학습이 필요하다. weld-zone
precedence를 SCI와 같은 ignore-wins로 바꾸기로 결정하면 target이 바뀌므로 KCI M1–M6도 전부 다시
학습해야 한다. precedence를 KCI의 label-wins로 유지한다면 두 논문의 label contract 차이를 명시하고
그 결과는 SCI로 이식하지 않는다.

## 11. 잠정 실험 예산

> **2026-08-17 pre-result freeze note:** 현재 `leakage_72/`에 구현된 72회는
> P1T matched의 A/E1000/W-excluded 36회와 단일 CNN P2 paired-input 36회인
> partial block이다. 아래 core design 전체와 동의어가 아니다. minimal 72를 primary로
> 고정할지, full-support RGB 12회를 더한 84회로 할지, 아래 core 222회를 수행할지는
> 결과를 보기 전에 사용자 승인과 Gate G record로 동결한다. 선택되지 않은 블록은
> confirmatory 주장으로 사후 승격하지 않는다.

| 단계 | 최대/기본 run 수 |
|---|---:|
| development-only architecture/budget pilot | 30–40 |
| P0, 2 references × 3 seeds | 6 |
| P1T matched, 5 conditions × 4 folds × 3 seeds | 60 |
| P1T natural-pool sensitivity | 60 |
| P2, 2 families × 3 RGB input conditions × 4 folds × 3 seeds | 72 |
| P2S, 2 frozen conditions × 4 folds × 3 seeds | 24 |
| confirmatory 기본 + natural sensitivity | 약 222 |
| IR/cross-sensor secondary | 필요 시 48–72 추가 |

전체 GPU-hour는 development median runtime으로 `planned runs × median runtime × 1.15`를 계산해 Gate G에서
동결한다. full matrix를 바로 실행하지 않는다.

## 12. 논문 구성과 핵심 산출물

1. Introduction — video-derived frame dependence와 benchmark gap
2. Dataset provenance — 공개범위, documented test 부재, W/clip hierarchy
3. Forensic audit — OptionC와 released TS/VS exposure taxonomy
4. Protocol — P0/P1T/P2/P2S, targets, controls, estimands
5. Results — exposure dose-response, corrected generalization, conclusion stability
6. Mechanism/failure analysis — nearest-neighbor transfer, metadata fingerprint, tiny objects
7. Discussion — no official test, missing video IDs, registration·annotation·governance limits

필수 그림/표:

- data provenance와 population flow
- 동일 W timeline의 TS/VS interleaving
- P0/P1T/P2/P2S protocol diagram
- temporal gap dose-response paired W plot
- leaky/corrected modality gain forest plot
- W별 failure/heterogeneity 및 efficiency table

## 13. 주장 경계

허용:

> The released training–validation allocation was work-group-overlapping and
> temporally interleaved, yielding non-independent validation estimates.

> Corrected results estimate cross-validated unseen-W generalization within the
> complete publicly downloadable labeled snapshot.

금지:

- AI Hub raw dataset 자체가 leakage라고 단정
- 공개되지 않은 official test의 leakage 또는 성능 주장
- test가 의도적으로 숨겨졌다고 주장
- RGB exact image duplicate가 TS/VS를 넘었다고 주장
- independent-session, 외부 공장 또는 실제 화재·품질·안전 기준 일반화

## 14. 실행 정지선

다음이 완료되기 전 long-running training과 confirmatory outer-test inference를 시작하지 않는다.

1. canonical execution repository 단일화와 public audit asset hash binding
2. sensor-specific label/metadata contract 이관·검증
3. development/confirmatory/P1T/P2/P2S manifest hash 검증
4. common runner unit/integration tests
5. development-only pilot로 budget/checkpoint rule의 feasibility와 반복 변동성 점검
6. 외부·운영 근거 또는 결과 비의존적 규칙으로 SESOI 동결
7. 이미 고정된 confirmatory seeds 17/29/41의 seed↔replicate binding과 반복 수 검증
8. P0/P1T/P2/P2S 전체 matrix·분석 및 결과 검토 순서 동결
9. 사용자 full-run 승인

## 15. 2026-08-16 학습 준비 상태

> **운영 단순화 amendment (2026-08-16):** 최초 development 6회는 `development_6/`의
> `config.yaml + seed + GPU` 인터페이스로 새 suite를 시작한다. GPU 점유·메모리·순서는 사용자가
> 관리하고 별도 local authorization/hash 명령은 사용하지 않는다. 공통 runner의 자동 provenance와
> 연구 불변조건은 유지한다. 기존 run-001/run-002와 fail-closed control 기록은 historical/reference로
> 보존하며 새 suite와 섞지 않는다. 이 변경은 development-only 운영에만 적용하며 Gate G 이전
> confirmatory 실행 금지는 그대로다.

공개 data/V2 manifest와 공통 학습 코드의 canonical source는 `/ssd1/choi/nia_paper`로 유지한다.
사용자가 직접 다루는 실행·로그·상태 인터페이스만 이 workspace의 `development_6/`에 단순하게 둔다.

현재 준비된 최초 실험은 permanent-development 12 W의 RGB D-P2 learning-curve suite다.
DeepLabV3-ResNet50, 2 rotations, 3 candidate seeds, 2,000 optimizer updates로 구성되며 논문 성능이
아니다. upstream candidate seed 17/29/43은 개발 evidence에만 사용한다. P1T/P2/P2S confirmatory
불변조건 17/29/41은 변경하지 않는다.

검증 상태:

- public pair 68,844행, development RGB mask support 11,543행 확인
- operator runner 33 tests + 61 subtests PASS
- 새 wrapper의 2 splits × 3 seeds 매핑과 nohup stdout 경로를 학습 없이 검증
- 새 `development_6/run_001` 결과 root는 구현 완료 시점에 비어 있음
- 물리 GPU 선택·점유·여유 메모리·실행 순서는 사용자가 관리
- 기존 run-001/run-002 산출물은 historical/reference로만 보존

development 6개가 모두 completion marker를 만들면 `development_6/aggregate_results.sh`로 한 번
집계한다. 같은 member는 덮어쓰지 않으며, 새로 시작해야 할 때는 기존 결과를 보존하고 새로운 suite
이름을 사용한다. confirmatory training/inference는 `leakage_72/`의 runner와 Gate G 동결이 끝날 때까지
실행하지 않는다. 사용자 명령은 `TRAINING_GUIDE.md`를 따른다.
