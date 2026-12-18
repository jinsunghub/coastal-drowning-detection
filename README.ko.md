<div align="center">

<img src="assets/logo-mark.svg" width="64" height="64" alt="Coastal Drowning Detection 로고">

# 해안 CCTV에서 익수 의심 경보까지

### 파도에 가려졌던 수영자까지 끝까지 추적해 실제 익수 의심 대상에게만 경보를 표시합니다.

**RF-DETR · YOLO26x · Kalman Re-ID · Gemini 3-Vote Review**

수역 타일 가지치기와 로컬 1차 선별, 칼만 필터 기반 파도 가림 재연결,<br>
선택적 비동기 Gemini 3표 재검토를 결합한 해안 CCTV 익수 경보 파이프라인입니다.

[![CI](https://github.com/jinsunghub/coastal-drowning-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/jinsunghub/coastal-drowning-detection/actions/workflows/ci.yml)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)](https://opencv.org/)
[![RF-DETR](https://img.shields.io/badge/RF--DETR-006B5B)](https://huggingface.co/dronefreak/seadronessee-rfdetr-medium)
[![YOLO26x](https://img.shields.io/badge/YOLO26x-243B53)](scripts/run.py)

[빠른 실행](#빠른-실행) · [왜 C1인가](#해안-cctv-실측과-해변-전체-관제) · [성능 비교](#성능-비교) · [추적과 경보 과정](#추적과-경보-과정) · [시스템 구성](#시스템-구성) · [연구진과 한계](#연구진과-한계)

[English](README.md) · **한국어**

</div>

---

파도에 가려졌던 수영자를 다시 찾았을 때, **같은 사람을 계속 추적하고 그 사람에게 경보를 표시할 수 있을까?** 이 저장소는 해안 CCTV에서 사람별 움직임을 추적해 익수 의심 구간을 선별합니다. 기본 설정에서는 로컬에서 후보를 찾고, Gemini 검토를 켜면 후보 구간을 재검토합니다([4편 실측](docs/c1-live.csv) 기준 **분석 시간 58.7% 단축**, **구조 사례 2편 모두 대상 일치** · 와이키키·송정 대조군 오경보 `0건`, [26편 검증](docs/regression.md) `3,801`프레임 · 후보 `68건` 전수 검토).

[![93번의 실제 탐지와 칼만 필터 예측, 연속 미탐과 경보 단계를 함께 표시한 추적 재생](assets/c1/track.gif)](assets/c1/track.gif)

<sub>구조 사례 1 · 93번 수영자: <code>WADE → 2.52초 SWIM → 8.88초 CHECK → 10.32초 ALERT</code> — 8프레임 동안 탐지가 끊겼지만 <code>9.00초</code>에 같은 ID로 다시 연결했습니다. 클릭하면 원본 크기로 볼 수 있습니다.</sub>

---

## 해안 CCTV 실측과 해변 전체 관제

두 실행기는 동일한 추적·재연결·검토 코어를 공유합니다. 수영자 중심 고속 추론이 필요하면 **C1**을, 물가 보행자까지 함께 감시해야 하면 **기본 2모델 실행기**를 선택할 수 있습니다.

| 수영자 중심 · C1 (`scripts/c1.py`) | 해변 전체 관제 · 기본 실행기 (`scripts/run.py`) |
|---|---|
| **4편 합계 분석 시간 58.7% 단축** — 1단계에서 YOLO를 빼고 `RF-DETR`만 사용해 동일 609프레임 기준 **13분 05초 → 5분 24초**(`1.88 FPS`)로 단축 | **해변 + 수역 동시 관제** — `YOLO26x + RF-DETR` 결합으로 정답과 연결된 수중 관측 **43/43**, 육지 관측 **196/202** 확보 |
| **수역 타일 가지치기** — 육지 타일을 제외해([water_tiles.py](src/detector/water_tiles.py)) 1080p 로컬 연산량을 **21.5%** 줄이면서 후보 손실 없음 | **로컬 우선 기본 설계** — `--gemini`를 명시하지 않으면 외부 네트워크 전송 없이 로컬에서만 후보를 탐지 |
| **구조 사례 2편 모두 대상 일치** — NSRI 1·2호 실제 구조 대상에 경보 표시, 와이키키·송정 대조 영상 오경보 **0건** | **비동기 ROI 프리페치 & ActionScorer 훅** — 30초 NSRI 영상 추가 **-20.2%** 단축 및 VLM 전처리 훅([action_scorer.py](scripts/action_scorer.py)) 지원 |
| **원거리 설정 (`--small-swimmers`)** — 송정 서핑 영상 사람 탐지율 **30.6% → 83.9%**(`52/62`) 향상 및 최종 오경보 **0건** 유지 | **GPU 없는 합성 시연 & CI** — 결정론적 궤적 시연([demo.py](scripts/demo.py))과 `pytest` 스위트로 오프라인 검증 |

---

## 성능 비교

### 4편 실측 비교 (기존 2모델 vs. C1)

기존 2모델(`YOLO26x + RF-DETR`)과 C1(`RF-DETR` 단독)의 처리 시간과 경보 대상을 동일 프레임·동일 지정 수역에서 영상별로 비교했습니다.

| 영상 | 기존 2모델 (`YOLO26x + RF-DETR`) | C1 (`RF-DETR` 단독) | 기존 결과 | C1 결과 |
|---|---:|---:|---|---|
| NSRI 1호 · 16초 | 151.54초 | 62.09초 | 대상 일치 | **대상 일치** |
| NSRI 2호 · 9초 | 59.22초 | 23.17초 | 놓침 | **대상 일치** |
| 와이키키 · 30초 | 344.29초 | 143.45초 | 없음 | 없음 |
| 송정 서핑 · 20초 | 229.56초 | 95.15초 | 오경보 1건 | **없음** |
| **합계 · 처리량** | **784.62초 (0.78 FPS)** | **323.86초 (1.88 FPS)** | — | **58.7% 단축 · 2/2 일치** |

<sub>GTX 1660 Ti Max-Q에서 방식별로 각 영상을 한 번씩 분석했습니다(초당 약 8장 표본 추출 기준 609프레임). 동일한 프레임과 지정 수역을 사용했으며 Gemini 응답 대기는 포함하고 모델 적재·예열·MP4 저장은 제외했습니다. 상세 기록은 [docs/c1-live.csv](docs/c1-live.csv)에 있습니다.</sub>

### 송정 후속 실험 · 원거리 서퍼를 더 잘 찾을 수 있을까? (`--small-swimmers`)

[scripts/c1.py](scripts/c1.py)에 `--small-swimmers`를 추가하면 원거리 설정을 사용하며, 생략하면 기존 C1 설정을 유지합니다. RF-DETR 단독으로 탐지·추적 기준을 조정하고 수역을 자동 추정한 결과 **62건 중 33건을 더 찾았지만, 보드에 앉아 대기하는 서퍼를 수영으로 잘못 분류한 경우가 39건이었습니다.**

| 평가 항목 | 기존 C1 · 지정 수역 | 원거리 설정 · 자동 수역 |
|---|---:|---:|
| 사람 탐지율 | 30.6% (19/62) | **83.9% (52/62)** |
| 탐지 정밀도 | 95.0% (19/20) | 92.9% (52/56) |
| 상태 정확도 | 31.6% (6/19) | 23.1% (12/52) |
| 검토 후보 | 14건 | 22건 → 21건 |
| 최종 오경보 | 0건 | 1건 → **0건** |

<sub>화살표는 [수역 재연결 규칙](docs/c1.md) 변경 전후를 나타내며, 저장된 탐지와 동일 후보의 Gemini 응답으로 다시 계산했습니다. 탐지와 상태는 2·10·18초 수동 판독 3장을 합산했고(동일 인물 중복 가능), 검토·오경보는 20초 전체 기준이며 위 처리 시간 <code>95.15초</code>는 기존 C1 실측입니다.</sub>

<details>
<summary>수역 설정의 효과와 오경보 원인</summary>

- **원거리 설정**　탐지 점수 하한 `0.09` · 추적 1차·2차 점수 기준 `0.11 / 0.09` · 중심 거리 기준 `12px`
- **자동 수역**　영상에서 `16장`을 골라 수역을 한 번 추정하고 `160장`에 동일하게 적용했습니다.
- **18초 장면**　카메라 구도가 바뀐 뒤, 같은 원거리 설정에서 지정 수역은 `8/21건`, 자동 수역은 `19/21건`을 찾았습니다.
- **변경 전 7.75초 오경보**　Gemini는 `102번`을 정상 서핑으로 판단했으나 탐지 박스 대각선의 75백분위가 `12.69px`로 해제 기준 `14px`에 못 미쳐 경보가 한 프레임 남았습니다. 새 규칙은 `23프레임` 공백 뒤 박스 대각선이 `2.27배` 커진 `215번`을 `102번`에 연결하지 않아 해당 후보가 사라졌습니다.

</details>

<details>
<summary>25개 조합에서 C1까지 · 무엇을 확인하고 설계를 바꿨나</summary>

| 실험 | 확인한 사실 | 다음 설계에 반영한 점 |
|---|---|---|
| [25개 조합 탐색과 A/B 비교](docs/experiments.md) | B는 첫 구조 영상에서 경보가 울렸지만 대상이 달랐습니다. | 경보 개수와 구조 대상 일치 여부를 따로 평가했습니다. |
| [C1 속도 비교](docs/c1-live.csv) | 수영자 전용 탐지, GPU 타일 배치, 수역 타일 가지치기(`1080p -21.5%`), 비동기 ROI 프리페치(`30초 NSRI -20.2%`)로 후보 손실 없이 로컬 처리를 가속했습니다. | 수영자 중심 실행기를 분리하고 기존 2모델도 보존했습니다. |
| [26편 후보 검증](docs/regression.md) | 두 번째 구조 영상에서 깊은 물 구역을 지정해야 위험 후보가 생겼습니다. | 자동 수역과 카메라별 깊은 물 경계를 따로 설정할 수 있게 했습니다. |

<sub>초기 A/B 평가는 균등 추출한 600프레임, C1 비교는 원본에서 일정 간격으로 고른 609프레임을 사용했습니다. <a href="docs/regression.md">26편 회귀 검증</a>에서는 26편(3,801프레임)의 후보 68건을 모두 검토하고 영상별 최종 경보를 확인했습니다.</sub>

</details>

---

## 추적과 경보 과정

<table>
<tr>
<td width="380" align="center">
<a href="assets/c1/alert.jpg">
<img src="assets/c1/alert.jpg" width="360" alt="NSRI 1호 영상의 동일한 93번 수영자에게 8.88초에 CHECK, 10.32초에 ALERT가 표시된 두 장면">
</a>
</td>
<td valign="top">
<h3>구조 사례 1 · 93번 수영자</h3>
<p>파도에 가려 8프레임 동안 탐지가 끊겼지만 <code>9.00초</code>에 같은 ID로 재연결하고 <code>CHECK (8.88초) → ALERT (10.32초)</code> 경보를 표시했습니다.</p>
<ol>
<li><b>수역 추정 &amp; 타일링</b> — 수역 경계를 구하고 육지 타일을 제외한 뒤(<a href="src/detector/water_tiles.py">water_tiles.py</a>), 전체 화면과 겹치는 타일 예측을 <code>FP32</code>로 결합합니다(GTX 1660 Ti 기준 RF-DETR <code>FP16</code>이 약 3배 느려 <code>FP32</code> 사용).</li>
<li><b>칼만 추적 &amp; 재연결</b> — 관측이 끊기면 칼만 필터로 위치를 예측해 1초 주기로 끊어진 ID를 다시 잇고, 반복 미탐·수중 정지·격렬 움직임 후보를 선별합니다.</li>
<li><b>비동기 3표 Gemini 재검토</b> — <code>--gemini</code> 옵션 시 워커 스레드가 ROI 크롭 영상·주변 프레임·추적 요약을 생성(<a href="scripts/c1_media.py">c1_media.py</a>)하고, 선택적 <a href="scripts/action_scorer.py">action_scorer.py</a> 필터 후 3표 투표로 최종 경보를 확정합니다.</li>
</ol>
<p><a href="docs/c1.md">수역 추정부터 Gemini 요청·응답까지 그림으로 보기 →</a></p>
<sub>위 시간은 분석 결과를 NSRI 1호 영상에 표시한 재생 위치입니다. 클릭하면 원본 크기로 볼 수 있습니다.</sub>
</td>
</tr>
</table>

---

## 시스템 구성

[![기본 실행기가 YOLO26x와 RF-DETR 탐지를 통합하고 사람별 추적과 재연결, 상태 판정, 선택적 Gemini 검토를 거쳐 경보를 결정하는 과정](assets/architecture.png)](assets/architecture.png)

<sub>해변과 수역을 함께 보는 기본 2모델 실행기의 전체 흐름입니다. <b>C1</b>은 첫 단계에서 YOLO26x를 빼고 RF-DETR만 사용해 수영자에 집중하며, 추적·재연결·선택적 Gemini 검토 파이프라인은 동일하게 공유합니다.</sub>

### 두 실행기를 유지한 이유

[SeaDronesSee로 학습한 RF-DETR Medium](https://huggingface.co/dronefreak/seadronessee-rfdetr-medium)은 해상 영상의 작은 수영자를 찾는 데 특화돼 있습니다. 육지 보행자와 물가 인원까지 추적할 때는 `YOLO26x` 결합이 여전히 필요해 두 실행기를 모두 유지했습니다.

| 용도 | 탐지 구성 | 정답과 연결된 수중 관측 | 육지 관측 |
|---|---|---:|---:|
| [전체 관제 · 기본 실행기](scripts/run.py) | `YOLO26x + RF-DETR` | **43/43** | **196/202** |
| [수영자 중심 · C1](scripts/c1.py) | `RF-DETR` 단독, 지정 수역 | 35/43 | 4/202 |

<sub>별도 검증에서 영상 3편의 9개 프레임을 사람이 판독했습니다(프레임별 관측 건수이며 동일 인물이 여러 번 포함될 수 있음). <a href="docs/regression.md">상태별 평가 기준과 결과</a></sub>

---

## 빠른 실행

### 1. 모델·GPU 없이 합성 궤적 시연 실행

Python 3.12에서 가중치나 API 키 없이 [합성 궤적 시연](assets/demo.mp4)을 생성할 수 있습니다:

```bash
python -m pip install numpy scipy opencv-python "Pillow>=11" av
python scripts/demo.py --media
```

### 2. 실제 해안 CCTV 영상 분석

[가중치 설치와 실행 옵션](docs/setup.md)을 완료한 뒤 목적에 맞는 실행기를 선택하세요:

| 실행 모드 | 명령어 | 용도 |
|---|---|---|
| 수영자 중심 로컬 실행 | `python scripts/c1.py --video <경로>` | 가장 빠른 수중 탐지·추적 (오프라인) |
| 원거리 서퍼 / 미세 표적 | `python scripts/c1.py --video <경로> --small-swimmers` | 자동 수역 추정 + 저임계 원거리 탐지 |
| Gemini 3표 재검토 포함 | `python scripts/c1.py --video <경로> --gemini` | 선별된 익수 의심 후보 3표 VLM 재검토 |
| 해변 + 수역 전체 관제 | `python scripts/run.py --video <경로>` | 육지 보행자·물가·수중 동시 추적 |

### 3. 테스트 실행

```bash
python -m pytest -q
```

<sub><code>--gemini</code>를 지정하지 않으면 외부 전송은 기본으로 꺼져 있습니다. 이 프로젝트는 관제 담당자의 추가 확인을 돕기 위한 개념 검증(PoC)입니다.</sub>

---

## 연구진과 한계

세 명이 해안 익수 탐지와 경보를 주제로 미세 객체 탐지, 시계열 행동 분류, 통합 경보를 나누어 연구했습니다. 이 저장소에는 실제 해안 구조 영상으로 평가한 통합 경보 파이프라인과 후속 통합 벤치마크([docs/step-b.md](docs/step-b.md))를 담았습니다.

| 참여자 | 주요 담당 연구 |
|---|---|
| [**김진성**](https://github.com/jinsunghub) | 해안 CCTV 통합 경보 파이프라인(`RF-DETR`·수역 추정·동일인 추적·Gemini 재검토·C1 최적화) 구현 및 실제 해안 구조 영상 검증 |
| [**김태인**](https://github.com/taein0926) | 원거리 미세 수영자 탐지 모델 비교 및 `SSPNet` 파인튜닝·외부 해안 영상 검증 |
| [**강신정**](https://github.com/seen02) | 시계열 익수 행동 분류 모델(`2Dseq-tiny`, `YOLO11-LiB`, `H20Saver`) 비교 실험 |

### 한계 및 향후 과제

- **경보 검증 범위** — [26편 평가](docs/regression.md)에서 익수 사례 9편 중 4편에 경보가 표시됐고(`44.4%`), 대조군 17편 중 1편에서 오경보가 발생했습니다(`5.9%`). 미탐이 발생한 익수 사례 2편(`V10`, `V13`)은 후보가 생성되지 않았으며, 구조 사례 2편의 대상 일치와 별도로 추가 영상에서의 대상 일치 검증이 필요합니다.
- **처리 속도** — 초당 약 8장 추출 기준 C1은 노트북 `GTX 1660 Ti Max-Q`에서 `1.88–3.22 FPS`로 동작합니다(30초 720p 영상 로컬 분석 `74.55초`). 실시간 관제 적용을 위해서는 데스크톱/서버급 GPU가 필요합니다.
- **원거리 행동 구분** — 송정 실험에서는 보드에 앉은 서퍼를 수영 중으로 분류한 사례가 39건이었고, 오프라인 A/B 재생에서 단순 `RF-DETR + SSPNet` 결합은 `V10`을 복구하지 못하면서 정상 수영자 후보를 늘렸습니다(`V17`에서 `1 → 3건`, [docs/step-b.md](docs/step-b.md)). 후속 연구에서 학습된 `2Dseq-tiny` 가중치를 [scripts/action_scorer.py](scripts/action_scorer.py) 훅에 연결해 Gemini 검토 전 정상 수영과 익수를 1차 필터링할 수 있습니다.

---

## 더 알아보기

| 찾는 내용 | 문서 |
|---|---|
| 설치 · 가중치 · CLI 옵션 | [실행 방법](docs/setup.md) |
| 수역 추정 → 타일링 → 칼만 → Gemini 상세 해설 | [C1 단계별 시각화](docs/c1.md) |
| 4편 실측 처리 시간 원본 데이터 | [처리 시간 CSV](docs/c1-live.csv) |
| 26편 회귀 검증 및 68건 후보 전수 결과 | [26편 검증](docs/regression.md) |
| 25개 조합 탐색 및 초기 A/B 비교 | [실험 기록](docs/experiments.md) |
| SSPNet · 2Dseq-tiny 통합 실험 | [확장 실험](docs/step-b.md) |
| 기존 2모델 실행기 벤치마크 | [이전 실험](docs/baseline.md) |
| 데이터 출처 및 라이선스 고지 | [자료 출처](NOTICE.md) |
