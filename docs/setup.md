# 설치와 실행

## 모델 없이 시연하기

Python 3.12 환경에서 프로젝트 최상위 폴더를 열고 실행한다. 아래는 Windows PowerShell 예시다.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install numpy scipy opencv-python "Pillow>=11" av
.\.venv\Scripts\python.exe scripts/demo.py --media
```

합성 궤적 세 개에 상태 분석기를 적용한다. 첫 대상의 관측이 반복해서 끊기며 48번째 인덱스(4.8초)에 익수 의심 상태로 바뀐다. `outputs/demo`에 시연용 GIF, MP4, 정지 화면이 생긴다. 이 데모에는 카메라 입력, 모델 추론, 외부 요청이 없다.

## 실영상 분석 환경 설정

Windows, Python 3.12, PyTorch 2.6.0과 CUDA 12.4 환경에서 확인했다. [PyTorch 설치 안내](https://pytorch.org/get-started/previous-versions/)에서 장치에 맞는 패키지를 확인한다.

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
```

### 가중치

공식 배포 파일을 아래 이름으로 저장한다. [두 모델의 출처와 이용 조건](../NOTICE.md)을 확인한다. 실행기는 로드 전에 SHA-256이 일치하는지 검사한다. 현재 배포본의 해시가 다르면 동일 버전인지 먼저 확인한다.

| 모델 | 내려받을 파일 | 로컬 경로 |
|---|---|---|
| [Ultralytics YOLO26x](https://docs.ultralytics.com/models/yolo26/) | yolo26x.pt | checkpoints/coco_yolo26x.pt |
| [SeaDronesSee RF-DETR Medium](https://huggingface.co/dronefreak/seadronessee-rfdetr-medium/tree/main) | checkpoint_best_total.pth | checkpoints/seadronessee_rfdetr_medium.pth |

### 수역 집중 실험 C1

[실제 검토 예시와 요청·응답 형식](c1.md)에서 93번 수영자의 판정 과정을 확인할 수 있다.

RF-DETR 가중치 한 개를 준비한다. 위 패키지는 모두 설치한다. 기본 실행은 자동 수역 추정과 로컬 후보 생성까지 진행하며 외부 전송은 없다.

```powershell
.\.venv\Scripts\python.exe -B scripts/c1.py --video data/beach.mp4 --out outputs/c1
```

- 카메라별로 보정한 경우 `--water configs/water.example.json`과 동일한 형식의 `--deep-water 경로`를 지원한다. 자동 수역은 깊은 물 경계를 별도로 추정하지 않는다.
- 실제 검토를 하려면 전송 권한이 있는 영상에 한해 환경 변수 `GEMINI_API_KEY`를 설정하고 새 출력 폴더로 `--gemini --max-reviews 5`를 추가한다. C1의 기본 검토 상한은 영상당 32건이다. 이 예에서는 후보 5건까지 검토하고 각 후보에 최대 3회 유료 요청한다. 후보 영상과 장면 맥락이 전송된다. 미검토·실패 건은 확정 경보로 처리하지 않는다.
- `run.json`에 입력 장수, 시간, 요청 수, 미검토 건수가 남는다. `states.json`과 `monitor.mp4`로 전체 상태를 확인한다. `--no-render`로 저장을 생략할 수 있다. `rois`와 출력 기록은 로컬 보관한다.
- GPU 최적화는 위 버전의 내부 전처리 API에 의존한다. `--device cpu`는 표준 RF-DETR 경로를 이용한다.

#### 원거리 수영자 실험 · `--small-swimmers`

```powershell
.\.venv\Scripts\python.exe -B scripts/c1.py --video data/beach.mp4 --small-swimmers --out outputs/c1-small
```

| 설정 | 기본 C1 | `--small-swimmers` |
|---|---:|---:|
| RF-DETR 및 수역 박스 점수 하한 | 0.15 | 0.09 |
| 추적 1차 / 2차 점수 기준 | 0.20 / 0.12 | 0.11 / 0.09 |
| 박스 통합 시 중심 거리 기준 | 18px | 12px |

송정 실험에서는 수역을 16장으로 한 번 추정했다. 같은 영상에서 설정만 비교하려면 두 실행 모두 `--water`를 생략하거나 동일한 수역 파일을 지정한다. 적용한 원거리 설정은 `run.json`의 `detection_profile`에서 확인할 수 있다.

점수가 낮은 후보가 늘면서 오경보가 증가할 수 있다. 위 명령은 Gemini에 영상을 보내지 않으며, 검토 후 경보 결과는 별도로 `--gemini`를 켰을 때만 확인할 수 있다.

#### 실시간 관제 대시보드

CUDA와 위 RF-DETR 가중치를 준비한다. YouTube 라이브를 사용할 때만 `python -m pip install -U yt-dlp`를 같은 가상환경에서 실행한다.

```powershell
.\.venv\Scripts\python.exe -B scripts/live_dashboard.py --weights checkpoints --alerts-dir outputs/live_dashboard/alerts
```

[로컬 대시보드](http://127.0.0.1:8765)에서 프리셋을 고르거나 YouTube 라이브·RTSP·HLS 주소, 웹캠 번호(`0`), 로컬 영상 경로를 입력하고 **관제 시작**을 누른다. `--autostart demo`를 추가하면 저장소의 합성 영상 `assets/demo.mp4`로 시작한다. Gemini 검토는 기본으로 꺼져 있다. 전송 권한이 있는 영상에 한해 `GEMINI_API_KEY`를 설정하고 검토를 켜면 후보 영상과 주변 이미지가 전송되며 비용이 발생할 수 있다.

### 기존 2모델 실행

```powershell
.\.venv\Scripts\python.exe scripts/run.py --video data/beach.mp4 --out outputs/first
```

- 영상은 사용 권한이 있는 파일을 직접 준비한다. 파일의 원본 프레임률로 처리하며 매 실행마다 새 출력 폴더를 지정한다.
- 수역은 기본적으로 자동 추정한다. 카메라 시점에 맞게 [예시](../configs/water.example.json)의 원본 픽셀 좌표를 바꾸고 `--water configs/water.example.json`으로 직접 지정할 수 있다. 예시는 1280×720 기준이다. 깊은 수역을 별도로 정의했다면 `--deep-water 경로`를 사용한다.
- 다른 위치에 가중치가 있으면 `--weights 폴더`, 영상 저장을 생략하려면 `--no-render`를 추가한다. CPU 실행 옵션은 `--device cpu`다.
- `beach_states.json`은 사람별 상태와 경보 시점, `beach_monitor.mp4`는 표시 영상, `comparison.mp4`는 원본과 표시 영상 비교다. `run.json`에는 모델 로딩과 프로세스 시작을 포함한 단계별 경과 시간이 남는다.

### 선택 기능 · Gemini

기본 모드는 로컬에서 경보 후보를 표시한다. `--gemini`를 붙이면 Gemini에 후보별 영상, 맥락 이미지와 궤적 요약을 전송하고 비용이 발생할 수 있다. 전송이 허용된 자료만 사용한다. 키는 환경 변수 `GEMINI_API_KEY`로 전달하고 저장소에 기록하지 않는다.

기존 2모델 실행기(`scripts/run.py`)의 기본 상한은 검토 사건 12건, 기본 판정은 1표다. 예를 들어 `--gemini --max-reviews 2 --votes 3`은 최대 두 사건을 검토하고 조건을 충족할 때 사건당 최대 세 표를 사용한다. 통신 재시도 때문에 실제 요청 수는 달라질 수 있다. 판정 파일과 추출 영상은 결과 폴더에만 보관한다.

[실험 기록](experiments.md)은 균등 8fps로 별도 재평가한 결과다. 이 실행기의 원본 프레임률 처리와 표본 시점이 다르다.
