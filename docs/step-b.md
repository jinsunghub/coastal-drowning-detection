# C1 확장 실험 · SSPNet 재추적과 2Dseq-tiny 연결

[C1 파이프라인](c1.md) · [26편 회귀 검증](regression.md) · [환경 설정](setup.md)

## SSPNet을 추가하면 놓친 후보를 찾을 수 있을까?

**V10에서는 복구하지 못했다.** 결합 후 추적이 2개 늘었지만 Monitor가 검토 대상으로 고른 사건은 없었다. V13은 동일 구간의 SSPNet 결과가 없어 결합 효과를 판단할 수 없다.

Docker Desktop의 Linux 엔진에 연결할 수 없어 새 GPU 추론은 실행하지 못했다. 아래 결과는 기존 RF-DETR 원시 탐지와 `epoch_10.pth`로 기록된 SSPNet 캐시를 이용한 CPU 재추적 결과다. A는 RF-DETR 단독, B는 RF-DETR과 SSPNet을 결합했다. 두 조건에 같은 원본 프레임, 자동 수역 경계와 기본 C1 설정을 사용했다.

| 영상 | 구분 | 표본 프레임 | 수역 결합 후 박스 A → B | 추적 A → B | 검토 후보 A → B |
|---|---|---:|---:|---:|---:|
| V10 | 익수 | 115 | 300 → 338 | 9 → 11 | 0 → 0 |
| V13 | 익수 | 106 | 245 → 미실행 | 6 → 미실행 | 0 → 미실행 |
| V16 | 정상 수영 | 54 | 517 → 1,257 | 13 → 96 | 0 → 0 |
| V17 | 정상 수영 | 159 | 389 → 553 | 7 → 13 | 1 → 3 |

정상 수영 2편에서 총 후보가 1건에서 3건으로 늘었다. V17의 추가 검토 부담과 V16의 추적 수 증가를 확인했다. 이 실험은 영상 검토 직전에 끝나므로 **최종 오경보율 변화는 미측정**이다. 26편 검증의 경보 집계는 그대로 유지한다.

## 오프라인 재현

저장소 루트에서 PowerShell로 실행한다. 예시는 별도 연구 작업 폴더 `../coastal_sspnet`에 원본과 캐시가 있는 경우다. 영상, 캐시, 가중치는 저장소에 포함하지 않는다.

```powershell
$s = (Resolve-Path ../coastal_sspnet).Path
$py = "$s/.venv_yolo/Scripts/python.exe"
$base = "$s/outputs/speed_experiments_20261210/c1_optimization_20261214/release"
& $py scripts/sspnet_replay.py --c1-dir "$base/florida_rip_current/auto" --sspnet "$s/outputs/rip_current_sspnet/detections.json" --out ../tmp/replay-v10
& $py scripts/sspnet_replay.py --c1-dir "$base/imperial_48_62s/auto" --out ../tmp/baseline-v13
& $py scripts/sspnet_replay.py --c1-dir "$base/deadsea_cctv/auto" --sspnet "$s/outputs/real_deadsea/detections/real_coastal_deadsea_zone_detections.json" --out ../tmp/replay-v16
& $py scripts/sspnet_replay.py --c1-dir "$base/two_swimmers_drone/auto" --sspnet "$s/outputs/real_epoch10/detections/real_coastal_two_swimmers_detections.json" --out ../tmp/replay-v17
```

- [재추적 도구](../scripts/sspnet_replay.py)는 C1 출력의 `run.json`, `reviews.json`, `water.json`, `detections.jsonl`과 선택 항목 `deep.json`을 읽는다. 기존 프로필이 없으면 기본값을 쓴다.
- SSPNet의 탐지 JSON은 스키마 1.0을 따른다. 영상 파일명, 크기, 원본 프레임 수와 FPS를 확인한 뒤 C1의 `source`를 SSPNet의 `frame_idx`와 맞추고 시각을 검사한다. 표본 프레임이 누락되면 중단한다. 빈 탐지 목록은 허용한다.
- RF-DETR의 `raw`와 SSPNet의 `person` 및 `swimmer` 박스를 별도 입력으로 전달한다. 기존 수역 필터와 중복 결합을 적용하고 각 조건마다 새 Monitor로 추적과 사건 판정을 시작한다.
- 새 출력 폴더의 `comparison.json`에 두 조건의 집계와 후보 수 차이를 쓴다. SSPNet 생략 시 B와 차이는 `null`이다. `rf/`와 `rf_sspnet/`의 `fused.jsonl`, `tracks.json`, `candidates.json`에서 세부 결과를 확인한다. 조건 간 추적 ID는 달라질 수 있어 원본 시각과 위치를 함께 비교한다.

### Docker GPU 사용이 가능해지면 V13 보완

위 변수와 별도 연구 폴더의 Docker 실행기를 사용한다. 컨테이너 입력 경로는 마운트된 연구 폴더 기준이다. V10을 다시 추론하려면 영상 경로를 `data/raw_videos/real_coastal_rip_current_swimmers.mp4`로 바꾸고 출력 경로도 새로 지정한다.

```powershell
$detectorArgs = @(
  '--backend', 'sspnet', '--video', 'outputs/imperial_beach_clips/imperial_beach_48_62s.mp4',
  '--config', 'third_party/SSPNet/configs/sspnet/faster_rcnn_r50_sspnet_1x_coco.py',
  '--checkpoint', 'checkpoints/epoch_10.pth', '--model-tag', 'sspnet_epoch10',
  '--device', 'cuda:0', '--score-thr', '0.10', '--img-scale', '1280', '1024',
  '--output', 'outputs/sspnet_v13.json'
)
& "$s/docker/run_sspnet.ps1" -DetectorArgs $detectorArgs
if ($LASTEXITCODE -ne 0) { throw 'SSPNet 실행 실패' }
& $py scripts/sspnet_replay.py --c1-dir "$base/imperial_48_62s/auto" --sspnet "$s/outputs/sspnet_v13.json" --out ../tmp/replay-v13
```

## 2Dseq-tiny 연결 지점

[ActionScorer](../scripts/action_scorer.py)는 Monitor가 선별한 사건의 시간순 ROI 영상과 메타데이터를 받아 VlmRoiVerifier 호출 여부를 결정한다. 후보가 없는 V10과 V13에는 이 단계가 실행되지 않는다. **2Dseq-tiny 가중치와 전처리 규격은 아직 없어 실제 분류 성능은 검증하지 않았다.**

기본 실행은 기존 비동기 경로를 유지한다. 플러그인을 지정하면 후보 순서대로 ROI를 준비해 점수를 구한 뒤 검토를 예약한다. 모델은 실행당 한 번 생성한다. 신뢰할 수 있는 로컬 모듈만 사용한다.

```python
# scripts/local_action.py로 저장할 연결 예시
from action_scorer import MockActionScorer, TwoDSeqTinyAdapter

def build():
    return MockActionScorer(0.7)  # 연결 확인용 고정 점수
```

```powershell
& $py scripts/c1.py --video "$s/data/raw_videos/real_coastal_two_swimmers.mp4" --weights "$s/checkpoints" --out ../tmp/action-check --action-scorer local_action:build --action-threshold 0.5 --no-render
```

가중치 수령 후 `build()`에서 모델을 로드하고 `TwoDSeqTinyAdapter(predict)`를 반환한다. `predict(sample)`에서 `sample.clip`(기본 4 FPS, 320×320 MP4)과 `sample.roi_meta`(ROI별 시각과 좌표)를 사용해 모델 규격에 맞게 표본 추출과 정규화를 수행한다. 입력에는 `track_id`와 C1 표본 기준 `alert_frame`도 있다. 익수 의심 확률을 Python 실수로 반환한다.

| 반환값 | 처리 |
|---|---|
| 임계값 이상 | 기존 검토 경로로 전달 |
| 임계값 미만 | `action_filtered`로 기록하고 검토 한도에서 제외 |
| `None`, 추론 예외, 범위 밖 값, NaN | 보류 또는 오류를 기록하고 기존 검토 경로로 전달 |

`--gemini`가 없으면 외부 검토를 호출하지 않는다. 기본 임계값 0.5는 연결 시험용이며 실측으로 보정하지 않았다. `action_scores.json`과 각 ROI의 `action.json`에서 판정 근거를 확인한다. `run.json`의 후보 수는 검토 완료, 미결, 행동 필터 제외 건수의 합이다. [단위 테스트](../tests/test_step_b.py)는 실제 모델과 외부 요청 없이 실행한다.
