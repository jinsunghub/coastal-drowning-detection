# 구성 요소와 자료 출처

- [Ultralytics YOLO26](https://docs.ultralytics.com/models/yolo26/)는 [Ultralytics의 라이선스 안내](https://www.ultralytics.com/license)를 따른다. 여기에서 사용한 패키지의 표기는 AGPL-3.0이다.
- [RF-DETR](https://github.com/roboflow/rf-detr)과 [dronefreak의 SeaDronesSee RF-DETR Medium 체크포인트](https://huggingface.co/dronefreak/seadronessee-rfdetr-medium)는 사용한 배포본에 Apache-2.0으로 표기되어 있다.
- 선택 기능인 [Gemini API](https://ai.google.dev/gemini-api/terms)는 서비스 제공자의 이용약관을 따른다.
- 각 패키지와 가중치는 별도 배포된다. 원본 실험 영상, 외부 모델 가중치, API 인증 정보와 전송용 원본 요청 파일은 저장소에 포함하지 않는다.

## 시연과 분석 자료

- [NSRI 구조 사례 1](https://www.youtube.com/watch?v=H0daduuzxdg)과 [구조 사례 2](https://www.youtube.com/watch?v=Gzzply4zgY8)는 남아프리카공화국 National Sea Rescue Institute의 해변 구조 영상이다. 원본 영상의 권리는 각 권리자에게 있다.
- [C1 분석 예시](docs/c1.md)의 타일, 탐지 박스, 추적 GIF와 경보 화면은 첫 번째 사례의 일부에 분석 결과를 표시한 자료다. 추적 ID는 해당 영상 안에서만 쓰인다. 와이키키 수역 도식은 OpenCV로 계산한 마스크와 경계를 나타낸다.
- [오프라인 시연](assets/demo.mp4)은 직접 구성한 합성 궤적을 사용한다. 성능 표는 실영상 평가에서 집계했다. 현장 구조 판단에 사용하려면 별도 검증이 필요하다.
