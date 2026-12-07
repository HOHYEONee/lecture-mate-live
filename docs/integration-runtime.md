# CLUE 통합 실행

탐색기에서 **CLUE 실행.vbs**를 열면 설치 상태를 확인한 뒤 CLUE Full을 시작합니다. 설치나 복구가 필요한 경우에만 진행 창이 열립니다. 설치 실패 원인은 `clue-launch.log`에서 확인합니다.

앱은 콘솔 창 없이 `pythonw.exe`로 실행합니다. `clue.log`의 `runtime interpreter`와 `runtime libraries` 항목에서 Python 실행 경로, 콘솔 연결 여부, 대체한 표준 스트림, 설치된 주요 라이브러리 버전을 확인할 수 있습니다. 초기화 오류와 traceback도 같은 로그에 기록됩니다.

도구 모음의 **OpenAI API 키 설정**에서 마스킹된 입력란에 키를 입력합니다. 저장한 키는 다음 API 요청에 반영됩니다. 키가 없거나 인증·권한 오류가 나면 질문창에서 안내와 API 키 설정을 표시합니다. 실패한 질문은 입력란에 남아 다시 전송할 수 있습니다. 캡처와 전사는 계속 사용할 수 있습니다.

관리자는 PowerShell에서 다음 명령으로 실행 환경을 확인할 수 있습니다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-demo.ps1 -Diagnose
```

진단은 NVIDIA 장치, 드라이버, 전체·가용 VRAM과 모델별 GPU 검사 결과를 보여 줍니다. 여러 CUDA 장치가 있을 때는 장치 UUID와 가용 VRAM을 대응해 검사 순서를 정합니다. [Windows 설치와 요구사항](../INSTALL-dependencies-win-py312.md)

## 모델 준비와 수집

| 모드 | 프레임 | 전사 | 검색 |
| --- | --- | --- | --- |
| CLUE Full | GPU PP-DocLayout_plus-L 및 CPU P/C/R SSIM | GPU Whisper Large-v3-turbo | CPU MiniLM Hybrid RAG, 설정 시 재정렬 |
| Recent-window | 1 FPS 캡처와 최대 30개 최근 프레임 | GPU Whisper Large-v3-turbo | 최근 프레임·전사와 대화, 평가용 시간 경계 |

창을 먼저 표시한 뒤 백그라운드에서 모델과 WASAPI 기본 장치 및 리샘플러를 준비합니다. 시작 요청은 현재 선택한 모드가 준비되면 처리합니다. Full 모델의 캡처 크기별 워밍업은 수집 시작 단계에서 실행하고, 그 뒤 세션 시계를 시작합니다. 로그에서 모델별 `preparation_ms`, `frame classifier_warmup_ms`, `request_to_capture_workers_ms` 및 첫 저장 시각을 확인할 수 있습니다.

Full 세션을 연달아 실행하면 준비된 모델을 재사용합니다. Recent-window로 전환할 때 Full 전용 분류기와 검색 모델을 해제하고, 공통 Whisper 모델은 재사용합니다. WASAPI 스트림은 세션 종료 후 같은 출력 장치에 다시 사전 연결합니다. 호환 검사나 실제 모델 준비에 실패하면 앱이 원인을 표시하고 수집 시작을 막습니다. 복구 불가능한 GPU 추론 오류가 나면 앱을 재시작해야 합니다.

모드 전환은 수집 대기 중에 가능합니다. 각 세션의 모델·장치, 질문과 선택 맥락, 응답 시간, 프레임과 전사는 `sessions/<session_id>/`에 저장됩니다. [평가 데이터와 분석기](recent-window-evaluation.md)

## 개발 실행

`run-demo.ps1 -Development`와 직접 Python 실행에서는 프로젝트 `.env`의 개발 설정을 적용할 수 있습니다. `CLUE_FRAME_CLASSIFIER=cpu`, `CLUE_ASR_DEVICE=cpu`, `CLUE_ENABLE_AUDIO=0`, `CLUE_FAKE_LLM=1` 및 초기 `CLUE_EVALUATION_MODE`는 개발·점검용입니다. 기본 실행은 Full, 실제 OpenAI Responses API, GPU 분류와 전사를 선택합니다. `CLUE_MODEL`(기본 `gpt-6.2-sol`)과 생성 옵션은 두 평가 모드에서 같은 설정을 사용합니다. `CLUE_USE_KO_RERANKER=1`은 Full의 CPU 재정렬 사전 로딩을 활성화합니다.
