# final-integration 통합 및 검증

## 반영 기준

| 기준 | 채택한 구현 |
| --- | --- |
| `main` `0b76496` | 안정 버전의 P/C/R SSIM, 대표 프레임과 그룹, 실시간 전사·동기화, Hybrid RAG, 저장, 세션 분석기 및 GUI 키 저장 방식 |
| `integration` `a7411bc` | 개선된 창 선택, 최소화 후 자동 복구, 채팅 UI·화면 분할과 튜토리얼, 시작 요청 대기, 측정 로그와 WASAPI 사전 연결 |
| `feat/recent-window-baseline` `ac52611` | Full/Recent-window 모드, 선택적 사전 로딩, 최근 30개 프레임 보존, 제출 시각 이하의 입력, 평가 지표와 분석기 |

Full은 P/C/R과 질문 시점 스냅샷을 사용한다. 스냅샷이 없으면 해당 필드만 `None`으로 처리하고, 지금 화면을 확인할 수 없는 경우 프롬프트에 알린다. Recent-window는 주기 캡처만 사용하고 나노초 제출 경계를 고정한다. 두 모드는 프레임·전사 시계, Whisper GPU 모델, OpenAI 생성 옵션, 세션 분리와 기록을 공유한다. 최종 평가의 멀티모달 맥락 활용 효과 검증은 [평가 프로그램](final-evaluation.md)에 정리한다.

## 모델 및 실행

UI가 먼저 열리고 별도 Python 제어 스레드에서 모델 준비 상태를 관리한다. Full은 Paddle 분류기, Whisper, CPU 임베딩 및 설정된 재정렬 모델을 준비한다. Recent-window는 공통 Whisper만 유지한다. Full을 벗어날 때 Paddle 모델을 해제하고 검색 모듈 참조를 정리한다. WASAPI와 리샘플러는 사전 준비하며, 세션 종료 후 같은 출력 장치를 재연결한다.

이전 코드에서는 Qt가 모델 로딩과 수집을 별도 작업으로 호출할 때 같은 Windows 스레드의 Python 상태가 바뀌었고, Paddle 입력 복사에서 `0xC0000005`가 재현됐다. 전용 Python 스레드가 Paddle 생성, 캡처 크기별 워밍업, 최초·이후 추론과 해제를 모두 담당한다. 캡처 크기별 워밍업 이후에 세션 시계를 시작한다.

서비스 실행은 Full, GPU PP-DocLayout_plus-L과 GPU Whisper Large-v3-turbo, 실제 OpenAI API, Hybrid RAG를 활성화한다. 호환 검사에 실패하면 수집을 제한하고 원인을 표시한다. 복구 불가능한 GPU 상태는 재시작 안내를 표시한다. 도구 모음의 **OpenAI API 키 설정**은 마스킹 입력을 제공하며 다음 요청부터 변경된 키를 사용한다. 화면·음성 수집은 키 없이도 가능하다. [설치와 실행](integration-runtime.md)

## 충돌 해결

| 파일 | 통합 결과 |
| --- | --- |
| `desktop_app/controller.py`, `desktop_app/runtime.py` | 단계별 준비와 대기 요청, GPU 수명 관리, 모드별 준비, 전사 모델 재사용과 엄격한 GPU 정책을 결합 |
| `desktop_app/main.py`, `desktop_app/main_window.py` | 개선 UI와 튜토리얼을 유지하고 평가 선택과 API 키 도구를 배치 |
| `audio_processing/processor.py` | 장치·리샘플러 사전 준비와 전사 시각·평가 메타데이터를 결합 |
| `frame_processing/pipeline.py`, `frame_processing/processor.py` | 창 최소화 예외, 동적 크기, 나노초 관측 시각과 Recent-window 저장을 결합 |
| `context_qa/selector.py`, `context_qa/service.py`, `context_qa/store.py` | 독립적인 선택적 스냅샷, 모드별 프롬프트, 세션·평가 기록을 유지 |
| `interface_spec/contracts.py` | 선택적 시작·제출 프레임과 정밀 제출 시각을 함께 검증 |
| `docs/context_qa_db.md`, `scripts/gen_db_doc.py`, `tests/test_ssim_experiments.py` | DB 설명의 `-1` 의미를 통일하고 실험 생성자 호출을 정리 |

## 검증 결과

- 자동화 테스트 362개 통과. Paddle의 생성·워밍업·프레임 스레드에서 요청한 추론·해제가 같은 Python 스레드에서 실행되는 회귀 검사를 추가했다. GPU 초기화 실패 시 CPU가 로딩되지 않는 경로, 선택적 스냅샷, 평가 시간 경계·격리·토큰·비용·세션 분석을 검사했다.
- API 키의 마스킹과 교체, 다른 설정 보존, 인증 오류 마스킹, 이미 만든 OpenAI SDK 클라이언트의 다음 HTTP 요청에 적용되는 Authorization을 검증했다. HTTP 검증은 로컬 테스트 전송 계층을 사용했다. 실제 API 키가 필요한 온라인 응답과 청구 단가 대조는 미검증이다.
- Windows x64, Python 3.12.16, RTX 4060 Ti 8GB, 드라이버 610.88, Paddle 3.3.1 CUDA 12.9 환경에서 실제 Win32 창 선택과 영역 캡처, WASAPI와 Whisper GPU를 사용했다. 테스트 창을 최소화하고 복원했으며 같은 세션에서 자동 재개됐다. 명시적 일시정지·재개와 종료도 확인했다.
- Full → Recent-window → Full 순서로 세 세션을 실행했다. Full 양쪽에서 실제 GPU 분류 결과와 JPEG가 저장됐고, 생성한 음성을 기본 출력으로 재생한 첫 Full 세션에는 전사 5개가 저장됐다. Recent-window는 GPU 분류기와 RAG가 비어 있는 상태에서 세션을 저장했고 분석기 HTML·CSV·JSON 내보내기를 완료했다.
- 새 프로세스에서 기본 실행 진입점을 다시 실행했다. 다른 개발용 환경 설정이 있던 프로세스에서도 Full, GPU, 실제 API 모드로 준비됐고 정상 종료했다. 이 재실행에서 창은 약 264ms에 표시됐고 모델은 총 54.1초에 준비됐다.
- 다른 GPU 세대·VRAM 용량, 오랜 강의의 지속 성능, 다중 GPU, 실제 API 질문 유형별 품질은 추가 실측 대상이다. CPU 호환 경로는 개발 실행에 남아 있다.

## 실제 기기 측정

| 항목 | 이번 실행의 관측값 |
| --- | ---: |
| 초기 Full Paddle 준비, GPU 검사 포함 | 26.3초 |
| 초기 Whisper 준비, GPU 검사 포함 | 6.0초 |
| 초기 MiniLM 사전 로딩 | 27.3초 |
| Full 창 캡처 / 돌아온 Full 영역 캡처 워밍업 | 435 / 220ms |
| 수집 클릭 → 워커 시작, Full 창 / Recent-window 영역 / Full 영역 | 492 / 61 / 277ms |
| GPU 전체 사용량, 앱 준비 전 / 첫 Full 수집 / Recent-window 수집 / 마지막 Full 수집 | 1,115 / 3,716 / 3,563 / 4,013MiB |
| GPU 전체 사용량, 앱 자원 정리 직후 | 1,584MiB |

VRAM은 같은 PC의 다른 그래픽 사용량을 포함한 `nvidia-smi` 샘플이다. 이 실측은 최소 요구량이나 프로세스 단독 피크를 뜻하지 않는다. 모델 준비 시간은 질문 응답 시간 지표에 포함되지 않는다.
