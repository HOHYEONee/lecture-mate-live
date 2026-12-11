# CLUE — Lecture Mate Live

**온라인 강의의 실시간 맥락을 이해하는 멀티모달 AI 학습 파트너**

CLUE는 온라인 강의의 화면과 음성을 실시간으로 수집하고, 학습자가 별도의 자료 첨부나 맥락 설명 없이 강의 내용에 대해 질문할 수 있도록 지원하는 Windows 데스크톱 애플리케이션입니다. 현재 화면뿐 아니라 이전 강의 내용과 대화 이력을 활용하여 답변합니다.

가천대학교 P-실무프로젝트 · SW1분반 1조 · 팀 CLUE

## 1. 실행 환경

| 항목 | 요구사항 및 권장 환경 |
| --- | --- |
| 운영체제 | Windows 10/11 (64비트) |
| Python | Python 3.12 (64비트), Python Launcher |
| GPU | NVIDIA GeForce GTX 10 시리즈 이상 권장 |
| GPU 메모리 | 8GB 이상 권장 |
| NVIDIA 드라이버 | 해당 GPU의 최신 호환 드라이버 권장 |
| RAM | 16GB 이상 권장 |
| 저장 공간 | 15GB 이상 여유 공간 권장 |
| 인터넷 | 초기 설치 및 OpenAI API 사용 시 필요 |
| API | OpenAI API 키 및 API 사용 권한 |

- GPU, 메모리 및 저장 공간은 원활한 사용을 위한 권장 환경이며, 실제 실행 가능 여부는 GPU와 드라이버의 호환성 및 모델 준비 과정에서 확인됩니다.
- CUDA Toolkit과 cuDNN을 별도로 설치할 필요는 없습니다. 필요한 CUDA 12.9 호환 런타임과 라이브러리는 자동 설치 과정에서 구성됩니다.
- NVIDIA GPU가 확인되면 PP-DocLayout_plus-L과 Whisper Large-v3-turbo를 준비합니다. NVIDIA GPU가 확인되지 않으면 경량 화면 분류기와 Whisper base를 CPU에서 실행합니다. 임베딩과 SSIM은 두 환경에서 CPU를 사용합니다.

## 2. 설치 및 실행

1. [Python 공식 다운로드 페이지](https://www.python.org/downloads/windows/)에서 Python 3.12 Windows 64비트 설치 프로그램을 내려받아 Python Launcher와 함께 설치합니다.
2. 필요한 경우 [NVIDIA 드라이버 다운로드](https://www.nvidia.com/ko-kr/drivers/)에서 해당 GPU의 최신 호환 드라이버로 업데이트합니다.
3. [GitHub 저장소](https://github.com/HOHYEONee/lecture-mate-live)의 `main` 브랜치에서 **Code → Download ZIP**을 선택하고 전체 파일을 압축 해제합니다.
4. 압축을 해제한 폴더에서 **`CLUE 실행.vbs`**를 더블클릭합니다.
5. 최초 실행 시 필요한 가상환경, 라이브러리 및 AI 모델을 자동으로 설치합니다. 설치가 완료되면 CLUE가 실행됩니다. 이후에도 동일한 파일로 실행할 수 있습니다.

최초 실행은 모델과 패키지 다운로드가 필요하므로 인터넷 연결과 충분한 저장 공간을 확보해 주세요. 실행 파일만 따로 이동하지 말고 프로젝트 폴더 전체를 유지해 주세요.

## 3. 사용 방법

### 3-1. OpenAI API 키 설정

앱 상단의 **i 버튼(사용 안내 및 API 키 설정)**에서 API 키를 입력하거나 변경합니다. API 키는 [OpenAI API 플랫폼](https://platform.openai.com/api-keys)에서 발급받을 수 있습니다.

ChatGPT 구독과 OpenAI API 사용료는 별개입니다. API 키와 사용 가능한 결제 및 모델 권한이 필요하며, 실제 질의응답 시 API 사용량에 따라 비용이 발생할 수 있습니다. 키가 없어도 화면과 음성 수집은 사용할 수 있습니다.

### 3-2. 강의 화면 설정 및 수집 시작

1. 시청할 온라인 강의 영상을 엽니다.
2. CLUE에서 **강의 화면 영역 선택** 또는 상단의 **프로그램 창 선택**을 이용하여 강의 화면을 지정합니다.
3. 상단의 실행 모드는 기본값인 **CLUE Full**을 유지합니다.
4. 모델 준비 상태를 확인한 뒤 시작 버튼을 눌러 수집을 시작합니다.
5. 강의를 재생합니다. CLUE가 화면과 시스템 오디오를 수집하여 질의응답에 필요한 맥락을 구성합니다.

강의 소리는 Windows의 기본 출력 장치를 사용합니다. 강의와 관련 없는 시스템 소리 및 알림이 함께 수집되지 않도록 주의해 주세요.

### 3-3. 강의 내용에 질문하기

강의 시청 중 채팅창에 질문을 입력하고 Enter 또는 전송 버튼을 누릅니다. 답변은 스트리밍으로 표시됩니다.

**질문 예시**

- 지금 화면에 있는 수식이 의미하는 것은 무엇인가요?
- 방금 설명한 개념을 예시를 들어 다시 설명해 주세요.
- 아까 설명한 방법과 현재 방법의 차이는 무엇인가요?
- 이 예제와 비슷한 연습 문제를 만들어 주세요.
- 이전 답변에서 설명한 방법을 조금 더 자세히 알려주세요.

수집은 상단 버튼으로 일시정지하거나 재개할 수 있으며, 강의가 끝나면 수집 종료 버튼을 누릅니다. i 버튼에서 사용 안내를 열고 톱니바퀴 버튼에서 현재 창과 수집 상태를 확인할 수 있습니다.

## 4. 주요 기능 및 시스템 구성

- **이미지 처리:** 1 FPS 화면 캡처, P/C/R 기반 SSIM 프레임 관리와 PP-DocLayout_plus-L 기반 화면 분류.
- **음성 처리:** WASAPI Loopback 시스템 오디오 수집, faster-whisper Large-v3-turbo 기반 실시간 전사.
- **맥락 검색:** BM25와 임베딩 기반 Hybrid RAG를 활용한 과거 강의 맥락 검색.
- **멀티모달 질의응답:** 질문과 관련된 화면, 전사 및 대화 이력을 구성하여 OpenAI Responses API로 답변 생성.
- **데스크톱 UI:** PySide6 기반 화면 선택, 수집 제어, 스트리밍 채팅.

```mermaid
flowchart LR
    A[강의 화면] --> C[프레임 처리 및 관리]
    B[강의 음성] --> D[음성 전사 및 검색]
    C --> E[맥락 관리]
    D --> E
    F[사용자 질문 및 대화 이력] --> E
    E --> G[OpenAI Responses API]
    G --> H[스트리밍 답변]
```

상세한 모듈 구성 및 연동 방식은 [전체 데이터 흐름](interface_spec/README.md)을 참고해 주세요.

## 5. 오류 발생 시

| 증상 | 확인 및 조치 |
| --- | --- |
| 최초 설치 또는 실행 실패 | Python 3.12, 드라이버, 인터넷 연결, 폴더 쓰기 권한, 저장 공간 확인 후 실행 파일 다시 실행 |
| GPU 또는 모델 준비 실패 | NVIDIA 드라이버 및 사용 가능한 GPU 메모리 확인 |
| 강의 음성이 수집되지 않음 | Windows 기본 오디오 출력 장치와 강의 음량 확인 |
| 질문 전송 실패 | API 키, API 사용 권한 및 인터넷 연결 확인 |
| 기타 오류 | 프로젝트 폴더의 `clue-launch.log` 및 `clue.log` 확인 |

자세한 설치 및 진단 방법은 [Windows 설치 안내](INSTALL-dependencies-win-py312.md)와 [통합 실행 안내](docs/integration-runtime.md)를 참고해 주세요.

## 6. 데이터 저장 및 개인정보

- 화면 프레임, 전사 및 대화 기록은 프로젝트 폴더의 `sessions/`에 로컬 저장됩니다.
- 질의응답 시 질문과 관련된 이미지, 전사 및 대화 맥락은 OpenAI API 요청에 포함됩니다.
- API 키는 로컬 설정 파일에 저장되며, 키와 설정 파일을 다른 사람에게 공유하지 않도록 주의해 주세요.
- 강의 자료는 사용 권한이 있는 콘텐츠를 이용해 주세요.

## 7. 개발 및 평가 참고

일반 사용은 **CLUE Full** 모드를 선택합니다. 비교 실험에서는 앱의 Recent-window 모드 및 별도의 공식 평가 프로그램(`evaluation` 브랜치)을 사용합니다. [평가 모드와 지표](docs/recent-window-evaluation.md)

개발 및 실행 진단 시에는 저장소 루트에서 다음 PowerShell 명령을 사용할 수 있습니다.

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\setup-demo.ps1
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-demo.ps1 -Diagnose
```

### 세션 분석기

`CLUE 세션 분석.cmd`를 더블클릭하거나 아래처럼 분석할 세션을 지정합니다.

```powershell
python -m scripts.analyze_session .\sessions\SESSION_ID
```

분석기는 세션의 `metadata.db`와 `frames/`를 읽어 프레임·전사·질문 맥락·응답 지표를 HTML, CSV, JSON으로 내보냅니다. Python 3.10 이상과 표준 라이브러리로 오프라인 실행할 수 있습니다. [세션 분석기 사용법과 합성 시연](docs/session-analyzer.md)

완료된 Full 세션을 현재 분류기와 선택기로 검토할 때는 `python -m scripts.replay_session --session .\sessions\SESSION_ID`를 실행합니다. 기본 재생은 원본을 보존하고 로컬 보고서를 생성합니다. [저장 세션 재생](context_qa/README.md#저장-세션-재질문-scriptsreplay_sessionpy)

## 8. 개발 문서와 담당

| 모듈 | 담당 | 문서 |
| --- | --- | --- |
| 프레임 처리 | 강호현 | [모듈 안내](frame_processing/README.md) · [개발 기록](frame_processing/DEVELOPMENT.md) · [SSIM 실험](frame_processing/experiments/README.md) |
| 음성 처리 및 RAG | 심영진 | [모듈 책임](interface_spec/README.md#음성-처리-및-rag-체크리스트) · [오디오 CLI](audio_processing/__main__.py) |
| 맥락 관리 및 Q&A | 김혜연 | [모듈 안내](context_qa/README.md) · [연동 가이드](docs/context_qa_usage.md) · [DB 구조](docs/context_qa_db.md) |
| 앱 및 시스템 통합 | 신혜연 | [통합 실행 안내](docs/integration-runtime.md) · [앱 코드](desktop_app/) |

공통 기반은 [개발 시작 가이드](docs/getting-started.md), [Python 계약](interface_spec/contracts.py), [v1.6 상세 명세](interface_spec/interface_spec_v1.md), [기획서 대비 변경 사항](interface_spec/proposal_changes.md), [세션 기반 코드](core/README.md)에서 확인할 수 있습니다.

## 9. 개발 테스트

통합 환경을 준비한 뒤 저장소 루트에서 실행합니다. 두 번째 테스트 명령은 분석기를 표준 라이브러리만으로 검증합니다.

```powershell
& .\.venv312\Scripts\python.exe -m pip install -r requirements-dev-win-py312.txt
& .\.venv312\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv312\Scripts\python.exe -S -m unittest discover -s tests -p test_session_analyzer.py -v
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-demo.ps1 -Diagnose
```

기본 세션 구조는 `sessions/<session_id>/metadata.db`와 `sessions/<session_id>/frames/`입니다. API 키, 모델·가상환경·캐시, 강의·실험 데이터와 분석 보고서는 로컬에 보관합니다.
