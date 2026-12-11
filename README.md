# CLUE — Lecture Mate Live

**온라인 강의의 실시간 맥락을 이해하는 멀티모달 AI 학습 보조 시스템 개발**

CLUE는 온라인 강의의 화면과 시스템 오디오를 수집해, 시청 중인 화면이나 앞서 나온 설명에 대해 바로 질문할 수 있는 Windows 데스크톱 앱입니다. 질문에 맞춰 화면, 전사, 이전 대화에서 관련 맥락을 고르고 답변을 스트리밍합니다.

가천대학교 P-실무프로젝트 · SW1분반 1조 · 팀 CLUE

| 목적 | 버전과 진입점 |
| --- | --- |
| 일반 서비스 | **`v1.0.0`** · CLUE Full · **`CLUE 실행.vbs`**. [버전 소스](https://github.com/HOHYEONee/lecture-mate-live/tree/v1.0.0) · [v1.0.0 ZIP 다운로드](https://github.com/HOHYEONee/lecture-mate-live/archive/refs/tags/v1.0.0.zip) |
| 공식 평가와 오프라인 분석 | **`evaluation-v1.0`** · **`CLUE_Evaluation.bat`**. [평가 버전 소스](https://github.com/HOHYEONee/lecture-mate-live/tree/evaluation-v1.0) · [평가 문서](https://github.com/HOHYEONee/lecture-mate-live/tree/evaluation#readme) |

이 README는 `main`에서 관리합니다. 앱을 같은 코드로 다시 설치할 때는 버전 ZIP을 사용하세요.

![CLUE v1.0.0 앱의 강의 미리보기와 질의응답](docs/images/clue-desktop-v1.0.0.png)

*v1.0.0 앱 화면에 예시 강의 화면과 모의 답변을 표시했습니다.*

## 설치 및 실행

1. Windows 10/11 x64에서 Python 3.12 x64와 Python Launcher를 설치합니다. [Python Windows 다운로드](https://www.python.org/downloads/windows/)
2. v1.0.0 ZIP을 풀고 프로젝트 폴더에서 **CLUE 실행.vbs**를 더블클릭합니다. 처음 실행할 때는 인터넷에 연결한 상태에서 패키지와 모델 준비를 기다립니다. 이후에도 같은 파일로 실행합니다. [v1.0.0 ZIP 다운로드](https://github.com/HOHYEONee/lecture-mate-live/archive/refs/tags/v1.0.0.zip)
3. 질문을 보내려면 상단의 **i 버튼**을 눌러 OpenAI API 키를 설정합니다. ChatGPT 구독과 API 결제는 별개입니다. 키 없이 화면과 음성 수집을 사용할 수 있습니다. [OpenAI API 키 발급](https://platform.openai.com/api-keys)

| 환경 | 화면 분류 | 음성 전사 |
| --- | --- | --- |
| 호환 NVIDIA GPU가 감지된 경우 | GPU PP-DocLayout_plus-L | GPU faster-whisper Large-v3-turbo |
| NVIDIA GPU가 감지되지 않은 경우 | CPU 경량 분류기 | CPU faster-whisper base |

SSIM과 기본 검색 임베딩은 CPU에서 실행합니다. RAM 16GB와 저장 공간 15GB를 권장합니다. GPU 경로는 드라이버와 모델 호환성을 시작 시 검사합니다. 설치 프로그램이 필요한 CUDA 12.9 호환 런타임을 구성합니다. [Windows 설치와 진단](INSTALL-dependencies-win-py312.md) · [모델 준비와 실행 로그](docs/integration-runtime.md)

## 강의 시청 중 사용하기

1. 강의를 열고 **강의 화면 영역 선택** 또는 **프로그램 창 선택**으로 캡처 대상을 지정합니다.
2. 모델 준비 상태를 확인한 뒤 수집을 시작하고 강의를 재생합니다. 오디오는 Windows 기본 출력 장치에서 수집합니다.
3. 채팅에 질문을 입력하고 Enter 또는 전송 버튼을 누릅니다. 답변은 생성되는 순서대로 표시됩니다.
4. 필요에 따라 상단에서 수집을 일시정지·재개하거나 종료합니다. 사용 안내는 **i 버튼**, 창과 수집 상태는 톱니바퀴 버튼에서 확인할 수 있습니다.

- 현재 화면을 참조할 때는 “이 수식에서 각 항은 무엇을 뜻하나요?”처럼 질문합니다.
- 앞부분으로 돌아갈 때는 “아까 설명한 방법과 지금 방법은 무엇이 다른가요?”처럼 묻습니다.
- 강의를 정리하거나 연습할 때는 “오늘 강의의 핵심을 요약해 주세요” 또는 “이 예제와 비슷한 문제를 만들어 주세요”처럼 요청합니다.

## 시스템 구성

```mermaid
flowchart LR
    A[강의 화면] --> C[P/C/R 대표 프레임과 화면 유형]
    B[시스템 오디오] --> D[Whisper 전사와 Hybrid RAG]
    C --> E[질문에 맞는 맥락 선택]
    D --> E
    F[질문과 이전 대화] --> E
    E --> G[OpenAI Responses API]
    G --> H[데스크톱 스트리밍 답변]
```

화면과 전사에 공통 세션 시계를 적용합니다. 화면은 1 FPS로 관측하며 P/C/R SSIM으로 중복 저장을 줄입니다. 과거 전사는 BM25와 다국어 MiniLM을 조합해 검색합니다. [서비스 아키텍처](docs/architecture.md) · [공통 인터페이스](interface_spec/README.md)

## 공식 평가 결과

4개 강의의 60문항을 여섯 조건에서 비교했습니다. 아래 답변 품질은 두 사람의 독립 채점 후 확정한 인간 합의 점수입니다.

| 지표 | 관측 결과 |
| --- | --- |
| 일반 문항 완전 정답률 | Full **86.54%** (45/52) · Recent-window 86.54% (45/52) · Hovie 65.38% (34/52) |
| Full 통합 품질 | **93.33/100** (일반 52문항과 유사 문제 생성 8문항) |
| Full의 Hovie 대비 완전 정답률 차이 | **+21.15%p** |
| Full의 Recent-window 대비 입력 토큰·추정 API 비용 절감 | **48.05% · 46.29%** (대응 59문항) |
| 새 스냅샷을 사용한 일반 최신 맥락·참조 문항 | Full **12/12** · Recent-window 12/12 · Hovie 8/12 |
| 인간 합의와 Claude 점수 벡터 일치 | **91.67%** (330/360), 보조 평가 |

비교 범위는 이 강의와 문항 표본입니다. Full과 Recent-window의 관측 정답률은 같았으며, 통계적 동등성은 확인되지 않았습니다. 평가의 5초는 질문을 보낸 뒤 입력을 고정하는 마감으로 사용했습니다. 새 강의 정보가 일반 앱에서 참조 가능해지기까지의 지연은 별도로 측정하지 않았습니다. Hovie는 노트 갱신을 포함한 서비스 절차로 비교했으며, 추정 API 비용은 당시 기록으로 계산했습니다. [평가 지표와 예외](https://github.com/HOHYEONee/lecture-mate-live/blob/evaluation/docs/evaluation-metrics.md) · [공식 결과 재현 범위](https://github.com/HOHYEONee/lecture-mate-live/blob/evaluation/docs/offline-reproduction.md)

## 알려진 한계

전사 품질은 시스템 오디오와 모델에 영향을 받습니다. 캡처 대상이 최소화되거나 보호된 화면이면 사용 가능한 이미지가 제한될 수 있습니다. 답변 품질은 선택된 근거와 외부 모델에 따라 달라지므로 중요한 내용은 강의 원문과 대조하세요. 다음 검증 과제는 장치별 새 정보 반영 지연의 계측과 강의·문항 범위 확대입니다.

## 저장 데이터와 오프라인 검토

- 세션 이미지, 전사와 Q&A는 프로젝트 아래 `sessions/<session_id>/`의 `frames/`와 `metadata.db`에 저장합니다. 캡처 범위와 Windows 기본 출력 장치에 다른 화면이나 알림음이 포함될 수 있습니다.
- 질문을 전송하면 관련 이미지, 전사, 대화 및 질문이 OpenAI 요청에 포함됩니다. 키는 로컬 `.env`에 보관합니다. 사용 권한이 있는 강의 자료를 선택하고 세션과 키의 공유 범위를 확인하세요.
- **CLUE 세션 분석.cmd** 또는 `python -m scripts.analyze_session .\sessions\SESSION_ID`로 저장된 세션의 HTML·CSV·JSON을 생성할 수 있습니다. 프로젝트 루트에서 실행하며, 분석기는 표준 라이브러리로 오프라인 실행됩니다. `python -m scripts.replay_session --session .\sessions\SESSION_ID`는 기본 설정에서 실제 API 호출 없이 선택기를 재실행하는 개발 도구입니다. [세션 분석 안내](docs/session-analyzer.md) · [맥락 선택 재생](context_qa/README.md#저장-세션-재질문-scriptsreplay_sessionpy)

## 문제 해결

| 증상 | 확인할 항목 |
| --- | --- |
| 설치 또는 첫 실행 실패 | Python 3.12 x64, 인터넷 연결, 폴더 쓰기 권한, 남은 저장 공간, `clue-launch.log` |
| GPU 또는 모델 준비 실패 | NVIDIA 드라이버, 가용 VRAM, `clue.log`의 모델 준비 기록 |
| 음성이 들어오지 않음 | Windows 기본 오디오 출력 장치와 플레이어 음량 |
| 질문이 전송되지 않음 | 앱의 API 키 설정, 모델 권한, API 결제 및 인터넷 연결 |

환경 진단은 프로젝트 루트에서 실행합니다. [통합 실행 안내](docs/integration-runtime.md)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\run-demo.ps1 -Diagnose
```

## 개발 문서와 담당

| 모듈 | 담당 | 문서 |
| --- | --- | --- |
| 프레임 처리 | 강호현 | [모듈 안내](frame_processing/README.md) · [실험](frame_processing/experiments/README.md) |
| 음성 처리 및 RAG | 심영진 | [공통 계약 안내](interface_spec/README.md#음성-처리-및-rag-체크리스트) · [음성 CLI](audio_processing/__main__.py) · [검색 구현](rag/index.py) |
| 맥락 관리 및 Q&A | 김혜연 | [모듈 안내](context_qa/README.md) · [연동](docs/context_qa_usage.md) · [DB 구조](docs/context_qa_db.md) |
| 앱 및 시스템 통합 | 신혜연 | [통합 실행 안내](docs/integration-runtime.md) · [앱 코드](desktop_app/) |

[개발 이력과 검증 범위](docs/development-history.md) · [공통 Python 계약](interface_spec/contracts.py) · [공통 개발 시작 가이드](docs/getting-started.md)

## 테스트

통합 환경을 준비한 뒤 프로젝트 루트에서 실행합니다. 마지막 명령은 세션 분석기를 표준 라이브러리만으로 검증합니다.

```powershell
& .\.venv312\Scripts\python.exe -m pip install -r requirements-dev-win-py312.txt
& .\.venv312\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv312\Scripts\python.exe -S -m unittest discover -s tests -p test_session_analyzer.py -v
```
