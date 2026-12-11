# Recent-window Baseline 평가

이 문서는 데스크톱 비교 구현과 저장 세션의 이력을 설명합니다. 공식 평가는 별도 Evaluation Mode에서 Full과 Recent-window를 포함한 다섯 내부 조건을 같은 스냅샷으로 실행합니다. [공식 조건과 실행 절차](final-evaluation.md#실험-조건) · [일반 서비스](https://github.com/HOHYEONee/lecture-mate-live/tree/main#readme)

Recent-window Baseline은 Recent-window, Hovie, CLUE를 같은 강의와 질문으로 비교할 때 사용하는 CLUE의 평가 모드입니다.

| 조건 | CLUE `full` | `recent_window` |
| --- | --- | --- |
| 화면 수집 | 1FPS, SSIM 그룹화와 대표 저장, 분류 | 1FPS, 최근 일반 프레임 최대 30장 보관 |
| 질문 이미지 | 질문 유형에 따라 대표 화면과 시작·제출 스냅샷 포함 | 제출 시점까지 최근 30초에서 최대 10장 |
| 전사 | 최근 전사 및 유형에 따라 Hybrid RAG로 찾은 과거 맥락 | 제출까지의 확정 누적 전사, 시간순 |
| 이전 대화 | 최근 이력 및 주제 번호에 따른 이력 | 현재 세션의 최근 정상 완료 5쌍, 시간순 |

두 모드의 창·영역 선택, 캡처 백엔드, 원본 픽셀 크기, JPEG 품질 90, 세션 시계, WASAPI Loopback, faster-whisper 경로를 공통으로 사용합니다. 둘 다 기본 오디오 전사 주기는 신규 5초와 직전 1초 중첩이며 청크 경계의 보류와 전사 후처리도 같습니다. 두 모드는 동일한 OpenAI Responses 설정, 스트리밍, 재시도, 응답 시간의 시작점과 종료 조건을 사용합니다. Baseline 프롬프트는 학습 파트너 역할과 근거·정정 규칙을 유지하고, 화면 참조 표현과 대화 주제 태그 지시만 해당 입력에 맞게 조정합니다.

## 실행

저장소 루트에서 Windows 설치 안내에 따라 Python 3.12 환경과 공통 ASR 모델을 먼저 준비합니다. 두 모드에서 동일한 `CLUE_ASR_DEVICE`, `CLUE_ASR_MODEL`, `CLUE_MODEL`, `CLUE_REASONING_EFFORT`, `CLUE_IMAGE_DETAIL`, `CLUE_MAX_OUTPUT_TOKENS` 설정을 적용합니다. Auto 음성 모드를 사용했다면 보고서에서 실제 활성 모델·장치·정밀도를 비교합니다.

```powershell
$env:CLUE_EVALUATION_MODE = 'recent_window'
& .\.venv312\Scripts\python.exe -m desktop_app.main

# 앱을 처음 열 때 CLUE Full을 선택하려면
$env:CLUE_EVALUATION_MODE = 'full'
& .\.venv312\Scripts\python.exe -m desktop_app.main
```

일반 실행은 `CLUE Full`에서 시작합니다. 앱 상단의 평가 모드 메뉴에서 대기 중인 앱을 `Recent-window`로 전환합니다. 수집 시작 후에는 모드를 고정하고, 각 세션의 `metadata.db`에 전략과 모델·장치 설정을 남깁니다. 실측에서는 도구 모음의 **OpenAI API 키 설정**에 키를 저장합니다. 개발 실행에서 `CLUE_FAKE_LLM=1`로 리허설할 수 있습니다.

창이 표시되면 선택한 모드의 모델 가중치를 백그라운드에서 준비합니다. Whisper는 두 모드에서 공유하고, 화면 분류와 RAG 모델은 Full에 필요할 때 준비합니다. 준비 중에도 캡처 영역을 선택할 수 있습니다. 녹화를 먼저 누르면 준비가 끝난 뒤 수집을 시작합니다. WASAPI 장치는 모델 준비 중 사전 연결합니다. Full 분류기의 크기별 워밍업은 수집 시작 단계에서 진행합니다.

각 세션에서 같은 강의 파일, 재생 위치와 시점, 재생 속도, 캡처 창 또는 영역, 질문 본문을 사용합니다. 수집이 시작된 뒤 강의를 재생하고 강의의 재생 시각을 기준으로 질문합니다. 공통 세션 시계는 사전 모델 준비가 끝난 뒤 수집 직전에 시작하며 일시정지 시간은 제외됩니다. Baseline의 30초, 10장, 5쌍은 고정입니다. Full 전용 `CLUE_MAX_FRAMES`, `CLUE_RECENT_WINDOW_MS`, 분류기·RAG 설정은 Baseline 선택에 영향을 주지 않습니다.


Full은 질문 분류와 과거 검색 또는 전체 요약 선택을 적용합니다. Recent-window는 기존 주기 캡처·누적 전사·대화 정책을 사용합니다. `CLUE_PLAIN_MATH`와 `CLUE_TIME_STYLE`은 공통 표기 설정으로 두 모드에 같은 값을 사용하고, 실제 값은 세션 평가 설정의 `prompt_style`에 남습니다. [Full 세션 재생 도구](../context_qa/README.md#저장-세션-재질문-scriptsreplay_sessionpy)와 [세션 분석기](session-analyzer.md)에서 저장 결과를 확인할 수 있습니다.

## 컷오프와 샘플링

- 제출 클릭의 세션 시각을 기록합니다. 정기 캡처는 화면을 가져온 직후 같은 시계로 취득 시각을 기록합니다. 나노초 컷오프는 같은 밀리초에 들어온 미래 프레임도 제거합니다. 이미 시작한 캡처의 저장·전달과 큐의 앞선 이벤트 반영을 기다립니다.
- 양 끝을 포함한 30초 구간에서 10장 이하면 모두 사용합니다. 10장을 초과하면 최초·최신 이미지를 포함하고 사이의 8개 등간격 목표 시각에 가까운 서로 다른 프레임을 시간순으로 고릅니다. 프레임 간 공백이 있으면 실제 취득 시각 기준으로 고르므로 선택 간격이 서로 다를 수 있습니다.
- 일반 프레임이 30장에 도달하면 다음 캡처를 저장하기 전에 가장 오래된 일반 JPEG와 해당 프레임·관측 행을 삭제합니다. 질문 제출 시점에 해당하는 프레임은 선택이 끝날 때까지 보호합니다. 선택된 이미지는 `frames/questions/`에 프레임 ID별로 보존해 API 재시도와 분석 보고서에서 사용합니다. 질문 근거 이미지는 이후 질문의 화면 후보에 포함되지 않습니다.
- 이미 확정된 발화 중 발화 종료와 원본 오디오 청크 끝이 모두 제출 시각 이하인 전사를 사용합니다. 기존 CLUE의 질문 경로와 같이 강제 오디오 플러시를 호출하지 않습니다. 컷오프 전 오디오의 지연 전사는 선택 시점에 확보되어 있으면 포함할 수 있습니다. 제출 시각을 넘는 청크에서 생성된 전사는 발화 시각이 앞서더라도 제외합니다.
- 최근에 성공한 질문·답변의 전문을 최대 5쌍 넣습니다. 처리 실패·취소는 이력에서 빠집니다. 모델에 보내는 전사는 자르지 않습니다. Responses에 `truncation=disabled`를 명시하고 용량 초과 응답은 `llm_context_limit` 실패로 기록합니다.

## 평가 데이터 추출

앱에서 수집을 종료한 뒤 세션 폴더를 지정합니다.

```powershell
& .\.venv312\Scripts\python.exe -m scripts.analyze_session .\sessions\SESSION_ID --no-open
& .\.venv312\Scripts\python.exe -m scripts.show_answers .\sessions\SESSION_ID --full
```

기존 분석기의 `analysis/` 보고서에 다음 파일이 생성됩니다.

| 파일 | 평가 항목 |
| --- | --- |
| `summary.json` | 세션 ID와 평가 전략, 실행 설정, 정기 관측·저장 수, 정기 저장 감소율, 이미지 바이트와 파일 수, 전사 수, 질문·상태별 건수 |
| `question_context.csv` | 질문 ID·본문·제출 시각, 답변·상태, 전달 이미지 수와 프레임 ID·시각, 전사 Segment ID·구간, 사용 Q&A ID |
| `response_analysis.csv` | 첫 답변 텍스트와 종료까지의 시간, 모델·추론/이미지/출력 설정, 요청별 사용량·재시도·비용, 오류 |
| `session_analysis.json` | 위 지표와 프레임·전사·질문 행을 함께 확인할 수 있는 전체 데이터 |

원본은 기존 `metadata.db`에 남습니다. `session_evaluation`은 세션 전략·설정을, `answers.evaluation`은 질문별 설정과 API 호출 단위 사용량을 기록합니다. 기존 질문 스냅샷 컬럼은 정수 제약을 유지하며 Baseline에서는 `-1`을 사용합니다. 내보내기에서는 빈 값으로 표시합니다. Baseline 프레임 분류의 저장 표식 `Unclassified`도 보고서에서 빈 값으로 나오며 분류 분포에는 포함되지 않습니다.

FIFO를 사용하는 새 Recent-window 세션은 누적 일반 캡처 수, 삭제 수, 현재 일반 보존 수와 JPEG 바이트를 `recent_window_storage`에 기록합니다. 보고서의 JPEG 전체 용량에는 별도로 보존한 질문 근거가 포함됩니다. 일반 프레임 보관 정책을 비교할 때는 일반 JPEG 용량을 사용하세요. 기존 세션 보고서는 원래 기록으로 열 수 있습니다.

입력·출력 토큰은 실제 API usage를 합산합니다. 재시도 중 일부의 usage가 없으면 질문 합계는 비워 두고 알려진 시도별 usage를 남깁니다. 기본 모델 `gpt-6.2-sol`과 모델을 재정의한 `gpt-6.1-sol`은 확인된 공개 OpenAI Standard 요청의 usage와 2026-12-06 단가로 비용을 계산합니다. 캐시 읽기·쓰기, 12시간 쓰기 및 272K 입력 토큰 초과에 대한 요율을 적용합니다. 금액은 USD 단가로 계산한 값이며 청구서와 대조할 수 있습니다. 모델·서비스 티어·캐시 내역이 확인되지 않으면 비용은 비워 둡니다. Fake LLM 응답의 토큰이나 비용은 실측 열에 기록하지 않습니다. [모델 단가](https://developers.openai.com/api/docs/pricing) · [Responses usage](https://developers.openai.com/api/reference/resources/responses/methods/create)

## 테스트와 통합 지점

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
& .\.venv312\Scripts\python.exe -m unittest discover -s tests -p test_recent_window.py -v
& .\.venv312\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv312\Scripts\python.exe -S -m unittest discover -s tests -p test_session_analyzer.py -v
```

- `frame_processing/recent_window.py`는 정기 저장 정책입니다. 공통 취득·저장과 `FrameProcessor`의 스케줄링 및 pause/resume/stop을 공유합니다.
- `context_qa/recent_window.py`는 시간 기반 선택 정책입니다. `ContextQAService`가 전략에 맞는 선택기를 호출하고 프롬프트·LLM 어댑터·평가지표 저장을 공유합니다.
- `desktop_app/controller.py`의 `production_controller()`는 모드를 조립합니다. 일반 앱의 `begin_question()`과 `submit_question()`은 기존 단일 조건 흐름을 유지합니다. [최종 평가 전용 실행](final-evaluation.md)에서는 동일한 Baseline 샘플러를 공통 스냅샷에 적용하고 조건별 결과를 별도 기록합니다.
- 현재 테스트는 원격 `main`의 `0b76496` 기준입니다. 12월 7일 최종 통합 이후 같은 명령으로 회귀 검증을 다시 실행하고 두 모드에서 실제 장치와 동일 질문을 확인합니다.

## 알려진 한계

- 같은 영상이어도 일시정지, 장치 지연, 캡처 실패에 따라 실제 관측 간격은 달라집니다. FIFO 세션의 개별 시각과 간격 통계는 남아 있는 일반 관측을 사용하며, 삭제한 구간의 누적 캡처 수는 별도 집계로 확인할 수 있습니다. CLUE Full의 저장 감소율에는 DB 관측 이벤트가 남지 않은 실패 시도가 포함되지 않습니다. 누락 이미지는 분석기에서 별도로 표시합니다.
- 강의 길이에 따라 누적 전사가 모델 한도를 넘을 수 있습니다. ASR 청크 주기와 보류로 인해 질문 직전의 발화가 아직 확정되지 않았을 수 있습니다. 원본 오디오 끝 시각을 기록하지 않은 구형 전사는 발화 종료 시각만으로 확인할 수 있습니다.
- 평가 비교는 첫 텍스트와 종료 시간의 앱 내부 측정값을 사용합니다. 정확도 채점은 외부 모범답안과 채점 기준으로 수행합니다.
- 평가 보고서에는 강의 이미지, 전사, 질문과 답변이 들어갑니다. API 키와 함께 로컬에 보관합니다.
