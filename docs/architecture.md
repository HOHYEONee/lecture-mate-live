# CLUE Full 서비스 아키텍처

일반 앱의 기준 버전은 `v1.0.0`입니다. `CLUE 실행.vbs`가 Windows 환경을 확인하고 런처를 거쳐 콘솔 없이 앱을 시작합니다. 데스크톱 질의응답은 Full로 고정됩니다. 공식 실험 조건, 채점과 통합 분석은 평가 저장소 경로에서 실행합니다. [서비스 버전](https://github.com/HOHYEONee/lecture-mate-live/tree/v1.0.0) · [평가 브랜치](https://github.com/HOHYEONee/lecture-mate-live/tree/evaluation#readme)

## 수집부터 응답까지

| 구성 | 책임 |
| --- | --- |
| [데스크톱 앱](../desktop_app/) | PySide6 UI, 물리 픽셀 영역과 Windows 창 선택, 창 최소화·복원 상태, 모델 준비와 수집 제어, API 키 안내, 스트리밍 Markdown·LaTeX 표시 |
| [공통 기반](../core/README.md) | 세션 폴더, 공통 이벤트 큐와 누적 수집 시계. 일시정지 시간은 누적 시계에서 제외 |
| [프레임 처리](../frame_processing/README.md) | 화면을 1 FPS로 관측하고 SSIM을 적용해 JPEG 대표 프레임과 관측 이력 생성 |
| [음성 및 검색](../rag/index.py) | WASAPI 시스템 오디오의 STT, 로컬 청킹과 BM25·의미 검색 |
| [맥락 관리](../context_qa/README.md) | 공유 큐의 화면·전사 처리, SQLite 쓰기, Q&A용 맥락 선택, OpenAI 스트리밍과 결과 저장 |

시작할 때 모델과 오디오를 백그라운드에서 준비합니다. 수집 시작 시 선택한 영역 크기로 워밍업한 뒤 세션 시계와 수집을 시작합니다. 수집을 끝낼 때는 워커와 큐를 정리하고 저장을 마친 뒤 세션을 종료합니다. [Windows 실행 흐름과 오류 대응](integration-runtime.md) · [공통 시간·데이터 계약](../interface_spec/README.md)

## 화면과 음성

- 화면 비교에서 `P`는 직전 관측, `C`는 현재 관측, `R`은 현재 그룹의 대표입니다. 첫 프레임이나 `SSIM(P,C) < 0.90`이면 새 그룹을 만들고, 같은 그룹에서 `SSIM(R,C) < 0.98`이면 대표를 갱신합니다. 기존 대표를 쓴 관측도 시간과 프레임 ID를 기록합니다. [비교 코드](../frame_processing/comparison.py) · [SSIM 실험](../frame_processing/experiments/README.md)
- 새 대표 화면은 GPU PP-DocLayout_plus-L 또는 CPU 경량 분류기로 `Text`, `Visual`, `Unknown` 중 하나를 부여합니다. 질문 입력 시작과 제출 시점에는 별도 화면을 취득할 수 있습니다. 창 최소화 등으로 이미지가 없는 경우는 캡처 상태에 기록합니다. [프레임 모듈](../frame_processing/README.md) · [창 복구 구현 시점](https://github.com/HOHYEONee/lecture-mate-live/commit/a7411bc)
- 같은 원본 프레임을 여러 임계값에서 재생해 새 그룹, 대표 갱신과 보존량을 비교했습니다. 최종 비교 코드는 P/C에서 이미 새 그룹으로 판정하거나 두 이미지가 같은 경우 불필요한 비교를 줄입니다. 공식 평가의 주기 프레임 보존 감소율은 60개 스냅샷의 평균 71.95%였고, 통계 강의 최종 스냅샷에서는 4.01%였습니다. 강의와 집계 범위에 따라 달라지며 통계 강의의 낮은 감소율을 특정 화면 변화와 연결할 근거는 확보하지 못했습니다. [실험 방법](../frame_processing/experiments/README.md) · [보존량 집계 정의](https://github.com/HOHYEONee/lecture-mate-live/blob/evaluation/docs/evaluation-metrics.md#시간-비용-프레임과-안정성)
- 시스템 기본 출력의 WASAPI Loopback 오디오는 새 오디오 5초 단위로 처리하고 직전 오디오 1초를 겹칩니다. faster-whisper가 확정한 전사에는 세션 기준 시작·종료 시간이 들어갑니다. 겹친 청크의 경계에서 중복 텍스트를 제거합니다. 모델과 장치의 처리 시간은 다를 수 있습니다. [수집·청크 처리](../audio_processing/processor.py) · [발화 경계 처리](../audio_processing/chunks.py)
- 텍스트 청크는 Kiwi 기반 한국어 형태소 BM25와 다국어 MiniLM 코사인 유사도로 검색하며, RRF로 두 순위를 결합합니다. 기본 임베딩은 CPU에서 실행하고 설정에 따라 재정렬을 적용합니다. [청킹](../rag/sentence_chunking.py) · [검색](../rag/index.py) · [임베딩](../rag/embeddings.py)

## 맥락 선택, 생성과 저장

현재 화면 참조, 과거 설명, 전체 강의 개요, 이전 답변에 대한 후속 질문 등 질문의 범위가 맥락 선택을 바꿉니다. 예를 들어 “이 표”처럼 현재 화면을 가리키는 질문은 화면 근거를 우선하고, 과거 질문은 검색으로 찾은 전사 주변의 화면과 발화 구간을 살핍니다. 전체 개요는 강의의 여러 시간 구간에서 발췌합니다. 선택된 화면과 전사, 관련 대화는 OpenAI Responses API로 전송되고 답변이 스트리밍됩니다. UI는 취소, API 키 오류 표시와 재전송을 지원합니다. [맥락 선택과 질의응답](../context_qa/README.md) · [Responses API 클라이언트](../context_qa/llm.py)

`ContextQAService`가 SQLite 쓰기를 맡습니다. 이미지 파일, 캡처 관측, 전사, 검색 청크, 질문별 맥락과 응답 지표는 세션 폴더에서 나중에 조회할 수 있습니다. 세션 분석기는 기록된 데이터만 읽어 HTML·CSV·JSON을 만듭니다. 맥락 재생 도구는 현재 로직으로 저장 질문의 선택을 다시 확인할 때 사용합니다. [DB 구조](context_qa_db.md) · [세션 분석기](session-analyzer.md) · [저장 세션 재생](../context_qa/README.md#저장-세션-재질문-scriptsreplay_sessionpy)

## 검증과 운영 한계

- 서비스 기준 코드에서 자동 테스트 394개를 통과했습니다. Windows CPU 환경에서 설치, 캡처 영역과 창 선택·복귀, WASAPI 및 Whisper base 전사, 로컬 MiniLM 검색과 Full 세션 저장을 확인했습니다. 동일 점검에서 실제 NVIDIA GPU, 탐색기의 VBS 더블클릭, 유료 OpenAI 응답은 실행하지 않았습니다.
- 프레임과 전사에 공통 시간축을 사용하지만, 장치·캡처 대상·모델과 시스템 부하에 따라 화면 취득과 전사 확정 시점이 달라집니다. 일반 앱의 새 정보 반영 지연 표본은 아직 없습니다. [공식 평가 시간 경계](https://github.com/HOHYEONee/lecture-mate-live/blob/evaluation/docs/final-evaluation.md#시간과-처리-경계)
- 출시 전 통합 시험과 과거 개발 플래그의 기록은 개발 이력에서 확인할 수 있습니다. [개발 이력과 검증 기록](development-history.md)
