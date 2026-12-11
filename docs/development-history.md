# CLUE 개발 이력

| 단계 | 기술 결정과 확인 기록 |
| --- | --- |
| 기획·조사 | 매번 강의 자료를 첨부하거나 이전 설명을 다시 적지 않고 질문할 수 있도록, Windows에서 화면과 시스템 소리를 함께 수집하는 방식으로 설계했습니다. 프레임 재사용, 로컬 전사 검색, 질문에 따른 맥락 선택을 모듈로 나눴습니다. [초기 기획 대비 변경](../interface_spec/proposal_changes.md) |
| 공통 기반과 독립 검증 | 누적 수집 시간, 세션 폴더, 큐와 Python 계약을 먼저 맞춰 각 모듈이 테스트 입력으로 개발될 수 있게 했습니다. 음성과 RAG, 맥락 관리 및 Q&A를 독립 구현한 뒤 통합했습니다. [공통 계약](../interface_spec/README.md) · [음성 PR #6](https://github.com/HOHYEONee/lecture-mate-live/pull/6) · [맥락 PR #5](https://github.com/HOHYEONee/lecture-mate-live/pull/5) · [프레임 실험](../frame_processing/experiments/README.md) |
| 1차 통합·산학 멘토링 | 화면, 음성, 질문 스트리밍을 연결해 시연하고, GPU 준비 및 장시간 수집·보관을 점검했습니다. 저장 세션의 화면·전사·질문 근거를 추적할 수 있도록 오프라인 분석기를 추가했습니다. [멘토링 시연 태그](https://github.com/HOHYEONee/lecture-mate-live/tree/mentoring-demo-v1) · [시연 기록](mentoring-demo.md) · [1차 통합 PR #7](https://github.com/HOHYEONee/lecture-mate-live/pull/7) · [세션 분석기](session-analyzer.md) |
| 실강의 점검·2차 통합 | 장시간 수집에서 대표 화면 및 저장 동작을 살피고, 최소화 후 캡처가 복구되지 않던 경우를 수정했습니다. 화면 참조, 과거 설명과 전체 강의 개요를 구분하도록 맥락 선택을 보강하고 저장 세션 재생으로 비교했습니다. 멘토링 후에는 맥락 선택과 시간 동기화를 평가 설계에도 반영했습니다. [창 복구 Issue #8](https://github.com/HOHYEONee/lecture-mate-live/issues/8) · [2차 통합 검증](second-integration-validation.md) · [통합 PR #9](https://github.com/HOHYEONee/lecture-mate-live/pull/9) · [최종 통합 PR #10](https://github.com/HOHYEONee/lecture-mate-live/pull/10) |
| 비교 평가 설계 | 초기 외부 비교 후보 ALIVE는 사전 처리된 자료를 전제로 해 시청 중 수집하는 이번 조건과 맞추기 어려웠습니다. 동일 내부 모델과 수집 조건을 쓰는 Recent-window를 비교 기준으로 구현했습니다. Hovie는 노트 갱신을 포함한 서비스 단위 비교로 유지했습니다. [Recent-window 초기 구현](https://github.com/HOHYEONee/lecture-mate-live/commit/410c120) · [평가 조건 명세](https://github.com/HOHYEONee/lecture-mate-live/blob/evaluation/docs/final-evaluation.md#실험-조건) |
| 공식 평가 | 별도 평가 앱에서 동일 문항으로 내부 다섯 조건과 Hovie를 비교하고 두 사람의 블라인드 채점, 합의 및 Claude 교차 검증을 연결했습니다. Hovie Recorder와 분석 규칙을 평가 버전에 포함했습니다. [Recorder 통합](https://github.com/HOHYEONee/lecture-mate-live/commit/4d2fa1e) · [평가 버전](https://github.com/HOHYEONee/lecture-mate-live/tree/evaluation-v1.0) · [공식 평가 재현](https://github.com/HOHYEONee/lecture-mate-live/blob/evaluation/docs/offline-reproduction.md) |
| 서비스 최종화 | 첫 실행 튜토리얼을 반영하고 일반 서비스의 질의응답을 Full로 고정했습니다. 통합된 기준 버전에 394개 자동 테스트와 Windows CPU 실동작 점검을 적용했습니다. [튜토리얼 PR #11](https://github.com/HOHYEONee/lecture-mate-live/pull/11) · [서비스 v1.0.0](https://github.com/HOHYEONee/lecture-mate-live/tree/v1.0.0) · [최종 서비스 검증 범위](architecture.md#검증과-운영-한계) |

## 모듈별 기록

- **강호현 · 프레임 처리** — P/C/R SSIM과 중복 비교 단축, 화면 분류, 대표 프레임 검증 및 평가 조율. [프레임 개발 기록](../frame_processing/DEVELOPMENT.md)
- **심영진 · 음성 처리 및 RAG** — WASAPI 수집, 전사 청크와 중첩 경계, 문장 청킹·검색. [오디오 모듈](../audio_processing/processor.py) · [Hybrid RAG](../rag/index.py)
- **김혜연 · 맥락 관리 및 Q&A** — SQLite 세션 저장, 질문별 맥락 정책, Responses 스트리밍과 재생. [서비스 연동](context_qa_usage.md) · [DB 구조](context_qa_db.md)
- **신혜연 · 앱 및 시스템 통합** — PySide6 데스크톱 UI, 캡처 선택과 제어, Windows 모델 설치·실행 및 진단. [통합 실행](integration-runtime.md) · [최종 통합 검증](final-integration-validation.md)

초기 인터페이스 안내와 과거 통합 검증에는 작성 시점의 실행 조건과 검사 수가 남아 있습니다. 현재 설치 명령은 루트 README와 Windows 설치 안내를 따르세요. [현재 서비스 README](../README.md) · [Windows 설치 안내](../INSTALL-dependencies-win-py312.md)
