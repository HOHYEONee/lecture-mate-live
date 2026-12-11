# CLUE 공식 평가

**온라인 강의의 실시간 맥락을 이해하는 멀티모달 AI 학습 보조 시스템 개발**

이 브랜치는 CLUE의 맥락 선택 효과와 서비스 비교를 검증하는 평가 도구를 관리합니다. 답변 생성, Hovie 기록 가져오기, 블라인드 채점, 인간 합의, Claude 보조 평가와 오프라인 분석을 지원합니다.

- **평가 기준 버전 `evaluation-v1.0`** · `e7e6cfb`. [버전 소스](https://github.com/HOHYEONee/lecture-mate-live/tree/evaluation-v1.0) · [평가 버전 ZIP](https://github.com/HOHYEONee/lecture-mate-live/archive/refs/tags/evaluation-v1.0.zip)
- **일반 서비스 `v1.0.0`** · CLUE Full 설치와 사용법은 `main`에 있습니다. [일반 서비스 README](https://github.com/HOHYEONee/lecture-mate-live/tree/main#readme)

현재 문서는 `evaluation` 브랜치에서 관리합니다. 재현 시에는 태그로 평가 코드를 고정하세요. 공식 강의, 응답과 채점 원본은 팀의 접근 제한 보관본을 사용합니다. 공개 소스만으로 합성 검증을 실행할 수 있습니다. [오프라인 재현 절차와 범위](docs/offline-reproduction.md)

## 평가 설계

4개 강의(통계, 미적분, 최단 경로, 컴퓨터구조)에서 각 15문항, 총 60문항을 사용했습니다. 일반 문항 52개와 유사 문제 생성 8개를 여섯 조건에서 비교해 답변 360개를 얻었습니다. 답변마다 두 사람이 블라인드 채점하고, 일치한 점수는 자동 합의하고 차이가 있는 경우에는 두 평가자가 확인한 합의 점수와 근거를 기록했습니다. Claude는 같은 블라인드 자료를 사용한 보조 검증입니다.

| 조건 | 질문에 제공한 내용 |
| --- | --- |
| A · 질문만 | 질문과 공통 학습 파트너 지침 |
| B · 전사 | 최근 10분 전사, 해당 질문에서 관련 과거 청크를 찾으면 청크 중심 전후 5분의 전사 추가 |
| C · 화면 | Recent-window와 같은 최근 30초 이미지 최대 10장 |
| D · CLUE Full | 대표 프레임·제출 이미지·전사·Hybrid RAG·이전 대화 중 질문에 맞춘 맥락 |
| Recent-window Baseline | 동일한 내부 모델과 생성 설정, 최근 30초 이미지 최대 10장, 질문 시점까지 확정된 누적 전사와 최근 성공 Q&A 5쌍 |
| Hovie | 강의를 멈추고 노트 갱신이 끝난 뒤 질문한 외부 서비스의 응답 |

실험 1은 A/B/C/D의 맥락 구성 효과를 비교합니다. 실험 2는 Full·Recent-window·Hovie를 비교하며, Full은 두 실험에서 같은 답변입니다. 초기 비교 후보 ALIVE의 사전 처리 자료 전제와 프로젝트의 시청 중 수집 조건을 맞추기 어려워 Recent-window를 내부 비교 기준으로 구현했습니다. Hovie는 실제 사용 절차에 맞춘 서비스 단위 비교입니다. [조건과 스냅샷 설계](docs/final-evaluation.md) · [지표와 분모](docs/evaluation-metrics.md)

## 실행과 기록

| 단계 | 사용 절차 |
| --- | --- |
| 실측 답변 생성 | Windows x64에서 **CLUE_Evaluation.bat → Evaluation Mode**를 엽니다. 수집 영역 1120×630, 1 FPS, 배속 1.0으로 설정합니다. 라이브 생성에는 캡처·전사·검색 환경과 OpenAI API가 필요합니다. [팀원용 실행 가이드](docs/evaluation-guide.md) |
| Hovie 기록 | 브라우저에 Recorder를 설치하고 노트 갱신·질문·첫 텍스트·완료 이벤트를 관측합니다. 내보낸 JSON을 Evaluation Mode의 결과 탭에서 강의별로 가져옵니다. [Recorder 설치와 기록](hovie-evaluation-recorder/README.md) |
| 인간 독립 채점 | 팀장용 원본 ZIP과 블라인드 ZIP을 별도로 내보냅니다. 두 평가자는 **Scoring Mode**에서 블라인드 ZIP으로 독립 채점하고 각자의 확정 JSON을 제출합니다. [채점 모드](docs/scoring-mode.md) |
| Claude 교차 평가 | **Claude Evaluation Mode**에서 같은 블라인드 ZIP을 사용해 묶음을 준비합니다. 운영자가 Claude 시크릿 채팅에서 채점한 반환 JSON을 가져옵니다. 오프라인 재현에서는 저장된 확정 결과를 읽습니다. [Claude 평가 절차](docs/evaluation-guide.md#claude-보조-평가-담당자) |
| 합의·분석 | **Analysis Mode**에서 시행 원본과 확정 채점을 가져온 뒤 인간 합의 및 최종 분석을 확정합니다. Excel·CSV·JSON·Markdown·PNG·SVG와 매니페스트를 내보냅니다. [분석 모드](docs/analysis-mode.md) |

기본 데이터 폴더는 `evaluation_data/`이며 `--data-dir`로 다른 로컬 폴더를 지정할 수 있습니다. 분석 DB는 그 폴더의 `analysis/analysis.db`에 저장됩니다. 평가·채점 파일은 사용 권한이 있는 자료만 이용하세요. [데이터 구조](docs/final-evaluation.md#파일-스키마와-재사용-지점)

## 오프라인에서 시작하기

Windows PowerShell의 태그 프로젝트 폴더에서 아래 명령을 실행합니다. 최초 공통 패키지 설치에 인터넷 또는 사전 확보한 휠이 필요합니다. 그 뒤에는 GPU, 전사·임베딩 모델 및 API 키 없이 분석할 수 있습니다.

```powershell
py -3.12 -m venv .venv312
& .\.venv312\Scripts\python.exe -m pip install -r requirements-evaluation-common-win-py312.txt
& .\.venv312\Scripts\python.exe -m final_evaluation --analysis --data-dir ..\clue-analysis-work
```

공식 자료가 없으면 [합성 통합 검증](docs/offline-reproduction.md#공개-소스로-검증하기)에서 독립 채점 가져오기, 합의 및 보고서 출력을 확인할 수 있습니다. 공식 입력을 가진 팀원은 [원본 확인과 재현 절차](docs/offline-reproduction.md#공식-입력을-사용한-재현)를 따르세요.

## 최종 평가 요약과 해석

- 일반 문항 완전 정답률은 Full 45/52(86.54%), Recent-window 45/52(86.54%), Hovie 34/52(65.38%)였습니다. Full 통합 품질은 93.33점, Recent-window 통합 품질은 94.17점입니다. 이 표본에서 두 내부 조건의 정답률은 같았으며 동등성은 확인되지 않았습니다.
- Full은 Recent-window 대비 대응 59문항에서 입력 토큰을 48.05%, 추정 API 비용을 46.29% 절감했습니다. 인간 합의와 Claude의 점수 벡터는 330/360(91.67%) 일치했습니다.
- 5초는 질문 전송 이후 평가 입력으로 사용할 게시 완료 자료의 마감입니다. 새 정보가 서비스에서 참조 가능해지는 실제 지연은 별도로 계측하지 않았습니다.
- 컴퓨터구조 Q08의 크레딧 오류와 재시도는 원본에 보존합니다. 정상 응답시간·대응 지연에만 문항별 제외 규칙을 적용합니다. Hovie 단독 시간과 점수는 유지하며, 토큰·비용의 누락값은 그대로 표시합니다. [Q08 제외 규칙](docs/evaluation-metrics.md#실제-평가-계측-예외--컴퓨터구조-q08-2026-12-10-기록)
- 공식 최신 보고서에는 당시의 별도 분석 변경과 Cutoff 부록이 포함됩니다. 태그의 기본 출력에서 재현한 항목과 원시 기록을 별도로 검증한 항목은 재현 문서에 정리했습니다. [검증 결과와 한계](docs/offline-reproduction.md#검증-결과와-한계)
