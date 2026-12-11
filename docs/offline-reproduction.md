# CLUE 평가 오프라인 재현

평가 코드의 기준은 **`evaluation-v1.0` (`e7e6cfbfed8ec41462f492d116420bae4cf46617`)**입니다. 이 커밋은 공식 매니페스트의 분석 기반입니다. 네 강의에서 답변을 생성했을 때의 실행 커밋은 원본에 기록되어 있지 않습니다. 재현 안내는 `evaluation` 브랜치에서 관리합니다. [고정 평가 버전](https://github.com/HOHYEONee/lecture-mate-live/tree/evaluation-v1.0)

## 공개 소스로 검증하기

Windows PowerShell에서 태그의 ZIP을 푼 프로젝트 폴더를 엽니다. Git을 쓸 경우 아래 명령으로 같은 소스를 펼칠 수 있습니다. [평가 버전 ZIP](https://github.com/HOHYEONee/lecture-mate-live/archive/refs/tags/evaluation-v1.0.zip)

```powershell
git clone --branch evaluation-v1.0 --depth 1 https://github.com/HOHYEONee/lecture-mate-live.git clue-eval-v1
Set-Location clue-eval-v1
git rev-parse HEAD
```

Python 3.12 x64와 공통 패키지를 한 번 준비합니다. 이후 분석과 합성 검증은 화면 수집, GPU, 모델 다운로드와 외부 요청 없이 실행됩니다.

```powershell
py -3.12 -m venv .venv312
& .\.venv312\Scripts\python.exe -m pip install -r requirements-evaluation-common-win-py312.txt
```

공개 소스에 포함된 통합 테스트를 실행합니다. 테스트가 만든 자료는 합성 전용이며, 보고서에 합성 표기가 붙습니다.

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
$env:CLUE_ANALYSIS_SAMPLE_DIR = [IO.Path]::GetFullPath((Join-Path $PWD '..\clue-analysis-synthetic'))
& .\.venv312\Scripts\python.exe -m unittest discover -s tests -p test_analysis_mode.py -k test_full_synthetic_run_consensus_export_and_reopen -v
Remove-Item Env:QT_QPA_PLATFORM, Env:CLUE_ANALYSIS_SAMPLE_DIR
```

출력 폴더의 `synthetic-v001-*/` 아래에서 `CLUE_Final_Evaluation.xlsx`, `lectures/` Excel 4개, `csv/`, `charts/`, 요약 Markdown, `analysis_results.json`과 `analysis_manifest.json`을 확인합니다. 테스트는 4개 모의 강의의 360개 기본 답변과 720개 최초 인간 채점, 360개 Claude 채점 및 별도 Hovie 추가 예시를 만들어 가져옵니다. 합의 저장·다시 열기, 합성 자료의 공식 확정 차단, 그래프 값·표본 수와 매니페스트 해시를 검증합니다.

## 공식 입력을 사용한 재현

공식 자료에 접근 권한이 있는 팀원은 팀이 보관한 **최신 Cutoff 분석 묶음과 연결된 원본 20개**를 준비합니다. 공식 원본을 보존하고 저장소 밖에 작업 복사본과 별도의 분석 DB를 둡니다.

| 입력 | 수량 | 검증 역할 |
| --- | --- | --- |
| 팀장용 원본 실행 ZIP | 4 | 강의·질문·답변 ID, 조건 매핑, 공통 근거, 저장 요청, 원시 지연·토큰·비용·시도 |
| 확정 인간 독립 채점 JSON | 8 | 강의별 두 사람의 최초 점수·근거 및 답변·블라인드 패키지 연결 |
| 보관된 합의 JSON | 4 | 인간 합의 중 불일치 답변의 승인 점수와 근거를 대조하는 자료 |
| 확정 Claude 결과 JSON | 4 | 동일 블라인드 자료의 보조 점수와 실패·누락 기록 |

### 1. 원본과 실행 확인

작업 복사본의 SHA-256을 최종 보관 매니페스트에 기록된 값과 대조합니다. 최신 보고서 ZIP도 압축 무결성과 내부 파일 매니페스트를 확인합니다. 분석이 끝나면 작업 복사본의 해시를 다시 확인합니다.

```powershell
Get-ChildItem ..\clue-official-inputs -File | Get-FileHash -Algorithm SHA256
& .\.venv312\Scripts\python.exe -m zipfile -t ..\clue-official-report.zip
& .\.venv312\Scripts\python.exe -m final_evaluation --analysis --data-dir ..\clue-analysis-work
```

**입력과 검증**에서 공식 실행 ZIP 4개, 확정 인간 JSON 8개, Claude JSON 4개를 불러옵니다. 합의 JSON 4개는 결정 출처를 확인하는 보관 자료입니다. 기본 가져오기에서 합의 결과를 일괄 복원하지 않습니다. 실제 1120×630과 공통 실행 설정, 기록된 `mock=false`, 답변 ID와 각 채점의 버전을 확인합니다. 미기록 설정은 N/A로 유지하세요. [입력과 공식 확정 검사](analysis-mode.md#입력과-검증)

### 2. 공식 자료의 연결과 합의

기본 분석기는 네 강의의 담당자와 독립 채점 배정 요건 및 동일 블라인드 패키지 연결을 검사합니다. 당시 승인된 실제 배정과 통계의 자료 개정 연결은 별도의 검증용 DB에서 다음 근거를 살펴 재현했습니다. 태그의 UI에서 아래 과거 기록을 그대로 가져와 공식 확정하는 경로에는 제한이 있습니다.

- **담당자·채점자** — 공식 실행의 실제 강의 담당자와 두 독립 채점자의 배정 기록을 확인합니다. 모든 강의에 담당자를 제외한 서로 다른 두 채점자가 있음을 확인하고, 보관된 실제 배정을 사용합니다.
- **통계 근거 개정** — 통계 v1 채점 파일의 출처는 v1로 보존합니다. v2 원본을 분석에 연결할 때는 보관된 승인에 따라 15개 문항, 90개 답변의 ID·원문, 모범답안·루브릭·텍스트 근거를 v1과 대조하고 v2에서 추가된 이미지를 확인합니다. 두 패키지의 해시와 v1 채점의 출처를 남깁니다.
- **인간 합의** — 동일 최초 점수 벡터 307건은 자동 합의, 불일치 53건은 검증된 합의 JSON의 결정·근거를 분석 작업 DB에 적용합니다. 답변과 블라인드 패키지 ID, 최초 채점 출처와 평가자, 점수 벡터를 대조합니다. 검증 결과와 원본의 변경 기록을 분리해 보관합니다.

이 검증으로 공식 품질·Claude 대조의 360개 답변을 확인했습니다. 재현에 필요한 프로젝트 내부 승인 기록이나 원본 연결을 입증할 수 없으면 확보한 입력 범위만 보고하고, 태그의 합성 검증 결과와 구분하세요. [합의와 버전 관리](analysis-mode.md#블라인드-합의와-버전)

### 3. 기본 출력과 보충 계측 대조

1. 기본 분석 출력의 매니페스트, 표의 유효 `n`, 그래프 CSV와 원시 결과를 대조합니다. 품질은 52개 일반 문항의 완전 정답률과 8개 생성 문항을 포함한 통합 품질로 나눕니다. 시간·비용은 같은 문항·실행의 유효한 두 조건을 맞추고 누락값은 N/A로 둡니다. 대응 신뢰구간은 강의별 표본 수를 보존하는 10,000회 복원 추출에 시드 75,281을 사용합니다. [집계 공식과 시점](evaluation-metrics.md)
2. 컴퓨터구조 Q08은 지연 산출에서 보관된 전체값과 정상 지연을 둘 다 냅니다. 내부 조건과 대응 비교의 제외 범위, Hovie 단독과 품질·안정성 처리 방식은 지표 문서의 규칙을 적용합니다. 해당 사건을 반영한 공식 보충 시간 분석은 태그의 기본 내보내기와 별도로 대조합니다. [Q08 상세 규칙](evaluation-metrics.md#실제-평가-계측-예외--컴퓨터구조-q08-2026-12-10-기록)
3. Cutoff는 새 질문의 제출 monotonic 시각에 5초를 더한 경계입니다. 새 스냅샷과 연속 질문의 이전 스냅샷 재사용을 구분하고, 저장된 입력의 게시 시각과 프롬프트의 이미지 ID·전사 구간을 대조합니다. Cutoff 부록의 게시 전후 이벤트를 원본 실행과 확인합니다. [평가 시간과 처리 경계](final-evaluation.md#시간과-처리-경계)

## 검증 결과와 한계

| 검증 항목 | 보관 원본 기반 확인 결과 |
| --- | --- |
| 공식 입력 | 20개 원본의 SHA-256과 최신 Cutoff 묶음의 매니페스트 351개 파일 일치 |
| 품질·합의·비용 | 60문항·360답변, 최초 인간 채점 720건, Claude 점수 360건. Full 일반 45/52, 통합 93.33점, 인간 합의–Claude 330/360 일치. 대응 59문항의 추정 질문당 비용 Full USD 0.03431, Recent-window USD 0.06388 |
| Q08 시간 | 내부 조건 실패 25회, 이후 성공 5회. Full 전송 기준 평균 첫 텍스트/완료는 전체 25.43/29.90초(n=60), 사건 제외 8.73/13.24초(n=59). 대응 민감도 표 36행 대조 |
| Cutoff | 새 스냅샷 56건과 재사용 4건. 게시 시각 연결 입력 1,701개(이미지 108개, 전사 1,593개)에서 마감 후 게시된 입력 0개 확인. 마감 전후 이벤트 35건 대조 |
| 기본 출력과 공식 묶음 | 보관 입력을 연결해 Excel 5개, Markdown·JSON, CSV 80개, PNG·SVG 각 41개를 재생성. 전체 행이 일치한 표 23개, 재생성 그래프 41개 중 값·시리즈가 일치한 그래프 34개 |

공식 최신 묶음에는 태그 외 로컬 분석 변경으로 생성된 표 17개, 그래프 7개와 보고서 형식·합의 출처 필드가 더 들어 있습니다. 보충 수치는 원시 기록에서 독립 확인했습니다. 공식 ZIP을 바이트 단위로 복제하려면 당시의 로컬 분석 변경과 공식 입력이 함께 필요합니다. 공개 태그에서 기본 내보내기를 실행하면 공식 최신 ZIP과 다른 묶음이 생성됩니다. 저장 기록의 재분석은 녹화·화면이나 음성의 재수집, 새 OpenAI·Hovie 답변 생성 또는 Claude 재평가를 포함하지 않습니다. 평가의 5초 마감으로 서비스에서 새 정보가 참조 가능해지기까지의 지연을 판단할 수 없습니다. 네 강의 내 표본이며, 동등성 판정에는 별도의 설계와 표본이 필요합니다.
