# STEP 2 채점 모드 개발 문서

## 평가 설계

인간 평가자 두 명이 동일한 모범답안·채점 기준·공통 근거를 보고 절대 점수를 독립적으로 부여한다. Claude는 같은 자료를 받는 보조 평가자다. 인간의 두 원점수와 Claude 결과는 각각 보존한다. 인간 점수의 합의와 Claude 비교는 STEP 3에서 수행한다.

- Recent-window Baseline의 맥락 범위 비교는 장시간 연속 비디오에서 최근 프레임과 과거 맥락의 활용을 평가한 StreamArena를 참고했다. [StreamArena, 2026](https://arxiv.org/abs/2608.05703)
- 사전 기준, 평가자 준비, 배치와 절차 기록에는 생성 텍스트 인간 평가 모범 사례를 참고했다. [van der Lee 외, INLG 2019](https://aclanthology.org/W19-8643/)
- Claude 보조 평가에서 위치·답변 길이·자기 선호 편향을 고려한다. 논문은 평가 방법 선택의 배경이며 CLUE의 자체 루브릭 검증은 별도 실험 문제다. [Zheng 외, NeurIPS 2023](https://papers.nips.cc/paper_files/paper/2023/hash/91f18a1287b398d378ef22505bf41832-Abstract-Datasets_and_Benchmarks.html)

## 실행과 데이터 위치

저장소 루트에서 다음 명령을 실행한다. 인간과 Claude의 독립 실행에 필요한 런타임은 Python 3.12 및 PySide6다. 기존 **저장 결과 · Hovie** 탭에서도 ZIP 내보내기, 블라인드 채점, Claude 평가 관리 버튼을 열 수 있다.

```powershell
& .\.venv312\Scripts\python.exe -m final_evaluation --scoring
& .\.venv312\Scripts\python.exe -m final_evaluation --claude
```

별도 시험 환경은 `--data-dir`로 지정한다. 기본 `evaluation_data/scoring/scoring.db`는 기존 STEP 1 실행 DB와 분리된 SQLite다. 담당자와 근거 초안은 `run_owners`/`evidence`, 검증된 패키지와 PNG는 `packages`/`assets`, 독립 채점은 `scores`에 저장한다. `(run_id, evaluator_type, evaluator_id)` 유일 제약과 트랜잭션을 사용한다. 인간 채점 화면의 데이터 폴더는 최초 성공한 평가자 한 명에 연결한다. 공유 PC에서 다른 사람의 독립 채점을 진행할 때는 별도의 `--data-dir`를 쓴다. 로컬 DB 파일 접근 권한은 운영체제와 작업 환경으로 관리한다.

## 교환 포맷 v1

| 결과물 | 포함 내용 |
| --- | --- |
| 팀장용 원본 ZIP | `package.json`에 실행·담당자·버전·`answer_map`과 원본 JSON 해시. 답변 ID별 `generation_failed`는 이 원본 매핑에만 추가한다. 공식 블라인드 패키지를 만들 수 있으면 `scoring_package`에 같은 패키지 ID/해시를 연결하고 공통 근거도 보존한다. `evaluation.json`에 STEP 1의 확정 데이터셋, 설정, 답변, 측정·비용, 스냅샷, 요청 이력, Hovie 기본·추가 기록. 캡처 DB가 있으면 `session/collection.json`과 참조된 `session/frames/`·`session/raw_evidence/` 이미지. |
| 블라인드 ZIP | `package.json`과 `evidence/<sha256>.png`. 헤더에 `kind=clue-blind-scoring`, `schema_version`, 실행·강의·담당자·데이터셋 버전, 패키지 ID 및 해시. Q01~Q15에 원래 질문·참고시점·실행조건·유형·연속 플래그·모범답안·유효 루브릭·공통 근거를 담고, 각 답변은 원본 `answer_id`와 `answer`만 사용한다. |
| 인간 채점 JSON | `kind=clue-human-scores`, `schema_version`, `scoring_id`, 실행·강의·데이터셋 버전·패키지 ID/해시, 사람의 ID와 이름, 시작·확정 시각. `scores`에는 `question_id`, `answer_id`, `score` 또는 `subscores`, `total_score`, `note`를 기록한다. |
| Claude 평가 ZIP | 하나의 `prompt.txt`, 묶음별 `<batch_id>/request.json`과 실제 첨부용 `<batch_id>/evidence/…png`. `result_header`가 모델·프롬프트 버전/해시·묶음·패키지·실행·데이터셋을 고정한다. 버전 2의 `records`에는 질문과 유형, `reference_time`, `trigger_condition`, `follow_up`, 모범답안, 항목별 0·1·2점 기준, 공통 근거, 답변 ID와 답변 원문을 담는다. |
| 확정 Claude JSON | `kind=clue-claude-scores`, `evaluator_type=llm`, Anthropic 제공자, 사용 모델 및 확인 가능한 버전, 설정·특이사항, 묶음·가져오기 기록, 최신 `results`와 삭제하지 않는 `history`, 미수신·평가 불가·기술 실패 집계. |

원본 실행은 기존 `read_run()`의 단일 읽기 트랜잭션으로 읽고, 수집 DB는 SQLite 온라인 백업으로 읽기 스냅샷을 만든 뒤 기존 세션 분석기의 컬럼만 추출한다. 수집과 실행이 진행 중인 원본 백업에서는 두 DB의 읽기 시점 차이로 후행 관측이 존재할 수 있다. 원본 ZIP에는 `missing_media`도 기록한다. 데이터 폴더의 환경 파일은 읽거나 포함하지 않으며, 기록에서 발견한 비밀 설정 필드와 자격 증명 패턴을 검사한다. 텍스트나 공통 근거 이미지 자체에 개인·비밀 정보가 들어 있지 않은지 공유 전에 검토한다.

블라인드 ZIP은 원본의 명시적 허용 필드만 새로 구성한다. 75개 내부 저장 완료 + 15개 Hovie 기본 기록이 필요하며, Hovie 30초 기록이 있는 문항에는 그대로 한 답변을 더한다. STEP 1에서 사용한 UUID 답변 ID는 그대로 유지한다. 배열은 문항별로 섞고, 인간 화면에서는 평가자별·문항별로 별도 배치를 생성한다. 같은 내용의 재내보내기는 같은 패키지 ID와 해시를 생성한다. 첨부나 답변을 바꾸면 새 패키지가 생성되며, 이미 시작한 동일 평가자·실행에는 원래 패키지로 복구한다.

ZIP을 내보낼 때 최신 맥락 및 참조 대상 이해 문항에 Hovie 30초 결과가 미등록이면 해당 문항 ID를 경고한다. 기본 답변 90개를 확보하면 기본 블라인드 ZIP을 저장할 수 있다. 실패로 등록한 30초 결과는 미등록 경고 대상에서 제외한다.

패키지 해시는 정렬된 키의 UTF-8 JSON에 대해 계산하며 PNG의 파일명은 내용 SHA-256이다. 해시는 전송 중 내용 무결성을 검증한다. 신뢰할 수 있는 팀원 간에 교환하고 패키지 ID/해시를 확인한다. ZIP은 파일시스템에 풀지 않고 허용 이름만 읽는다. 중복·경로 탈출·비정상 이름·링크·실행 파일·암호화·허용 크기 초과를 거부한다. 이미지 첨부는 픽셀을 새 PNG로 변환하고 주석·원래 파일명 등 메타데이터를 제거한다.

## 공통 근거와 독립 채점

원본 실행의 공통 제출 스냅샷을 문항별로 선택하거나, 질문 시점까지의 전사·과거 화면·연속 질문 참고 정보를 붙인다. 수동 자료의 시간 범위는 작성자가 확인한다. 연속 질문의 지시 대상은 질문 원문이나 공통 근거로 특정할 수 있도록 문항을 교차 검토한다. 인간과 Claude는 같은 질문 정보와 공통 근거로 평가한다. Claude 버전 2의 `scoring_criteria`는 각 항목에 `"0"`, `"1"`, `"2"` 키를 사용하며 인간 화면에도 같은 세 수준을 표시한다.

인간 채점의 `orders`에는 문항별 UUID 배열을 저장하며 UI 번호는 그 배열의 위치다. 입력 점수·메모·이동을 트랜잭션으로 저장하고, 동일 평가자·실행·패키지로 재접속하면 복구한다. 일반 문항은 `score`가 0~2다. 유사 문제 생성은 `relevance`, `validity`, `answer_correctness`가 각각 0~2이고 합계는 0~6이다. 모든 선택을 완료해야 다음 문항으로 이동할 수 있다. 0점은 유효한 점수다. 최종 확정 전까지 이전 문항을 수정할 수 있고, 확정 시각과 최초 독립 점수는 읽기 전용으로 보존한다.

Hovie 기술 실패 여부와 5초·30초 구분은 원본에 남긴다. 블라인드 패키지와 채점 결과의 답변은 원문 그대로 유지한다. 빈 응답은 기록된 답변 없음으로 표시한다. 답변의 문체·내용으로 조건을 추측하거나, 일곱 번째 답변의 존재로 추가 실험을 짐작할 수 있는 한계가 있다.

## Claude 수동 처리 계약

공식 평가 시작 전에 모델명과 확인 가능한 버전·설정을 확정한다. 확인 불가 모델 버전과 실제 평가 시각은 null을 허용하고 발행·수신 시각은 별도 기록한다. 기본 묶음 상한은 15이며 1~15개로 조정할 수 있다. 한 묶음의 질문 ID는 모두 다르다. 입력이 길거나 이미지가 많다는 경고가 표시되면 상한을 줄여 다시 내보낼 수 있다. 기존 발행 묶음은 같은 ID로 다시 저장할 수 있다. 재처리 묶음은 누락, 기술 실패 또는 확인하지 못한 첨부로 제한하고 사유, 발행 및 기존 결과를 보존한다.

묶음마다 프로젝트 밖에서 새 Claude 시크릿 채팅을 열고 같은 모델과 표준 프롬프트를 사용한다. 가능한 경우 개인 맞춤 설정과 사용자 지정 스타일을 끈다. Claude가 반환한 JSON 원본을 로컬에 저장한 뒤 채팅을 종료한다. 새 시크릿 채팅은 이전 채팅과의 영향을 줄이는 절차이며, 같은 묶음 안의 위치·길이 편향이나 답변 간 영향을 완전히 제거할 수 없다. [Claude 시크릿 채팅 공식 안내](https://support.claude.com/en/articles/12260368-use-incognito-chats)

각 작업은 시작 시 표준 프롬프트의 버전과 해시를 고정한다. 이번 개정 이후 새 작업은 버전 2를 사용하며, 기존 버전 1 작업의 ZIP 다시 저장·결과 가져오기·최종 내보내기는 기존 프롬프트와 레코드 형식으로 유지된다. 표준 프롬프트는 앱에서 복사·저장할 수 있고 요청 ZIP에도 포함된다. 묶음 디렉터리의 `request.json`과 실제 PNG를 함께 첨부한다. `result_header`를 복사한 JSON 객체에 `results` 배열을 추가해 반환받는다. 확인한 이미지 경로는 요청의 `common_evidence.images` 값으로 적는다. [Claude 표준 프롬프트 v2](../final_evaluation/scoring/claude_prompt.txt)

| 상태 | 레코드 형식 |
| --- | --- |
| `scored` | `question_id`, `answer_id`, `status`, `reason`, `review_required`, `images_seen`와 일반 `score` 또는 유사 문제 `subscores` 및 `total_score`. 세부 점수 합계와 확인 이미지 목록을 검증한다. |
| `unscorable` | 평가 기준 또는 공통 근거가 부족하거나 누락되어 채점이 불가능하다. `score: null`, `review_required: true`로 기록한다. 미확인 이미지 목록은 `missing_evidence`에 남는다. |
| `technical_error` | Claude 자체의 처리 실패다. `score: null`, `review_required: true`로 기록한다. 원래 답변을 생성한 시스템의 장애와는 별개다. |
| 미수신 | 결과 레코드 없음. 발행 내역과 대조해 표시한다. |

문항 매핑·묶음·해시·형식·범위·중복을 검증한 후 파일 또는 붙여넣은 JSON을 저장한다. 여러 묶음의 기록을 합칠 수 있고 이미 들어온 점수를 덮어쓰지 않는다. 미수신·평가 불가가 있는 상태에서 운영자가 확정하면 `finalized_with_gaps`로 표시한다.

## STEP 3의 생성 실패 처리 규칙

`generation_failed=true`는 원본에 기록된 답변 생성 실패다. Hovie는 원본 `hovie.record.failed`를 사용한다. 내부 결과는 최종 상태가 `failed`이고 마지막으로 기록된 생성 시도가 `failed`인 경우에만 표시한다. 내부 결과가 `saved`이면 이전 실패 후 재시도 성공을 포함해 `false`다. 준비·저장 실패, 미완료 등으로 생성 실패가 확인되지 않은 내부 결과는 `null`로 유지한다. 이전 원본 ZIP에 필드가 없으면 같은 기준을 `evaluation.json`에 적용할 수 있다.

STEP 3에서는 확인된 생성 실패의 시스템 성능용 파생 점수를 0으로 집계한다. 유사 문제 생성은 세 항목 각각 0으로 집계한다. 정상 생성 답변은 합의 점수를 사용한다. 답변 원문, 사람의 독립 점수와 Claude 점수는 그대로 보존한다. Claude 자체의 채점 실패, 근거 누락·부족, 미수신은 각각의 누락 상태를 보존한다.

## 파일과 STEP 3 연계

- `final_evaluation/scoring/packages.py`는 원본 읽기, 허용 필드 투영, 검증 및 ZIP 처리를 담당한다. `package_ui.py`에서 공통 근거를 편집하고 STEP 1 결과 탭에서 내보낸다.
- `final_evaluation/scoring/store.py`와 `ui.py`는 로컬 채점·배치·0점 구분·자동 저장·확정을 담당한다.
- `final_evaluation/scoring/claude.py`, `claude_ui.py`, `claude_prompt.txt`는 배치 포맷, 운영자 화면 및 프롬프트를 정의한다. `final_evaluation/__main__.py`와 `results_ui.py`에서 이 화면을 연다.
- `tests/test_scoring.py`는 STEP 1 합성 결과부터 패키지, 인간·Claude 점수, 오프라인 실행 및 답변 매핑을 검증한다.

STEP 3는 원본의 `scoring_package`와 채점의 `package_id`/`package_hash`를 검증한 뒤 `run_id + dataset_version + question_id + answer_id`로 점수를 연결한다. 원본의 `condition_id` 및 `variant`로 기본 응답과 Hovie 30초를 구분한다. 강의별 담당자 제외, 인간 평가자 2인, 팀원별 타 강의 2개와 전체 360개 기본 답변·720개 인간 점수·360개 Claude 결과를 검증한다. 순서형 0~2점의 가중 Kappa는 합의 전 인간 점수로 계산하고, 유사 문제 생성은 원본 세부 점수를 보존해 총합을 3으로 나눈 환산값을 별개로 산출한다. Claude 교차 검증에는 동일한 유효 답변 집합을 사용한다. 누락과 평가 불가는 별도 비율로 보고한다.

```powershell
$env:QT_QPA_PLATFORM = 'offscreen'
& .\.venv312\Scripts\python.exe -m unittest discover -s tests -p test_scoring.py -v
& .\.venv312\Scripts\python.exe -m unittest discover -s tests -v
```

2026-12-08에 실제 로컬 MiniLM 테스트를 활성화한 전체 자동 테스트 409건과 표준 라이브러리 세션 분석기 테스트 38건을 통과했다. 합성 강의 4개의 기본 인간 점수 720건과 Claude 점수 360건, Hovie 추가 답변의 채점 기록 12건을 원본 답변 ID에 연결했다. 오프라인 실행 검증에서는 STT·RAG·프레임 처리·PyTorch·OpenAI·dotenv의 가져오기를 차단했다.

STEP 2 검토 반영 후 실제 로컬 MiniLM 경로를 포함한 전체 자동 테스트 412건과 세션 분석기 단독 테스트 38건이 통과했다. Claude v2 문항과 근거 일치, 15개 묶음 내 문항 중복 방지, 기존 v1 복구, 원본 ZIP에만 생성 실패 표시, Hovie 30초 미등록 시 두 ZIP의 경고와 저장을 확인했다.

Claude 웹에 실제 자료를 전송하는 절차는 팀원이 수동 수행한다. 자동 테스트는 합성 반환 JSON을 사용하며 외부 계정과 웹의 첨부 판독은 실측 항목이다. [팀원용 평가 가이드](evaluation-guide.md)

팀장은 `python -m final_evaluation --analysis`에서 강의별 원본 ZIP과 확정 JSON을 연결한다. v1과 v2 모두 가져올 수 있으며, 다른 모델·설정·프롬프트가 섞이면 교차 검증 결과에 표시한다. 두 사람의 점수 벡터가 모두 같으면 자동 합의된다. 차이가 있는 답변은 두 평가자의 확인, 팀장 등록 정보 및 근거가 필요하다. Claude 비교와 실제 실험 조건은 인간 평가 확정 뒤 분석 화면에서 공개된다. [분석 운영 절차](analysis-mode.md)

재평가 파일을 선택할 때 기존 합의의 채점 내용 해시와 블라인드 패키지, 최초 평가자와 점수를 대조한다. 동일 채점 ID의 내용이 변경되면 재합의가 필요하다. 이전 합의와 새 합의는 이력에 보존한다.
