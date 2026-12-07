from __future__ import annotations

import re
from enum import StrEnum


class QuestionType(StrEnum):
    CURRENT_VISUAL = "current_visual"
    PAST = "past"
    PAST_VISUAL = "past_visual"
    DISPUTE_ANSWER = "dispute_answer"
    DISPUTE_LECTURE = "dispute_lecture"
    OVERVIEW = "overview"
    GENERAL = "general"


PAST_CUES = (
    "아까",
    "조금 전",
    "방금 전",
    "앞에서",
    "앞서",
    "처음에",
    "전에",
    "이전에",
    "지난번",
)

PAST_PATTERNS = (
    r"앞\s*부분",
    r"앞쪽",
    r"앞에",
    r"앞서",
    r"처음에",
    r"처음부터",
    r"초반",
    r"도입부",
    r"시작할\s*때",
    r"전반부",
    r"아까",
    r"조금\s*전",
    r"방금\s*전",
    r"전에",
    r"지난번",
    r"몇\s*분\s*전",
    r"오늘\s*강의에서",
    r"오늘\s*배운",
    r"이번\s*강의에서",
    r"이미\s*배운",
    r"배웠던",
    r"배웠다고",
    r"설명했던",
    r"말했던",
    r"나왔던",
    r"다뤘던",
    r"(?:비교|설명|정리|말|언급|소개)(?:한|했던)\s*내용",
)

PAST_CUE_WORDS = (
    "앞부분", "앞쪽", "앞에", "처음부터", "초반", "도입부", "전반부", "배웠던", "배웠다고",
    "설명했던", "말했던", "나왔던", "다뤘던",
)

STRONG_DEICTIC = r"(?:지금(?!까지)|현재|여기)"

VISUAL_NOUNS = (
    "그래프",
    "그림",
    "도표",
    "다이어그램",
    "수식",
    "공식",
    "차트",
    "도식",
    "화면",
    "슬라이드",
    "코드",
    "표 ",
    "표가",
    "표를",
    "표에",
)

DEICTIC_CUES = (" 이 ", " 저 ", "지금", "여기", "현재", "위의", "아래")

ANSWER_REFERENCE_CUES = (
    "네가 ",
    "너가 ",
    "니가 ",
    " 너는 ",
    " 넌 ",
    " 니는 ",
    "답변",
    "대답",
    "다르게 답",
    "답이 바뀌",
)

CONTRADICTION_CUES = (
    "라며",
    "라면서",
    "다르게 말했",
    "말이 다르",
    "말이 바뀌",
    "고 했잖",
    "다며",
)

LECTURER_CUES = ("교수님", "교수가", "교수는", "강사", "선생님", "강의에서는", "강의에선")

LECTURE_DISPUTE_CUES = (
    "라고 했는데",
    "라고 하셨는데",
    "고 했는데",
    "고 하셨는데",
    "다고 했잖",
    "다고 하셨잖",
    "틀린",
    "틀렸",
    "다른데",
    "잘못 말",
    "잘못 설명",
    "아닌 것 같",
    "맞는 거야",
    "맞나요",
    "맞아?",
)


OVERVIEW_DIRECT = (
    r"총\s*(?:정리|요약)",
    r"전체\s*(?:적으로\s*)?(?:정리|요약)",
)

OVERVIEW_SCOPES = (
    r"강의\s*전체",
    r"전체\s*강의",
    r"전체\s*내용",
    r"내용\s*전체",
    r"전체적으로",
    r"오늘\s*강의",
    r"이번\s*강의",
    r"오늘\s*배운",
    r"처음부터",
    r"지금까지",
)

SUMMARY_REQUEST = r"(?:정리|요약)\s*(?:해|좀|부탁|하면)"

DEICTIC_VISUAL = (
    r"(?<!\S)(?:이|위|아래)\s*(?:수식|식|표|행렬|그래프|코드)"
    r"(?=$|[\s?.,!]|에서|에|이|은|는|을|를|의|으로|도|만|처럼|과|와|이랑|랑)"
)

_PAST = re.compile("|".join(PAST_PATTERNS))
_DEICTIC_VISUAL = re.compile(DEICTIC_VISUAL)
_OVERVIEW_DIRECT = re.compile("|".join(OVERVIEW_DIRECT))
_OVERVIEW_SCOPE = re.compile("|".join(OVERVIEW_SCOPES))
_SUMMARY_REQUEST = re.compile(SUMMARY_REQUEST)
_STRONG_DEICTIC = re.compile(STRONG_DEICTIC)


def classify(text: str) -> QuestionType:
    normalized = " " + " ".join(text.split()) + " "

    def has(cues: tuple[str, ...]) -> bool:
        return any(cue in normalized for cue in cues)

    contradiction = has(CONTRADICTION_CUES) or has(LECTURE_DISPUTE_CUES)
    if has(ANSWER_REFERENCE_CUES) and contradiction:
        return QuestionType.DISPUTE_ANSWER
    if has(LECTURER_CUES):
        if contradiction:
            return QuestionType.DISPUTE_LECTURE
    elif has(CONTRADICTION_CUES):
        return QuestionType.DISPUTE_ANSWER
    deictic_visual = _DEICTIC_VISUAL.search(normalized) is not None
    visual = has(VISUAL_NOUNS) or deictic_visual
    if visual and _STRONG_DEICTIC.search(normalized):
        return QuestionType.CURRENT_VISUAL
    if _OVERVIEW_DIRECT.search(normalized) or (
        _OVERVIEW_SCOPE.search(normalized) and _SUMMARY_REQUEST.search(normalized)
    ):
        return QuestionType.OVERVIEW
    if has(PAST_CUES) or _PAST.search(normalized):
        return QuestionType.PAST_VISUAL if visual else QuestionType.PAST
    if deictic_visual or (visual and has(DEICTIC_CUES)):
        return QuestionType.CURRENT_VISUAL
    return QuestionType.GENERAL
