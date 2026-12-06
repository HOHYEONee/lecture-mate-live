from __future__ import annotations

import unittest

from context_qa import QuestionType, classify

Q = QuestionType

CASES = {
    Q.DISPUTE_ANSWER: (
        "아까는 X19가 인자 레지스터라며? 왜 지금은 다르게 말해?",
        "네가 방금 한 답변이랑 화면 내용이 다른데?",
        "답변이 틀린 것 같아. 스택은 위로 자라는 거 아니야?",
        "아까 대답이랑 지금 대답이 말이 다르잖아",
        "처음에는 캐시가 빠르다면서 다르게 말했네?",
        "아까 너는 V가 유저 매트릭스라고 했잖아. 맞아?",
        "넌 아까 SVD가 필요 없다며?",
    ),
    Q.DISPUTE_LECTURE: (
        "교수님은 X19가 임시 레지스터라고 했는데 맞나요?",
        "교수님이 스택은 아래로 자란다고 하셨는데 틀린 거 아니야?",
        "강의에서는 파이프라인이 5단계라고 했는데 아닌 것 같아",
        "선생님이 잘못 설명한 것 같은데 LDUR이 저장 명령어 맞아?",
    ),
    Q.PAST_VISUAL: (
        "아까 나온 그래프 다시 설명해줘",
        "조금 전에 말한 공식 다시 알려줘",
        "앞에서 본 다이어그램에서 화살표는 뭐야?",
        "처음에 보여준 코드에서 BL은 뭐였지?",
    ),
    Q.PAST: (
        "아까 설명한 스택 프레임이 뭐였지?",
        "앞에서 나온 예시가 뭐야",
        "처음에 정의한 용어가 뭐였죠",
        "방금 전 설명 다시 해줘",
        "오늘 강의에서 콘텐츠 기반이랑 협업 필터링 장단점 비교한 내용으로 객관식 문제 만들어 줘",
        "오늘 강의에서 협업 필터링 장단점 비교한 내용으로 객관식 문제 만들어 줘",
        "저쪽 앞부분에서 배웠다고 한 내용 다시 설명해줘",
        "이미 배운 개념이랑 비교해줘",
        "처음에 나왔던 예시 다시",
        "초반에 말한 콜드 스타트가 뭐였지",
        "도입부에서 소개한 예시 다시 알려줘",
        "몇 분 전에 다룬 개념 다시",
        "회선 교환이랑 패킷 교환 비교한 내용으로 문제 내줘",
        "오늘 강의에서 콘텐츠 기반이랑 협업 필터링 장단점 비교한 내용으로 객관식 문제 하나 만들어 줘. 정답이랑 해설도",
        "아까 회선 교환이랑 패킷 교환 비교한 내용으로 객관식 문제 하나 만들어 줘. 정답이랑 해설도",
        "오늘 강의에서 정리한 내용으로 문제 내줘",
    ),
    Q.OVERVIEW: (
        "오늘 강의 내용 총정리해줘",
        "강의 내용 총 정리해줄래?",
        "처음부터 지금까지 배운 거 정리해줘",
        "강의 전체 요약해줘",
        "지금까지 나온 내용 요약해줘",
        "오늘 강의 내용 정리해줘",
        "전체적으로 정리해줘",
    ),
    Q.CURRENT_VISUAL: (
        "이 그래프가 의미하는 게 뭐야?",
        "지금 이 코드에서 X19는 왜 저장해?",
        "여기 수식에서 시그마는?",
        "이 표 해석해줘",
        "지금 화면 이 표 해석해줘",
        "오늘 강의에서 지금 이 그래프는 뭐야?",
        "이 슬라이드 정리해줘",
    ),
    Q.GENERAL: (
        "캐시 메모리가 뭐야?",
        "표현이 뭐야",
        "그래프 이론이 뭐야",
        "교수님 이메일 주소가 뭐야?",
        "너는 추천 시스템을 어떻게 정의해?",
        "레지스터와 메모리 차이는?",
        "방식이 뭐야",
        "지식 그래프가 뭐야",
        "전체 이진 트리가 뭐야",
        "콜드 스타트 문제 해결 방법은?",
        "방금 거 정리해줘",
        "지금까지 http 알려준 적 있어?",
        "전체 이진 트리 정리해줘",
    ),
}


class ClassifierTests(unittest.TestCase):
    def test_table(self) -> None:
        for expected, texts in CASES.items():
            for text in texts:
                with self.subTest(text=text):
                    self.assertEqual(classify(text), expected)

    def test_every_type_has_four_cases(self) -> None:
        self.assertEqual(set(CASES), set(QuestionType))
        self.assertTrue(all(len(v) >= 4 for v in CASES.values()))

    def test_whitespace_is_normalized(self) -> None:
        self.assertEqual(classify("  이   그래프\n뭐야 "), Q.CURRENT_VISUAL)


if __name__ == "__main__":
    unittest.main()
