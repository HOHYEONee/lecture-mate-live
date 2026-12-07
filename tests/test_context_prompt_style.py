from __future__ import annotations

import os
import unittest
from unittest import mock

from context_qa import build_prompt
from context_qa.llm import TextPart
from context_qa.prompt import INSTRUCTIONS, PLAIN_MATH_RULE
from tests.test_context_selector import LectureFixture

PAST_QUESTION = "아까 설명한 스택 프레임이 뭐였지?"
CLEAN_ENV = {k: v for k, v in os.environ.items() if k not in ("CLUE_TIME_STYLE", "CLUE_PLAIN_MATH")}


def texts(bundle) -> list[str]:
    return [p.text for p in bundle.request.parts if isinstance(p, TextPart)]


class PromptStyleTests(LectureFixture):
    def bundle(self, env: dict[str, str] | None = None, **kw):
        request, sel = self.pick(PAST_QUESTION)
        with mock.patch.dict(os.environ, {**CLEAN_ENV, **(env or {})}, clear=True):
            return build_prompt(request, sel, self.session_dir, **kw)

    def test_default_matches_explicit_absolute_without_plain_math(self) -> None:
        default = self.bundle()
        explicit = self.bundle(time_style="absolute", plain_math=False)
        self.assertEqual(default.request, explicit.request)
        self.assertEqual(default.request.instructions, INSTRUCTIONS)
        self.assertIn("## 관련 과거 전사 (09:04 전후)\n[04:00] 레지스터 할당 예시 24번", "\n".join(texts(default)))
        self.assertTrue(texts(default)[-1].startswith("## 학생 질문 (제출 시각 60:00)\n"))

    def test_unknown_values_fall_back_to_default(self) -> None:
        self.assertEqual(self.bundle({"CLUE_TIME_STYLE": "weird", "CLUE_PLAIN_MATH": "0"}).request,
                         self.bundle().request)

    def test_plain_math_appends_rule(self) -> None:
        bundle = self.bundle({"CLUE_PLAIN_MATH": "1"})
        self.assertEqual(bundle.request.instructions, INSTRUCTIONS + PLAIN_MATH_RULE)
        self.assertEqual(bundle.request.parts, self.bundle().request.parts)

    def test_relative_style_uses_minutes_ago(self) -> None:
        bundle = self.bundle({"CLUE_TIME_STYLE": "relative"})
        joined = "\n".join(texts(bundle))
        self.assertIn('"강의에서 약 N분 전에"', bundle.request.instructions)
        self.assertNotIn("[mm:ss]경에", bundle.request.instructions)
        self.assertIn("## 관련 과거 전사 (약 51분 전 전후)\n[약 56분 전] 레지스터 할당 예시 24번", joined)
        self.assertIn("## 최근 강의 전사\n[약 10분 전] 레지스터 할당 예시 300번", joined)
        self.assertIn("[과거 대표 화면, 약 52분 전, Unknown]", joined)
        self.assertIn("[제출 화면, 1분 이내]", joined)
        self.assertTrue(texts(bundle)[-1].startswith("## 학생 질문 (지금)\n"))

    def test_baseline_uses_common_style_without_full_sections(self) -> None:
        bundle = self.bundle({"CLUE_TIME_STYLE": "relative", "CLUE_PLAIN_MATH": "1"}, recent_window=True)
        joined = "\n".join(texts(bundle))
        self.assertIn(PLAIN_MATH_RULE, bundle.request.instructions)
        self.assertIn('"강의에서 약 N분 전에"', bundle.request.instructions)
        self.assertIn("## 누적 강의 전사", joined)
        self.assertNotIn("과거 대표 화면", joined)
        self.assertNotIn("제출 화면", joined)
        self.assertNotIn("새 주제 번호", joined)
        self.assertNotIn("<tag>", bundle.request.instructions)

    def test_collected_style_changes_only_citation(self) -> None:
        bundle = self.bundle({"CLUE_TIME_STYLE": "collected"})
        self.assertEqual(bundle.request.instructions,
                         INSTRUCTIONS.replace('"강의에서 [mm:ss]경에"', '"수집 시작 후 [mm:ss]경에"'))
        self.assertEqual(bundle.request.parts, self.bundle().request.parts)


if __name__ == "__main__":
    unittest.main()
