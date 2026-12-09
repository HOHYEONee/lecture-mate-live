"""MV3 integration against a synthetic two-origin page with the observed Hovie DOM structure."""

from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from playwright.sync_api import expect, sync_playwright

from final_evaluation.dataset import Dataset, TYPES
from final_evaluation.storage import RunStore, read_run


ROOT = Path(__file__).resolve().parents[1]
VIDEO = "https://www.youtube.com/watch?v=HnvitMTkXro"
HOVIE = "https://hovernotes.io/extension/new"
QUESTION = "토큰 두 개의 확률을 표와 수식으로 보여 주세요."
FOLLOW = "확률의 합은 얼마인가요?"

PLAYER = """
<!doctype html><meta charset=utf-8>
<video id=inactive style="display:none" muted></video>
<video id=active width=500 height=220 muted></video>
<button id=play>Play</button><button id=pause>Pause</button>
<button id=playHidden>Play inactive</button><button id=replaceVideo>Replace active</button>
<iframe src="https://hovernotes.io/extension/new?session=dummy-local-fixture" width=550 height=350></iframe>
<script>
const canvas = document.createElement('canvas');
const ctx = canvas.getContext('2d');
setInterval(() => { ctx.fillStyle = Math.random() > .5 ? 'red' : 'blue'; ctx.fillRect(0,0,100,100); }, 60);
const stream = canvas.captureStream(12);
document.querySelector('#active').srcObject = stream;
document.querySelector('#inactive').srcObject = stream;
play.onclick = () => document.querySelector('#active').play();
pause.onclick = () => document.querySelector('#active').pause();
playHidden.onclick = () => document.querySelector('#inactive').play();
replaceVideo.onclick = () => {
  const old = document.querySelector('#active');
  const next = old.cloneNode();
  old.replaceWith(next);
  next.srcObject = stream;
};
</script>
"""

FRAME = """
<!doctype html><meta charset=utf-8>
<main id="your-scrollable-element-id">
  <div id=editor contenteditable=true data-lexical-editor=true>
    <div class=transcription-block data-lexical-decorator=true>
      <div><div><span class=ai-notes-shimmer-label-neutral>HoverNotes가 비디오를 보고 있습니다</span></div>
      <span class=font-mono>19</span></div>
    </div>
  </div>
</main>
<button id=begin>Start note</button><button id=finish>Finish note</button>
<button id=openChat aria-label="Ask Hovie about your open note or video">Open Hovie</button>
<div role=dialog id=chat hidden><h2>Hovie</h2>
<button id=closeChat>Close Hovie</button>
<div class="overflow-y-auto space-y-3"></div>
<form><textarea></textarea><button type=submit aria-label="보내기">Send</button></form>
<button id=first>Show first text</button><button id=complete>Finish answer</button></div>
<script>
const messages = chat.querySelector('.space-y-3');
const form = chat.querySelector('form');
const insert = (root, html) => root.insertAdjacentHTML('beforeend', html);
begin.onclick = () => insert(editor, '<div id=writing class=transcription-block data-lexical-decorator=true>'
  + '<span class=ai-notes-shimmer-label-neutral>노트를 작성하고 있습니다...</span></div>');
finish.onclick = () => { document.querySelector('#writing').remove(); insert(editor, '<h2>새 노트</h2><p>예제</p>'); };
openChat.onclick = () => { chat.hidden = false; openChat.hidden = true; };
closeChat.onclick = () => { chat.hidden = true; openChat.hidden = false; };
form.querySelector('textarea').addEventListener('keydown', e => {
  if (e.key === "Enter") { e.preventDefault(); form.requestSubmit(); }
});
form.onsubmit = e => {
  e.preventDefault();
  const text = form.querySelector('textarea');
  insert(messages, '<div class="flex justify-end"><div class=bg-primary><p class=whitespace-pre-wrap></p></div></div>'
    + '<div class="flex items-start"><span class=progress>생각 중…</span></div>');
  Array.from(messages.querySelectorAll('p')).filter(p => p.classList.contains('whitespace-pre-wrap')).at(-1).textContent = text.value;
  text.value = '';
  form.querySelector('button').outerHTML = '<button type=button aria-label="중지">Stop</button>';
};
first.onclick = () => insert(messages.lastElementChild, '<div class=hovie-markdown><p>예측 확률</p></div>');
complete.onclick = () => {
  const row = messages.lastElementChild;
  row.querySelector('.progress').remove();
  insert(row.querySelector('.hovie-markdown'), '<table><tr><th>토큰</th><th>확률</th></tr><tr><td>A</td><td>70%</td></tr></table>'
    + '<span class=katex><span class=katex-mathml><math><semantics><mrow><mi>x</mi></mrow>'
    + '<annotation encoding="application/x-tex">x+y=1</annotation></semantics></math></span>'
    + '<span class=katex-html aria-hidden=true>visual duplicate</span></span><button>UI copy</button>');
  insert(row, '<button aria-label="Copy answer">Copy</button><button title="노트 끝에 추가">노트에 추가</button>');
  form.querySelector('button').outerHTML = '<button type=submit aria-label="보내기">Send</button>';
};
</script>
"""


def dataset():
    draft = Dataset.draft()
    questions = tuple(
        replace(q, question_type=TYPES[-1], reference_time="00:01", trigger_condition="시험 실행",
                question=QUESTION if n == 0 else FOLLOW if n == 1 else f"시험 문항 {n + 1}",
                expected_answer="채점 전용", scoring_criteria=(("0", "1", "2"),) * 4, follow_up=n == 1)
        for n, q in enumerate(draft.questions)
    )
    return replace(draft, lecture_id="fixture", title="브라우저 시험", source=VIDEO, questions=questions).finalize()


class ChromiumRecorderTest(unittest.TestCase):
    def test_cross_origin_capture_export_and_recovery(self):
        with TemporaryDirectory(prefix="recorder-browser-") as profile, sync_playwright() as playwright:
            options = dict(channel="chromium", headless=True,
                           args=[f"--disable-extensions-except={ROOT}", f"--load-extension={ROOT}"])
            context = playwright.chromium.launch_persistent_context(profile, **options)
            try:
                def route_request(route):
                    url = route.request.url
                    if url == VIDEO or url.startswith(HOVIE + "?"):
                        route.fulfill(content_type="text/html", body=PLAYER if url == VIDEO else FRAME)
                    elif url.startswith("chrome-extension://"):
                        route.continue_()
                    else:
                        route.abort()
                context.route("**/*", route_request)
                worker = next(iter(context.service_workers), None) or context.wait_for_event("serviceworker")
                extension = worker.url.split("/")[2]
                lecture = context.pages[0]
                lecture.goto(VIDEO)
                iframe = lecture.frame_locator("iframe")
                lecture.wait_for_function("document.querySelector('#active')?.srcObject != null")
                tab_id = None
                for _ in range(30):
                    tab_id = worker.evaluate("""async () => Object.keys((await chrome.storage.session
                        .get('hovieRecorderLive')).hovieRecorderLive?.tabs || {})[0]""")
                    if tab_id:
                        break
                    lecture.wait_for_timeout(100)
                self.assertTrue(tab_id, "The YouTube content script should report a tab")
                dashboard = context.new_page()
                dashboard.goto(f"chrome-extension://{extension}/dashboard/index.html?tab={tab_id}")
                dashboard.locator("#dataset").set_input_files({
                    "name": "dataset.json", "mimeType": "application/json",
                    "buffer": json.dumps(dataset().payload(), ensure_ascii=False).encode(),
                })
                dashboard.get_by_role("button", name="새 세션 시작").click()
                expect(dashboard.locator("#progress")).to_have_text("답변 저장 0 / 15")
                expect(dashboard.locator("#monitor")).to_contain_text("영상 관측 중")
                lecture.locator("#playHidden").click()
                expect(dashboard.locator("#monitor")).to_contain_text("일시정지")
                lecture.locator("#replaceVideo").click()
                lecture.locator("#play").click()
                expect(dashboard.locator("#monitor")).to_contain_text("재생 중")
                iframe.locator("#begin").click()  # The generation started before pause.
                expect(dashboard.locator("#monitor")).to_contain_text("노트 작성 중")
                lecture.locator("#pause").click()
                expect(dashboard.locator("#monitor")).to_contain_text("일시정지")
                iframe.locator("#finish").click()
                expect(dashboard.locator("#readiness")).not_to_have_text("노트 갱신 확인 · 질문 가능")
                iframe.locator("#begin").click()
                expect(dashboard.locator("#monitor")).to_contain_text("노트 작성 중")
                iframe.locator("#finish").click()
                expect(dashboard.locator("#readiness")).to_have_text("노트 갱신 확인 · 질문 가능")

                iframe.locator("#openChat").click()
                expect(dashboard.locator("#monitor")).to_contain_text("채팅창에 가려짐")
                iframe.locator("textarea").fill(QUESTION)
                expect(dashboard.locator("#outcome")).to_have_text("기록 대기")
                iframe.get_by_role("button", name="보내기").click()
                expect(dashboard.locator("#outcome")).to_have_text("답변 수신 대기")
                iframe.locator("#first").click()
                expect(dashboard.locator("#outcome")).to_have_text("답변 수신 대기")
                iframe.locator("#complete").click()
                expect(dashboard.locator("#outcome")).to_have_text("답변 저장 완료")
                expect(dashboard.locator("#answer")).to_contain_text("x+y=1")
                expect(dashboard.locator("#answer")).not_to_contain_text("visual duplicate")

                dashboard.get_by_role("button", name="다음 문항").click()
                expect(dashboard.locator("#readiness")).to_have_text("연속 질문 · 질문 가능")
                iframe.locator("textarea").fill(FOLLOW)
                iframe.locator("textarea").press("Enter")
                expect(dashboard.locator("#outcome")).to_have_text("답변 수신 대기")
                iframe.locator("#first").click()
                iframe.locator("#complete").click()
                expect(dashboard.locator("#progress")).to_have_text("답변 저장 2 / 15")
                iframe.locator("#closeChat").click()
                iframe.locator("#openChat").click()
                expect(dashboard.locator("#progress")).to_have_text("답변 저장 2 / 15")

                with dashboard.expect_download() as json_download:
                    dashboard.get_by_role("button", name="JSON", exact=True).click()
                report = json.loads(Path(json_download.value.path()).read_text(encoding="utf-8"))
                result, follow = report["results"]
                self.assertEqual(result["submitted_question"], QUESTION)
                self.assertEqual(result["measurement_method"], "dom")
                self.assertIn("| 토큰 | 확률 |", result["answer_markdown"])
                self.assertIn(r"\(x+y=1\)", result["answer_markdown"])
                self.assertIsNotNone(result["metrics"]["first_response_sec"])
                self.assertIsNotNone(result["metrics"]["note_wait_sec"])
                self.assertIsNone(follow["metrics"]["note_wait_sec"])
                self.assertIsNotNone(follow["metrics"]["complete_response_sec"])
                self.assertNotIn("dummy-local-fixture", json.dumps(report))
                self.assertNotIn("채점 전용", json.dumps(report, ensure_ascii=False))
                self.assertEqual(len(report["attempts"]), 2)
                run_folder = Path(profile) / "clue-run"
                run_folder.mkdir()
                store = RunStore(run_folder)
                store.create(dataset(), {})
                plan = store.import_hovie_recorder(report, preview=True)
                self.assertEqual((len(plan.records), len(plan.missing), plan.errors), (2, 13, ()))
                self.assertEqual(read_run(run_folder)["hovie"], [])
                store.import_hovie_recorder(report)
                saved = read_run(run_folder)["hovie"]
                self.assertEqual(saved[0]["record"]["metrics"], result["metrics"])
                self.assertEqual(saved[1]["record"]["recorder"]["result"]["answer"], follow["answer"])
                self.assertEqual(store.import_hovie_recorder(report).unchanged, ("Q01", "Q02"))
                with dashboard.expect_download() as csv_download:
                    dashboard.get_by_role("button", name="CSV", exact=True).click()
                self.assertIn("system_complete_response_sec", Path(csv_download.value.path()).read_text(encoding="utf-8-sig"))
                client = context.new_cdp_session(dashboard)
                client.send("ServiceWorker.enable")
                client.send("ServiceWorker.stopAllWorkers")
                dashboard.reload()
                expect(dashboard.locator("#progress")).to_have_text("답변 저장 2 / 15")
            finally:
                context.close()

            context = playwright.chromium.launch_persistent_context(profile, **options)
            try:
                dashboard = context.new_page()
                dashboard.goto(f"chrome-extension://{extension}/dashboard/index.html")
                expect(dashboard.locator("#progress")).to_have_text("답변 저장 2 / 15")
                expect(dashboard.locator("#connection")).to_contain_text("Recorder 아이콘")
            finally:
                context.close()


if __name__ == "__main__":
    unittest.main()
