from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from dotenv import dotenv_values

from context_qa.llm import LLMError, LLMRequest, OpenAIClient
from desktop_app.controller import production_controller
from desktop_app.settings import save_openai_api_key
from scripts import prepare_demo_models


class DemoReadinessTests(unittest.TestCase):
    def test_real_qa_without_key_reports_configuration_required(self):
        with patch.dict(os.environ, clear=True):
            controller = production_controller()
            self.addCleanup(controller.deleteLater)
            self.assertTrue(controller.needs_openai_api_key)
            self.assertIsNone(controller.context_qa._llm)
            with self.assertRaises(LLMError) as exc:
                OpenAIClient()
            self.assertEqual(exc.exception.code, "llm_api_key_required")

    def test_openai_sdk_key_provider_reads_the_current_environment_value(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "initial-test-value"}, clear=True):
            with patch("openai.OpenAI") as factory:
                OpenAIClient()
            provider = factory.call_args.kwargs["api_key"]
            self.assertEqual(provider(), "initial-test-value")
            os.environ["OPENAI_API_KEY"] = "rotated-test-value"
            self.assertEqual(provider(), "rotated-test-value")

    def test_api_key_settings_preserve_other_values_and_update_a_running_client(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, clear=True):
            env_file = Path(folder) / ".env"
            env_file.write_text("# local settings\nCLUE_MODEL=example\n", encoding="utf-8")
            save_openai_api_key("first-value", env_file)
            with patch("openai.OpenAI") as factory:
                OpenAIClient()
            provider = factory.call_args.kwargs["api_key"]
            save_openai_api_key("rotated-value", env_file)
            self.assertEqual(provider(), "rotated-value")
            self.assertEqual(dict(dotenv_values(env_file)), {
                "CLUE_MODEL": "example", "OPENAI_API_KEY": "rotated-value",
            })
            self.assertIn("# local settings", env_file.read_text(encoding="utf-8"))

    def test_rotated_key_reaches_the_next_sdk_http_request(self):
        import httpx2
        from openai import OpenAI

        headers = []
        def reject(request):
            headers.append(request.headers.get("authorization"))
            return httpx2.Response(401, json={"error": {"message": "invalid key"}})

        with TemporaryDirectory() as folder, patch.dict(os.environ, clear=True):
            env_file = Path(folder) / ".env"
            save_openai_api_key("initial-fixture", env_file)
            with OpenAI(
                api_key=lambda: os.environ["OPENAI_API_KEY"],
                http_client=httpx2.Client(transport=httpx2.MockTransport(reject)),
                max_retries=0,
            ) as sdk:
                client = OpenAIClient(client=sdk)
                for key in ("initial-fixture", "rotated-fixture"):
                    save_openai_api_key(key, env_file)
                    with self.assertRaisesRegex(LLMError, "OpenAI 인증"):
                        client.stream(LLMRequest("", ()))
        self.assertEqual(headers, ["Bearer initial-fixture", "Bearer rotated-fixture"])

    def test_malformed_key_is_reported_before_request_and_preserves_saved_key(self):
        with TemporaryDirectory() as folder, patch.dict(os.environ, {"OPENAI_API_KEY": "테스트용자리표시자"}):
            with patch("openai.OpenAI") as factory:
                with self.assertRaises(LLMError) as error:
                    OpenAIClient()
                factory.assert_not_called()
            self.assertEqual(error.exception.code, "llm_api_key_invalid")
            self.assertNotIn("테스트용자리표시자", str(error.exception))
            controller = production_controller()
            try:
                self.assertTrue(controller.needs_openai_api_key)
                self.assertIn("형식", controller.openai_api_key_issue)
            finally:
                controller.shutdown()
            env_file = Path(folder) / ".env"
            save_openai_api_key("valid-fixture", env_file)
            with self.assertRaisesRegex(ValueError, "형식"):
                save_openai_api_key("입력값", env_file)
            self.assertEqual(dotenv_values(env_file)["OPENAI_API_KEY"], "valid-fixture")

    def test_api_authentication_failure_hides_credential(self):
        class Rejected(Exception):
            status_code = 401

        responses = SimpleNamespace(create=Mock(side_effect=Rejected("unit-test-value")))
        client = OpenAIClient(client=SimpleNamespace(responses=responses))
        with self.assertRaises(LLMError) as exc:
            client.stream(LLMRequest("", ()))
        self.assertEqual(exc.exception.code, "llm_auth_failed")
        self.assertNotIn("unit-test-value", str(exc.exception))

    def test_stream_access_error_distinguishes_permission_from_bad_key(self):
        for provider_code, expected in (
            ("insufficient_permissions", "llm_permission_denied"),
            ("invalid_api_key", "llm_auth_failed"),
        ):
            with self.subTest(provider_code=provider_code):
                event = SimpleNamespace(type="error", code=provider_code, message="sensitive-fixture")
                responses = SimpleNamespace(create=Mock(return_value=iter([event])))
                client = OpenAIClient(client=SimpleNamespace(responses=responses))
                with self.assertRaises(LLMError) as exc:
                    list(client.stream(LLMRequest("", ())))
                self.assertEqual(exc.exception.code, expected)
                self.assertFalse(exc.exception.transient)
                self.assertNotIn("sensitive-fixture", str(exc.exception))

    def test_missing_key_from_a_reused_client_keeps_its_error_code(self):
        responses = SimpleNamespace(create=Mock(side_effect=LLMError("llm_api_key_required", "missing")))
        client = OpenAIClient(client=SimpleNamespace(responses=responses))
        with self.assertRaises(LLMError) as exc:
            client.stream(LLMRequest("", ()))
        self.assertEqual(exc.exception.code, "llm_api_key_required")

    def test_connection_failure_is_reported_as_transient(self):
        class APIConnectionError(Exception):
            pass

        responses = SimpleNamespace(create=Mock(side_effect=APIConnectionError()))
        client = OpenAIClient(client=SimpleNamespace(responses=responses))
        with self.assertRaises(LLMError) as exc:
            client.stream(LLMRequest("", ()))
        self.assertTrue(exc.exception.transient)
        self.assertIn("인터넷", str(exc.exception))

    def test_prepared_models_bypass_downloads(self):
        with TemporaryDirectory() as directory:
            frame_dir = Path(directory)
            for name in prepare_demo_models.MODEL_FILES:
                (frame_dir / name).write_text("fixture", encoding="utf-8")
            with (
                patch.object(prepare_demo_models, "DEFAULT_MODEL_DIR", frame_dir),
                patch.object(prepare_demo_models, "local_whisper_model", return_value=frame_dir),
                patch.object(prepare_demo_models, "default_embedding_is_ready", return_value=True),
                patch("huggingface_hub.snapshot_download") as download,
                patch.object(prepare_demo_models, "SentenceTransformerEmbedder") as embedder,
                patch.dict(os.environ),
                redirect_stdout(StringIO()),
            ):
                prepare_demo_models.prepare_models(gpu=True)
            download.assert_not_called()
            embedder.assert_not_called()

    def test_model_download_failure_includes_retry_instructions(self):
        output = StringIO()
        with (
            patch.object(prepare_demo_models, "prepare_models", side_effect=OSError("offline")),
            patch("sys.argv", ["prepare_demo_models", "--gpu"]),
            redirect_stderr(output),
        ):
            self.assertEqual(prepare_demo_models.main(), 1)
        self.assertIn("다시 실행", output.getvalue())
