from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import (
    ChatService,
    describe_image_request,
    generate_svg_image,
    is_code_request,
    is_image_request,
)
from model import OllamaAnswerer


class RenderDeploymentTests(unittest.TestCase):
    def test_public_landing_page_explains_features_and_offers_auth_actions(self) -> None:
        landing_page = Path(__file__).resolve().parents[1] / "web" / "index.html"
        markup = landing_page.read_text(encoding="utf-8")

        self.assertIn('id="landing-page"', markup)
        self.assertIn('id="features"', markup)
        self.assertIn('id="about"', markup)
        self.assertIn('data-auth-mode="signup"', markup)
        self.assertIn('data-auth-mode="login"', markup)

    def test_chat_service_creates_knowledge_directory_and_reads_api_key(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            knowledge_dir = Path(temporary_directory) / "persistent" / "knowledge"
            with patch.dict(
                os.environ,
                {"OLLAMA_API_KEY": "test-token"},
                clear=False,
            ):
                service = ChatService(
                    knowledge_dir,
                    3,
                    "qwen2.5:0.5b",
                    "https://ollama.example.com",
                )

            self.assertTrue(knowledge_dir.is_dir())
            self.assertEqual(service.answerer.api_key, "test-token")

    def test_render_chat_database_is_on_the_persistent_disk(self) -> None:
        render_config = Path(__file__).resolve().parents[1] / "render.yaml"
        configuration = render_config.read_text(encoding="utf-8")

        self.assertIn("mountPath: /var/data", configuration)
        self.assertIn("value: /var/data/knowledge/.hathes.sqlite3", configuration)
        self.assertIn("key: HATHES_DATABASE", configuration)

    def test_remote_ollama_request_sends_bearer_token(self) -> None:
        captured: dict[str, object] = {}

        class FakeResponse:
            def __enter__(self) -> FakeResponse:
                return self

            def __exit__(self, *_args: object) -> None:
                return None

            def read(self) -> bytes:
                return b'{"message":{"content":"Hello."}}'

        def fake_urlopen(request, timeout):
            captured["request"] = request
            captured["timeout"] = timeout
            return FakeResponse()

        answerer = OllamaAnswerer(
            base_url="https://ollama.example.com/",
            api_key="test-token",
        )
        with patch("model.urlopen", side_effect=fake_urlopen):
            answer, sources = answerer.answer(
                "Make a small game",
                [],
                [],
                mode="code",
            )

        request = captured["request"]
        self.assertEqual(answer, "Hello.")
        self.assertEqual(sources, [])
        self.assertEqual(request.full_url, "https://ollama.example.com/api/chat")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-token")
        payload = json.loads(request.data)
        self.assertEqual(payload["messages"][-1]["content"], "Make a small game")
        self.assertIn("The user is asking for code", payload["messages"][0]["content"])
        self.assertIn("filename", payload["messages"][0]["content"])
        self.assertEqual(payload["options"]["num_predict"], 1024)
        self.assertEqual(payload["options"]["num_ctx"], 4096)

    def test_model_timeout_returns_a_specific_error(self) -> None:
        answerer = OllamaAnswerer(timeout=5)
        with patch("model.urlopen", side_effect=TimeoutError):
            with self.assertRaisesRegex(RuntimeError, "did not finish within 5 seconds"):
                answerer.answer("Make a game", [], [], mode="code")

    def test_code_mode_skips_single_word_lookup_and_invalid_modes_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            knowledge_dir = Path(temporary_directory) / "knowledge"
            knowledge_dir.mkdir()
            service = ChatService(
                knowledge_dir,
                3,
                "qwen2.5:0.5b",
                "http://127.0.0.1:11434",
            )
            captured: dict[str, object] = {}

            class Answerer:
                model = "qwen2.5:0.5b"

                def answer(
                    self,
                    question,
                    passages,
                    web_results,
                    history,
                    *,
                    mode="chat",
                ):
                    captured["question"] = question
                    captured["mode"] = mode
                    return "```python\nprint('hello')\n```", []

            service.answerer = Answerer()
            with patch(
                "app.lookup_word",
                side_effect=AssertionError("Code mode should call the model."),
            ):
                result = service.answer(
                    {"message": "python", "mode": "code", "web_search": False}
                )

            self.assertEqual(captured["question"], "python")
            self.assertEqual(captured["mode"], "code")
            self.assertIn("print('hello')", result["answer"])
            with self.assertRaisesRegex(ValueError, "Answer mode"):
                service.answer({"message": "Hello", "mode": "video"})

    def test_game_request_is_routed_to_model_without_web_search(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            knowledge_dir = Path(temporary_directory) / "knowledge"
            knowledge_dir.mkdir()
            service = ChatService(
                knowledge_dir,
                3,
                "qwen2.5:0.5b",
                "http://127.0.0.1:11434",
            )
            captured: dict[str, object] = {}

            class Answerer:
                model = "qwen2.5:0.5b"

                def answer(
                    self,
                    question,
                    passages,
                    web_results,
                    history,
                    *,
                    mode="chat",
                ):
                    captured["mode"] = mode
                    captured["web_results"] = web_results
                    return "```html\n<canvas></canvas>\n```", []

            service.answerer = Answerer()
            with patch.object(
                service.web_searcher,
                "search",
                side_effect=AssertionError("Game requests should not use web search."),
            ):
                service.answer(
                    {
                        "message": "Create a browser game with keyboard controls.",
                        "web_search": True,
                    }
                )

        self.assertTrue(is_code_request("Make a ping pong game."))
        self.assertFalse(is_code_request("What is table tennis?"))
        self.assertEqual(captured["mode"], "code")
        self.assertEqual(captured["web_results"], [])

    def test_image_creation_only_runs_for_explicit_image_requests(self) -> None:
        self.assertTrue(is_image_request("Create an image of a driving game."))
        self.assertTrue(is_image_request("Could you draw a picture of a red car?"))
        self.assertTrue(is_image_request("Create a pixel image of a car from above."))
        self.assertFalse(is_image_request("Make a driving game."))
        self.assertFalse(is_image_request("Write code to generate an image."))
        self.assertEqual(
            describe_image_request("Create an image of a red car."),
            "a red car.",
        )

        with tempfile.TemporaryDirectory() as temporary_directory:
            knowledge_dir = Path(temporary_directory) / "knowledge"
            knowledge_dir.mkdir()
            service = ChatService(
                knowledge_dir,
                3,
                "qwen2.5:0.5b",
                "http://127.0.0.1:11434",
            )
            captured: dict[str, object] = {}

            class Answerer:
                model = "qwen2.5:0.5b"

                def answer(
                    self,
                    question,
                    passages,
                    web_results,
                    history,
                    *,
                    mode="chat",
                ):
                    captured["question"] = question
                    captured["mode"] = mode
                    return (
                        '<svg xmlns="http://www.w3.org/2000/svg" onload="bad()">'
                        '<script>bad()</script><rect width="100" height="100" '
                        'fill="#ffcc00" onclick="bad()"/></svg>',
                        [],
                    )

            service.answerer = Answerer()
            with patch.object(
                service.web_searcher,
                "search",
                side_effect=AssertionError("Image requests should not use web search."),
            ):
                result = service.answer(
                    {
                        "message": "Create an image of a driving game.",
                        "web_search": True,
                    }
                )

        self.assertEqual(captured["mode"], "image")
        self.assertIn("Image description:", captured["question"])
        self.assertEqual(result["answer"], "Here is the image you requested.")
        self.assertNotIn("<script", result["image_svg"])
        self.assertNotIn("onload", result["image_svg"])
        self.assertNotIn("onclick", result["image_svg"])
        self.assertIn("#ffcc00", result["image_svg"])

    def test_image_generation_retries_invalid_model_output(self) -> None:
        class Answerer:
            def __init__(self) -> None:
                self.calls = 0

            def answer(
                self,
                question,
                passages,
                web_results,
                history,
                *,
                mode="chat",
            ):
                self.calls += 1
                if self.calls == 1:
                    return "I could not draw that.", []
                return '<svg><circle cx="20" cy="20" r="10" fill="blue"/></svg>', []

        answerer = Answerer()
        image = generate_svg_image(answerer, "Create an image of a blue circle.")
        self.assertEqual(answerer.calls, 2)
        self.assertIn("<circle", image)

    def test_image_generation_falls_back_to_a_vector_image(self) -> None:
        class Answerer:
            def answer(self, *_args, **_kwargs):
                return "I could not draw that.", []

        image = generate_svg_image(
            Answerer(),
            "Create an image of a car from above.",
        )
        self.assertIn("<svg", image)
        self.assertIn("F15D68", image)
        self.assertIn("<rect", image)

    def test_ping_pong_request_returns_playable_game_without_calling_model(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            knowledge_dir = Path(temporary_directory) / "knowledge"
            knowledge_dir.mkdir()
            service = ChatService(
                knowledge_dir,
                3,
                "qwen2.5:0.5b",
                "http://127.0.0.1:11434",
            )
            service.answerer = type(
                "Answerer",
                (),
                {
                    "model": "qwen2.5:0.5b",
                    "answer": lambda *_args, **_kwargs: self.fail(
                        "A Ping Pong request should use the built-in game."
                    ),
                },
            )()
            with patch.object(
                service.web_searcher,
                "search",
                side_effect=AssertionError("A Ping Pong request should not use web search."),
            ):
                result = service.answer(
                    {
                        "message": "Create a ping pong game.",
                        "web_search": True,
                    }
                )

        self.assertIn("<canvas", result["answer"])
        self.assertIn("requestAnimationFrame", result["answer"])
        self.assertIn("```html ping-pong.html", result["answer"])
        self.assertEqual(result["sources"], [])


if __name__ == "__main__":
    unittest.main()
