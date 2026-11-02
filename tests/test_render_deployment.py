from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app import ChatService
from model import OllamaAnswerer


class RenderDeploymentTests(unittest.TestCase):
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
            answer, sources = answerer.answer("Hello", [], [])

        request = captured["request"]
        self.assertEqual(answer, "Hello.")
        self.assertEqual(sources, [])
        self.assertEqual(request.full_url, "https://ollama.example.com/api/chat")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-token")


if __name__ == "__main__":
    unittest.main()
