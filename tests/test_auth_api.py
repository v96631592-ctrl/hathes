from __future__ import annotations

import http.client
import json
import tempfile
import threading
import unittest
import uuid
from pathlib import Path
from http.server import ThreadingHTTPServer

from app import ChatService, make_handler


class AccountApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        knowledge_dir = Path(self.temporary_directory.name) / "knowledge"
        knowledge_dir.mkdir()
        service = ChatService(
            knowledge_dir,
            3,
            "qwen2.5:0.5b",
            "http://127.0.0.1:11434",
        )
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service))
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.connection = http.client.HTTPConnection(
            "127.0.0.1",
            self.server.server_address[1],
            timeout=5,
        )
        self.cookie = ""

    def tearDown(self) -> None:
        self.connection.close()
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)
        self.temporary_directory.cleanup()

    def request_json(
        self,
        method: str,
        path: str,
        payload: dict[str, object] | None = None,
    ) -> tuple[int, dict[str, object], http.client.HTTPResponse]:
        headers = {"Content-Type": "application/json"}
        if self.cookie:
            headers["Cookie"] = self.cookie
        body = json.dumps(payload) if payload is not None else None
        self.connection.request(method, path, body=body, headers=headers)
        response = self.connection.getresponse()
        data = json.loads(response.read())
        set_cookie = response.getheader("Set-Cookie")
        if set_cookie:
            self.cookie = set_cookie.split(";", 1)[0]
        return response.status, data, response

    def test_signup_signin_and_chat_history_require_a_session(self) -> None:
        status, data, _ = self.request_json("GET", "/api/auth/status")
        self.assertEqual(status, 200)
        self.assertTrue(data["setup_required"])

        status, data, response = self.request_json(
            "POST",
            "/api/auth/signup",
            {"username": "Jane Doe", "password": "p"},
        )
        self.assertEqual(status, 201)
        self.assertEqual(data["username"], "Jane Doe")
        self.assertIn("HttpOnly", response.getheader("Set-Cookie"))
        self.assertIn("SameSite=Strict", response.getheader("Set-Cookie"))

        conversation = {
            "id": str(uuid.uuid4()),
            "title": "First saved chat",
            "updatedAt": 1_700_000_000_000,
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi", "sources": []},
            ],
        }
        status, _, _ = self.request_json(
            "POST",
            "/api/chats",
            {"conversation": conversation},
        )
        self.assertEqual(status, 200)
        status, data, _ = self.request_json("GET", "/api/chats")
        self.assertEqual(status, 200)
        self.assertEqual(data["conversations"], [conversation])

        status, _, _ = self.request_json("POST", "/api/auth/logout", {})
        self.assertEqual(status, 200)
        self.cookie = ""
        status, data, _ = self.request_json("GET", "/api/chats")
        self.assertEqual(status, 401)
        self.assertFalse(data.get("conversations"))

        status, data, _ = self.request_json(
            "POST",
            "/api/auth/login",
            {"username": "jane doe", "password": "p"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(data["username"], "Jane Doe")
        status, data, _ = self.request_json("GET", "/api/chats")
        self.assertEqual(status, 200)
        self.assertEqual(data["conversations"], [conversation])

    def test_wrong_password_is_rejected(self) -> None:
        self.request_json(
            "POST",
            "/api/auth/signup",
            {"username": "local_user", "password": "p"},
        )
        self.cookie = ""
        status, data, _ = self.request_json(
            "POST",
            "/api/auth/login",
            {"username": "local_user", "password": "wrong"},
        )
        self.assertEqual(status, 401)
        self.assertEqual(data["error"], "Name or password is incorrect.")


if __name__ == "__main__":
    unittest.main()
