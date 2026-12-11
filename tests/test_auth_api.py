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
            {
                "username": "Jane Doe",
                "email": "jane@example.com",
                "password": "p",
            },
        )
        self.assertEqual(status, 201)
        self.assertEqual(data["username"], "Jane Doe")
        self.assertTrue(data["is_admin"])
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
            {
                "username": "local_user",
                "email": "local@example.com",
                "password": "p",
            },
        )
        self.cookie = ""
        status, data, _ = self.request_json(
            "POST",
            "/api/auth/login",
            {"username": "local_user", "password": "wrong"},
        )
        self.assertEqual(status, 401)
        self.assertEqual(data["error"], "Name or password is incorrect.")

    def test_multiple_accounts_keep_chat_history_separate(self) -> None:
        status, _, _ = self.request_json(
            "POST",
            "/api/auth/signup",
            {
                "username": "first_user",
                "email": "first@example.com",
                "password": "first",
            },
        )
        self.assertEqual(status, 201)
        first_conversation = {
            "id": str(uuid.uuid4()),
            "title": "First user's chat",
            "updatedAt": 1_700_000_000_000,
            "messages": [{"role": "user", "content": "Private to first user"}],
        }
        status, _, _ = self.request_json(
            "POST",
            "/api/chats",
            {"conversation": first_conversation},
        )
        self.assertEqual(status, 200)

        status, invitation, _ = self.request_json(
            "POST",
            "/api/admin/invitations",
            {"email": "second@example.com"},
        )
        self.assertEqual(status, 201)
        self.assertTrue(invitation["code"])
        status, data, _ = self.request_json(
            "POST",
            "/api/auth/invitation",
            {
                "email": "second@example.com",
                "invitation_code": invitation["code"],
            },
        )
        self.assertEqual(status, 200)
        self.assertTrue(data["valid"])
        status, data, _ = self.request_json(
            "POST",
            "/api/auth/invitation",
            {
                "email": "someone-else@example.com",
                "invitation_code": invitation["code"],
            },
        )
        self.assertEqual(status, 200)
        self.assertFalse(data["valid"])
        status, data, _ = self.request_json(
            "POST",
            "/api/auth/invitation",
            {"email": "second@example.com", "invitation_code": "wrong"},
        )
        self.assertEqual(status, 200)
        self.assertFalse(data["valid"])
        status, _, _ = self.request_json(
            "POST",
            "/api/admin/invitations",
            {"email": "revoked@example.com"},
        )
        self.assertEqual(status, 201)
        status, _, _ = self.request_json(
            "DELETE",
            "/api/admin/invitations",
            {"email": "revoked@example.com"},
        )
        self.assertEqual(status, 200)

        self.request_json("POST", "/api/auth/logout", {})
        self.cookie = ""
        status, data, _ = self.request_json(
            "POST",
            "/api/auth/signup",
            {
                "username": "second_user",
                "email": "second@example.com",
                "password": "second",
                "invitation_code": invitation["code"],
            },
        )
        self.assertEqual(status, 201)
        self.assertFalse(data["is_admin"])
        status, data, _ = self.request_json(
            "POST",
            "/api/auth/invitation",
            {
                "email": "second@example.com",
                "invitation_code": invitation["code"],
            },
        )
        self.assertFalse(data["valid"])
        status, data, _ = self.request_json("GET", "/api/chats")
        self.assertEqual(status, 200)
        self.assertEqual(data["conversations"], [])
        status, data, _ = self.request_json("GET", "/api/admin/dashboard")
        self.assertEqual(status, 403)
        self.assertIn("Admin access", data["error"])

        second_conversation = {
            "id": str(uuid.uuid4()),
            "title": "Second user's chat",
            "updatedAt": 1_700_000_000_001,
            "messages": [{"role": "user", "content": "Private to second user"}],
        }
        self.request_json(
            "POST",
            "/api/chats",
            {"conversation": second_conversation},
        )
        self.request_json("POST", "/api/auth/logout", {})
        self.cookie = ""
        self.request_json(
            "POST",
            "/api/auth/login",
            {"username": "first_user", "password": "first"},
        )
        status, data, _ = self.request_json("GET", "/api/chats")
        self.assertEqual(status, 200)
        self.assertEqual(data["conversations"], [first_conversation])
        status, dashboard, _ = self.request_json("GET", "/api/admin/dashboard")
        self.assertEqual(status, 200)
        second_member = next(
            member
            for member in dashboard["members"]
            if member["username"] == "second_user"
        )
        status, _, _ = self.request_json(
            "POST",
            "/api/admin/members/admin",
            {"account_id": second_member["id"]},
        )
        self.assertEqual(status, 200)
        self.request_json("POST", "/api/auth/logout", {})
        self.cookie = ""
        status, _, _ = self.request_json(
            "POST",
            "/api/auth/login",
            {"username": "second_user", "password": "second"},
        )
        self.assertEqual(status, 200)
        status, data, _ = self.request_json("GET", "/api/auth/status")
        self.assertEqual(status, 200)
        self.assertTrue(data["is_admin"])
        status, _, _ = self.request_json("GET", "/api/admin/dashboard")
        self.assertEqual(status, 200)

    def test_existing_site_requires_invitation_to_join(self) -> None:
        self.request_json(
            "POST",
            "/api/auth/signup",
            {
                "username": "owner",
                "email": "owner@example.com",
                "password": "owner-password",
            },
        )
        self.request_json("POST", "/api/auth/logout", {})
        self.cookie = ""
        status, data, _ = self.request_json(
            "POST",
            "/api/auth/signup",
            {
                "username": "uninvited",
                "email": "uninvited@example.com",
                "password": "some-password",
            },
        )
        self.assertEqual(status, 403)
        self.assertIn("invitation code", data["error"])

    def test_homepage_visits_are_counted_without_an_ip_address(self) -> None:
        self.connection.request("GET", "/")
        first_response = self.connection.getresponse()
        self.assertEqual(first_response.status, 200)
        first_response.read()
        visitor_cookie = first_response.getheader("Set-Cookie")
        self.assertIsNotNone(visitor_cookie)
        visitor_cookie = visitor_cookie.split(";", 1)[0]

        self.connection.request("GET", "/", headers={"Cookie": visitor_cookie})
        second_response = self.connection.getresponse()
        self.assertEqual(second_response.status, 200)
        second_response.read()
        self.assertIsNone(second_response.getheader("Set-Cookie"))

        status, _, _ = self.request_json(
            "POST",
            "/api/auth/signup",
            {
                "username": "owner",
                "email": "owner@example.com",
                "password": "owner-password",
            },
        )
        self.assertEqual(status, 201)
        status, data, _ = self.request_json("GET", "/api/admin/dashboard")
        self.assertEqual(status, 200)
        self.assertEqual(data["visitors"], 1)
        self.assertEqual(data["page_views"], 2)


if __name__ == "__main__":
    unittest.main()
