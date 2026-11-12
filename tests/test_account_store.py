from __future__ import annotations

import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from account_store import (
    AccountExistsError,
    AccountError,
    AccountStore,
    InvalidCredentialsError,
)


class AccountStoreTests(unittest.TestCase):
    def test_account_creation_login_and_single_account_rule(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = AccountStore(Path(temporary_directory) / "hathes.sqlite3")
            self.assertFalse(store.has_account())
            username, first_token = store.create_account("Jane Doe", "x")
            self.assertTrue(store.has_account())
            self.assertEqual(username, "Jane Doe")
            self.assertEqual(store.authenticate(first_token), "Jane Doe")

            with self.assertRaises(AccountExistsError):
                store.create_account("another", "y")
            logged_in_username, second_token = store.login(
                "jane doe",
                "x",
            )
            self.assertEqual(logged_in_username, "Jane Doe")
            self.assertEqual(store.authenticate(second_token), "Jane Doe")
            with self.assertRaises(InvalidCredentialsError):
                store.login("Jane Doe", "incorrect password")

    def test_name_or_email_and_password_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = AccountStore(Path(temporary_directory) / "hathes.sqlite3")
            username, _ = store.create_account("  jane@example.com  ", "p")
            self.assertEqual(username, "jane@example.com")

        with tempfile.TemporaryDirectory() as temporary_directory:
            store = AccountStore(Path(temporary_directory) / "hathes.sqlite3")
            with self.assertRaisesRegex(AccountError, "name or email"):
                store.create_account("   ", "password")
            with self.assertRaisesRegex(AccountError, "Enter your password"):
                store.create_account("Jane Doe", "")

    def test_session_expiration_slides_with_activity_and_logout_revokes(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = AccountStore(
                Path(temporary_directory) / "hathes.sqlite3",
                session_inactivity_seconds=100,
            )
            with patch("account_store.time.time", return_value=1_000):
                _, token = store.create_account("user_1", "a long local password")
            with patch("account_store.time.time", return_value=1_090):
                self.assertEqual(store.authenticate(token), "user_1")
            with patch("account_store.time.time", return_value=1_150):
                self.assertEqual(store.authenticate(token), "user_1")
            with patch("account_store.time.time", return_value=1_251):
                self.assertIsNone(store.authenticate(token))
            store.logout(token)
            self.assertIsNone(store.authenticate(token))

    def test_conversations_persist_and_can_be_deleted(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = AccountStore(Path(temporary_directory) / "hathes.sqlite3")
            conversation_id = str(uuid.uuid4())
            conversation = {
                "id": conversation_id,
                "title": "A saved chat",
                "updatedAt": 1_234,
                "messages": [
                    {"role": "user", "content": "Hello"},
                    {"role": "assistant", "content": "Hi", "sources": []},
                ],
            }
            store.save_conversation(conversation)
            self.assertEqual(store.list_conversations(), [conversation])
            store.delete_conversation(conversation_id)
            self.assertEqual(store.list_conversations(), [])

    def test_rejects_malformed_conversations(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = AccountStore(Path(temporary_directory) / "hathes.sqlite3")
            with self.assertRaisesRegex(AccountError, "Conversation ID"):
                store.save_conversation(
                    {
                        "id": "not-an-id",
                        "title": "invalid",
                        "updatedAt": 1,
                        "messages": [],
                    }
                )


if __name__ == "__main__":
    unittest.main()
