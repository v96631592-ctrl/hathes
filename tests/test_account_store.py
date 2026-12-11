from __future__ import annotations

import sqlite3
import tempfile
import unittest
import uuid
from pathlib import Path
from unittest.mock import patch

from account_store import (
    AccountExistsError,
    AccountError,
    AccountStore,
    InvalidInvitationError,
    InvalidCredentialsError,
)


class AccountStoreTests(unittest.TestCase):
    def test_account_creation_login_and_unique_usernames(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = AccountStore(Path(temporary_directory) / "hathes.sqlite3")
            self.assertFalse(store.has_account())
            username, first_token = store.create_account("Jane Doe", "x")
            self.assertTrue(store.has_account())
            self.assertEqual(username, "Jane Doe")
            self.assertEqual(store.authenticate(first_token), "Jane Doe")

            with self.assertRaises(AccountExistsError):
                store.create_account("jane doe", "different")
            other_username, other_token = store.create_account("another", "y")
            self.assertEqual(other_username, "another")
            self.assertEqual(store.authenticate(other_token), "another")
            logged_in_username, second_token = store.login(
                "jane doe",
                "x",
            )
            self.assertEqual(logged_in_username, "Jane Doe")
            self.assertEqual(store.authenticate(second_token), "Jane Doe")
            with self.assertRaises(InvalidCredentialsError):
                store.login("Jane Doe", "incorrect password")

    def test_invites_admin_metrics_and_email_login(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = AccountStore(Path(temporary_directory) / "hathes.sqlite3")
            _, owner_token, owner_is_admin = store.register_invited_account(
                "Owner",
                "owner@example.com",
                "owner-password",
            )
            owner_id = store.authenticate_account(owner_token)[0]
            self.assertTrue(owner_is_admin)
            self.assertTrue(store.is_admin(owner_id))

            invitation = store.create_invitation(owner_id, "guest@example.com")
            with self.assertRaises(InvalidInvitationError):
                store.register_invited_account(
                    "Guest",
                    "guest@example.com",
                    "guest-password",
                    "incorrect-code",
                )
            _, guest_token, guest_is_admin = store.register_invited_account(
                "Guest",
                "guest@example.com",
                "guest-password",
                invitation["code"],
            )
            guest_id = store.authenticate_account(guest_token)[0]
            self.assertFalse(guest_is_admin)
            self.assertFalse(store.is_admin(guest_id))
            self.assertEqual(store.login("GUEST@example.com", "guest-password")[0], "Guest")

            store.record_page_view("visitor-token-0123456789")
            store.record_page_view("visitor-token-0123456789")
            dashboard = store.admin_dashboard(owner_id)
            self.assertEqual(dashboard["accounts"], 2)
            self.assertEqual(dashboard["visitors"], 1)
            self.assertEqual(dashboard["page_views"], 2)
            self.assertEqual(dashboard["visitors_today"], 1)
            self.assertEqual(dashboard["page_views_today"], 2)
            self.assertEqual(dashboard["invitations"], [])

            with self.assertRaisesRegex(AccountError, "Admin access"):
                store.create_invitation(guest_id, "other@example.com")
            store.grant_admin(owner_id, guest_id)
            self.assertTrue(store.is_admin(guest_id))
            self.assertEqual(
                next(
                    member
                    for member in store.admin_dashboard(owner_id)["members"]
                    if member["id"] == guest_id
                )["is_admin"],
                True,
            )

    def test_conversations_are_private_to_each_account(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = AccountStore(Path(temporary_directory) / "hathes.sqlite3")
            _, first_token = store.create_account("Jane", "first")
            _, second_token = store.create_account("Alex", "second")
            first_account_id = store.authenticate_account(first_token)[0]
            second_account_id = store.authenticate_account(second_token)[0]
            first_conversation = {
                "id": str(uuid.uuid4()),
                "title": "Jane's chat",
                "updatedAt": 100,
                "messages": [],
            }
            second_conversation = {
                "id": str(uuid.uuid4()),
                "title": "Alex's chat",
                "updatedAt": 200,
                "messages": [],
            }
            store.save_conversation(first_conversation, first_account_id)
            store.save_conversation(second_conversation, second_account_id)

            self.assertEqual(
                store.list_conversations(first_account_id),
                [first_conversation],
            )
            self.assertEqual(
                store.list_conversations(second_account_id),
                [second_conversation],
            )
            store.delete_conversation(
                first_conversation["id"],
                second_account_id,
            )
            self.assertEqual(
                store.list_conversations(first_account_id),
                [first_conversation],
            )

    def test_migrates_existing_single_account_database(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "hathes.sqlite3"
            password_salt = bytes(range(16))
            password_hash = AccountStore._password_hash("p", password_salt)
            legacy_token = "legacy-session-token"
            legacy_conversation = {
                "id": str(uuid.uuid4()),
                "title": "Saved before migration",
                "updatedAt": 123,
                "messages": [{"role": "user", "content": "Keep this chat."}],
            }
            with sqlite3.connect(database_path) as connection:
                connection.executescript(
                    """
                    CREATE TABLE account (
                        id INTEGER PRIMARY KEY CHECK (id = 1),
                        username TEXT NOT NULL,
                        username_key TEXT NOT NULL UNIQUE,
                        password_salt BLOB NOT NULL,
                        password_hash BLOB NOT NULL
                    );
                    CREATE TABLE session (
                        token_hash TEXT PRIMARY KEY,
                        created_at INTEGER NOT NULL,
                        expires_at INTEGER NOT NULL
                    );
                    CREATE TABLE conversation (
                        id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        updated_at INTEGER NOT NULL,
                        messages_json TEXT NOT NULL
                    );
                    """
                )
                connection.execute(
                    "INSERT INTO account VALUES (1, ?, ?, ?, ?)",
                    ("Jane", "jane", password_salt, password_hash),
                )
                connection.execute(
                    "INSERT INTO session VALUES (?, 1, ?)",
                    (AccountStore._token_hash(legacy_token), 2**63 - 1),
                )
                connection.execute(
                    "INSERT INTO conversation VALUES (?, ?, ?, ?)",
                    (
                        legacy_conversation["id"],
                        legacy_conversation["title"],
                        legacy_conversation["updatedAt"],
                        '[{"role": "user", "content": "Keep this chat."}]',
                    ),
                )

            store = AccountStore(database_path)
            self.assertEqual(store.authenticate(legacy_token), "Jane")
            self.assertTrue(store.is_admin(1))
            self.assertEqual(store.login("jane", "p")[0], "Jane")
            self.assertEqual(store.list_conversations(1), [legacy_conversation])
            _, new_token = store.create_account("Alex", "q")
            self.assertEqual(store.authenticate(new_token), "Alex")
            self.assertEqual(store.list_conversations(2), [])

    def test_name_or_email_and_password_validation(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            store = AccountStore(Path(temporary_directory) / "hathes.sqlite3")
            username, _ = store.create_account(
                "  jane.with.a.long.name@example.com  ",
                "p",
            )
            self.assertEqual(username, "jane.with.a.long.name@example.com")
            self.assertEqual(
                store.login("jane.with.a.long.name@example.com", "p")[0],
                username,
            )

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
                    {
                        "role": "assistant",
                        "content": "Here is your image.",
                        "sources": [],
                        "image_svg": '<svg xmlns="http://www.w3.org/2000/svg"></svg>',
                    },
                ],
            }
            store.save_conversation(conversation)
            self.assertEqual(store.list_conversations(), [conversation])
            store.delete_conversation(conversation_id)
            self.assertEqual(store.list_conversations(), [])

    def test_chat_history_is_not_trimmed_by_conversation_or_message_count(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            database_path = Path(temporary_directory) / "hathes.sqlite3"
            store = AccountStore(database_path)
            for index in range(45):
                store.save_conversation(
                    {
                        "id": str(uuid.uuid4()),
                        "title": f"Saved chat {index}",
                        "updatedAt": index + 1,
                        "messages": [],
                    }
                )

            long_conversation = {
                "id": str(uuid.uuid4()),
                "title": "Long saved chat",
                "updatedAt": 100,
                "messages": [
                    {"role": "user", "content": f"Message {index}"}
                    for index in range(100)
                ],
            }
            store.save_conversation(long_conversation)

            store = AccountStore(database_path)
            saved_conversations = store.list_conversations()
            self.assertEqual(len(saved_conversations), 46)
            self.assertEqual(saved_conversations[0], long_conversation)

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
