"""Local account, session, and conversation storage for Hathes."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


PASSWORD_ITERATIONS = 600_000
PASSWORD_MAX_LENGTH = 1_024
USERNAME_MAX_LENGTH = 254
SESSION_COOKIE_NAME = "hathes_session"
SESSION_INACTIVITY_SECONDS = 2 * 24 * 60 * 60
MAX_CONVERSATIONS = 40
MAX_MESSAGES_PER_CONVERSATION = 80
MAX_MESSAGE_CONTENT_LENGTH = 50_000


class AccountError(ValueError):
    """A user-facing local account error."""


class AccountExistsError(AccountError):
    """The local app already has its single personal account."""


class InvalidCredentialsError(AccountError):
    """The supplied account credentials did not match."""


class AccountStore:
    """Persist one local account, its sliding sessions, and its chat history."""

    def __init__(
        self,
        database_path: str | Path,
        session_inactivity_seconds: int = SESSION_INACTIVITY_SECONDS,
    ) -> None:
        self.database_path = Path(database_path)
        if session_inactivity_seconds < 1:
            raise ValueError("Session inactivity period must be positive.")
        self.session_inactivity_seconds = session_inactivity_seconds
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.database_path, timeout=10)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS account (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    username TEXT NOT NULL,
                    username_key TEXT NOT NULL UNIQUE,
                    password_salt BLOB NOT NULL,
                    password_hash BLOB NOT NULL
                );
                CREATE TABLE IF NOT EXISTS session (
                    token_hash TEXT PRIMARY KEY,
                    created_at INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS conversation (
                    id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,
                    messages_json TEXT NOT NULL
                );
                """
            )
        self.database_path.chmod(0o600)

    @staticmethod
    def _validate_username(username: Any) -> tuple[str, str]:
        if not isinstance(username, str):
            raise AccountError("Enter your name or email.")
        display_name = username.strip()
        if (
            not display_name
            or len(display_name) > USERNAME_MAX_LENGTH
            or any(ord(character) < 32 for character in display_name)
        ):
            raise AccountError("Enter a name or email up to 254 characters.")
        return display_name, display_name.casefold()

    @staticmethod
    def _validate_password(password: Any) -> str:
        if not isinstance(password, str) or len(password) > PASSWORD_MAX_LENGTH:
            raise AccountError("Password is too long.")
        if not password:
            raise AccountError("Enter your password.")
        return password

    @staticmethod
    def _password_hash(password: str, salt: bytes) -> bytes:
        return hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            salt,
            PASSWORD_ITERATIONS,
        )

    @staticmethod
    def _token_hash(token: str) -> str:
        return hashlib.sha256(token.encode("ascii")).hexdigest()

    @staticmethod
    def _new_token() -> str:
        return secrets.token_urlsafe(32)

    def _create_session(
        self,
        connection: sqlite3.Connection,
        now: int,
    ) -> str:
        token = self._new_token()
        connection.execute(
            "INSERT INTO session (token_hash, created_at, expires_at) VALUES (?, ?, ?)",
            (
                self._token_hash(token),
                now,
                now + self.session_inactivity_seconds,
            ),
        )
        connection.execute("DELETE FROM session WHERE expires_at <= ?", (now,))
        return token

    def has_account(self) -> bool:
        with self._connection() as connection:
            return connection.execute(
                "SELECT 1 FROM account WHERE id = 1"
            ).fetchone() is not None

    def create_account(self, username: Any, password: Any) -> tuple[str, str]:
        display_name, username_key = self._validate_username(username)
        valid_password = self._validate_password(password)
        salt = secrets.token_bytes(16)
        password_hash = self._password_hash(valid_password, salt)
        now = int(time.time())
        connection = self._connect()
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                exists = connection.execute(
                    "SELECT 1 FROM account WHERE id = 1"
                ).fetchone()
                if exists:
                    raise AccountExistsError(
                        "This local app already has an account. Sign in instead."
                    )
                connection.execute(
                    """
                    INSERT INTO account
                        (id, username, username_key, password_salt, password_hash)
                    VALUES (1, ?, ?, ?, ?)
                    """,
                    (display_name, username_key, salt, password_hash),
                )
                token = self._create_session(connection, now)
        finally:
            connection.close()
        return display_name, token

    def login(self, username: Any, password: Any) -> tuple[str, str]:
        if not isinstance(username, str) or len(username) > 32:
            username = ""
        if not isinstance(password, str) or len(password) > PASSWORD_MAX_LENGTH:
            password = ""

        with self._connection() as connection:
            account = connection.execute(
                """
                SELECT username, password_salt, password_hash
                FROM account WHERE username_key = ?
                """,
                (username.casefold(),),
            ).fetchone()

        if account is None:
            self._password_hash(password, bytes(16))
            raise InvalidCredentialsError("Name or password is incorrect.")

        candidate = self._password_hash(password, account["password_salt"])
        if not hmac.compare_digest(candidate, account["password_hash"]):
            raise InvalidCredentialsError("Name or password is incorrect.")

        now = int(time.time())
        connection = self._connect()
        try:
            with connection:
                token = self._create_session(connection, now)
        finally:
            connection.close()
        return account["username"], token

    def authenticate(self, token: str | None) -> str | None:
        if not token:
            return None
        try:
            token_hash = self._token_hash(token)
        except UnicodeEncodeError:
            return None

        now = int(time.time())
        connection = self._connect()
        try:
            with connection:
                session = connection.execute(
                    """
                    SELECT account.username, session.expires_at
                    FROM session CROSS JOIN account
                    WHERE session.token_hash = ? AND account.id = 1
                    """,
                    (token_hash,),
                ).fetchone()
                if session is None:
                    return None
                if session["expires_at"] <= now:
                    connection.execute(
                        "DELETE FROM session WHERE token_hash = ?",
                        (token_hash,),
                    )
                    return None
                connection.execute(
                    "UPDATE session SET expires_at = ? WHERE token_hash = ?",
                    (now + self.session_inactivity_seconds, token_hash),
                )
                return str(session["username"])
        finally:
            connection.close()

    def logout(self, token: str | None) -> None:
        if not token:
            return
        try:
            token_hash = self._token_hash(token)
        except UnicodeEncodeError:
            return
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM session WHERE token_hash = ?",
                (token_hash,),
            )

    def save_conversation(self, conversation: Any) -> None:
        if not isinstance(conversation, dict):
            raise AccountError("Conversation data is invalid.")
        conversation_id = conversation.get("id")
        try:
            uuid.UUID(conversation_id)
        except (ValueError, TypeError, AttributeError) as error:
            raise AccountError("Conversation ID is invalid.") from error

        title = conversation.get("title")
        updated_at = conversation.get("updatedAt")
        messages = conversation.get("messages")
        if (
            not isinstance(title, str)
            or not title.strip()
            or len(title) > 200
            or not isinstance(updated_at, int)
            or isinstance(updated_at, bool)
            or not isinstance(messages, list)
            or len(messages) > MAX_MESSAGES_PER_CONVERSATION
        ):
            raise AccountError("Conversation data is invalid.")

        clean_messages = []
        for message in messages:
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"user", "assistant"}
                or not isinstance(message.get("content"), str)
                or len(message["content"]) > MAX_MESSAGE_CONTENT_LENGTH
            ):
                raise AccountError("Conversation contains an invalid message.")
            clean_messages.append(message)

        messages_json = json.dumps(clean_messages, ensure_ascii=False)
        if len(messages_json) > 4_000_000:
            raise AccountError("Conversation is too large to save.")
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO conversation (id, title, updated_at, messages_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    updated_at = excluded.updated_at,
                    messages_json = excluded.messages_json
                WHERE excluded.updated_at >= conversation.updated_at
                """,
                (conversation_id, title.strip(), updated_at, messages_json),
            )
            connection.execute(
                """
                DELETE FROM conversation
                WHERE id NOT IN (
                    SELECT id FROM conversation
                    ORDER BY updated_at DESC LIMIT ?
                )
                """,
                (MAX_CONVERSATIONS,),
            )

    def list_conversations(self) -> list[dict[str, Any]]:
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, title, updated_at, messages_json
                FROM conversation ORDER BY updated_at DESC LIMIT ?
                """,
                (MAX_CONVERSATIONS,),
            ).fetchall()
        return [
            {
                "id": row["id"],
                "title": row["title"],
                "updatedAt": row["updated_at"],
                "messages": json.loads(row["messages_json"]),
            }
            for row in rows
        ]

    def delete_conversation(self, conversation_id: str) -> None:
        try:
            normalized_id = str(uuid.UUID(conversation_id))
        except (ValueError, TypeError, AttributeError) as error:
            raise AccountError("Conversation ID is invalid.") from error
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM conversation WHERE id = ?",
                (normalized_id,),
            )
