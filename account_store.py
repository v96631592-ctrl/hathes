"""Local account, session, and conversation storage for Hathes."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
import secrets
import sqlite3
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


PASSWORD_ITERATIONS = 600_000
PASSWORD_MAX_LENGTH = 1_024
USERNAME_MAX_LENGTH = 254
SESSION_COOKIE_NAME = "hathes_session"
SESSION_INACTIVITY_SECONDS = 2 * 24 * 60 * 60
MAX_MESSAGE_CONTENT_LENGTH = 50_000


class AccountError(ValueError):
    """A user-facing local account error."""


class AccountExistsError(AccountError):
    """An account already uses the supplied name or email."""


class InvalidCredentialsError(AccountError):
    """The supplied account credentials did not match."""


class InvalidInvitationError(AccountError):
    """The supplied email and invitation code do not match an invitation."""


class AccountStore:
    """Persist accounts, their sliding sessions, and private chat histories."""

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
            account_table = connection.execute(
                "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'account'"
            ).fetchone()
            if account_table is None:
                connection.execute(
                    """
                    CREATE TABLE account (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT NOT NULL,
                        username_key TEXT NOT NULL UNIQUE,
                        password_salt BLOB NOT NULL,
                        password_hash BLOB NOT NULL,
                        email TEXT,
                        email_key TEXT,
                        is_admin INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
            elif "check(id=1)" in "".join(str(account_table["sql"]).casefold().split()):
                connection.execute(
                    """
                    CREATE TABLE account_new (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        username TEXT NOT NULL,
                        username_key TEXT NOT NULL UNIQUE,
                        password_salt BLOB NOT NULL,
                        password_hash BLOB NOT NULL,
                        email TEXT,
                        email_key TEXT,
                        is_admin INTEGER NOT NULL DEFAULT 0
                    )
                    """
                )
                connection.execute(
                    """
                    INSERT INTO account_new
                        (id, username, username_key, password_salt, password_hash,
                         is_admin)
                    SELECT id, username, username_key, password_salt, password_hash,
                           CASE WHEN id = (SELECT MIN(id) FROM account) THEN 1 ELSE 0 END
                    FROM account
                    """
                )
                connection.execute("DROP TABLE account")
                connection.execute("ALTER TABLE account_new RENAME TO account")

            account_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(account)")
            }
            if "email" not in account_columns:
                connection.execute("ALTER TABLE account ADD COLUMN email TEXT")
            if "email_key" not in account_columns:
                connection.execute("ALTER TABLE account ADD COLUMN email_key TEXT")
            if "is_admin" not in account_columns:
                connection.execute(
                    "ALTER TABLE account ADD COLUMN is_admin INTEGER NOT NULL DEFAULT 0"
                )
            connection.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS account_email_key_unique "
                "ON account(email_key) WHERE email_key IS NOT NULL"
            )
            connection.execute(
                """
                UPDATE account SET is_admin = 1
                WHERE id = (SELECT MIN(id) FROM account)
                    AND NOT EXISTS (SELECT 1 FROM account WHERE is_admin = 1)
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS invitation (
                    email TEXT NOT NULL,
                    email_key TEXT PRIMARY KEY,
                    code_hash TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    created_by INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS site_visitor (
                    visitor_hash TEXT PRIMARY KEY,
                    first_seen INTEGER NOT NULL,
                    last_seen INTEGER NOT NULL,
                    total_views INTEGER NOT NULL
                )
                """
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS site_visit_day (
                    visitor_hash TEXT NOT NULL,
                    visit_date TEXT NOT NULL,
                    views INTEGER NOT NULL,
                    PRIMARY KEY (visitor_hash, visit_date)
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS site_visit_day_date "
                "ON site_visit_day(visit_date)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS session (
                    token_hash TEXT PRIMARY KEY,
                    account_id INTEGER NOT NULL,
                    created_at INTEGER NOT NULL,
                    expires_at INTEGER NOT NULL
                )
                """
            )
            session_columns = {
                row["name"] for row in connection.execute("PRAGMA table_info(session)")
            }
            if "account_id" not in session_columns:
                connection.execute(
                    "ALTER TABLE session ADD COLUMN account_id INTEGER NOT NULL DEFAULT 1"
                )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation (
                    id TEXT PRIMARY KEY,
                    account_id INTEGER NOT NULL,
                    title TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,
                    messages_json TEXT NOT NULL
                )
                """
            )
            conversation_columns = {
                row["name"]
                for row in connection.execute("PRAGMA table_info(conversation)")
            }
            if "account_id" not in conversation_columns:
                connection.execute(
                    "ALTER TABLE conversation ADD COLUMN account_id INTEGER NOT NULL DEFAULT 1"
                )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS session_account_id ON session(account_id)"
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS conversation_account_updated "
                "ON conversation(account_id, updated_at DESC)"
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
    def _validate_email(email: Any) -> tuple[str, str]:
        if not isinstance(email, str):
            raise AccountError("Enter a valid email address.")
        display_email = email.strip()
        email_key = display_email.casefold()
        if (
            len(display_email) > USERNAME_MAX_LENGTH
            or not re.fullmatch(r"[^@\s]+@[^@\s.]+(?:\.[^@\s.]+)+", display_email)
        ):
            raise AccountError("Enter a valid email address.")
        return display_email, email_key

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
        account_id: int,
    ) -> str:
        token = self._new_token()
        connection.execute(
            """
            INSERT INTO session (token_hash, account_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)
            """,
            (
                self._token_hash(token),
                account_id,
                now,
                now + self.session_inactivity_seconds,
            ),
        )
        connection.execute("DELETE FROM session WHERE expires_at <= ?", (now,))
        return token

    def has_account(self) -> bool:
        with self._connection() as connection:
            return connection.execute(
                "SELECT 1 FROM account LIMIT 1"
            ).fetchone() is not None

    def create_account(
        self,
        username: Any,
        password: Any,
        email: Any = None,
    ) -> tuple[str, str]:
        display_name, username_key = self._validate_username(username)
        valid_password = self._validate_password(password)
        display_email, email_key = (
            self._validate_email(email) if email is not None else (None, None)
        )
        salt = secrets.token_bytes(16)
        password_hash = self._password_hash(valid_password, salt)
        now = int(time.time())
        connection = self._connect()
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                is_admin = int(
                    connection.execute("SELECT 1 FROM account LIMIT 1").fetchone()
                    is None
                )
                cursor = connection.execute(
                    """
                    INSERT INTO account
                        (username, username_key, password_salt, password_hash,
                         email, email_key, is_admin)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        display_name,
                        username_key,
                        salt,
                        password_hash,
                        display_email,
                        email_key,
                        is_admin,
                    ),
                )
                account_id = int(cursor.lastrowid)
                token = self._create_session(connection, now, account_id)
        except sqlite3.IntegrityError as error:
            if "account.username_key" in str(error) or "account.email_key" in str(error):
                raise AccountExistsError(
                    "An account with that name or email already exists."
                ) from error
            raise
        finally:
            connection.close()
        return display_name, token

    def register_invited_account(
        self,
        username: Any,
        email: Any,
        password: Any,
        invitation_code: Any = None,
    ) -> tuple[str, str, bool]:
        display_name, username_key = self._validate_username(username)
        display_email, email_key = self._validate_email(email)
        valid_password = self._validate_password(password)
        if not isinstance(invitation_code, str) or len(invitation_code) > 128:
            invitation_code = ""

        salt = secrets.token_bytes(16)
        password_hash = self._password_hash(valid_password, salt)
        now = int(time.time())
        connection = self._connect()
        try:
            with connection:
                connection.execute("BEGIN IMMEDIATE")
                has_accounts = (
                    connection.execute("SELECT 1 FROM account LIMIT 1").fetchone()
                    is not None
                )
                is_admin = not has_accounts
                if has_accounts:
                    invitation = connection.execute(
                        """
                        SELECT code_hash FROM invitation WHERE email_key = ?
                        """,
                        (email_key,),
                    ).fetchone()
                    code_hash = hashlib.sha256(
                        invitation_code.encode("utf-8")
                    ).hexdigest()
                    if invitation is None or not hmac.compare_digest(
                        code_hash,
                        invitation["code_hash"] if invitation is not None else "",
                    ):
                        raise InvalidInvitationError(
                            "That email and invitation code do not match an invitation."
                        )

                cursor = connection.execute(
                    """
                    INSERT INTO account
                        (username, username_key, password_salt, password_hash,
                         email, email_key, is_admin)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        display_name,
                        username_key,
                        salt,
                        password_hash,
                        display_email,
                        email_key,
                        int(is_admin),
                    ),
                )
                account_id = int(cursor.lastrowid)
                if has_accounts:
                    connection.execute(
                        "DELETE FROM invitation WHERE email_key = ?",
                        (email_key,),
                    )
                token = self._create_session(connection, now, account_id)
        except sqlite3.IntegrityError as error:
            if "account.username_key" in str(error) or "account.email_key" in str(error):
                raise AccountExistsError(
                    "An account with that name or email already exists."
                ) from error
            raise
        finally:
            connection.close()
        return display_name, token, bool(is_admin)

    def login(self, username: Any, password: Any) -> tuple[str, str]:
        if not isinstance(username, str) or len(username) > USERNAME_MAX_LENGTH:
            username = ""
        if not isinstance(password, str) or len(password) > PASSWORD_MAX_LENGTH:
            password = ""

        with self._connection() as connection:
            account = connection.execute(
                """
                SELECT id, username, password_salt, password_hash
                FROM account WHERE username_key = ? OR email_key = ?
                """,
                (username.casefold(), username.casefold()),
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
                token = self._create_session(connection, now, int(account["id"]))
        finally:
            connection.close()
        return account["username"], token

    def is_admin(self, account_id: int) -> bool:
        with self._connection() as connection:
            account = connection.execute(
                "SELECT is_admin FROM account WHERE id = ?",
                (account_id,),
            ).fetchone()
        return account is not None and bool(account["is_admin"])

    def create_invitation(self, admin_id: int, email: Any) -> dict[str, Any]:
        display_email, email_key = self._validate_email(email)
        code = secrets.token_urlsafe(18)
        now = int(time.time())
        with self._connection() as connection:
            if not self._is_admin(connection, admin_id):
                raise AccountError("Admin access is required.")
            if connection.execute(
                "SELECT 1 FROM account WHERE email_key = ?",
                (email_key,),
            ).fetchone():
                raise AccountExistsError("That email already has an account.")
            try:
                connection.execute(
                    """
                    INSERT INTO invitation (email, email_key, code_hash, created_at, created_by)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        display_email,
                        email_key,
                        hashlib.sha256(code.encode("ascii")).hexdigest(),
                        now,
                        admin_id,
                    ),
                )
            except sqlite3.IntegrityError as error:
                raise AccountExistsError(
                    "That email already has a pending invitation."
                ) from error
        return {"email": display_email, "created_at": now, "code": code}

    def is_invitation_valid(self, email: Any, invitation_code: Any) -> bool:
        _, email_key = self._validate_email(email)
        if (
            not isinstance(invitation_code, str)
            or not invitation_code
            or len(invitation_code) > 128
            or not invitation_code.isascii()
        ):
            return False
        code_hash = hashlib.sha256(invitation_code.encode("ascii")).hexdigest()
        with self._connection() as connection:
            invitation = connection.execute(
                "SELECT code_hash FROM invitation WHERE email_key = ?",
                (email_key,),
            ).fetchone()
        return invitation is not None and hmac.compare_digest(
            code_hash,
            invitation["code_hash"] if invitation is not None else "",
        )

    def remove_invitation(self, admin_id: int, email: Any) -> None:
        _, email_key = self._validate_email(email)
        with self._connection() as connection:
            if not self._is_admin(connection, admin_id):
                raise AccountError("Admin access is required.")
            connection.execute(
                "DELETE FROM invitation WHERE email_key = ?",
                (email_key,),
            )

    def grant_admin(self, admin_id: int, member_id: Any) -> None:
        if not isinstance(member_id, int) or isinstance(member_id, bool) or member_id < 1:
            raise AccountError("Account ID is invalid.")
        with self._connection() as connection:
            if not self._is_admin(connection, admin_id):
                raise AccountError("Admin access is required.")
            if connection.execute(
                "SELECT 1 FROM account WHERE id = ?",
                (member_id,),
            ).fetchone() is None:
                raise AccountError("That account does not exist.")
            connection.execute(
                "UPDATE account SET is_admin = 1 WHERE id = ?",
                (member_id,),
            )

    @staticmethod
    def _is_admin(connection: sqlite3.Connection, account_id: int) -> bool:
        account = connection.execute(
            "SELECT is_admin FROM account WHERE id = ?",
            (account_id,),
        ).fetchone()
        return account is not None and bool(account["is_admin"])

    def admin_dashboard(self, admin_id: int) -> dict[str, Any]:
        if not self.is_admin(admin_id):
            raise AccountError("Admin access is required.")
        today = datetime.now(timezone.utc).date().isoformat()
        with self._connection() as connection:
            accounts = connection.execute("SELECT COUNT(*) FROM account").fetchone()[0]
            visitors = connection.execute(
                "SELECT COUNT(*) FROM site_visitor"
            ).fetchone()[0]
            views = connection.execute(
                "SELECT COALESCE(SUM(total_views), 0) FROM site_visitor"
            ).fetchone()[0]
            visitors_today = connection.execute(
                "SELECT COUNT(*) FROM site_visit_day WHERE visit_date = ?",
                (today,),
            ).fetchone()[0]
            views_today = connection.execute(
                "SELECT COALESCE(SUM(views), 0) FROM site_visit_day WHERE visit_date = ?",
                (today,),
            ).fetchone()[0]
            invitations = connection.execute(
                "SELECT email, created_at FROM invitation ORDER BY created_at DESC"
            ).fetchall()
            members = connection.execute(
                "SELECT id, username, email, is_admin FROM account ORDER BY id"
            ).fetchall()
        return {
            "accounts": accounts,
            "visitors": visitors,
            "visitors_today": visitors_today,
            "page_views": views,
            "page_views_today": views_today,
            "invitations": [
                {"email": row["email"], "created_at": row["created_at"]}
                for row in invitations
            ],
            "members": [
                {
                    "id": row["id"],
                    "username": row["username"],
                    "email": row["email"],
                    "is_admin": bool(row["is_admin"]),
                }
                for row in members
            ],
        }

    def record_page_view(self, visitor_token: str) -> None:
        if not isinstance(visitor_token, str) or not re.fullmatch(
            r"[A-Za-z0-9_-]{20,128}", visitor_token
        ):
            raise ValueError("Visitor token is invalid.")
        visitor_hash = hashlib.sha256(visitor_token.encode("ascii")).hexdigest()
        now = int(time.time())
        today = datetime.fromtimestamp(now, timezone.utc).date().isoformat()
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO site_visitor (visitor_hash, first_seen, last_seen, total_views)
                VALUES (?, ?, ?, 1)
                ON CONFLICT(visitor_hash) DO UPDATE SET
                    last_seen = excluded.last_seen,
                    total_views = site_visitor.total_views + 1
                """,
                (visitor_hash, now, now),
            )
            connection.execute(
                """
                INSERT INTO site_visit_day (visitor_hash, visit_date, views)
                VALUES (?, ?, 1)
                ON CONFLICT(visitor_hash, visit_date) DO UPDATE SET
                    views = site_visit_day.views + 1
                """,
                (visitor_hash, today),
            )

    def authenticate_account(self, token: str | None) -> tuple[int, str] | None:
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
                    SELECT account.id, account.username, session.expires_at
                    FROM session
                    JOIN account ON account.id = session.account_id
                    WHERE session.token_hash = ?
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
                return int(session["id"]), str(session["username"])
        finally:
            connection.close()

    def authenticate(self, token: str | None) -> str | None:
        account = self.authenticate_account(token)
        return account[1] if account is not None else None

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

    def save_conversation(self, conversation: Any, account_id: int = 1) -> None:
        if not isinstance(account_id, int) or isinstance(account_id, bool) or account_id < 1:
            raise AccountError("Account ID is invalid.")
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
        ):
            raise AccountError("Conversation data is invalid.")

        clean_messages = []
        for message in messages:
            image_svg = message.get("image_svg") if isinstance(message, dict) else None
            if (
                not isinstance(message, dict)
                or message.get("role") not in {"user", "assistant"}
                or not isinstance(message.get("content"), str)
                or len(message["content"]) > MAX_MESSAGE_CONTENT_LENGTH
                or (
                    image_svg is not None
                    and (
                        not isinstance(image_svg, str)
                        or len(image_svg) > 60_000
                        or not image_svg.lstrip().startswith("<svg")
                    )
                )
            ):
                raise AccountError("Conversation contains an invalid message.")
            clean_messages.append(message)

        messages_json = json.dumps(clean_messages, ensure_ascii=False)
        if len(messages_json) > 4_000_000:
            raise AccountError("Conversation is too large to save.")
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO conversation
                    (id, account_id, title, updated_at, messages_json)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    title = excluded.title,
                    updated_at = excluded.updated_at,
                    messages_json = excluded.messages_json
                WHERE conversation.account_id = excluded.account_id
                    AND excluded.updated_at >= conversation.updated_at
                """,
                (conversation_id, account_id, title.strip(), updated_at, messages_json),
            )

    def list_conversations(self, account_id: int = 1) -> list[dict[str, Any]]:
        if not isinstance(account_id, int) or isinstance(account_id, bool) or account_id < 1:
            raise AccountError("Account ID is invalid.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, title, updated_at, messages_json
                FROM conversation
                WHERE account_id = ?
                ORDER BY updated_at DESC
                """,
                (account_id,),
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

    def delete_conversation(self, conversation_id: str, account_id: int = 1) -> None:
        if not isinstance(account_id, int) or isinstance(account_id, bool) or account_id < 1:
            raise AccountError("Account ID is invalid.")
        try:
            normalized_id = str(uuid.UUID(conversation_id))
        except (ValueError, TypeError, AttributeError) as error:
            raise AccountError("Conversation ID is invalid.") from error
        with self._connection() as connection:
            connection.execute(
                "DELETE FROM conversation WHERE id = ? AND account_id = ?",
                (normalized_id, account_id),
            )
