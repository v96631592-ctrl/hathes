"""Serve a local browser app for the Hathes RAG assistant."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import mimetypes
import os
import re
import tempfile
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit
from urllib.request import Request, urlopen

from account_store import (
    SESSION_COOKIE_NAME,
    SESSION_INACTIVITY_SECONDS,
    AccountError,
    AccountExistsError,
    AccountStore,
    InvalidCredentialsError,
)
from document_reader import (
    MAX_FILE_BYTES,
    SUPPORTED_EXTENSIONS,
    extract_document_text,
)
from model import BingRssSearch, LocalKnowledgeBase, OllamaAnswerer


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
DICTIONARY_API = "https://api.dictionaryapi.dev/api/v2/entries/en"
MAX_REQUEST_BYTES = 12 * 1024 * 1024
MAX_MESSAGE_LENGTH = 2_000
MAX_UPLOAD_FILES = 5
MAX_UPLOAD_BATCH_BYTES = 8 * 1024 * 1024
WORD_PATTERN = re.compile(r"[A-Za-z]+")


def encode_word(word: str) -> tuple[str, str]:
    letters = word.lower()
    values = [str(ord(letter) - ord("a") + 1) for letter in letters]
    return "".join(values), " · ".join(
        f"{letter}={value}" for letter, value in zip(letters, values)
    )


def answer_identity_question(question: str, ollama_model: str) -> str | None:
    normalized = " ".join(
        re.findall(r"[a-z0-9]+", question.casefold().replace("'", ""))
    )
    creator_patterns = (
        r"\bwho (?:is|are) (?:your|the) (?:creator|creators|developer|developers|maker|makers)\b",
        r"\bwho (?:created|made|built|developed) (?:you|hathes|this chatbot|this assistant)\b",
        r"\bwho is behind (?:you|hathes|this chatbot|this assistant)\b",
    )
    if any(re.search(pattern, normalized) for pattern in creator_patterns):
        return "I’m Hathes, an AI chatbot created by v96631592-ctrl on GitHub."

    name_questions = {
        "what is your name",
        "whats your name",
        "what should i call you",
        "what are you called",
        "who are you",
        "identify yourself",
    }
    if normalized in name_questions:
        return "My name is Hathes. I’m an AI chatbot created by v96631592-ctrl on GitHub."

    model_questions = {
        "what model are you",
        "what model do you use",
        "which model are you",
        "which model do you use",
        "what ai model are you",
        "what is your model",
        "what model powers you",
        "which model powers you",
        "are you qwen",
    }
    if normalized in model_questions:
        return (
            "I’m Hathes, an AI chatbot created by v96631592-ctrl on GitHub. "
            f"I run locally using the {ollama_model} model through Ollama."
        )
    return None


def lookup_word(word: str) -> dict[str, Any]:
    request = Request(
        f"{DICTIONARY_API}/{quote(word.lower(), safe='')}",
        headers={"User-Agent": "Hathes local assistant/1.0"},
    )
    try:
        with urlopen(request, timeout=15) as response:
            payload = json.loads(response.read())
    except HTTPError as error:
        if error.code == 404:
            return {"found": False}
        raise RuntimeError(
            f"The dictionary service returned HTTP {error.code}."
        ) from error
    except (URLError, TimeoutError) as error:
        raise RuntimeError(
            "The online dictionary is not responding. Check your internet "
            "connection and try again."
        ) from error
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise RuntimeError("The dictionary service returned invalid data.") from error

    if not isinstance(payload, list):
        raise RuntimeError("The dictionary service returned an unexpected response.")

    definitions: list[str] = []
    source_urls: list[str] = []
    license_name = "CC BY-SA"
    for entry in payload:
        if not isinstance(entry, dict):
            continue
        meanings = entry.get("meanings", [])
        if isinstance(meanings, list):
            for meaning in meanings:
                if not isinstance(meaning, dict):
                    continue
                part_of_speech = meaning.get("partOfSpeech", "")
                items = meaning.get("definitions", [])
                if not isinstance(items, list):
                    continue
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    definition = item.get("definition")
                    if isinstance(definition, str) and definition.strip():
                        prefix = (
                            f"({part_of_speech}) "
                            if isinstance(part_of_speech, str) and part_of_speech
                            else ""
                        )
                        definitions.append(f"{prefix}{definition.strip()}")
                        if len(definitions) == 5:
                            break
                if len(definitions) == 5:
                    break

        entry_sources = entry.get("sourceUrls", [])
        if isinstance(entry_sources, list):
            for source_url in entry_sources:
                if not isinstance(source_url, str):
                    continue
                parsed_url = urlsplit(source_url)
                if (
                    parsed_url.scheme == "https"
                    and parsed_url.hostname == "en.wiktionary.org"
                ):
                    source_urls.append(source_url)

        license_data = entry.get("license")
        if isinstance(license_data, dict):
            name = license_data.get("name")
            if isinstance(name, str) and name.strip():
                license_name = name.strip()
        if len(definitions) == 5:
            break

    if not definitions:
        return {"found": False}

    answer = f"{word.capitalize()}\n\n" + "\n".join(
        f"{index}. {definition}"
        for index, definition in enumerate(definitions, 1)
    )
    sources = [
        {
            "label": f"Wiktionary ({license_name})",
            "kind": "dictionary",
            "url": source_urls[0] if source_urls else "https://en.wiktionary.org/",
        },
        {
            "label": "Free Dictionary API",
            "kind": "dictionary",
            "url": "https://dictionaryapi.dev/",
        },
    ]
    return {"found": True, "answer": answer, "sources": sources}


class ChatService:
    def __init__(
        self,
        knowledge_dir: Path,
        top_k: int,
        ollama_model: str,
        ollama_url: str,
        database_path: Path | None = None,
    ) -> None:
        self.knowledge_dir = knowledge_dir
        self.knowledge_dir.mkdir(parents=True, exist_ok=True)
        self.account_store = AccountStore(
            database_path or self.knowledge_dir / ".hathes.sqlite3"
        )
        self.knowledge_base = LocalKnowledgeBase(knowledge_dir)
        self._knowledge_signature = self._get_knowledge_signature()
        self.top_k = top_k
        self.answerer = OllamaAnswerer(
            model=ollama_model,
            base_url=ollama_url,
            api_key=os.environ.get("OLLAMA_API_KEY"),
        )
        self.web_searcher = BingRssSearch()

    def _get_knowledge_signature(self) -> tuple[tuple[str, int, int], ...]:
        files = []
        for path in sorted(self.knowledge_dir.rglob("*")):
            if (
                path.is_symlink()
                or not path.is_file()
                or path.suffix.casefold() not in SUPPORTED_EXTENSIONS
            ):
                continue
            stat = path.stat()
            files.append(
                (path.relative_to(self.knowledge_dir).as_posix(), stat.st_mtime_ns, stat.st_size)
            )
        return tuple(files)

    def refresh_knowledge_base(self) -> None:
        signature = self._get_knowledge_signature()
        if signature != self._knowledge_signature:
            self.knowledge_base = LocalKnowledgeBase(self.knowledge_dir)
            self._knowledge_signature = signature

    @staticmethod
    def _uploaded_filename(value: Any) -> str:
        if not isinstance(value, str) or not value.strip() or len(value) > 255:
            raise ValueError("Each uploaded file needs a valid filename.")
        name = value.replace("\\", "/").rsplit("/", 1)[-1]
        name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(" .")
        if not name or name.startswith("."):
            raise ValueError("Uploaded filenames must have a normal file name.")
        if Path(name).suffix.casefold() not in SUPPORTED_EXTENSIONS:
            supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
            raise ValueError(f"{name} has an unsupported file type. Supported: {supported}.")
        return name

    def list_uploaded_files(self) -> list[str]:
        uploads_dir = self.knowledge_dir / "uploads"
        if not uploads_dir.is_dir() or uploads_dir.is_symlink():
            return []
        return sorted(
            path.name
            for path in uploads_dir.iterdir()
            if path.is_file()
            and not path.is_symlink()
            and path.suffix.casefold() in SUPPORTED_EXTENSIONS
        )

    def add_uploaded_files(self, files: Any) -> list[str]:
        if not isinstance(files, list) or not files:
            raise ValueError("Select at least one file to upload.")
        if len(files) > MAX_UPLOAD_FILES:
            raise ValueError(f"Upload no more than {MAX_UPLOAD_FILES} files at a time.")

        decoded_files: list[tuple[str, bytes]] = []
        filenames: set[str] = set()
        total_size = 0
        for item in files:
            if not isinstance(item, dict):
                raise ValueError("Each uploaded file must include a name and content.")
            name = self._uploaded_filename(item.get("name"))
            if name in filenames:
                raise ValueError(f"{name} was selected more than once.")
            filenames.add(name)
            encoded = item.get("content")
            if not isinstance(encoded, str):
                raise ValueError(f"{name} is missing its file content.")
            try:
                content = base64.b64decode(encoded, validate=True)
            except (binascii.Error, ValueError) as error:
                raise ValueError(f"{name} has invalid encoded file content.") from error
            if not content:
                raise ValueError(f"{name} is empty.")
            if len(content) > MAX_FILE_BYTES:
                raise ValueError(
                    f"{name} is larger than the {MAX_FILE_BYTES // (1024 * 1024)} MB limit."
                )
            total_size += len(content)
            if total_size > MAX_UPLOAD_BATCH_BYTES:
                raise ValueError(
                    f"Uploads must total no more than "
                    f"{MAX_UPLOAD_BATCH_BYTES // (1024 * 1024)} MB."
                )
            extract_document_text(name, content)
            decoded_files.append((name, content))

        uploads_dir = self.knowledge_dir / "uploads"
        if uploads_dir.is_symlink():
            raise RuntimeError("The uploads folder cannot be a symbolic link.")
        uploads_dir.mkdir(parents=True, exist_ok=True)
        if not uploads_dir.resolve().is_relative_to(self.knowledge_dir.resolve()):
            raise RuntimeError("The uploads folder must stay inside the knowledge folder.")

        saved_names: list[str] = []
        for name, content in decoded_files:
            destination = uploads_dir / name
            temporary_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(
                    mode="wb",
                    dir=uploads_dir,
                    prefix=".upload-",
                    suffix=".tmp",
                    delete=False,
                ) as temporary_file:
                    temporary_path = Path(temporary_file.name)
                    temporary_file.write(content)
                temporary_path.replace(destination)
            except OSError as error:
                if temporary_path is not None:
                    temporary_path.unlink(missing_ok=True)
                raise RuntimeError(f"Could not save {name}: {error}") from error
            saved_names.append(name)

        self.refresh_knowledge_base()
        return saved_names

    def answer(self, request_data: dict[str, Any]) -> dict[str, Any]:
        message = request_data.get("message")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Enter a question before sending.")
        if len(message) > MAX_MESSAGE_LENGTH:
            raise ValueError(f"Questions must be {MAX_MESSAGE_LENGTH} characters or fewer.")

        history_data = request_data.get("history", [])
        if not isinstance(history_data, list):
            raise ValueError("Chat history must be a list.")
        history: list[dict[str, str]] = []
        for item in history_data[-8:]:
            if (
                not isinstance(item, dict)
                or item.get("role") not in {"user", "assistant"}
                or not isinstance(item.get("content"), str)
            ):
                raise ValueError("Chat history contains an invalid message.")
            history.append({"role": item["role"], "content": item["content"][:MAX_MESSAGE_LENGTH]})

        use_web = request_data.get("web_search", False)
        if not isinstance(use_web, bool):
            raise ValueError("Web search setting must be true or false.")

        identity_answer = answer_identity_question(
            message,
            self.answerer.model,
        )
        if identity_answer is not None:
            return {
                "answer": identity_answer,
                "sources": [],
                "warning": None,
                "general": True,
                "word_code": None,
                "word_breakdown": None,
            }

        if WORD_PATTERN.fullmatch(message):
            if len(message) > 64:
                raise ValueError("Single-word lookups must be 64 letters or fewer.")
            self.refresh_knowledge_base()
            uploaded_passages = self.knowledge_base.search(
                message,
                top_k=self.top_k,
            )
            if not any(
                passage.source.startswith("uploads/")
                for passage in uploaded_passages
            ):
                word_code, breakdown = encode_word(message)
                entry = lookup_word(message)
                if not entry["found"]:
                    return {
                        "answer": (
                            f"I couldn't find a dictionary definition for “{message}”."
                        ),
                        "sources": [],
                        "warning": None,
                        "general": True,
                        "word_code": word_code,
                        "word_breakdown": breakdown,
                    }
                return {
                    "answer": entry["answer"],
                    "sources": entry["sources"],
                    "warning": None,
                    "general": False,
                    "word_code": word_code,
                    "word_breakdown": breakdown,
                }

        self.refresh_knowledge_base()
        passages = self.knowledge_base.search(message, top_k=self.top_k)
        web_results = []
        warning = None
        if use_web:
            try:
                web_results = self.web_searcher.search(message, top_k=self.top_k)
            except RuntimeError as error:
                warning = f"Web search is unavailable: {error}"

        answer, sources = self.answerer.answer(
            message,
            passages,
            web_results,
            history,
        )
        web_urls = {
            f"{result.title} — {result.url}": result.url for result in web_results
        }
        source_items = [
            {
                "label": source,
                "kind": "web" if source in web_urls else "file",
                "url": web_urls.get(source),
            }
            for source in sources
        ]
        return {
            "answer": answer,
            "sources": source_items,
            "warning": warning,
            "general": not source_items,
            "word_code": None,
            "word_breakdown": None,
        }


def make_handler(service: ChatService) -> type[BaseHTTPRequestHandler]:
    class AppHandler(BaseHTTPRequestHandler):
        server_version = "HathesApp/1.0"

        def _session_token(self) -> str | None:
            cookie = SimpleCookie()
            try:
                cookie.load(self.headers.get("Cookie", ""))
            except CookieError:
                return None
            morsel = cookie.get(SESSION_COOKIE_NAME)
            return morsel.value if morsel else None

        def _session_cookie(self, token: str, *, clear: bool = False) -> str:
            max_age = 0 if clear else SESSION_INACTIVITY_SECONDS
            cookie = (
                f"{SESSION_COOKIE_NAME}={token}; Path=/; HttpOnly; "
                f"SameSite=Strict; Max-Age={max_age}"
            )
            forwarded_protocol = self.headers.get("X-Forwarded-Proto", "")
            if forwarded_protocol.split(",", 1)[0].strip().casefold() == "https":
                cookie += "; Secure"
            return cookie

        def _send_json(
            self,
            status: int,
            payload: dict[str, Any],
            *,
            set_cookie: str | None = None,
        ) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            cookie = set_cookie or getattr(self, "_renewed_session_cookie", None)
            if cookie:
                self.send_header("Set-Cookie", cookie)
            self.end_headers()
            self.wfile.write(body)

        def _require_authentication(self) -> bool:
            token = self._session_token()
            username = service.account_store.authenticate(token)
            if username is None:
                self._send_json(401, {"error": "Sign in to continue."})
                return False
            assert token is not None
            self._renewed_session_cookie = self._session_cookie(
                token
            )
            return True

        def _read_json_request(self) -> dict[str, Any] | None:
            if self.headers.get_content_type() != "application/json":
                self._send_json(415, {"error": "Send the request as JSON."})
                return None
            try:
                request_length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": "Invalid request length."})
                return None
            if request_length < 1 or request_length > MAX_REQUEST_BYTES:
                self._send_json(413, {"error": "Request is empty or too large."})
                return None
            try:
                request_data = json.loads(self.rfile.read(request_length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send_json(400, {"error": "Request body must be valid JSON."})
                return None
            if not isinstance(request_data, dict):
                self._send_json(400, {"error": "Request body must be a JSON object."})
                return None
            return request_data

        def do_GET(self) -> None:
            if self.path == "/api/health":
                self._send_json(200, {"ok": True})
                return
            if self.path == "/api/auth/status":
                token = self._session_token()
                username = service.account_store.authenticate(token)
                response = {
                    "authenticated": username is not None,
                    "setup_required": not service.account_store.has_account(),
                    "username": username,
                }
                cookie = None
                if username is not None and token is not None:
                    cookie = self._session_cookie(token)
                elif token is not None:
                    cookie = self._session_cookie("", clear=True)
                self._send_json(200, response, set_cookie=cookie)
                return
            if self.path == "/api/chats":
                if not self._require_authentication():
                    return
                self._send_json(
                    200,
                    {"conversations": service.account_store.list_conversations()},
                )
                return
            if self.path == "/api/files":
                if not self._require_authentication():
                    return
                self._send_json(200, {"files": service.list_uploaded_files()})
                return

            relative_path = "index.html" if self.path == "/" else self.path.lstrip("/")
            requested_path = (WEB_DIR / relative_path).resolve()
            if not requested_path.is_relative_to(WEB_DIR.resolve()) or not requested_path.is_file():
                self.send_error(404)
                return
            body = requested_path.read_bytes()
            content_type = mimetypes.guess_type(requested_path.name)[0] or "application/octet-stream"
            self.send_response(200)
            self.send_header("Content-Type", f"{content_type}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; "
                "img-src 'self' data:; connect-src 'self'; base-uri 'none'; "
                "frame-ancestors 'none'",
            )
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            public_paths = {"/api/auth/signup", "/api/auth/login"}
            protected_paths = {"/api/auth/logout", "/api/chat", "/api/chats", "/api/files"}
            if self.path not in public_paths | protected_paths:
                self._send_json(404, {"error": "Not found."})
                return
            if self.path in protected_paths and not self._require_authentication():
                return
            request_data = self._read_json_request()
            if request_data is None:
                return
            try:
                if self.path == "/api/auth/signup":
                    username, token = service.account_store.create_account(
                        request_data.get("username"),
                        request_data.get("password"),
                    )
                    self._send_json(
                        201,
                        {"username": username},
                        set_cookie=self._session_cookie(token),
                    )
                    return
                if self.path == "/api/auth/login":
                    username, token = service.account_store.login(
                        request_data.get("username"),
                        request_data.get("password"),
                    )
                    self._send_json(
                        200,
                        {"username": username},
                        set_cookie=self._session_cookie(token),
                    )
                    return
                if self.path == "/api/auth/logout":
                    service.account_store.logout(self._session_token())
                    self._send_json(
                        200,
                        {"ok": True},
                        set_cookie=self._session_cookie("", clear=True),
                    )
                    return
                if self.path == "/api/chats":
                    service.account_store.save_conversation(
                        request_data.get("conversation")
                    )
                    response = {"ok": True}
                elif self.path == "/api/files":
                    service.add_uploaded_files(request_data.get("files"))
                    response = {"files": service.list_uploaded_files()}
                else:
                    response = service.answer(request_data)
            except AccountExistsError as error:
                self._send_json(409, {"error": str(error)})
                return
            except InvalidCredentialsError as error:
                self._send_json(401, {"error": str(error)})
                return
            except (AccountError, ValueError) as error:
                self._send_json(400, {"error": str(error)})
                return
            except (RuntimeError, URLError) as error:
                self._send_json(503, {"error": str(error)})
                return
            self._send_json(201 if self.path == "/api/files" else 200, response)

        def do_DELETE(self) -> None:
            if not self.path.startswith("/api/chats/"):
                self._send_json(404, {"error": "Not found."})
                return
            if not self._require_authentication():
                return
            conversation_id = self.path.removeprefix("/api/chats/")
            try:
                service.account_store.delete_conversation(conversation_id)
            except AccountError as error:
                self._send_json(400, {"error": str(error)})
                return
            self._send_json(200, {"ok": True})

        def log_message(self, format: str, *args: object) -> None:
            print(f"[hathes] {self.address_string()} - {format % args}")

    return AppHandler


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the local Hathes chat app.")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    parser.add_argument(
        "--knowledge-dir",
        type=Path,
        default=Path(os.environ.get("KNOWLEDGE_DIR", ROOT / "knowledge")),
    )
    parser.add_argument(
        "--database",
        type=Path,
        default=Path(os.environ["HATHES_DATABASE"])
        if os.environ.get("HATHES_DATABASE")
        else None,
        help="SQLite account/chat database (defaults to .hathes.sqlite3 in the knowledge folder).",
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument(
        "--ollama-model",
        default=os.environ.get("OLLAMA_MODEL", "qwen2.5:0.5b"),
    )
    parser.add_argument(
        "--ollama-url",
        default=os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434"),
    )
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be at least 1")
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")

    service = ChatService(
        knowledge_dir=args.knowledge_dir,
        top_k=args.top_k,
        ollama_model=args.ollama_model,
        ollama_url=args.ollama_url,
        database_path=args.database,
    )
    server = ThreadingHTTPServer((args.host, args.port), make_handler(service))
    print(f"Hathes is ready at http://{args.host}:{args.port}")
    print("Press Ctrl+C to stop the app.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Hathes.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
