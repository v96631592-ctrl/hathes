"""Serve a local browser app for the Hathes RAG assistant."""

from __future__ import annotations

import argparse
import base64
import binascii
import json
import mimetypes
import os
import re
import secrets
import tempfile
import xml.etree.ElementTree as ElementTree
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
    InvalidInvitationError,
    InvalidCredentialsError,
)
from document_reader import (
    MAX_FILE_BYTES,
    SUPPORTED_EXTENSIONS,
    extract_document_text,
)
from model import BingRssSearch, LocalKnowledgeBase, OllamaAnswerer, RetrievedPassage


ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"
DICTIONARY_API = "https://api.dictionaryapi.dev/api/v2/entries/en"
MAX_REQUEST_BYTES = 12 * 1024 * 1024
MAX_MESSAGE_LENGTH = 2_000
MAX_UPLOAD_FILES = 5
MAX_UPLOAD_BATCH_BYTES = 8 * 1024 * 1024
VISITOR_COOKIE_NAME = "hathes_visitor"
WORD_PATTERN = re.compile(r"[A-Za-z]+")
CODE_ACTION_PATTERN = re.compile(
    r"\b(?:make|create|build|write|generate|implement|develop|code|program)\b",
    re.IGNORECASE,
)
CODE_TARGET_PATTERN = re.compile(
    r"\b(?:code|program|script|app|application|api|website|webpage|game|bot|"
    r"function|class|component|tool|service)\b",
    re.IGNORECASE,
)
PING_PONG_PATTERN = re.compile(
    r"\b(?:ping[\s-]?pong|pong|table[\s-]+tennis)\b",
    re.IGNORECASE,
)
IMAGE_REQUEST_PATTERN = re.compile(
    r"^\s*(?:please\s+)?(?:(?:can|could)\s+you\s+)?"
    r"(?:i want you to\s+)?(?:create|generate|make|draw|paint|illustrate)\s+"
    r"(?:me\s+)?(?:(?:an?|some)\s+)?"
    r"(?:[\w-]+\s+){0,3}"
    r"(?:image|picture|illustration|drawing|artwork|logo|photo|poster|wallpaper|graphic)\b",
    re.IGNORECASE,
)
IMAGE_ACTION_PREFIX_PATTERN = re.compile(
    r"^\s*(?:please\s+)?(?:(?:can|could)\s+you\s+)?"
    r"(?:i want you to\s+)?(?:create|generate|make|draw|paint|illustrate)\s+"
    r"(?:me\s+)?",
    re.IGNORECASE,
)
SVG_NAMESPACE = "http://www.w3.org/2000/svg"
SVG_ALLOWED_ELEMENTS = {
    "svg",
    "g",
    "defs",
    "linearGradient",
    "radialGradient",
    "stop",
    "rect",
    "circle",
    "ellipse",
    "line",
    "polyline",
    "polygon",
    "path",
    "text",
    "tspan",
    "clipPath",
}
SVG_ALLOWED_ATTRIBUTES = {
    "id",
    "x",
    "y",
    "x1",
    "y1",
    "x2",
    "y2",
    "cx",
    "cy",
    "r",
    "rx",
    "ry",
    "width",
    "height",
    "viewBox",
    "preserveAspectRatio",
    "fill",
    "fill-opacity",
    "fill-rule",
    "stroke",
    "stroke-width",
    "stroke-opacity",
    "stroke-linecap",
    "stroke-linejoin",
    "stroke-dasharray",
    "opacity",
    "d",
    "points",
    "transform",
    "font-family",
    "font-size",
    "font-weight",
    "text-anchor",
    "dominant-baseline",
    "offset",
    "stop-color",
    "stop-opacity",
    "gradientUnits",
    "clip-path",
    "clip-rule",
}
SVG_STYLE_ATTRIBUTES = {
    "fill",
    "fill-opacity",
    "fill-rule",
    "stroke",
    "stroke-width",
    "stroke-opacity",
    "stroke-linecap",
    "stroke-linejoin",
    "font-family",
    "font-size",
    "font-weight",
    "stop-color",
    "stop-opacity",
}
SVG_SAFE_VALUE_PATTERN = re.compile(r"^[A-Za-z0-9#(),.%+\-\s]+$")
SVG_SAFE_COLOR_PATTERN = re.compile(
    r"^(?:none|transparent|currentColor|#[0-9a-f]{3,8}|[a-z]{1,20}|"
    r"rgba?\([0-9.,%\s]+\)|url\(#[A-Za-z0-9_.-]+\))$",
    re.IGNORECASE,
)
SVG_SAFE_ID_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]{0,63}$")


def encode_word(word: str) -> tuple[str, str]:
    letters = word.lower()
    values = [str(ord(letter) - ord("a") + 1) for letter in letters]
    return "".join(values), " · ".join(
        f"{letter}={value}" for letter, value in zip(letters, values)
    )


def is_code_request(message: str) -> bool:
    return bool(
        CODE_ACTION_PATTERN.search(message)
        and CODE_TARGET_PATTERN.search(message)
    )


def is_image_request(message: str) -> bool:
    return bool(IMAGE_REQUEST_PATTERN.search(message))


def describe_image_request(message: str) -> str:
    description = IMAGE_ACTION_PREFIX_PATTERN.sub("", message, count=1).strip()
    description = re.sub(r"^(?:an?|some)\s+", "", description, flags=re.IGNORECASE)
    description = re.sub(
        r"^(?:image|picture|illustration|drawing|artwork|logo|photo|poster|wallpaper|graphic)\s+",
        "",
        description,
        flags=re.IGNORECASE,
    )
    description = re.sub(r"^(?:of|showing|depicting)\s+", "", description, flags=re.IGNORECASE)
    description = re.sub(r"\bplease\b[.!?]*$", "", description, flags=re.IGNORECASE).strip()
    return description or "a colorful abstract illustration with layered shapes"


def sanitize_generated_svg(generated: str) -> str:
    if not isinstance(generated, str) or len(generated) > 60_000:
        raise RuntimeError("The generated image was too large or invalid.")
    if "<!DOCTYPE" in generated.upper() or "<!ENTITY" in generated.upper():
        raise RuntimeError("The generated image was invalid. Please try again.")
    match = re.search(
        r"<svg\b[^>]*?(?:/>|>[\s\S]*?</svg\s*>)",
        generated,
        re.IGNORECASE,
    )
    if match is None:
        raise RuntimeError(
            "The model did not return an image. Try describing the image more simply."
        )
    try:
        root = ElementTree.fromstring(match.group(0))
    except ElementTree.ParseError as error:
        raise RuntimeError(
            "The generated image was invalid. Please try a different description."
        ) from error

    root_tag = root.tag
    if root_tag.startswith("{"):
        namespace, root_name = root_tag[1:].split("}", 1)
        if namespace != SVG_NAMESPACE:
            raise RuntimeError("The model returned an unsupported image format.")
    else:
        root_name = root_tag
    if root_name != "svg":
        raise RuntimeError("The model returned an unsupported image format.")

    node_count = 0

    def clean_children(parent: ElementTree.Element, depth: int) -> None:
        nonlocal node_count
        if depth > 32:
            parent.clear()
            return
        seen_children: set[str] = set()
        for child in list(parent):
            node_count += 1
            child_tag = child.tag
            namespace = ""
            if child_tag.startswith("{"):
                namespace, child_tag = child_tag[1:].split("}", 1)
            if (
                namespace not in {"", SVG_NAMESPACE}
                or child_tag not in SVG_ALLOWED_ELEMENTS
                or node_count > 1_000
            ):
                parent.remove(child)
                continue
            child.tag = child_tag
            clean_attributes(child)
            clean_children(child, depth + 1)
            signature = ElementTree.tostring(child, encoding="unicode")
            if signature in seen_children:
                parent.remove(child)
            else:
                seen_children.add(signature)

    def clean_attributes(element: ElementTree.Element) -> None:
        style = element.attrib.pop("style", "")
        for declaration in style.split(";"):
            if ":" not in declaration:
                continue
            name, value = declaration.split(":", 1)
            name = name.strip()
            value = value.strip()
            if name in SVG_STYLE_ATTRIBUTES and name not in element.attrib:
                element.set(name, value)
        for name, value in list(element.attrib.items()):
            if name not in SVG_ALLOWED_ATTRIBUTES or len(value) > 256:
                del element.attrib[name]
                continue
            if name in {"fill", "stroke", "stop-color"}:
                if not SVG_SAFE_COLOR_PATTERN.fullmatch(value):
                    del element.attrib[name]
            elif name == "id":
                if not SVG_SAFE_ID_PATTERN.fullmatch(value):
                    del element.attrib[name]
            elif name in {"stroke-linecap"}:
                if value not in {"butt", "round", "square"}:
                    del element.attrib[name]
            elif name in {"stroke-linejoin"}:
                if value not in {"miter", "round", "bevel"}:
                    del element.attrib[name]
            elif name in {"fill-rule", "clip-rule"}:
                if value not in {"nonzero", "evenodd"}:
                    del element.attrib[name]
            elif not SVG_SAFE_VALUE_PATTERN.fullmatch(value):
                del element.attrib[name]

    root.tag = "svg"
    clean_attributes(root)
    clean_children(root, 1)
    root.set("xmlns", SVG_NAMESPACE)
    root.set("width", "1024")
    root.set("height", "1024")
    root.set("viewBox", "0 0 1024 1024")
    ElementTree.register_namespace("", SVG_NAMESPACE)
    clean_svg = ElementTree.tostring(root, encoding="unicode")
    if len(clean_svg) > 60_000:
        raise RuntimeError("The generated image was too large or invalid.")
    return clean_svg


def fallback_svg_image(description: str) -> str:
    label = " ".join(
        "".join(character for character in description if ord(character) >= 32).split()
    )[:70]
    if not label:
        label = "A colorful abstract illustration"

    root = ElementTree.Element(
        "svg",
        {
            "xmlns": SVG_NAMESPACE,
            "width": "1024",
            "height": "1024",
            "viewBox": "0 0 1024 1024",
        },
    )
    defs = ElementTree.SubElement(root, "defs")
    gradient = ElementTree.SubElement(
        defs,
        "linearGradient",
        {"id": "background", "x1": "0%", "y1": "0%", "x2": "0%", "y2": "100%"},
    )
    ElementTree.SubElement(
        gradient,
        "stop",
        {"offset": "0%", "stop-color": "#34356F"},
    )
    ElementTree.SubElement(
        gradient,
        "stop",
        {"offset": "100%", "stop-color": "#F3A17F"},
    )
    ElementTree.SubElement(
        root,
        "rect",
        {"width": "1024", "height": "1024", "fill": "url(#background)"},
    )

    if re.search(r"\b(?:car|vehicle|race|driving|automobile)\b", description, re.I):
        ElementTree.SubElement(
            root,
            "circle",
            {"cx": "790", "cy": "225", "r": "90", "fill": "#FFD58A"},
        )
        ElementTree.SubElement(
            root,
            "path",
            {
                "d": "M0 650 L250 340 L430 650 Z",
                "fill": "#686A9B",
            },
        )
        ElementTree.SubElement(
            root,
            "path",
            {
                "d": "M300 650 L610 300 L920 650 Z",
                "fill": "#4E527F",
            },
        )
        if re.search(r"\b(?:top|overhead)\b", description, re.I):
            ElementTree.SubElement(
                root,
                "rect",
                {"x": "330", "width": "364", "height": "1024", "fill": "#303246"},
            )
            ElementTree.SubElement(
                root,
                "path",
                {
                    "d": "M512 680 L512 1024",
                    "stroke": "#F7D77E",
                    "stroke-width": "14",
                    "stroke-dasharray": "38 32",
                },
            )
            ElementTree.SubElement(
                root,
                "rect",
                {
                    "x": "408",
                    "y": "425",
                    "width": "208",
                    "height": "350",
                    "rx": "68",
                    "fill": "#F15D68",
                },
            )
            ElementTree.SubElement(
                root,
                "rect",
                {
                    "x": "438",
                    "y": "480",
                    "width": "148",
                    "height": "110",
                    "rx": "32",
                    "fill": "#B9E6F2",
                },
            )
            for wheel_y in ("475", "710"):
                ElementTree.SubElement(
                    root,
                    "rect",
                    {
                        "x": "380",
                        "y": wheel_y,
                        "width": "38",
                        "height": "86",
                        "rx": "12",
                        "fill": "#202237",
                    },
                )
                ElementTree.SubElement(
                    root,
                    "rect",
                    {
                        "x": "606",
                        "y": wheel_y,
                        "width": "38",
                        "height": "86",
                        "rx": "12",
                        "fill": "#202237",
                    },
                )
        else:
            ElementTree.SubElement(
                root,
                "path",
                {
                    "d": "M0 730 L1024 730 L800 1024 L224 1024 Z",
                    "fill": "#303246",
                },
            )
            ElementTree.SubElement(
                root,
                "path",
                {
                    "d": "M512 760 L512 1024",
                    "stroke": "#F7D77E",
                    "stroke-width": "14",
                    "stroke-dasharray": "38 32",
                },
            )
            ElementTree.SubElement(
                root,
                "path",
                {
                    "d": "M300 675 L360 565 L640 565 L730 675 L760 735 L275 735 Z",
                    "fill": "#F15D68",
                },
            )
            ElementTree.SubElement(
                root,
                "path",
                {
                    "d": "M382 570 L425 500 L570 500 L635 570 Z",
                    "fill": "#B9E6F2",
                },
            )
            for wheel_x in ("385", "655"):
                ElementTree.SubElement(
                    root,
                    "circle",
                    {"cx": wheel_x, "cy": "720", "r": "43", "fill": "#202237"},
                )
                ElementTree.SubElement(
                    root,
                    "circle",
                    {"cx": wheel_x, "cy": "720", "r": "19", "fill": "#DDE1EC"},
                )
    else:
        ElementTree.SubElement(
            root,
            "circle",
            {"cx": "512", "cy": "420", "r": "200", "fill": "#A99CF7"},
        )
        ElementTree.SubElement(
            root,
            "path",
            {
                "d": "M180 680 Q350 470 512 680 T844 680 V850 H180 Z",
                "fill": "#83DDB7",
            },
        )
        ElementTree.SubElement(
            root,
            "circle",
            {"cx": "300", "cy": "300", "r": "30", "fill": "#FFD58A"},
        )
        ElementTree.SubElement(
            root,
            "circle",
            {"cx": "760", "cy": "470", "r": "22", "fill": "#F6C8A8"},
        )

    caption = ElementTree.SubElement(
        root,
        "text",
        {
            "x": "512",
            "y": "930",
            "fill": "#FFFFFF",
            "font-family": "Arial, sans-serif",
            "font-size": "30",
            "text-anchor": "middle",
        },
    )
    caption.text = label
    return ElementTree.tostring(root, encoding="unicode")


def generate_svg_image(answerer: OllamaAnswerer, prompt: str) -> str:
    description = describe_image_request(prompt)[:500]
    image_request = f"Image description: {description}"
    generated, _ = answerer.answer(
        image_request,
        [],
        [],
        [],
        mode="image",
    )
    try:
        return sanitize_generated_svg(generated)
    except RuntimeError:
        retry_request = (
            f"Draw a simple picture of {description}. Return a short, complete "
            "SVG with a background and a few clear shapes."
        )
        generated, _ = answerer.answer(
            retry_request,
            [],
            [],
            [],
            mode="image",
        )
        try:
            return sanitize_generated_svg(generated)
        except RuntimeError:
            return sanitize_generated_svg(fallback_svg_image(description))


def ping_pong_game_answer() -> str:
    try:
        game_source = (WEB_DIR / "ping-pong.html").read_text(encoding="utf-8").strip()
    except OSError as error:
        raise RuntimeError("The built-in Ping Pong game is unavailable.") from error
    return (
        "Here is a playable, self-contained Ping Pong game. Copy the HTML into "
        "`ping-pong.html` and open it in a browser.\n\n"
        f"```html ping-pong.html\n{game_source}\n```"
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
        self.account_data_dir = self.knowledge_dir.parent / f".{self.knowledge_dir.name}-accounts"
        if self.account_store.has_account():
            self._move_legacy_uploads(1)
        self.knowledge_base = LocalKnowledgeBase(knowledge_dir)
        self._knowledge_signature = self._get_knowledge_signature()
        self._account_knowledge_bases: dict[
            int, tuple[tuple[tuple[str, int, int], ...], LocalKnowledgeBase]
        ] = {}
        self.top_k = top_k
        self.answerer = OllamaAnswerer(
            model=ollama_model,
            base_url=ollama_url,
            api_key=os.environ.get("OLLAMA_API_KEY"),
        )
        self.web_searcher = BingRssSearch()

    @staticmethod
    def _directory_signature(directory: Path) -> tuple[tuple[str, int, int], ...]:
        files = []
        for path in sorted(directory.rglob("*")):
            if (
                path.is_symlink()
                or not path.is_file()
                or path.suffix.casefold() not in SUPPORTED_EXTENSIONS
            ):
                continue
            stat = path.stat()
            files.append(
                (path.relative_to(directory).as_posix(), stat.st_mtime_ns, stat.st_size)
            )
        return tuple(files)

    def _get_knowledge_signature(self) -> tuple[tuple[str, int, int], ...]:
        return self._directory_signature(self.knowledge_dir)

    def _account_knowledge_directory(self, account_id: int) -> Path:
        if account_id < 1:
            raise ValueError("Account ID is invalid.")
        if self.account_data_dir.is_symlink():
            raise RuntimeError("The account data folder cannot be a symbolic link.")
        self.account_data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.account_data_dir.chmod(0o700)
        directory = self.account_data_dir / str(account_id)
        if directory.is_symlink():
            raise RuntimeError("An account data folder cannot be a symbolic link.")
        directory.mkdir(parents=True, exist_ok=True, mode=0o700)
        directory.chmod(0o700)
        if not directory.resolve().is_relative_to(self.account_data_dir.resolve()):
            raise RuntimeError("Account data must stay inside the account data folder.")
        return directory

    def _move_legacy_uploads(self, account_id: int) -> bool:
        if account_id != 1:
            return False
        legacy_uploads = self.knowledge_dir / "uploads"
        if legacy_uploads.is_symlink():
            raise RuntimeError("The legacy uploads folder cannot be a symbolic link.")
        if not legacy_uploads.is_dir():
            return False
        account_directory = self._account_knowledge_directory(account_id)
        account_uploads = account_directory / "uploads"
        if account_uploads.exists() or account_uploads.is_symlink():
            raise RuntimeError(
                "Could not move legacy uploads because the account uploads folder already exists."
            )
        legacy_uploads.replace(account_uploads)
        return True

    def migrate_legacy_uploads(self, account_id: int) -> None:
        if self._move_legacy_uploads(account_id):
            self.refresh_knowledge_base()
            self._refresh_account_knowledge_base(account_id)

    def refresh_knowledge_base(self) -> None:
        signature = self._get_knowledge_signature()
        if signature != self._knowledge_signature:
            self.knowledge_base = LocalKnowledgeBase(self.knowledge_dir)
            self._knowledge_signature = signature

    def _refresh_account_knowledge_base(self, account_id: int) -> LocalKnowledgeBase:
        directory = self._account_knowledge_directory(account_id)
        signature = self._directory_signature(directory)
        cached = self._account_knowledge_bases.get(account_id)
        if cached is None or cached[0] != signature:
            cached = (signature, LocalKnowledgeBase(directory))
            self._account_knowledge_bases[account_id] = cached
        return cached[1]

    def _search_passages(
        self,
        message: str,
        account_id: int,
    ) -> list[RetrievedPassage]:
        self.refresh_knowledge_base()
        bases = (
            self.knowledge_base,
            self._refresh_account_knowledge_base(account_id),
        )
        passages = [
            passage
            for knowledge_base in bases
            for passage in knowledge_base.search(message, top_k=self.top_k)
        ]
        return sorted(passages, key=lambda passage: passage.score, reverse=True)[
            : self.top_k
        ]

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

    def list_uploaded_files(self, account_id: int = 1) -> list[str]:
        uploads_dir = self._account_knowledge_directory(account_id) / "uploads"
        if not uploads_dir.is_dir() or uploads_dir.is_symlink():
            return []
        return sorted(
            path.name
            for path in uploads_dir.iterdir()
            if path.is_file()
            and not path.is_symlink()
            and path.suffix.casefold() in SUPPORTED_EXTENSIONS
        )

    def add_uploaded_files(self, files: Any, account_id: int = 1) -> list[str]:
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

        account_knowledge_dir = self._account_knowledge_directory(account_id)
        uploads_dir = account_knowledge_dir / "uploads"
        if uploads_dir.is_symlink():
            raise RuntimeError("The uploads folder cannot be a symbolic link.")
        uploads_dir.mkdir(parents=True, exist_ok=True)
        if not uploads_dir.resolve().is_relative_to(account_knowledge_dir.resolve()):
            raise RuntimeError("The uploads folder must stay inside the account data folder.")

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

        self._refresh_account_knowledge_base(account_id)
        return saved_names

    def answer(
        self,
        request_data: dict[str, Any],
        account_id: int = 1,
    ) -> dict[str, Any]:
        message = request_data.get("message")
        if not isinstance(message, str) or not message.strip():
            raise ValueError("Enter a question before sending.")
        if len(message) > MAX_MESSAGE_LENGTH:
            raise ValueError(f"Questions must be {MAX_MESSAGE_LENGTH} characters or fewer.")
        requested_mode = request_data.get("mode", "chat")
        if not isinstance(requested_mode, str) or requested_mode not in {"chat", "code"}:
            raise ValueError("Answer mode must be 'chat' or 'code'.")
        mode = "code" if requested_mode == "code" or is_code_request(message) else "chat"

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
        if mode == "code":
            use_web = False

        if is_image_request(message):
            return {
                "answer": "Here is the image you requested.",
                "sources": [],
                "warning": None,
                "general": True,
                "word_code": None,
                "word_breakdown": None,
                "image_svg": generate_svg_image(self.answerer, message),
            }

        if mode == "code" and PING_PONG_PATTERN.search(message):
            return {
                "answer": ping_pong_game_answer(),
                "sources": [],
                "warning": None,
                "general": True,
                "word_code": None,
                "word_breakdown": None,
            }

        if mode == "chat":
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

        if mode == "chat" and WORD_PATTERN.fullmatch(message):
            if len(message) > 64:
                raise ValueError("Single-word lookups must be 64 letters or fewer.")
            uploaded_passages = self._refresh_account_knowledge_base(account_id).search(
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

        passages = self._search_passages(message, account_id)
        web_results = []
        warning = None
        if use_web:
            try:
                web_results = self.web_searcher.search(message, top_k=self.top_k)
            except RuntimeError as error:
                warning = f"Web search is unavailable: {error}"

        if mode == "code":
            answer, sources = self.answerer.answer(
                message,
                passages,
                web_results,
                history,
                mode=mode,
            )
        else:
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

        def _visitor_token(self) -> str | None:
            cookie = SimpleCookie()
            try:
                cookie.load(self.headers.get("Cookie", ""))
            except CookieError:
                return None
            morsel = cookie.get(VISITOR_COOKIE_NAME)
            if morsel is None or not re.fullmatch(r"[A-Za-z0-9_-]{20,128}", morsel.value):
                return None
            return morsel.value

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

        def _require_authentication(self) -> int | None:
            token = self._session_token()
            account = service.account_store.authenticate_account(token)
            if account is None:
                self._send_json(401, {"error": "Sign in to continue."})
                return None
            assert token is not None
            self._renewed_session_cookie = self._session_cookie(
                token
            )
            return account[0]

        def _require_admin(self) -> int | None:
            account_id = self._require_authentication()
            if account_id is None:
                return None
            if not service.account_store.is_admin(account_id):
                self._send_json(403, {"error": "Admin access is required."})
                return None
            return account_id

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
                account = service.account_store.authenticate_account(token)
                username = account[1] if account is not None else None
                response = {
                    "authenticated": username is not None,
                    "setup_required": not service.account_store.has_account(),
                    "username": username,
                    "is_admin": (
                        service.account_store.is_admin(account[0])
                        if account is not None
                        else False
                    ),
                }
                cookie = None
                if username is not None and token is not None:
                    cookie = self._session_cookie(token)
                elif token is not None:
                    cookie = self._session_cookie("", clear=True)
                self._send_json(200, response, set_cookie=cookie)
                return
            if self.path == "/api/admin/dashboard":
                account_id = self._require_admin()
                if account_id is None:
                    return
                self._send_json(
                    200,
                    service.account_store.admin_dashboard(account_id),
                )
                return
            if self.path == "/api/chats":
                account_id = self._require_authentication()
                if account_id is None:
                    return
                self._send_json(
                    200,
                    {
                        "conversations": service.account_store.list_conversations(
                            account_id
                        )
                    },
                )
                return
            if self.path == "/api/files":
                account_id = self._require_authentication()
                if account_id is None:
                    return
                self._send_json(
                    200,
                    {"files": service.list_uploaded_files(account_id)},
                )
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
            if self.path == "/":
                visitor_token = self._visitor_token()
                set_visitor_cookie = visitor_token is None
                visitor_token = visitor_token or secrets.token_urlsafe(32)
                service.account_store.record_page_view(visitor_token)
                if set_visitor_cookie:
                    cookie = (
                        f"{VISITOR_COOKIE_NAME}={visitor_token}; Path=/; HttpOnly; "
                        "SameSite=Lax; Max-Age=31536000"
                    )
                    forwarded_protocol = self.headers.get("X-Forwarded-Proto", "")
                    if forwarded_protocol.split(",", 1)[0].strip().casefold() == "https":
                        cookie += "; Secure"
                    self.send_header("Set-Cookie", cookie)
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            public_paths = {
                "/api/auth/signup",
                "/api/auth/login",
                "/api/auth/invitation",
            }
            protected_paths = {
                "/api/auth/logout",
                "/api/chat",
                "/api/chats",
                "/api/files",
                "/api/admin/invitations",
                "/api/admin/members/admin",
            }
            if self.path not in public_paths | protected_paths:
                self._send_json(404, {"error": "Not found."})
                return
            account_id = None
            if self.path in protected_paths:
                account_id = self._require_authentication()
                if account_id is None:
                    return
                if self.path.startswith("/api/admin/") and not service.account_store.is_admin(account_id):
                    self._send_json(403, {"error": "Admin access is required."})
                    return
            request_data = self._read_json_request()
            if request_data is None:
                return
            try:
                if self.path == "/api/auth/invitation":
                    self._send_json(
                        200,
                        {
                            "valid": service.account_store.is_invitation_valid(
                                request_data.get("email"),
                                request_data.get("invitation_code"),
                            )
                        },
                    )
                    return
                if self.path == "/api/auth/signup":
                    username, token, is_admin = service.account_store.register_invited_account(
                        request_data.get("username"),
                        request_data.get("email"),
                        request_data.get("password"),
                        request_data.get("invitation_code"),
                    )
                    account = service.account_store.authenticate_account(token)
                    if account is None:
                        raise RuntimeError("The new account session could not be created.")
                    service.migrate_legacy_uploads(account[0])
                    self._send_json(
                        201,
                        {"username": username, "is_admin": is_admin},
                        set_cookie=self._session_cookie(token),
                    )
                    return
                if self.path == "/api/auth/login":
                    username, token = service.account_store.login(
                        request_data.get("username"),
                        request_data.get("password"),
                    )
                    account = service.account_store.authenticate_account(token)
                    self._send_json(
                        200,
                        {
                            "username": username,
                            "is_admin": (
                                service.account_store.is_admin(account[0])
                                if account is not None
                                else False
                            ),
                        },
                        set_cookie=self._session_cookie(token),
                    )
                    return
                if self.path == "/api/admin/invitations":
                    assert account_id is not None
                    self._send_json(
                        201,
                        service.account_store.create_invitation(
                            account_id,
                            request_data.get("email"),
                        ),
                    )
                    return
                if self.path == "/api/admin/members/admin":
                    assert account_id is not None
                    service.account_store.grant_admin(
                        account_id,
                        request_data.get("account_id"),
                    )
                    response = {"ok": True}
                elif self.path == "/api/auth/logout":
                    service.account_store.logout(self._session_token())
                    self._send_json(
                        200,
                        {"ok": True},
                        set_cookie=self._session_cookie("", clear=True),
                    )
                    return
                elif self.path == "/api/chats":
                    assert account_id is not None
                    service.account_store.save_conversation(
                        request_data.get("conversation"),
                        account_id,
                    )
                    response = {"ok": True}
                elif self.path == "/api/files":
                    assert account_id is not None
                    service.add_uploaded_files(request_data.get("files"), account_id)
                    response = {"files": service.list_uploaded_files(account_id)}
                else:
                    assert account_id is not None
                    response = service.answer(request_data, account_id)
            except AccountExistsError as error:
                self._send_json(409, {"error": str(error)})
                return
            except InvalidCredentialsError as error:
                self._send_json(401, {"error": str(error)})
                return
            except InvalidInvitationError as error:
                self._send_json(403, {"error": str(error)})
                return
            except (AccountError, ValueError) as error:
                self._send_json(400, {"error": str(error)})
                return
            except (RuntimeError, URLError) as error:
                self._send_json(503, {"error": str(error)})
                return
            self._send_json(201 if self.path == "/api/files" else 200, response)

        def do_DELETE(self) -> None:
            if self.path == "/api/admin/invitations":
                account_id = self._require_admin()
                if account_id is None:
                    return
                request_data = self._read_json_request()
                if request_data is None:
                    return
                try:
                    service.account_store.remove_invitation(
                        account_id,
                        request_data.get("email"),
                    )
                except AccountError as error:
                    self._send_json(400, {"error": str(error)})
                    return
                self._send_json(200, {"ok": True})
                return
            if not self.path.startswith("/api/chats/"):
                self._send_json(404, {"error": "Not found."})
                return
            account_id = self._require_authentication()
            if account_id is None:
                return
            conversation_id = self.path.removeprefix("/api/chats/")
            try:
                service.account_store.delete_conversation(conversation_id, account_id)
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
