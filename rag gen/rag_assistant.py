"""
BUBU PIXBOT - a retrieval-augmented chat application built on Streamlit and Groq.

Setup
    pip install "streamlit>=1.40" groq pypdf python-docx

Run
    streamlit run rag_assistant.py

API key
    Paste it in the sidebar, or set the GROQ_API_KEY environment variable,
    or add GROQ_API_KEY to .streamlit/secrets.toml. The key is never written to disk by this app.

How it works
    1. Uploaded files are split into overlapping passages (page-aware for PDFs).
    2. Passages are indexed locally with BM25 keyword ranking. No embedding service is needed.
    3. Follow-up questions are rewritten into standalone search queries.
    4. The best passages are sent to a Groq model, which must cite them as [1], [2], ...
    5. Each answer carries its evidence: source cards with relevance bars and highlighted terms.
"""

from __future__ import annotations

import html
import importlib.util
import io
import math
import os
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import streamlit as st
from composer import chat_bar, library_upload, with_attachments
from pixel_theme import PALETTE, TYPING, apply_pixel_skin

# ----------------------------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------------------------

APP_NAME = "BUBU PIXBOT"
SUPPORTED_TYPES = ["pdf", "docx", "txt", "md", "csv", "tsv", "json", "log", "py", "js", "xml", "yaml", "yml"]
PREFERRED_MODELS = ("llama-3.3-70b-versatile", "openai/gpt-oss-120b", "llama-3.1-8b-instant")
FALLBACK_MODELS = ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"]
EXCLUDED_MODEL_PARTS = ("whisper", "guard", "tts", "orpheus", "embed", "playai", "safeguard")

CONTEXT_CHAR_BUDGET = 14000
PREVIEW_CHARS = 900
HISTORY_TURNS = 6
CURSOR = " \u258c"

ROLE_USER = '<span class="role-user"></span>'
ROLE_BOT = '<span class="role-bot"></span>'
AVATAR_USER = ":material/person:"
AVATAR_BOT = ":material/manage_search:"

SYSTEM_GROUNDED = (
    "You are a careful document analyst. Answer using only the numbered sources provided in the "
    "latest user message. Cite the sources that support each claim with bracketed numbers such as [1] "
    "or [2][3], placed directly after the claim. If the sources do not contain the answer, say so "
    "plainly and state what information is missing. Never invent facts, figures or quotations. "
    "Citation numbers refer only to the sources in the latest message, not to earlier turns. "
    "Write concisely: short paragraphs, or a list when the content is a list."
)

SYSTEM_FALLBACK = (
    "You are a careful document analyst. Prefer the numbered sources provided in the latest user "
    "message and cite them with bracketed numbers such as [1]. If the sources are insufficient, you "
    "may add general knowledge, but start that part with 'Outside the documents:' and do not cite it. "
    "Never invent facts, figures or quotations. Citation numbers refer only to the sources in the "
    "latest message. Write concisely."
)

SYSTEM_GENERAL = (
    "You are a helpful, precise assistant. Answer clearly and concisely. If you are unsure, say so."
)

STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being below
    between both but by can could did do does doing down during each few for from further had has have
    having he her here hers him his how i if in into is it its just me more most my no nor not now of
    off on once only or other our out over own same she should so some such than that the their them
    then there these they this those through to too under until up very was we were what when where
    which while who whom why will with would you your""".split()
)

OVERVIEW_RE = re.compile(
    r"\b(summari[sz]e|summary|overview|main points|key points|key takeaways|tl;?dr|outline|gist)\b",
    re.IGNORECASE,
)
CITE_RE = re.compile(r"\[(\d{1,2}(?:\s*,\s*\d{1,2})*)\]")
UNSAFE_TAG_RE = re.compile(r"<(/?)(script|iframe|style|object|embed|link|meta)", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+")
WORD_SPLIT_RE = re.compile(r"([A-Za-z0-9]+)")


# ----------------------------------------------------------------------------------------------
# Text processing: tokenising, chunking, ranking
# ----------------------------------------------------------------------------------------------

def stem(word: str) -> str:
    """Very light suffix stripping so that 'contracts' and 'contract' match."""
    if word.endswith("ss") or len(word) <= 3:
        return word
    for suffix in ("ingly", "edly", "ing", "ed", "ies", "es", "ly", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[:-3] + "y" if suffix == "ies" else word[: -len(suffix)]
    return word


def normalize_token(word: str) -> str | None:
    if len(word) < 2 or word in STOPWORDS:
        return None
    return stem(word)


def tokenize(text: str) -> list[str]:
    tokens = (normalize_token(w) for w in TOKEN_RE.findall(text.lower()))
    return [t for t in tokens if t]


def query_terms(query: str) -> set[str]:
    return set(tokenize(query))


def _wrap_words(text: str, size: int) -> list[str]:
    pieces, current, length = [], [], 0
    for word in text.split():
        if current and length + len(word) + 1 > size:
            pieces.append(" ".join(current))
            current, length = [], 0
        current.append(word)
        length += len(word) + 1
    if current:
        pieces.append(" ".join(current))
    return pieces


def _split_long_line(line: str, size: int) -> list[str]:
    parts: list[str] = []
    for sentence in re.split(r"(?<=[.!?])\s+", line):
        parts.extend([sentence] if len(sentence) <= size else _wrap_words(sentence, size))
    return parts


def _units(text: str, size: int) -> list[tuple[str, str]]:
    """Break text into (separator, unit) pairs, preserving paragraph and line structure."""
    units: list[tuple[str, str]] = []
    separator = ""
    for raw in text.replace("\r", "").split("\n"):
        line = raw.strip()
        if not line:
            separator = "\n\n"
            continue
        parts = [line] if len(line) <= size else _split_long_line(line, size)
        for index, part in enumerate(parts):
            units.append((separator if index == 0 else " ", part))
        separator = "\n"
    return units


def split_text(text: str, size: int, overlap: int) -> list[str]:
    """Greedy chunker that respects line and sentence boundaries and carries a word-aligned overlap."""
    overlap = max(0, min(overlap, size // 2))
    chunks: list[str] = []
    current = ""
    for separator, unit in _units(text, size):
        if current and len(current) + len(separator) + len(unit) > size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            if tail:
                cut = tail.find(" ")
                tail = tail[cut + 1:] if cut != -1 else ""
            current = f"{tail} {unit}".strip() if tail else unit
        else:
            current = f"{current}{separator}{unit}" if current else unit
    if current:
        chunks.append(current)
    return [c for c in chunks if len(c.strip()) >= 20]


@dataclass(frozen=True)
class Chunk:
    uid: int
    source: str
    page: int | None
    text: str


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rel: float | None  # None marks a passage sampled for an overview rather than ranked


class BM25Index:
    """Compact in-memory BM25 index with an inverted posting list."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        for position, chunk in enumerate(chunks):
            tokens = tokenize(chunk.text)
            self.lengths.append(len(tokens))
            for term, freq in Counter(tokens).items():
                self.postings[term].append((position, freq))
        self.size = len(chunks)
        self.avg_length = (sum(self.lengths) / self.size) if self.size else 0.0

    def search(self, query: str, k: int) -> list[Hit]:
        if not self.size or not self.avg_length:
            return []
        scores: dict[int, float] = defaultdict(float)
        for term in query_terms(query):
            postings = self.postings.get(term)
            if not postings:
                continue
            doc_freq = len(postings)
            idf = math.log(1 + (self.size - doc_freq + 0.5) / (doc_freq + 0.5))
            for position, freq in postings:
                norm = 1 - self.b + self.b * self.lengths[position] / self.avg_length
                scores[position] += idf * freq * (self.k1 + 1) / (freq + self.k1 * norm)
        if not scores:
            return []
        ranked = sorted(scores.items(), key=lambda item: -item[1])
        top = ranked[0][1]
        hits = [
            Hit(self.chunks[pos], score, score / top)
            for pos, score in ranked[:k]
            if score >= 0.2 * top
        ]
        return hits


@dataclass
class KnowledgeBase:
    index: BM25Index
    docs: list[dict] = field(default_factory=list)
    issues: list[tuple[str, str]] = field(default_factory=list)

    @property
    def chunk_count(self) -> int:
        return self.index.size


def sample_chunks(chunks: list[Chunk], count: int, exclude: set[int]) -> list[Chunk]:
    """Evenly spaced passages across the whole collection, used for overview style questions."""
    available = [c for c in chunks if c.uid not in exclude]
    if not available or count <= 0:
        return []
    if len(available) <= count:
        return available
    step = len(available) / count
    return [available[int(i * step + step / 2)] for i in range(count)]


def retrieve(kb: KnowledgeBase, search_query: str, original: str, k: int) -> list[Hit]:
    hits = kb.index.search(search_query, k)
    overview = bool(OVERVIEW_RE.search(original))
    if hits and not overview:
        return hits
    if overview:
        hits = hits[: max(1, k // 2)] if hits else []
    needed = k - len(hits)
    taken = {h.chunk.uid for h in hits}
    for chunk in sample_chunks(kb.index.chunks, needed, taken):
        hits.append(Hit(chunk, 0.0, None))
    return hits


# ----------------------------------------------------------------------------------------------
# File loading
# ----------------------------------------------------------------------------------------------

def extract_pages(name: str, data: bytes) -> tuple[list[tuple[int | None, str]], int | None, list[str]]:
    """Return (pages, page_count, warnings). Non-paged formats return a single page numbered None."""
    extension = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    warnings: list[str] = []

    if extension == "pdf":
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF support requires the pypdf package (pip install pypdf).") from exc
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                raise RuntimeError("The PDF is password protected.")
        pages: list[tuple[int | None, str]] = []
        for number, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception:
                text = ""
            if text.strip():
                pages.append((number, text))
        if not pages:
            warnings.append("No extractable text was found. Scanned documents need OCR first.")
        elif len(pages) < len(reader.pages) // 2:
            warnings.append("Many pages had no extractable text and were skipped.")
        return pages, len(reader.pages), warnings

    if extension == "docx":
        try:
            from docx import Document
        except ImportError as exc:
            raise RuntimeError("DOCX support requires the python-docx package (pip install python-docx).") from exc
        document = Document(io.BytesIO(data))
        lines = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
                if cells:
                    lines.append(" | ".join(cells))
        if not lines:
            warnings.append("The document contains no text.")
        return [(None, "\n".join(lines))], None, warnings

    text = data.decode("utf-8", errors="replace")
    if not text.strip():
        warnings.append("The file is empty.")
    return [(None, text)], None, warnings


@st.cache_resource(show_spinner=False, max_entries=4)
def build_knowledge_base(
    files: tuple[tuple[str, bytes], ...], notes: str, size: int, overlap: int
) -> KnowledgeBase:
    sources = list(files)
    if notes.strip():
        sources.append(("Pasted notes", notes.encode("utf-8")))

    chunks: list[Chunk] = []
    docs: list[dict] = []
    issues: list[tuple[str, str]] = []
    uid = 0

    for name, data in sources:
        try:
            pages, page_count, warnings = extract_pages(name, data)
        except Exception as exc:
            issues.append((name, str(exc) or type(exc).__name__))
            continue
        for warning in warnings:
            issues.append((name, warning))
        before = len(chunks)
        words = 0
        for page_number, text in pages:
            words += len(text.split())
            for piece in split_text(text, size, overlap):
                chunks.append(Chunk(uid, name, page_number, piece))
                uid += 1
        if len(chunks) > before:
            kind = name.rsplit(".", 1)[-1].upper() if "." in name else "TEXT"
            docs.append(
                {
                    "name": name,
                    "kind": kind,
                    "pages": page_count,
                    "passages": len(chunks) - before,
                    "words": words,
                    "kb": max(1, round(len(data) / 1024)),
                }
            )
    return KnowledgeBase(BM25Index(chunks), docs, issues)


# ----------------------------------------------------------------------------------------------
# Groq access
# ----------------------------------------------------------------------------------------------

@st.cache_resource(show_spinner=False)
def get_client(api_key: str):
    from groq import Groq

    return Groq(api_key=api_key)


def friendly_error(exc: Exception) -> str:
    name, detail = type(exc).__name__, str(exc)
    lowered = detail.lower()
    if name == "AuthenticationError" or "invalid api key" in lowered:
        return "The API key was rejected. Check the key in the sidebar and try again."
    if name == "RateLimitError":
        return "The rate limit was reached. Wait a moment, or choose a smaller model in the sidebar."
    if name in ("APIConnectionError", "APITimeoutError"):
        return "The Groq API could not be reached. Check your network connection and try again."
    if "decommission" in lowered or "model" in lowered and ("not found" in lowered or "does not exist" in lowered):
        return "The selected model is not available for this key. Choose another model in the sidebar."
    if "context" in lowered and "length" in lowered:
        return "The request was too long for this model. Lower the number of passages or the passage size."
    return f"{name}: {detail[:300]}"


@st.cache_data(ttl=120, show_spinner=False)
def fetch_models(api_key: str) -> tuple[list[str], str | None]:
    try:
        data = get_client(api_key).models.list().data
    except Exception as exc:
        return [], friendly_error(exc)
    ids = {
        m.id
        for m in data
        if getattr(m, "active", True) and not any(part in m.id.lower() for part in EXCLUDED_MODEL_PARTS)
    }
    ordered = [m for m in PREFERRED_MODELS if m in ids] + sorted(ids - set(PREFERRED_MODELS))
    return ordered, None


def rewrite_query(client, model: str, question: str, history: list[dict]) -> str:
    """Turn a follow-up such as 'and what about its cost?' into a standalone search query."""
    transcript = "\n".join(f"{m['role'].capitalize()}: {m['content'][:500]}" for m in history[-4:])
    messages = [
        {
            "role": "system",
            "content": (
                "Rewrite the user's last question as one standalone search query that makes sense without "
                "the conversation. Resolve pronouns and references. Output only the query."
            ),
        },
        {"role": "user", "content": f"Conversation:\n{transcript}\n\nLast question: {question}"},
    ]
    try:
        response = client.chat.completions.create(model=model, messages=messages, temperature=0, max_tokens=60)
        rewritten = (response.choices[0].message.content or "").strip().strip('"').strip()
        return rewritten if 3 <= len(rewritten) <= 300 else question
    except Exception:
        return question


def build_prompt(question: str, hits: list[Hit], has_docs: bool, mode: str) -> tuple[str, str]:
    if not has_docs:
        return SYSTEM_GENERAL, question
    blocks, used = [], 0
    for number, hit in enumerate(hits, start=1):
        location = hit.chunk.source + (f", page {hit.chunk.page}" if hit.chunk.page else "")
        block = f"[{number}] {location}\n{hit.chunk.text}"
        if used + len(block) > CONTEXT_CHAR_BUDGET and blocks:
            break
        blocks.append(block)
        used += len(block)
    sampled = any(h.rel is None for h in hits)
    heading = "Sources"
    if sampled:
        heading += " (some passages were sampled evenly across the documents to support an overview)"
    context = "\n\n".join(blocks) if blocks else "No passages matched this question."
    system = SYSTEM_GROUNDED if mode == "Documents only" else SYSTEM_FALLBACK
    return system, f"{heading}:\n\n{context}\n\nQuestion: {question}"


# ----------------------------------------------------------------------------------------------
# Rendering helpers
# ----------------------------------------------------------------------------------------------

def highlight(text: str, terms: set[str]) -> str:
    if len(text) > PREVIEW_CHARS:
        text = text[:PREVIEW_CHARS].rsplit(" ", 1)[0] + " ..."
    out = []
    for piece in WORD_SPLIT_RE.split(text):
        if not piece:
            continue
        if terms and WORD_SPLIT_RE.fullmatch(piece) and normalize_token(piece.lower()) in terms:
            out.append(f"<mark>{html.escape(piece)}</mark>")
        else:
            out.append(html.escape(piece))
    return "".join(out).replace("\n\n", "<br><br>").replace("\n", "<br>")


def source_cards_html(sources: list[dict]) -> str:
    cards = []
    for source in sources:
        terms = set(source.get("terms", []))
        location = f"Page {source['page']}" if source.get("page") else "Text"
        if source.get("rel") is None:
            relevance = '<span class="src-rel">Sampled for overview</span>'
        else:
            percent = max(4, round(source["rel"] * 100))
            relevance = (
                f'<span class="src-rel">Relative match<span class="src-bar"><i style="width:{percent}%"></i></span>'
                f"{percent}%</span>"
            )
        cards.append(
            '<div class="src">'
            f'<div class="src-head"><span class="src-n">{source["n"]}</span>'
            f'<span class="src-name">{html.escape(source["name"])}</span>'
            f'<span class="src-loc">{location}</span>{relevance}</div>'
            f'<div class="src-body">{highlight(source["text"], terms)}</div>'
            "</div>"
        )
    return "".join(cards)


def render_answer(text: str, sources: list[dict]) -> str:
    """Neutralise risky tags and turn [n] markers into citation chips with hover details."""
    text = UNSAFE_TAG_RE.sub(r"&lt;\1\2", text)
    by_number = {s["n"]: s for s in sources}

    def chip(match: re.Match) -> str:
        chips = []
        for number in (int(n) for n in re.findall(r"\d+", match.group(1))):
            source = by_number.get(number)
            if not source:
                return match.group(0)
            label = source["name"] + (f", page {source['page']}" if source.get("page") else "")
            chips.append(f'<span class="cite" title="{html.escape(label, quote=True)}">{number}</span>')
        return "".join(chips)

    return CITE_RE.sub(chip, text)


def meta_html(meta: dict) -> str:
    cells = [("Model", meta.get("model", "")), ("Time", f"{meta.get('seconds', 0):.1f} s")]
    if meta.get("passages") is not None:
        cells.insert(1, ("Passages", str(meta["passages"])))
    html_cells = "".join(
        f'<span class="meta-cell"><span class="meta-k">{k}</span> {html.escape(str(v))}</span>' for k, v in cells
    )
    extra = ""
    if meta.get("query"):
        extra = f'<div class="meta-query">Searched for: {html.escape(meta["query"])}</div>'
    return f'<div class="meta">{html_cells}</div>{extra}'


def render_extras(message: dict) -> None:
    if message.get("error"):
        st.markdown(f'<div class="callout callout-danger">{html.escape(message["error"])}</div>', unsafe_allow_html=True)
    if message.get("meta"):
        st.markdown(meta_html(message["meta"]), unsafe_allow_html=True)
    sources = message.get("sources") or []
    if sources:
        with st.expander(f"Sources ({len(sources)})"):
            st.markdown(source_cards_html(sources), unsafe_allow_html=True)


def regenerate() -> None:
    """Drop the last exchange and ask its question again."""
    messages = st.session_state.messages
    while messages:
        last = messages.pop()
        if last["role"] == "user":
            st.session_state.pending = last["content"]
            return


def render_actions(message: dict, index: int, is_last: bool) -> None:
    copy_col, redo_col, vote_col = st.columns([1, 1.4, 2])
    with copy_col.expander("Copy"):
        st.code(message.get("content", ""), language="markdown", wrap_lines=True)
    if is_last:
        redo_col.button("Regenerate", key=f"redo_{index}", on_click=regenerate)
    if hasattr(st, "feedback"):
        with vote_col:
            message["rating"] = st.feedback("thumbs", key=f"vote_{index}")


def render_message(message: dict, index: int = 0, is_last: bool = False) -> None:
    avatar = AVATAR_USER if message["role"] == "user" else AVATAR_BOT
    with st.chat_message(message["role"], avatar=avatar):
        if message["role"] == "user":
            st.markdown(ROLE_USER + html.escape(message["content"]).replace("\n", "  \n"), unsafe_allow_html=True)
        else:
            st.markdown(ROLE_BOT + render_answer(message.get("content", ""), message.get("sources", [])), unsafe_allow_html=True)
            render_extras(message)
            render_actions(message, index, is_last)


def export_markdown(messages: list[dict]) -> str:
    lines = [f"# {APP_NAME} conversation", ""]
    for message in messages:
        lines += [f"## {'You' if message['role'] == 'user' else 'Assistant'}", "", message.get("content", ""), ""]
        sources = message.get("sources") or []
        if sources:
            lines.append("Sources:")
            for s in sources:
                page = f", page {s['page']}" if s.get("page") else ""
                lines.append(f"- [{s['n']}] {s['name']}{page}")
            lines.append("")
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------
# UI layer
# ----------------------------------------------------------------------------------------------

st.set_page_config(page_title=APP_NAME, layout="wide", initial_sidebar_state="expanded")

PALETTES = {
    "Dark": {
        "scheme": "dark", "bg": "#0B1220", "sidebar": "#0F1828", "surface": "#121C2E", "surface2": "#17233A",
        "sunken": "#0A1019", "rule": "#243250", "ink": "#E8EEF7", "slate": "#93A4BE",
        "accent": "#6EC1F0", "accent-fg": "#06121F", "accent-ink": "#A8DBFA",
        "accent-soft": "rgba(110,193,240,.13)", "accent-line": "rgba(110,193,240,.38)", "user-bg": "#15294A",
        "danger": "#F59A9A", "danger-soft": "#2A1618", "danger-line": "#5A2A2E",
        "warn": "#EBC074", "warn-soft": "#2A2212", "warn-line": "#5A4818",
        "ok": "#5FD6A0", "ok-glow": "rgba(95,214,160,.30)", "code-bg": "#0A1019", "code-ink": "#BFE4FF",
        "mark": "rgba(110,193,240,.30)",
        "shadow": "0 1px 0 rgba(255,255,255,.04) inset, 0 10px 28px rgba(0,0,0,.30)",
    },
    "Light": {
        "scheme": "light", "bg": "#F3F6FA", "sidebar": "#E9EEF5", "surface": "#FFFFFF", "surface2": "#F8FAFC",
        "sunken": "#E6ECF3", "rule": "#D5DDE8", "ink": "#14202F", "slate": "#586579",
        "accent": "#1B6A92", "accent-fg": "#FFFFFF", "accent-ink": "#0E4663",
        "accent-soft": "#E3F0F7", "accent-line": "#B5D4E4", "user-bg": "#DDEBF5",
        "danger": "#9B2C2C", "danger-soft": "#FBEDED", "danger-line": "#EBC4C4",
        "warn": "#7A4A00", "warn-soft": "#FBF2E2", "warn-line": "#EBD6AE",
        "ok": "#1E7048", "ok-glow": "rgba(30,112,72,.22)", "code-bg": "#E9EEF5", "code-ink": "#12476A",
        "mark": "#CFE6F2",
        "shadow": "0 1px 2px rgba(20,32,47,.07)",
    },
}

MARK_SVG = (
    "data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32' fill='none' stroke='black' "
    "stroke-width='2' stroke-linecap='round'><rect x='1.5' y='1.5' width='29' height='29' rx='8'/>"
    "<path d='M9 11h9M9 16h5M9 21h6'/><circle cx='21' cy='19' r='4.5'/><path d='M24.4 22.4L27 25'/></svg>"
)

BASE_CSS = """
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=Source+Serif+4:opsz,wght@8..60,500;8..60,600&display=swap');

/* ---------- Foundation ---------- */
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"]{background:var(--bg) !important; color:var(--ink);}
.stApp, .stApp :is(p, li, label, div, button, input, textarea, h1, h2, h3, h4, td, th, summary){
  font-family:'IBM Plex Sans','Segoe UI',system-ui,sans-serif;
}
.stApp :is(p, li, label, h1, h2, h3, h4, td, th, summary, small), [data-testid="stMarkdownContainer"], [data-testid="stWidgetLabel"] *{color:var(--ink);}
.stApp h1, .stApp h2, .stApp h3{font-family:'Source Serif 4',Georgia,serif; font-weight:600; letter-spacing:-0.01em;}
.stApp a{color:var(--accent); text-decoration-color:var(--accent-line);}
::selection{background:var(--accent-line);}
header[data-testid="stHeader"]{background:transparent !important;}
header[data-testid="stHeader"] *{color:var(--slate);}
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"], #MainMenu, footer{display:none !important;}
.block-container{max-width:900px; padding-top:2rem; padding-bottom:9rem;}
:focus-visible{outline:2px solid var(--accent) !important; outline-offset:2px;}

/* ---------- Sidebar ---------- */
[data-testid="stSidebar"]{background:var(--sidebar) !important; border-right:1px solid var(--rule);}
[data-testid="stSidebar"] .block-container, [data-testid="stSidebarUserContent"]{padding-top:1.2rem;}
.stApp .brand{display:flex; align-items:center; gap:.6rem; font-family:'Source Serif 4',Georgia,serif; font-size:1.3rem; font-weight:600; color:var(--ink);}
.stApp .brand-sub{color:var(--slate); font-size:.84rem; margin:.15rem 0 .4rem;}
.mark{display:inline-block; width:28px; height:28px; flex:none; background:var(--accent);
  -webkit-mask:url("MARK") center/contain no-repeat; mask:url("MARK") center/contain no-repeat;}
.stApp .side-title{font-weight:600; font-size:.92rem; margin:1.3rem 0 .4rem; padding-top:.95rem; border-top:1px solid var(--rule); color:var(--ink);}
.stApp .side-note{color:var(--slate); font-size:.82rem; line-height:1.45; margin:.2rem 0 .5rem;}
.stApp .side-state{font-size:.84rem; margin:.3rem 0 .5rem; display:flex; align-items:center; gap:.5rem;}
.stApp .state-ok{color:var(--ok); font-weight:500;}
.stApp .state-bad{color:var(--danger); font-weight:500;}
.stApp .kbstat{display:flex; gap:1rem; flex-wrap:wrap; font-size:.84rem; color:var(--slate); margin:.5rem 0;}
.stApp .kbstat b{color:var(--ink); font-weight:600;}
.dot{display:inline-block; width:8px; height:8px; border-radius:50%; background:var(--slate); flex:none;}
.dot.ok{background:var(--ok); box-shadow:0 0 0 3px var(--ok-glow);}
.dot.bad{background:var(--danger); box-shadow:0 0 0 3px var(--danger-line);}

/* ---------- Form controls ---------- */
[data-testid="stTextInputRootElement"], [data-testid="stTextAreaRootElement"], [data-testid="stNumberInputContainer"], [data-testid="stSelectbox"] > div > div,
[data-baseweb="input"], [data-baseweb="textarea"], [data-baseweb="select"] > div{
  background:var(--surface2) !important; border:1px solid var(--rule) !important; border-radius:8px !important; color:var(--ink) !important;
}
[data-baseweb="input"] > div, [data-baseweb="base-input"]{background:transparent !important; border:0 !important;}
[data-testid="stTextInputRootElement"]:focus-within, [data-testid="stTextAreaRootElement"]:focus-within, [data-testid="stSelectbox"] > div > div:focus-within,
[data-baseweb="input"]:focus-within, [data-baseweb="textarea"]:focus-within, [data-baseweb="select"]:focus-within > div{
  border-color:var(--accent) !important; box-shadow:0 0 0 3px var(--accent-soft) !important;
}
.stApp input, .stApp textarea{color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important; background:transparent !important; caret-color:var(--accent);}
.stApp input::placeholder, .stApp textarea::placeholder{color:var(--slate) !important; -webkit-text-fill-color:var(--slate) !important; opacity:.85;}
[data-baseweb="input"] button, [data-testid="stTextInputRootElement"] button, [data-testid="stSelectbox"] button{background:transparent !important; color:var(--slate) !important; border:0 !important;}
[data-testid="stTextInputRootElement"] button *, [data-testid="stSelectbox"] button *{color:var(--slate) !important;}
[data-testid="stTextInputRootElement"] button svg, [data-testid="stSelectbox"] button svg{fill:var(--slate);}
[data-testid="stSelectbox"] *{color:var(--ink);}
.stApp input:focus-visible, .stApp textarea:focus-visible, [data-testid="stChatInput"] *:focus-visible{outline:none !important;}
[data-baseweb="select"] *{color:var(--ink) !important;}
[data-baseweb="select"] svg{fill:var(--slate);}
[data-baseweb="popover"], [data-baseweb="popover"] > div, [data-baseweb="menu"], ul[role="listbox"]{
  background:var(--surface2) !important; border:1px solid var(--rule); border-radius:8px; color:var(--ink);
}
[data-baseweb="popover"] li, [data-baseweb="menu"] li{background:transparent !important; color:var(--ink) !important;}
[data-baseweb="popover"] li:hover, [data-baseweb="menu"] li:hover, li[aria-selected="true"]{background:var(--accent-soft) !important;}
[data-baseweb="tooltip"] > div, [data-testid="stTooltipContent"]{background:var(--surface2) !important; color:var(--ink) !important; border:1px solid var(--rule);}
[data-testid="stWidgetLabel"] svg{color:var(--slate);}

/* Re-tint Streamlit's default red accent on sliders, toggles, radios */
[data-testid="stSlider"], [data-testid="stToggle"], [data-testid="stRadio"], [data-testid="stCheckbox"]{
  filter:hue-rotate(207deg) saturate(1.1) brightness(1.2);
}
[data-testid="stButtonGroup"] button{
  background:var(--surface2) !important; border:1px solid var(--rule) !important; border-radius:8px !important; color:var(--ink) !important;
}
[data-testid="stButtonGroup"] button *{color:var(--ink) !important;}
[data-testid="stButtonGroup"] button:hover{border-color:var(--accent) !important;}
[data-testid="stButtonGroup"] button[data-testid*="Active"], [data-testid="stButtonGroup"] button[aria-checked="true"], [data-testid="stButtonGroup"] button[aria-pressed="true"]{
  background:var(--accent) !important; border-color:var(--accent) !important; color:var(--accent-fg) !important;
}
[data-testid="stButtonGroup"] button[data-testid*="Active"] *, [data-testid="stButtonGroup"] button[aria-checked="true"] *, [data-testid="stButtonGroup"] button[aria-pressed="true"] *{color:var(--accent-fg) !important;}
[data-testid="stSlider"] [data-testid="stTickBar"] *, [data-testid="stSlider"] label *{filter:none;}

[data-testid="stFileUploaderDropzone"]{background:var(--surface2) !important; border:1px dashed var(--accent-line) !important; border-radius:10px !important;}
[data-testid="stFileUploaderDropzone"] *{color:var(--slate) !important;}
[data-testid="stFileUploaderDropzone"] button *{color:var(--ink) !important;}
[data-testid="stFileUploaderFile"] *{color:var(--ink) !important;}
[data-testid="stFileUploaderFileName"]{color:var(--ink) !important; font-weight:500;}
[data-testid="stFileUploaderFile"] small{color:var(--slate) !important;}

[data-testid^="stBaseButton-secondary"], .stButton > button, .stDownloadButton > button{
  background:var(--surface2) !important; color:var(--ink) !important; border:1px solid var(--rule) !important;
  border-radius:8px !important; font-weight:500; transition:border-color .15s, background .15s;
}
[data-testid^="stBaseButton-secondary"]:hover:not(:disabled), .stButton > button:hover:not(:disabled), .stDownloadButton > button:hover{
  border-color:var(--accent) !important; background:var(--accent-soft) !important;
}
[data-testid^="stBaseButton-secondary"] *, .stButton > button *, .stDownloadButton > button *{color:var(--ink) !important;}
[data-testid^="stBaseButton-secondary"]:hover:not(:disabled) *, .stButton > button:hover:not(:disabled) *{color:var(--accent-ink) !important;}
.stButton > button:disabled, .stDownloadButton > button:disabled{opacity:.45;}
[data-testid="stSidebar"] [data-testid="stButton"], [data-testid="stSidebar"] [data-testid="stDownloadButton"]{width:100%;}
[data-testid="stSidebar"] button[data-testid^="stBaseButton"]{width:100%; justify-content:flex-start;}
[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button[data-testid^="stBaseButton"]{width:auto;}
.suggest [data-testid="stButton"]{width:100%;}
.suggest button[data-testid^="stBaseButton"]{justify-content:flex-start; text-align:left; padding:.75rem 1rem; width:100%;}

[data-testid="stSegmentedControl"] button{border-radius:8px !important;}
[data-testid="stExpander"], [data-testid="stStatus"]{border:1px solid var(--rule) !important; border-radius:10px !important; background:var(--surface) !important;}
[data-testid="stExpander"] details, [data-testid="stStatus"] details{background:transparent !important; border:0 !important;}
[data-testid="stExpander"] summary, [data-testid="stStatus"] summary{font-weight:500; background:transparent !important; border-radius:10px;}
[data-testid="stExpander"] summary:hover, [data-testid="stStatus"] summary:hover{background:var(--accent-soft) !important;}
[data-testid="stExpanderDetails"]{background:transparent !important;}
[data-testid="stExpander"] summary:hover{color:var(--accent-ink);}

/* ---------- Header ---------- */
.stApp .hdr-row{display:flex; align-items:center; gap:.8rem; margin-bottom:.35rem;}
.stApp .hdr-row .mark{width:34px; height:34px;}
.stApp .hdr h1{font-size:2.15rem; margin:0; padding:0; line-height:1.1; color:var(--ink);}
.stApp .hdr p{color:var(--slate); margin:0; font-size:1rem; max-width:62ch; line-height:1.55;}
.strip{display:flex; flex-wrap:wrap; background:var(--surface); border:1px solid var(--rule); border-radius:12px; margin:1.3rem 0 1.5rem; box-shadow:var(--shadow);}
.cell{padding:.7rem 1.2rem; border-right:1px solid var(--rule); min-width:0;}
.cell:last-child{border-right:0;}
.stApp .cell .k{display:block; font-size:.74rem; color:var(--slate);}
.stApp .cell .v{display:flex; align-items:center; gap:.5rem; font-size:.93rem; font-weight:500; max-width:22ch; color:var(--ink);}
.stApp .cell .v span{overflow:hidden; text-overflow:ellipsis; white-space:nowrap;}
.stApp .cell .v.ok{color:var(--ok);} .stApp .cell .v.bad{color:var(--danger);}

/* ---------- Chat ---------- */
[data-testid="stChatMessage"]{border-radius:12px; padding:1rem 1.2rem; margin-bottom:.9rem; gap:1rem; border:1px solid transparent; box-shadow:none;}
.role-user, .role-bot{display:none;}
[data-testid="stChatMessage"]:has(.role-user){background:var(--user-bg) !important;}
[data-testid="stChatMessage"]:has(.role-bot){
  background:var(--surface) !important; border-color:var(--rule); border-left:3px solid var(--accent); box-shadow:var(--shadow);
}
[data-testid="stChatMessage"]:has(.role-user) [data-testid^="stChatMessageAvatar"]{background:var(--slate) !important; color:var(--bg) !important;}
[data-testid="stChatMessage"]:has(.role-bot) [data-testid^="stChatMessageAvatar"]{background:var(--accent) !important; color:var(--accent-fg) !important;}
[data-testid^="stChatMessageAvatar"] *{color:inherit !important;}
[data-testid="stChatMessage"] :is(p, li){line-height:1.7; max-width:74ch;}
[data-testid="stChatMessage"] :is(strong, b){font-weight:600;}

[data-testid="stBottom"], [data-testid="stBottom"] > div{background:transparent !important;}
[data-testid="stBottom"]::before{content:""; position:absolute; inset:-2.5rem 0 0 0; background:linear-gradient(to top, var(--bg) 62%, transparent); pointer-events:none;}
[data-testid="stBottomBlockContainer"]{position:relative;}
[data-testid="stChatInput"]{background:var(--surface) !important; border:1px solid var(--rule) !important; border-radius:14px !important; box-shadow:var(--shadow);}
[data-testid="stChatInput"] > div, [data-testid="stChatInput"] [data-baseweb="textarea"], [data-testid="stChatInput"] [data-baseweb="base-input"]{
  background:transparent !important; border:0 !important; box-shadow:none !important;
}
[data-testid="stChatInput"]:focus-within{border-color:var(--accent) !important; box-shadow:0 0 0 3px var(--accent-soft) !important;}
[data-testid="stChatInput"] textarea{color:var(--ink) !important; -webkit-text-fill-color:var(--ink) !important;}
[data-testid="stChatInputSubmitButton"]{background:var(--accent) !important; color:var(--accent-fg) !important; border-radius:9px !important;}
[data-testid="stChatInputSubmitButton"] *{color:var(--accent-fg) !important;}
[data-testid="stChatInputSubmitButton"] svg{fill:var(--accent-fg);}
[data-testid="stChatInputSubmitButton"]:disabled{background:var(--sunken) !important;}
[data-testid="stChatInputSubmitButton"]:disabled *{color:var(--slate) !important;}
[data-testid="stChatInputSubmitButton"]:disabled svg{fill:var(--slate);}

/* Code and tables inside answers */
.stApp code{background:var(--code-bg) !important; color:var(--code-ink) !important; border:1px solid var(--rule); border-radius:5px; padding:.08em .35em; font-size:.88em;}
.stApp pre, [data-testid="stCode"]{background:var(--code-bg) !important; border:1px solid var(--rule); border-radius:10px;}
.stApp pre code{border:0; background:transparent !important; padding:0;}
.stApp [data-testid="stMarkdownContainer"] table{border-collapse:collapse; width:100%; font-size:.92rem;}
.stApp [data-testid="stMarkdownContainer"] :is(th, td){border:1px solid var(--rule); padding:.45rem .7rem; text-align:left;}
.stApp [data-testid="stMarkdownContainer"] th{background:var(--surface2);}
.stApp [data-testid="stMarkdownContainer"] blockquote{border-left:3px solid var(--accent-line); margin-left:0; padding-left:1rem; color:var(--slate);}

/* ---------- Citations and evidence ---------- */
.cite{display:inline-flex; align-items:center; justify-content:center; min-width:1.2rem; height:1.2rem; padding:0 .28rem; margin:0 .1rem;
  font-size:.72rem; font-weight:600; color:var(--accent-ink); background:var(--accent-soft); border:1px solid var(--accent-line);
  border-radius:5px; vertical-align:.1em; cursor:help;}
.src{border:1px solid var(--rule); border-radius:10px; background:var(--surface2); margin:.6rem 0; overflow:hidden; transition:border-color .15s;}
.src:hover{border-color:var(--accent-line);}
.src-head{display:flex; align-items:center; gap:.7rem; padding:.55rem .85rem; border-bottom:1px solid var(--rule); background:var(--surface); font-size:.84rem; flex-wrap:wrap;}
.src-n{min-width:1.45rem; height:1.45rem; display:inline-flex; align-items:center; justify-content:center; border-radius:5px; background:var(--accent); color:var(--accent-fg); font-weight:600; font-size:.76rem;}
.stApp .src-name{font-weight:600; color:var(--ink);}
.stApp .src-loc{color:var(--slate);}
.stApp .src-rel{margin-left:auto; display:inline-flex; align-items:center; gap:.55rem; color:var(--slate); font-size:.78rem;}
.src-bar{display:inline-block; width:90px; height:5px; background:var(--sunken); border-radius:3px; overflow:hidden;}
.src-bar i{display:block; height:100%; background:var(--accent); border-radius:3px;}
.stApp .src-body{padding:.75rem .9rem; font-size:.88rem; line-height:1.65; color:var(--ink); opacity:.92;}
.stApp .src-body mark{background:var(--mark); color:var(--ink); padding:0 .12em; border-radius:3px;}
.meta{display:flex; flex-wrap:wrap; margin:.7rem 0 .2rem; font-size:.78rem;}
.stApp .meta-cell{padding-right:.9rem; margin-right:.9rem; border-right:1px solid var(--rule); color:var(--slate);}
.meta-cell:last-child{border-right:0; margin-right:0;}
.stApp .meta-k{font-weight:600; color:var(--ink);}
.stApp .meta-query{font-size:.78rem; color:var(--slate); margin-bottom:.4rem;}

/* ---------- Callouts, empty state, tables ---------- */
.stApp .callout{border-radius:10px; padding:.75rem .95rem; font-size:.92rem; line-height:1.5; margin:.6rem 0; border:1px solid var(--rule); background:var(--surface); color:var(--ink);}
.stApp .callout b{font-weight:600;}
.stApp .callout-warn{background:var(--warn-soft); border-color:var(--warn-line); color:var(--warn);}
.stApp .callout-danger{background:var(--danger-soft); border-color:var(--danger-line); color:var(--danger);}
.stApp .callout code{color:inherit !important;}
.empty{border:1px solid var(--rule); border-radius:14px; background:var(--surface); padding:1.5rem 1.6rem; margin:.4rem 0 1.2rem; box-shadow:var(--shadow);}
.stApp .empty h3{font-size:1.3rem; margin:0 0 .4rem; color:var(--ink);}
.stApp .empty p{color:var(--slate); margin:0 0 .3rem; max-width:62ch; line-height:1.6;}
.stApp .tbl{width:100%; border-collapse:separate; border-spacing:0; background:var(--surface); border:1px solid var(--rule); border-radius:10px; font-size:.9rem; overflow:hidden;}
.stApp .tbl th{text-align:left; font-weight:600; padding:.6rem .85rem; border-bottom:1px solid var(--rule); background:var(--surface2); color:var(--ink);}
.stApp .tbl td{padding:.6rem .85rem; border-bottom:1px solid var(--rule); color:var(--ink);}
.stApp .tbl tr:last-child td{border-bottom:0;}
.stApp .tbl td.num, .stApp .tbl th.num{text-align:right; font-variant-numeric:tabular-nums;}
.stApp .section-h{font-family:'Source Serif 4',Georgia,serif; font-size:1.2rem; font-weight:600; margin:1.6rem 0 .3rem; color:var(--ink);}
.stApp .muted{color:var(--slate); font-size:.92rem; margin-bottom:.6rem;}

@media (max-width:640px){
  .block-container{padding-left:1rem; padding-right:1rem;}
  .cell{padding:.55rem .8rem;}
  .stApp .src-rel{margin-left:0;}
}
@media (prefers-reduced-motion:reduce){*{transition:none !important; animation:none !important;}}
""".replace("MARK", MARK_SVG)


PALETTES["Pixel"] = PALETTE


def theme_css(name: str) -> str:
    palette = PALETTES.get(name, PALETTES["Dark"])
    variables = "".join(f"--{key}:{value};" for key, value in palette.items() if key != "scheme")
    return f":root{{{variables}color-scheme:{palette['scheme']};}}" + BASE_CSS


THEME = st.session_state.get("theme") or "Pixel"
st.markdown(f"<style>{theme_css(THEME)}</style>", unsafe_allow_html=True)
if THEME == "Pixel":
    apply_pixel_skin()

if importlib.util.find_spec("groq") is None:
    st.markdown(
        '<div class="callout callout-danger"><b>The groq package is not installed.</b> '
        "Run <code>pip install groq</code> and restart the app.</div>",
        unsafe_allow_html=True,
    )
    st.stop()

st.session_state.setdefault("messages", [])
st.session_state.setdefault("pending", None)


def default_api_key() -> str:
    key = os.environ.get("GROQ_API_KEY", "")
    if not key:
        try:
            key = st.secrets.get("GROQ_API_KEY", "")
        except Exception:
            key = ""
    return key


def clear_conversation() -> None:
    st.session_state.messages = []


def queue_prompt(text: str) -> None:
    st.session_state.pending = text


def render_sidebar() -> dict:
    cfg: dict = {}
    with st.sidebar:
        st.markdown(
            f'<div class="brand"><span class="mark"></span>{APP_NAME}</div><div class="brand-sub">Answers grounded in your own files.</div>',
            unsafe_allow_html=True,
        )

        st.markdown('<div class="side-title" style="border-top:0;margin-top:.6rem;padding-top:0">Connection</div>', unsafe_allow_html=True)
        cfg["api_key"] = st.text_input(
            "Groq API key",
            value=default_api_key(),
            type="password",
            placeholder="gsk_...",
            help="Create a key at console.groq.com. It is kept in this browser session only.",
        ).strip()

        models, model_error = ([], None)
        if cfg["api_key"]:
            models, model_error = fetch_models(cfg["api_key"])
        cfg["connected"] = bool(models)
        cfg["connection_error"] = model_error

        if not cfg["api_key"]:
            st.markdown('<div class="side-state state-bad"><i class="dot bad"></i>Enter an API key to begin.</div>', unsafe_allow_html=True)
        elif model_error:
            st.markdown(f'<div class="side-state state-bad">{html.escape(model_error)}</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="side-state state-ok"><i class="dot ok"></i>Connected. {len(models)} models available.</div>',
                unsafe_allow_html=True,
            )

        options = models or FALLBACK_MODELS
        cfg["model"] = st.selectbox("Model", options, index=0, disabled=not cfg["api_key"])

        st.markdown('<div class="side-title">Knowledge base</div>', unsafe_allow_html=True)
        uploads = st.file_uploader(
            "Add documents",
            type=SUPPORTED_TYPES,
            accept_multiple_files=True,
            help="PDF, DOCX, and plain text formats. Files stay in memory for this session.",
        )
        cfg["files"] = tuple((f.name, f.getvalue()) for f in (uploads or []))
        with st.expander("Paste text instead"):
            cfg["notes"] = st.text_area(
                "Pasted text", height=140, label_visibility="collapsed", placeholder="Paste notes, an email, or an excerpt."
            )
        cfg["kb_slot"] = st.container()

        st.markdown('<div class="side-title">Settings</div>', unsafe_allow_html=True)
        cfg["mode"] = st.radio(
            "Answer source",
            ["Documents only", "Documents, then general knowledge"],
            help="Documents only refuses to answer when the files do not contain the answer.",
        )
        cfg["top_k"] = st.slider("Passages per question", 1, 12, 5)
        cfg["rewrite"] = st.toggle("Rewrite follow-up questions", value=True, help="Makes short follow-ups searchable on their own.")
        with st.expander("Advanced"):
            cfg["chunk_size"] = st.slider("Passage length (characters)", 400, 2400, 1000, step=100)
            cfg["overlap"] = st.slider("Passage overlap (characters)", 0, 400, 150, step=25)
            cfg["temperature"] = st.slider("Temperature", 0.0, 1.0, 0.2, step=0.05)
            cfg["max_tokens"] = st.slider("Maximum answer length (tokens)", 256, 4096, 1024, step=128)

        st.markdown('<div class="side-title">Appearance</div>', unsafe_allow_html=True)
        if hasattr(st, "segmented_control"):
            st.segmented_control("Theme", ["Pixel", "Dark", "Light"], default="Pixel", key="theme", label_visibility="collapsed")
        else:
            st.radio("Theme", ["Pixel", "Dark", "Light"], horizontal=True, key="theme", label_visibility="collapsed")

        st.markdown('<div class="side-title">Conversation</div>', unsafe_allow_html=True)
        st.button("Clear conversation", on_click=clear_conversation, icon=":material/delete:", disabled=not st.session_state.messages)
        if st.session_state.messages:
            st.download_button(
                "Download as Markdown",
                data=export_markdown(st.session_state.messages),
                file_name="conversation.md",
                mime="text/markdown",
                icon=":material/download:",
            )
    return cfg


def render_kb_summary(cfg: dict, kb: KnowledgeBase | None) -> None:
    with cfg["kb_slot"]:
        if kb is None:
            st.markdown('<div class="side-note">No documents added. Chat works without them, but answers will not be cited.</div>', unsafe_allow_html=True)
            return
        words = sum(d["words"] for d in kb.docs)
        st.markdown(
            f'<div class="kbstat"><span><b>{len(kb.docs)}</b> document{"s" if len(kb.docs) != 1 else ""}</span>'
            f'<span><b>{kb.chunk_count:,}</b> passage{"s" if kb.chunk_count != 1 else ""}</span>'
            f'<span><b>{words:,}</b> words</span></div>',
            unsafe_allow_html=True,
        )
        for name, issue in kb.issues:
            st.markdown(
                f'<div class="callout callout-warn"><b>{html.escape(name)}</b><br>{html.escape(issue)}</div>',
                unsafe_allow_html=True,
            )


def render_header(cfg: dict, kb: KnowledgeBase | None) -> None:
    if not cfg["api_key"]:
        status, tone = "Key required", "bad"
    elif cfg["connection_error"]:
        status, tone = "Not connected", "bad"
    else:
        status, tone = "Connected", "ok"
    cells = [
        ("Connection", status, tone),
        ("Model", cfg["model"] if cfg["api_key"] else "None selected", ""),
        ("Documents", str(len(kb.docs)) if kb else "0", ""),
        ("Passages", f"{kb.chunk_count:,}" if kb else "0", ""),
        ("Retrieval", f"BM25, top {cfg['top_k']}", ""),
    ]
    def value_html(label: str, value: str, tone: str) -> str:
        dot = f'<i class="dot {tone}"></i>' if label == "Connection" else ""
        return f'{dot}<span title="{html.escape(value, quote=True)}">{html.escape(value)}</span>'

    strip = "".join(
        f'<div class="cell"><span class="k">{k}</span><span class="v {t}">{value_html(k, v, t)}</span></div>'
        for k, v, t in cells
    )
    st.markdown(
        f'<div class="hdr"><div class="hdr-row"><span class="mark"></span><h1>{APP_NAME}</h1></div>'
        "<p>Ask questions about your files. Every answer cites the passages it relies on, so you can check the evidence.</p></div>"
        f'<div class="strip">{strip}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(cfg: dict, kb: KnowledgeBase | None) -> None:
    if not cfg["api_key"]:
        st.markdown(
            '<div class="empty"><h3>Connect to Groq</h3>'
            "<p>Enter your API key in the sidebar. Then add documents and ask a question.</p></div>",
            unsafe_allow_html=True,
        )
        return
    if kb is None:
        st.markdown(
            '<div class="empty"><h3>Add documents to get cited answers</h3>'
            "<p>Upload PDF, DOCX or text files in the sidebar, or paste text. "
            "You can also chat without documents, but answers will not carry citations.</p></div>",
            unsafe_allow_html=True,
        )
        return
    st.markdown(
        f'<div class="empty"><h3>Your documents are ready</h3>'
        f"<p>{len(kb.docs)} document{'s' if len(kb.docs) != 1 else ''} indexed into {kb.chunk_count:,} passage{'s' if kb.chunk_count != 1 else ''}. "
        "Ask a question below, or start with one of these.</p></div>",
        unsafe_allow_html=True,
    )
    suggestions = [
        "Summarize the main points of these documents.",
        "List the key terms and how each is defined.",
        "What risks, open questions or deadlines are mentioned?",
    ]
    st.markdown('<div class="suggest">', unsafe_allow_html=True)
    for index, text in enumerate(suggestions):
        st.button(text, key=f"suggest_{index}", on_click=queue_prompt, args=(text,))
    st.markdown("</div>", unsafe_allow_html=True)


def generate_answer(question: str, cfg: dict, kb: KnowledgeBase | None) -> dict:
    client = get_client(cfg["api_key"])
    history = [
        {"role": m["role"], "content": m["content"]}
        for m in st.session_state.messages[:-1]
        if m.get("content") and not m.get("error")
    ][-HISTORY_TURNS:]
    has_docs = kb is not None and kb.chunk_count > 0
    started = time.time()

    hits: list[Hit] = []
    search_query = question
    if has_docs:
        status = st.status("Searching documents", expanded=False)
        if cfg["rewrite"] and history:
            status.update(label="Rewriting the question for search")
            search_query = rewrite_query(client, cfg["model"], question, history)
        hits = retrieve(kb, search_query, question, cfg["top_k"])
        count = len(hits)
        status.update(label=f"Retrieved {count} passage{'s' if count != 1 else ''}", state="complete")

    terms = sorted(query_terms(search_query))
    system, user_content = build_prompt(question, hits, has_docs, cfg["mode"])
    sources = [
        {
            "n": number,
            "name": hit.chunk.source,
            "page": hit.chunk.page,
            "text": hit.chunk.text,
            "rel": hit.rel,
            "terms": terms,
        }
        for number, hit in enumerate(hits, start=1)
    ]

    messages = [{"role": "system", "content": system}, *history, {"role": "user", "content": user_content}]
    placeholder = st.empty()
    full, error = "", None
    placeholder.markdown(ROLE_BOT + TYPING, unsafe_allow_html=True)
    try:
        stream = client.chat.completions.create(
            model=cfg["model"],
            messages=messages,
            temperature=cfg["temperature"],
            max_tokens=cfg["max_tokens"],
            stream=True,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta.content
            if delta:
                full += delta
                placeholder.markdown(ROLE_BOT + render_answer(full, sources) + CURSOR, unsafe_allow_html=True)
    except Exception as exc:
        error = friendly_error(exc)

    placeholder.markdown(ROLE_BOT + render_answer(full, sources), unsafe_allow_html=True)

    meta = {
        "model": cfg["model"],
        "seconds": time.time() - started,
        "passages": len(hits) if has_docs else None,
        "query": search_query if search_query != question else None,
    }
    message = {"role": "assistant", "content": full, "sources": sources if full else [], "meta": meta if full else None, "error": error}
    render_extras(message)
    return message


def conversation_view(cfg: dict, kb: KnowledgeBase | None) -> None:
    ready = bool(cfg["api_key"]) and not cfg["connection_error"]
    placeholder_text = "Ask a question about your documents" if kb else "Ask a question"
    typed = chat_bar(placeholder_text, ready, SUPPORTED_TYPES)
    prompt = typed or st.session_state.pending
    st.session_state.pending = None

    if prompt and ready:
        st.session_state.messages.append({"role": "user", "content": prompt})

    if not st.session_state.messages:
        render_empty_state(cfg, kb)
        return

    for index, message in enumerate(st.session_state.messages):
        render_message(message, index, index == len(st.session_state.messages) - 1)

    if prompt and ready:
        with st.chat_message("assistant", avatar=AVATAR_BOT):
            reply = generate_answer(prompt, cfg, kb)
        st.session_state.messages.append(reply)
        st.rerun()


def library_view(cfg: dict, kb: KnowledgeBase | None) -> None:
    if kb is None:
        st.markdown(
            '<div class="empty"><h3>No documents yet</h3>'
            "<p>Add files below. This view then lists what was indexed and lets you test the search.</p></div>",
            unsafe_allow_html=True,
        )
        library_upload(SUPPORTED_TYPES)
        return

    rows = "".join(
        f"<tr><td>{html.escape(d['name'])}</td><td>{d['kind']}</td>"
        f"<td class='num'>{d['pages'] if d['pages'] else '-'}</td><td class='num'>{d['passages']:,}</td>"
        f"<td class='num'>{d['words']:,}</td><td class='num'>{d['kb']:,} KB</td></tr>"
        for d in kb.docs
    )
    st.markdown('<div class="section-h">Indexed documents</div>', unsafe_allow_html=True)
    st.markdown(
        "<table class='tbl'><thead><tr><th>Document</th><th>Type</th><th class='num'>Pages</th>"
        "<th class='num'>Passages</th><th class='num'>Words</th><th class='num'>Size</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>",
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-h">Test a search</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="muted">See which passages the retriever would send to the model for a given query.</div>',
        unsafe_allow_html=True,
    )
    query = st.text_input("Search query", placeholder="For example: termination notice period", label_visibility="collapsed")
    if query.strip():
        hits = kb.index.search(query, cfg["top_k"])
        if not hits:
            st.markdown(
                '<div class="callout callout-warn"><b>No passages matched.</b> Try different words, '
                "or use terms that appear in the documents.</div>",
                unsafe_allow_html=True,
            )
        else:
            terms = sorted(query_terms(query))
            sources = [
                {"n": i, "name": h.chunk.source, "page": h.chunk.page, "text": h.chunk.text, "rel": h.rel, "terms": terms}
                for i, h in enumerate(hits, start=1)
            ]
            st.markdown(source_cards_html(sources), unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------
# Page assembly
# ----------------------------------------------------------------------------------------------

config = render_sidebar()

config["files"] = with_attachments(config["files"])
knowledge_base: KnowledgeBase | None = None
if config["files"] or config["notes"].strip():
    with st.spinner("Indexing documents"):
        built = build_knowledge_base(config["files"], config["notes"], config["chunk_size"], config["overlap"])
    knowledge_base = built if built.chunk_count else None
    render_kb_summary(config, built)
else:
    render_kb_summary(config, None)

render_header(config, knowledge_base)

if config["api_key"] and config["connection_error"]:
    st.markdown(
        f'<div class="callout callout-danger"><b>Could not connect.</b> {html.escape(config["connection_error"])}</div>',
        unsafe_allow_html=True,
    )

view_options = ["Conversation", "Library"]
st.session_state.setdefault("view", "Conversation")
if hasattr(st, "segmented_control"):
    view = st.segmented_control("View", view_options, label_visibility="collapsed", key="view") or "Conversation"
else:
    view = st.radio("View", view_options, horizontal=True, label_visibility="collapsed", key="view")

if view == "Conversation":
    conversation_view(config, knowledge_base)
else:
    library_view(config, knowledge_base)
