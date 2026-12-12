"""
title: Web Search and Crawl
description: Search and Crawls the web using SearXNG, OpenWebUI Native Search, and Crawl4AI. Extracts content from URLs using a self-hosted Crawl4AI instance, optionally researching using Crawl4AI Deep Research.
author: lexiismadd, zeioth
author_url: https://github.com/lexiismadd, https://github.com/zeioth
funding_url: https://github.com/open-webui
version: 4.2.0
license: MIT
requirements: aiohttp, loguru, crawl4ai, orjson, tiktoken, sentence-transformers, chromadb, snowballstemmer
"""

import sys

if "/app/backend/data/custom_lib" not in sys.path:
    sys.path.append("/app/backend/data/custom_lib")

import json
import os
import re
import traceback
import anyio
import requests
import orjson
import tiktoken
import aiohttp
import time
import asyncio
import hashlib
import numpy as np
import threading
import functools
import math
import textwrap
import unicodedata
from collections import Counter, OrderedDict
from datetime import datetime
from urllib.parse import parse_qs, urlparse, quote, quote_plus, unquote
from pydantic import BaseModel, Field
from typing import Any, Dict, Iterator, List, Optional, Union, Callable, Literal, Tuple
from loguru import logger
from crawl4ai import (
    CrawlerRunConfig,
    DefaultTableExtraction,
    BrowserConfig,
    CacheMode,
    DefaultMarkdownGenerator,
)
from crawl4ai.content_filter_strategy import PruningContentFilter
from crawl4ai.markdown_generation_strategy import DefaultMarkdownGenerator

# semantic search & caching
from sentence_transformers import SentenceTransformer
import chromadb

# OpenWebUI imports for native search
try:
    from open_webui.main import Request, app
    from open_webui.models.users import Users
    from open_webui.routers.retrieval import SearchForm, process_web_search

    NATIVE_SEARCH_AVAILABLE = True
except ImportError:
    NATIVE_SEARCH_AVAILABLE = False
    logger.warning(
        "OpenWebUI native search not available - install requirements or check OpenWebUI version"
    )

# Shared resources import
try:
    from shared_resources import (
        get_chroma_client as _shared_get_chroma_client,
        get_tiktoken_encoding as _shared_get_tiktoken_encoding,
        get_embedder as _shared_get_embedder,
        get_http_session,
    )

    _SHARED_RESOURCES_AVAILABLE = True
except ImportError:
    _SHARED_RESOURCES_AVAILABLE = False

import hashlib as _hashlib
import time as _time

# Cache for query expansion (OrderedDict for predictable eviction)
_EXPANSION_CACHE: OrderedDict = OrderedDict()
_EXPANSION_CACHE_TTL: int = 3600
_EXPANSION_CACHE_LOCKS: dict[str, asyncio.Lock] = {}

# Cache for homonym detection
_HOMONYM_CACHE: OrderedDict = OrderedDict()
_HOMONYM_CACHE_TTL: int = 3600
_HOMONYM_CACHE_LOCKS: dict[str, asyncio.Lock] = {}

# Cache for search results
_SEARCH_RESULT_CACHE: OrderedDict = OrderedDict()
_SEARCH_RESULT_CACHE_TTL: int = 600
_SEARCH_RESULT_CACHE_LOCK = asyncio.Lock()

# ── SearXNG engine health ─────────────────────────────────────────────────────
# SearXNG lists the engines that failed in every JSON response
# ("unresponsive_engines") but suspends them only for a short fixed time
# (search.suspended_times in its settings.yml: 180 s by default for "too many
# requests") and then queries them again, while the provider's own ban (Brave, Google,
# DuckDuckGo...) can last hours and grows if it keeps being hit. The tracker
# below keeps a longer, escalating ban per engine, restricts every query to
# the engines still available, and lets the tool say when none are left.

# SearXNG's English error text -> (first ban, longest ban), in seconds.
_ENGINE_BAN_POLICY: dict = {
    "too many requests": (15 * 60, 6 * 3600),
    "CAPTCHA": (3600, 24 * 3600),
    "access denied": (3600, 24 * 3600),
}
_ENGINE_TRANSIENT_LIMIT = 3  # consecutive non-ban errors before a pause
_ENGINE_TRANSIENT_PAUSE = 120  # seconds
_ENGINE_INVENTORY_TTL = 600  # seconds between reads of SearXNG's /config
_ENGINE_CATEGORY = "general"  # category SearXNG searches when no engine is named
_SEARXNG_MAX_CONCURRENT = 2  # simultaneous SearXNG queries
_SEARXNG_LOOP_STATE: dict = {"loop": None, "slots": None, "config_lock": None}


def _searxng_primitives() -> Tuple[asyncio.Semaphore, asyncio.Lock]:
    """Query semaphore and /config lock bound to the running event loop."""
    loop = asyncio.get_running_loop()
    if _SEARXNG_LOOP_STATE["loop"] is not loop:
        _SEARXNG_LOOP_STATE.update(
            loop=loop,
            slots=asyncio.Semaphore(_SEARXNG_MAX_CONCURRENT),
            config_lock=asyncio.Lock(),
        )
    return _SEARXNG_LOOP_STATE["slots"], _SEARXNG_LOOP_STATE["config_lock"]


def _format_duration(seconds: float) -> str:
    """Short human duration ('45 s', '15 min', '2 h 30 min'), minutes rounded up."""
    seconds = max(0, int(round(seconds)))
    if seconds < 60:
        return f"{seconds} s"
    minutes = (seconds + 59) // 60
    if minutes < 60:
        return f"{minutes} min"
    hours, rest = divmod(minutes, 60)
    return f"{hours} h" + (f" {rest} min" if rest else "")


def _format_clock(timestamp: float) -> str:
    """Wall-clock time of `timestamp` with its time zone, e.g. '23:42 UTC'."""
    return datetime.fromtimestamp(timestamp).astimezone().strftime("%H:%M %Z")


def _engine_health_path() -> str:
    """File holding the engine bans, inside Open WebUI's data directory."""
    base = os.environ.get("DATA_DIR") or os.path.abspath("./data")
    return os.path.join(base, "search_engine_health.json")


class SearxngEngineHealth:
    """Availability of each SearXNG engine, shared by every call of the tool.

    The inventory (enabled engines of the searched category) comes from
    SearXNG's /config; while it has never been read, the engines seen in
    responses stand in for it to tell whether any engine is left. Each
    response's "unresponsive_engines" updates the state: provider bans ("too
    many requests", "CAPTCHA", "access denied") block the engine for a time
    that doubles with each consecutive ban, and a run of transient errors
    pauses it briefly. When a ban expires, a single query probes the engine
    before it rejoins the others. The state is saved to disk so restarting
    Open WebUI does not forget active bans.
    """

    def __init__(self, path: str, clock: Callable[[], float] = time.time):
        self.path = path
        self.clock = clock
        self.inventory: List[str] = []
        self.inventory_time = 0.0
        self.seen: set = set()
        self.engines: dict = {}
        self._probing: set = set()
        self._warned_unrestricted = False
        self._lock = threading.Lock()
        self._load()

    # ── Persistence ──

    def _load(self) -> None:
        """Restore the inventory and the engine states, ignoring a bad file."""
        try:
            with open(self.path, encoding="utf-8") as fh:
                data = json.load(fh)
            inventory = [str(name) for name in data.get("inventory", [])]
            seen = {str(name) for name in data.get("seen", [])}
            engines = {
                str(name): {
                    "reason": state.get("reason"),
                    "kind": state.get("kind"),
                    "strikes": int(state.get("strikes", 0)),
                    "until": float(state.get("until", 0.0)),
                    "errors": int(state.get("errors", 0)),
                }
                for name, state in data.get("engines", {}).items()
            }
        except FileNotFoundError:
            return
        except Exception as e:
            logger.warning(f"Ignoring unreadable engine health file {self.path}: {e}")
            return
        # The saved inventory is a fallback; /config is read again before use.
        self.inventory, self.seen, self.engines = inventory, seen, engines

    def _save(self) -> None:
        """Write the state atomically (temporary file, then rename)."""
        payload = {
            "version": 1,
            "inventory": self.inventory,
            "seen": sorted(self.seen),
            "engines": self.engines,
        }
        try:
            os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
            tmp_path = f"{self.path}.{os.getpid()}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            os.replace(tmp_path, self.path)
        except Exception as e:
            logger.warning(f"Could not save engine health to {self.path}: {e}")

    # ── Inventory ──

    def inventory_is_stale(self) -> bool:
        """True when /config should be read again."""
        return self.clock() - self.inventory_time > _ENGINE_INVENTORY_TTL

    def set_inventory(self, names: List[str]) -> None:
        """Replace the list of engines the searched category may use."""
        with self._lock:
            self.inventory_time = self.clock()
            inventory = sorted(set(names))
            if inventory != self.inventory:
                self.inventory = inventory
                self._save()

    def postpone_inventory(self, seconds: float = 60) -> None:
        """After a failed /config read, try again in `seconds`, not on every query."""
        self.inventory_time = self.clock() - _ENGINE_INVENTORY_TTL + seconds

    # ── Selection ──

    def known(self) -> List[str]:
        """Engines to account for: the /config inventory, else those seen in responses."""
        return self.inventory or sorted(self.seen)

    def blocked(self) -> List[Tuple[str, dict]]:
        """Known engines that may not be queried now, soonest release first."""
        now = self.clock()
        rows = [
            (name, self.engines[name])
            for name in self.known()
            if name in self.engines and self.engines[name]["until"] > now
        ]
        return sorted(rows, key=lambda row: row[1]["until"])

    def all_blocked(self) -> bool:
        """True when engines are known and none of them may be queried."""
        known = self.known()
        return bool(known) and len(self.blocked()) == len(known)

    def select(self) -> Optional[List[str]]:
        """Engines the next query may use: [] if none, None to let SearXNG choose.

        None means the inventory is unknown, so no restriction can be built.
        An engine whose ban has just expired goes to one query only (its
        probe); concurrent queries skip it until that probe reports back.
        """
        if not self.inventory:
            return [] if self.all_blocked() else None
        now = self.clock()
        chosen = []
        with self._lock:
            for name in self.inventory:
                state = self.engines.get(name)
                if state and state["until"] > now:
                    continue
                if state and state["strikes"]:
                    if name in self._probing:
                        continue
                    self._probing.add(name)
                chosen.append(name)
        return chosen

    def release(self, names: Optional[List[str]]) -> None:
        """Forget the probes of a query that ended without a SearXNG response."""
        with self._lock:
            self._probing.difference_update(names or [])

    # ── Recording ──

    def record(self, queried: Optional[List[str]], data: dict) -> List[str]:
        """Update the states from one SearXNG JSON response; return status lines.

        `queried` is the engine list sent with the query (None when SearXNG
        chose them itself); engines in it that did not fail count as healthy.
        """
        now = self.clock()
        failed: dict = {}
        for entry in data.get("unresponsive_engines") or []:
            if isinstance(entry, (list, tuple)) and len(entry) >= 2:
                failed[str(entry[0])] = str(entry[1])
        responded = set()
        for result in data.get("results") or []:
            if isinstance(result, dict):
                names = result.get("engines") or (
                    [result["engine"]] if result.get("engine") else []
                )
                responded.update(str(name) for name in names)
        reported = responded | set(failed)
        events: List[str] = []
        with self._lock:
            outside = reported - set(queried) if queried is not None else set()
            if outside and not self._warned_unrestricted:
                self._warned_unrestricted = True
                logger.warning(
                    "SearXNG used engines outside the `engines` list sent "
                    f"({', '.join(sorted(outside))}): a `categories` parameter in "
                    "SEARXNG_BASE_URL, or categories locked in SearXNG's settings.yml, "
                    "overrides it, so blocked engines can still be queried."
                )
            changed = bool(failed) or not reported <= self.seen
            self.seen |= reported
            for name, message in sorted(failed.items()):
                event = self._register_failure(name, message, now)
                if event:
                    events.append(event)
            healthy = (set(queried) if queried is not None else responded) - set(failed)
            for name in sorted(healthy):
                state = self.engines.pop(name, None)
                if state is None:
                    continue
                changed = True
                if state["strikes"] or state["until"] > 0:
                    events.append(f"✅ SearXNG engine '{name}' is responding again.")
            self._probing.difference_update(queried or [])
            self._probing.difference_update(failed)
            if changed:
                self._save()
        return events

    def _register_failure(self, name: str, message: str, now: float) -> Optional[str]:
        """Apply one engine failure reported by SearXNG; return a status line or None."""
        suspended = message.startswith("Suspended: ")
        reason = message[len("Suspended: ") :] if suspended else message
        policy = next(
            (key for key in _ENGINE_BAN_POLICY if key.lower() in reason.lower()), None
        )
        state = self.engines.setdefault(
            name,
            {"reason": None, "kind": None, "strikes": 0, "until": 0.0, "errors": 0},
        )
        if state["until"] > now:
            # Already blocked: a query sent before the block started, or
            # SearXNG ignoring the engine list. The block stands unchanged.
            return None
        if policy is None:
            # Timeouts, network and parsing errors are not bans, but a run of
            # them pauses the engine instead of retrying it on every query.
            if suspended:
                return None
            state["errors"] += 1
            if state["errors"] < _ENGINE_TRANSIENT_LIMIT:
                return None
            state.update(
                reason=reason,
                kind="pause",
                until=now + _ENGINE_TRANSIENT_PAUSE,
                errors=0,
            )
            return (
                f"⏸️ SearXNG engine '{name}' paused for {_format_duration(_ENGINE_TRANSIENT_PAUSE)} "
                f"after {_ENGINE_TRANSIENT_LIMIT} consecutive errors ({reason})."
            )
        first, longest = _ENGINE_BAN_POLICY[policy]
        if suspended:
            # SearXNG skipped the engine without contacting the provider: no
            # new strike, but the engine stays blocked one more period.
            state["strikes"] = max(state["strikes"], 1)
        else:
            state["strikes"] += 1
        duration = min(first * 2 ** (state["strikes"] - 1), longest)
        state.update(reason=policy, kind="ban", until=now + duration, errors=0)
        return (
            f"⛔ SearXNG engine '{name}' blocked by its provider ({policy}) for "
            f"~{_format_duration(duration)}, until {_format_clock(now + duration)} "
            f"(consecutive block #{state['strikes']})."
        )

    # ── Reporting ──

    def status_note(self) -> str:
        """One line naming the engines blocked right now, or '' when none are."""
        now = self.clock()
        parts = [
            f"{name} ({state['reason']}, ~{_format_duration(state['until'] - now)})"
            for name, state in self.blocked()
        ]
        return f"Blocked search engines: {', '.join(parts)}." if parts else ""

    def unavailable_message(self) -> str:
        """Tool result for when no engine can be queried, or '' if one can."""
        if not self.all_blocked():
            return ""
        now = self.clock()
        rows = self.blocked()
        lines = []
        for name, state in rows:
            what = (
                "paused after repeated errors"
                if state["kind"] == "pause"
                else f"blocked by its provider, consecutive block #{state['strikes']}"
            )
            lines.append(
                f"- {name}: {state['reason']}; {what}; for ~"
                f"{_format_duration(state['until'] - now)} more (until {_format_clock(state['until'])})"
            )
        scope = (
            "every search engine enabled in SearXNG"
            if self.inventory
            else "every search engine SearXNG has reported so far (its engine list "
            "could not be read from /config)"
        )
        earliest = rows[0][1]["until"]
        return (
            f"Web search is unavailable right now: {scope} is blocked by its "
            "provider or paused after errors. The times are estimates; a "
            "provider's real ban can last longer.\n"
            + "\n".join(lines)
            + f"\nEarliest retry: in ~{_format_duration(earliest - now)} "
            f"({_format_clock(earliest)}). Until then this tool returns this same "
            "message without contacting any engine, so do not call it again with a "
            "query before that time. Answer from your own knowledge and tell the user "
            "that web search is temporarily unavailable, or ask the user for specific "
            "URLs: fetching URLs (empty query, urls set) still works."
        )


_ENGINE_HEALTH = SearxngEngineHealth(_engine_health_path())

# ── Per-turn search ledger ────────────────────────────────────────────────────
# Open WebUI keeps calling a tool while the model asks for it (up to
# CHAT_RESPONSE_MAX_TOOL_CALL_ITERATIONS, 1024 by default) and only stops early
# when the same call fails twice in a row. The ledger remembers what one
# assistant turn (chat_id + message_id) has already searched, so a repeated
# search and searches after too many fruitless ones are refused at once,
# without SearXNG or LLM calls, as failed results ("Error: ...").

_TURN_LEDGER: OrderedDict = OrderedDict()
_TURN_LEDGER_MAX = 256  # turns remembered
_TURN_LEDGER_TTL = 3 * 3600  # seconds a turn is remembered


def _turn_request_key(query: str, urls: Optional[List[str]]) -> str:
    """Identity of one call: its query words (any order, any punctuation) and URLs."""
    words = sorted(set(re.findall(r"\w+", (query or "").lower())))
    targets = sorted(
        {u.strip().rstrip("/").lower() for u in (urls or []) if u and u.strip()}
    )
    return " ".join(words) + " | " + " ".join(targets)


class _SearchTurn:
    """What one assistant turn has searched and how it went."""

    def __init__(self, now: float):
        self.requests: Dict[str, Optional[bool]] = {}  # key -> useful (None: running)
        self.fruitless = 0  # searches that returned no useful content
        self.calls = 0  # calls admitted and run
        self.touched = now

    def admit(
        self, key: str, has_query: bool, max_fruitless: int, max_calls: int
    ) -> Optional[str]:
        """Register a call; return why it is refused ("duplicate", "closed", "limit") or None."""
        if key in self.requests:
            return "duplicate"
        if has_query and self.fruitless >= max_fruitless:
            return "closed"
        if self.calls >= max_calls:
            return "limit"
        self.requests[key] = None
        self.calls += 1
        return None

    def record(
        self, key: str, has_query: bool, useful: bool, max_fruitless: int
    ) -> bool:
        """Store a call's outcome; True when this outcome closes searching for the turn."""
        self.requests[key] = useful
        if has_query and not useful:
            self.fruitless += 1
            return self.fruitless == max_fruitless
        return False


def _search_turn(
    chat_id: Optional[str], message_id: Optional[str]
) -> Optional[_SearchTurn]:
    """The ledger entry of the current turn, or None when Open WebUI gave no ids."""
    if not chat_id or not message_id:
        return None
    now = time.time()
    while _TURN_LEDGER:
        oldest_key, oldest = next(iter(_TURN_LEDGER.items()))
        if (
            now - oldest.touched <= _TURN_LEDGER_TTL
            and len(_TURN_LEDGER) < _TURN_LEDGER_MAX
        ):
            break
        del _TURN_LEDGER[oldest_key]
    key = (str(chat_id), str(message_id))
    turn = _TURN_LEDGER.pop(key, None) or _SearchTurn(now)
    turn.touched = now
    _TURN_LEDGER[key] = turn  # most recently used last
    return turn


def _turn_refusal_message(kind: str, max_fruitless: int, max_calls: int) -> str:
    """Tool result for a refused call; the "Error:" prefix marks it failed in Open WebUI."""
    fetch_hint = (
        "To read one specific page you know (official documentation, a PEP, an RFC, "
        "a specification), call this tool with an empty query and that URL in `urls`."
    )
    if kind == "duplicate":
        return (
            "Error: this exact search was already run in this turn, so it was not run "
            "again; its result is in an earlier tool result. Do not repeat searches. "
            f"{fetch_hint} Otherwise answer the user with what you already have."
        )
    if kind == "closed":
        return (
            f"Error: web search is closed for this turn after {max_fruitless} searches "
            "that found nothing useful, so this search was not run. Do not search "
            f"again in this turn. {fetch_hint} Otherwise answer the user now from your "
            "own knowledge and say that the web search did not return useful results."
        )
    return (
        f"Error: the limit of {max_calls} calls of this tool per turn was reached, so "
        "this call was not run. Answer the user now with the results you already have."
    )


# Local tiktoken cache (fallback)
_TIKTOKEN_CACHE_LOCAL: dict = {}
_TIKTOKEN_LOCK = threading.Lock()  # Thread safety for local tokenizer cache


def _get_tiktoken_enc_local(model: str = "gpt-4"):
    with _TIKTOKEN_LOCK:
        if model not in _TIKTOKEN_CACHE_LOCAL:
            try:
                _TIKTOKEN_CACHE_LOCAL[model] = tiktoken.encoding_for_model(model)
            except KeyError:
                _TIKTOKEN_CACHE_LOCAL[model] = tiktoken.get_encoding("cl100k_base")
        return _TIKTOKEN_CACHE_LOCAL[model]


def _get_enc(model: str = "gpt-4"):
    if _SHARED_RESOURCES_AVAILABLE:
        return _shared_get_tiktoken_encoding(model)
    return _get_tiktoken_enc_local(model)


# ── Global singleton for SentenceTransformer (used only when shared_resources is absent) ──
_EMBEDDER_INSTANCE = None
_EMBEDDER_LOCK = threading.Lock()


# ── Lexical ranking (used when the USE_EMBEDDINGS valve is off) ───────────────
# BM25 and shingle overlap replace the CPU embedder for the URL pre-filter, the
# page-cache lookup and deduplication. They cost milliseconds of CPU, so the
# cores and memory bandwidth stay with llama.cpp, whose MoE experts run on the
# CPU (--n-cpu-moe); the semantic judgement stays with the LLM on the GPU.

_QUERY_STOPWORDS = frozenset(
    {
        "de",
        "la",
        "el",
        "los",
        "las",
        "del",
        "en",
        "y",
        "o",
        "un",
        "una",
        "the",
        "of",
        "and",
        "or",
        "a",
        "an",
        "is",
        "que",
        "se",
        "su",
        "con",
        "por",
        "para",
        "al",
        "lo",
        "como",
        "sin",
        "sobre",
        "entre",
        "hacia",
        "hasta",
        "desde",
        "durante",
        "mediante",
    }
)
_LEXICAL_STOPWORDS = _QUERY_STOPWORDS | frozenset(
    {
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "at",
        "from",
        "as",
        "are",
        "be",
        "was",
        "it",
        "this",
        "that",
        "what",
        "how",
        "es",
        "son",
        "le",
        "les",
        "mas",
        "pero",
        "sus",
        "este",
        "esta",
        "esto",
    }
)
_LEXICAL_WORD_RE = re.compile(r"\w+")

try:  # direct dependency of crawl4ai, so present whenever this tool installs
    import snowballstemmer as _snowballstemmer
except ImportError:  # ranking still works, just without stemming
    _snowballstemmer = None
_STEMMER_LOCAL = threading.local()


@functools.lru_cache(maxsize=65536)
def _stem(word: str) -> str:
    """English Snowball stem ('threaded', 'threads' -> 'thread').

    Identity when snowballstemmer is missing. Stemmer objects keep state
    between calls, so each thread gets its own.
    """
    if _snowballstemmer is None:
        return word
    stemmer = getattr(_STEMMER_LOCAL, "stemmer", None)
    if stemmer is None:
        stemmer = _STEMMER_LOCAL.stemmer = _snowballstemmer.stemmer("english")
    return stemmer.stemWord(word)


def _lexical_terms(text: str, stem: bool = True) -> List[str]:
    """Lower-cased, accent-folded word terms without stopwords or 1-char words."""
    folded = unicodedata.normalize("NFKD", text.lower())
    folded = "".join(ch for ch in folded if not unicodedata.combining(ch))
    words = [
        w
        for w in _LEXICAL_WORD_RE.findall(folded)
        if len(w) > 1 and w not in _LEXICAL_STOPWORDS
    ]
    return [_stem(w) for w in words] if stem else words


def _bm25_scores(
    query_terms: List[str],
    docs_terms: List[List[str]],
    k1: float = 1.5,
    b: float = 0.75,
) -> List[float]:
    """Okapi BM25 of each document, scaled by its query-term coverage.

    IDF comes from `docs_terms`. The coverage factor (Lucene's classic
    "coord") makes a page that matches most query terms beat one that
    repeats a single term, e.g. "free" on a free-games page.
    """
    n_docs = len(docs_terms)
    if not n_docs or not query_terms:
        return [0.0] * n_docs
    avgdl = (sum(len(d) for d in docs_terms) / n_docs) or 1.0
    df: Counter = Counter()
    for terms in docs_terms:
        df.update(set(terms))
    unique_query = set(query_terms)
    idf = {
        t: math.log(1.0 + (n_docs - df[t] + 0.5) / (df[t] + 0.5)) for t in unique_query
    }
    scores = []
    for terms in docs_terms:
        tf = Counter(terms)
        norm = k1 * (1.0 - b + b * len(terms) / avgdl)
        matched = [t for t in unique_query if tf[t]]
        bm25 = sum(idf[t] * tf[t] * (k1 + 1.0) / (tf[t] + norm) for t in matched)
        scores.append(bm25 * len(matched) / len(unique_query))
    return scores


_RELEVANCE_PASSAGE_CHARS = 300  # page text shown to the relevance judge
_GENERIC_TOPICS = {"Content", "Information", "Extracted information"}


def _text_passages(text: str, size: int) -> List[str]:
    """Paragraph-aligned passages of at most `size` characters, whitespace collapsed."""
    passages: List[str] = []
    current = ""
    for paragraph in re.split(r"\n\s*\n", text):
        for piece in textwrap.wrap(" ".join(paragraph.split()), size) or []:
            if current and len(current) + 1 + len(piece) > size:
                passages.append(current)
                current = piece
            else:
                current = f"{current} {piece}".strip()
    if current:
        passages.append(current)
    return passages


def _relevance_fragment(
    item: dict, query: str, size: int = _RELEVANCE_PASSAGE_CHARS
) -> str:
    """What the relevance judge sees of a page: its title and its passage closest to the query.

    A page often starts with navigation, a table of contents or metadata
    (documentation, PEPs, wikis); judged on that start, a page about the query
    looks like noise. The passage is chosen with BM25 against the query; with
    no word in common, the page start is used.
    """
    passages = _text_passages(item.get("summary", "") or "", size)
    best = passages[0] if passages else ""
    query_terms = _lexical_terms(query)
    if len(passages) > 1 and query_terms:
        scores = _bm25_scores(query_terms, [_lexical_terms(p) for p in passages])
        top = max(range(len(passages)), key=scores.__getitem__)
        if scores[top] > 0:
            best = passages[top]
    title = " ".join(str(item.get("topic") or "").split())
    if title.startswith("From cache:") or title in _GENERIC_TOPICS:
        title = ""
    return f"[{title[:120]}] {best}" if title else best


def _json_array_format(item_schema: dict, min_items: int, max_items: int) -> dict:
    """OpenAI-style `response_format` constraining the reply to a JSON array.

    llama.cpp compiles the schema into a grammar, so the model cannot emit
    more or fewer items than allowed nor run on past the closing bracket.
    """
    return {
        "type": "json_schema",
        "json_schema": {
            "name": "result",
            "strict": True,
            "schema": {
                "type": "array",
                "items": item_schema,
                "minItems": min_items,
                "maxItems": max_items,
            },
        },
    }


def _word_shingles(text: str, size: int = 3) -> set:
    """Set of `size`-word shingles of `text` (its terms if shorter).

    Unstemmed: near-duplicate detection needs no morphology, and pages are
    long, so this skips the stemmer's cost on the event loop.
    """
    terms = _lexical_terms(text, stem=False)
    if len(terms) < size:
        return {tuple(terms)} if terms else set()
    return {tuple(terms[i : i + size]) for i in range(len(terms) - size + 1)}


class ArticleData(BaseModel):
    topic: str
    summary: str


class ResearchCrawlMode:
    PSEUDO_ADAPTIVE = "pseudo_adaptive"
    LLM_GUIDED = "llm_guided"
    BFS_DEEP = "bfs_deep"
    RESEARCH_FILTER = "research_filter"


class Tools:
    """Open WebUI tool: web search plus page crawling, returning page text to the model.

    Entry point: `search_and_crawl`, the only public method (Open WebUI exposes
    every public method as a tool). One call runs these stages, in this order:

    1. Turn ledger (`search_and_crawl`): refuse a request already run in this
       turn, or any call once the turn has spent its budget, so the model cannot
       loop on searches.
    2. `_search_and_crawl`, the body:
       a. No query: fetch the given `urls` directly and return them (raw files
          over HTTP, pages through Crawl4AI); no search and no relevance judge.
       b. `_prepare_search_urls`: query -> ordered URL list. Search (SearXNG
          and/or Open WebUI native), domain/static/HTTP checks, lexical or
          semantic ranking (list order becomes the crawl rank), drop URLs the
          cache filter rejected before, then the LLM URL filter (URL + title).
       c. Raw source files (GitHub blobs, .py, .json, ...) are fetched as text;
          the remaining URLs are crawled.
       d. Round loop (one round unless MAX_REFINEMENT_ROUNDS > 0): normal crawl
          (`_run_normal_crawl`) or link-following research crawl
          (`_run_research_crawl`), then the relevance judge
          (`_evaluate_content_relevance`) drops pages that do not address the
          query. Extra rounds search again with a reformulated query.
       e. Normalise, deduplicate, show media, return the items.
    3. `_emit_sources`: one citation per returned page, so the sources the user
       sees are exactly the pages the model read.
    4. Ledger record: a call without useful results counts toward closing the turn.

    Crawling (`_crawl_urls_with_cache`): cached URLs are served as their best
    chunks; the rest get a token budget that decays with rank
    (`_compute_token_budget`), are crawled in parallel batches through Crawl4AI
    (`_crawl_url`), trimmed to that budget (`_process_single_page`) and cached.
    The cache filter LLM then marks irrelevant chunks and excludes useless URLs
    from later searches; it never changes what the current call returns.

    Side LLM calls in a default search: homonym detection (cached per query),
    the URL filter and the relevance judge (one call per 10 URLs or items each),
    and the cache filter (one per crawled page). Query expansion and reformulation are off by default.
    """

    class Valves(BaseModel):
        INITIAL_RESPONSE: str = Field(
            title="Initial delta response",
            default="I'm going to search it on the internet using SearXNG....",
        )
        USE_NATIVE_SEARCH: bool = Field(default=False)
        SEARCH_WITH_SEARXNG: bool = Field(default=True)
        SEARXNG_BASE_URL: str = Field(
            default="http://host.docker.internal:8888/search?format=json&q=<query>"
        )
        SEARXNG_API_TOKEN: str = Field(default="")
        SEARXNG_LANGUAGE: str = Field(
            default="",
            description="SearXNG `language` sent with every query (e.g. 'en', 'es', 'all'). Empty: detected per query (Spanish if it has Spanish accents or function words, else English).",
        )
        SEARXNG_METHOD: Literal["GET", "POST"] = Field(default="GET")
        SEARXNG_TIMEOUT: int = Field(default=30)
        SEARXNG_MAX_RESULTS: int = Field(default=10)
        PREFLIGHT_TIMEOUT: int = Field(default=5)
        CRAWL4AI_BASE_URL: str = Field(default="http://host.docker.internal:11235")
        CRAWL4AI_API_TOKEN: str = Field(
            default="",
            description="Bearer token for the Crawl4AI server (required since Crawl4AI 0.9: without it the server only listens on loopback). Leave empty to use the CRAWL4AI_API_TOKEN environment variable of the Open WebUI container.",
        )
        CRAWL4AI_USER_AGENT: str = Field(
            default="Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/134.1.2.3 Safari/537.36"
        )
        CRAWL4AI_TIMEOUT: int = Field(default=60)
        CRAWL4AI_BATCH: int = Field(default=5)
        CRAWL4AI_MAX_URLS: int = Field(default=20)
        CRAWL4AI_MAX_URLS_FORCE: bool = Field(default=False)
        CRAWL4AI_PARALLEL_BATCHES: int = Field(default=3, ge=1, le=10)
        CRAWL4AI_MAX_TOKENS: int = Field(default=4000)
        CRAWL4AI_TOKEN_DECAY_ALPHA: float = Field(default=0.7, ge=0.0, le=2.0)
        CRAWL4AI_FULL_BUDGET_PAGES: int = Field(
            default=5,
            ge=1,
            description="Pages crawled together that share one rank in the token-budget decay: the first group gets the full CRAWL4AI_MAX_TOKENS each, the next group the second rank's budget, and so on. Search ranking is not reliable enough to bet everything on the first result, so the top pages are read in full before the budget decays.",
        )
        CRAWL4AI_MIN_PAGE_TOKEN_BUDGET: int = Field(default=700, ge=0)
        CRAWL4AI_EXTERNAL_DOMAINS: bool = Field(default=False)
        CRAWL4AI_EXCLUDE_DOMAINS: str = Field(default="")
        CRAWL4AI_EXCLUDE_SOCIAL_MEDIA_DOMAINS: str = Field(
            default="facebook.com,twitter.com,x.com,linkedin.com,instagram.com,pinterest.com,tiktok.com,snapchat.com,reddit.com"
        )
        CRAWL4AI_EXCLUDE_IMAGES: Literal["None", "External", "All"] = Field(
            default="All"
        )
        CRAWL4AI_WORD_COUNT_THRESHOLD: int = Field(default=50)
        CRAWL4AI_TEXT_ONLY: bool = Field(default=True)
        LLM_INSTRUCTION: str = Field(
            default="""Focus on extracting the core content. Summarize lengthy sections into concise points
            Include:
            - Key concepts and explanations
            - Important examples
            - Critical details that enhance understanding
            - Data from tables that support the main content
            - Any relevant data snippets
            Exclude:
            - Navigation elements
            - Sidebars
            - Footer content
            - Marketing or promotional material
            - Advertisements
            - User comments
            - Any other non-essential information
            Format the output as clean markdown with proper code blocks and headers.
            """
        )
        CRAWL4AI_MIN_IMAGE_SCORE: int = Field(default=6, ge=0, le=10)
        CRAWL4AI_VALIDATE_IMAGES: bool = Field(default=True)
        CRAWL4AI_DISPLAY_MEDIA: bool = Field(default=True)
        CRAWL4AI_MAX_MEDIA_ITEMS: int = Field(default=5)
        CRAWL4AI_DISPLAY_THUMBNAILS: bool = Field(default=False)
        CRAWL4AI_THUMBNAIL_SIZE: int = Field(default=200)
        USE_QUERY_EXPANSION: bool = Field(
            default=False,
            description="Search 5 LLM-written variants of the query besides the query itself. Off: one SearXNG query per search, the query the calling model wrote; six times fewer requests to the search providers, which rate-limit and block bursts.",
        )
        USE_LLM_URL_FILTER: bool = Field(default=True)
        USE_SEMANTIC_FILTER: bool = Field(default=True)
        USE_EMBEDDINGS: bool = Field(
            default=False,
            description="Use the CPU embedder (sentence-transformers) for the URL pre-filter, the page-cache lookup and deduplication. Off: lexical BM25 / shingle overlap, so this tool never loads the embedder and leaves CPU cores and memory bandwidth to llama.cpp (whose MoE experts run on the CPU with --n-cpu-moe). The LLM keeps the semantic judgement (URL filter, relevance).",
        )
        USE_PAGE_CACHE: bool = Field(default=True)
        CACHE_FILTER_ENABLED: bool = Field(default=True)
        CACHE_REINDEX: bool = Field(default=False)
        RAW_FILE_FETCH_ENABLED: bool = Field(default=True)
        RAW_FILE_MAX_SIZE: int = Field(default=100_000)
        RAW_FILE_EXTENSIONS: str = Field(
            default=".py,.js,.ts,.jsx,.tsx,.json,.yaml,.yml,.toml,.cfg,.ini,.sh,.bash,.md,.txt,.csv,.log,.env,.xml,.java,.c,.cpp,.h,.rs,.go,.rb,.php,.sql,.r,.m,.swift,.kt,.scala,.lua,.vim,.dockerfile,.makefile,.gradle,.properties,.conf,.rst,.adoc,.tex,.bib,.svg,.graphql,.proto"
        )
        STATIC_URL_VALIDATION: bool = Field(default=False)
        MAX_EXPANDED_QUERIES: int = Field(default=5)
        SEMANTIC_FILTER_MAX_URLS: int = Field(default=None, ge=1)
        CACHE_TTL_HOURS: int = Field(default=6, ge=1)
        CHROMA_DB_PATH: str = Field(default="./chroma_cache")
        LLM_BASE_URL: str = Field(default="http://host.docker.internal:8080")
        LLM_API_TOKEN: str = Field(
            default="",
            description="Bearer token for the inference API. Leave empty to use the LLM_API_TOKEN environment variable of the Open WebUI container, or for an unauthenticated local server.",
        )
        LLM_PROVIDER: str = Field(
            default="llamacpp/Kwaipilot_KAT-Coder-V2.5-Dev-APEX-MTP-I-Compact-v2D-lite"
        )
        EXPANSION_LLM_PROVIDER: str = Field(
            default="llamacpp/Kwaipilot_KAT-Coder-V2.5-Dev-APEX-MTP-I-Compact-v2D-lite"
        )
        FILTER_LLM_PROVIDER: str = Field(
            default="llamacpp/Kwaipilot_KAT-Coder-V2.5-Dev-APEX-MTP-I-Compact-v2D-lite"
        )
        REFINEMENT_LLM_PROVIDER: str = Field(default="")
        RESEARCH_MODE_POLICY: Literal["always", "never", "auto"] = Field(default="auto")
        RESEARCH_STRATEGY_POLICY: Literal[
            "auto", "pseudo_adaptive", "llm_guided", "bfs_deep", "research_filter"
        ] = Field(default="auto")
        RELEVANCE_FILTER_ENABLED: bool = Field(default=True)
        RELEVANCE_THRESHOLD: float = Field(default=0.6, ge=0.0, le=1.0)
        SEARCH_TURN_MAX_FRUITLESS: int = Field(
            default=2,
            ge=1,
            description="Searches without useful content allowed in one assistant turn. After that, further searches in the turn are refused at once (fetching given URLs stays allowed), so the model cannot retry a failing search forever.",
        )
        SEARCH_TURN_MAX_CALLS: int = Field(
            default=6,
            ge=1,
            description="Calls of this tool run in one assistant turn; further calls are refused at once. Repeating a call already made in the turn is always refused.",
        )
        MAX_REFINEMENT_ROUNDS: int = Field(
            default=0,
            ge=0,
            le=5,
            description="Extra search rounds with an LLM-reformulated query when too little crawled content is relevant. 0: one search per call; the calling model, which has the conversation context, decides whether and how to search again.",
        )
        MORE_STATUS: bool = Field(default=True)
        DEBUG: bool = Field(default=True)
        PRELOAD_EMBEDDER: bool = Field(default=True)
        LLM_TEMPERATURE: float = Field(default=0.1)
        LLM_MAX_TOKENS: int = Field(default=2024)
        LLM_TOP_P: float = Field(default=None)
        LLM_FREQUENCY_PENALTY: float = Field(default=None)
        LLM_PRESENCE_PENALTY: float = Field(default=None)
        LLAMACPP_ENDPOINT_TYPE: str = Field(
            default="chat",
            description="Endpoint type for llama.cpp: 'chat' (default) or 'completion'.",
        )

    class UserValves(BaseModel):
        SEARXNG_MAX_RESULTS: Optional[int] = Field(default=None)
        CRAWL4AI_MAX_URLS: Optional[int] = Field(default=None)
        CRAWL4AI_DISPLAY_MEDIA: Optional[bool] = Field(default=None)
        CRAWL4AI_MAX_MEDIA_ITEMS: Optional[int] = Field(default=None)
        CRAWL4AI_DISPLAY_THUMBNAILS: Optional[bool] = Field(default=None)
        CRAWL4AI_THUMBNAIL_SIZE: Optional[int] = Field(default=None)
        RESEARCH_MODE: bool = Field(default=False)
        RESEARCH_CRAWL_MODE: Literal[
            "pseudo_adaptive", "llm_guided", "bfs_deep", "research_filter"
        ] = Field(default="pseudo_adaptive")
        RESEARCH_KEYWORD_WEIGHT: float = Field(default=0.7)
        RESEARCH_MAX_DEPTH: int = Field(default=2, le=10)
        RESEARCH_BATCH_SIZE: int = Field(default=5)
        RESEARCH_LLM_LINK_SELECTION: bool = Field(default=True)
        RESEARCH_INCLUDE_EXTERNAL: bool = Field(default=False)

    def __init__(self):
        self.valves = self.Valves()
        self.user_valves = self.UserValves()

        self.crawl_counter = 0
        self.content_counter = 0
        self.pages_crawled = 0
        self.total_urls = 0
        self._detected_homonyms: Optional[List[str]] = None
        self.stats_lock = asyncio.Lock()
        self.status_lock = asyncio.Lock()
        self._cache_locks: dict[str, asyncio.Lock] = {}

        self._chroma_client = None
        self._cache_collection = None
        self._excluded_collection = None
        self._validation_session: Optional[aiohttp.ClientSession] = None
        self._visited_urls: set[str] = set()
        self._previous_queries: List[str] = []
        self._url_filter_rejected: List[Tuple[str, str]] = []

        # Semaphores to prevent resource exhaustion
        self._cache_filter_llm_sem = asyncio.Semaphore(
            2
        )  # Max 2 concurrent cache filter LLM calls
        self._image_validation_sem = asyncio.Semaphore(
            10
        )  # Max 10 concurrent image validations

        # Limit the number of pending cache filter tasks to avoid memory pressure
        self._pending_filter_tasks = 0
        self._pending_filter_lock = asyncio.Lock()
        self._max_pending_filter_tasks = 10

        self._configure()

        if self.valves.SEARCH_WITH_SEARXNG and self.valves.SEARXNG_BASE_URL:
            searxng_parsed_url = urlparse(self.valves.SEARXNG_BASE_URL)
            searxng_parsed_url_query = parse_qs(searxng_parsed_url.query)
            if "q" not in searxng_parsed_url_query:
                searxng_parsed_url_query["q"] = ["<query>"]
            if "format" in searxng_parsed_url_query:
                if searxng_parsed_url_query["format"][0] != "json":
                    searxng_parsed_url_query["format"][0] = "json"
            reconstructed_query = "&".join(
                [f"{key}={value[0]}" for key, value in searxng_parsed_url_query.items()]
            )
            self.valves.SEARXNG_BASE_URL = (
                f"{searxng_parsed_url.scheme}://{searxng_parsed_url.netloc}"
                f"{searxng_parsed_url.path}?{reconstructed_query}"
            )

        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search_and_crawl",
                    "description": (
                        "Search the web and crawl resulting pages to extract detailed content. "
                        "The returned content is already processed and ready to use. "
                        "You can combine it with your own knowledge when appropriate. "
                        "IMPORTANT: If the user provides URLs that point to raw source code files "
                        "(domains like raw.githubusercontent.com, gist.githubusercontent.com, raw.gitlab.com, "
                        "or URLs ending with .py, .js, .ts, .json, .yaml, .md, etc.), call this function with "
                        "an EMPTY query ('') and pass ALL those URLs in the 'urls' parameter. "
                        "Do NOT generate a search query for those. "
                        "Do not mention the internal name of this tool (search_and_crawl) in your final answer."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {
                                "type": "string",
                                "description": "The search query (e.g., 'latest AI developments', 'Python tutorial'). Leave empty when you only want to fetch specific URLs without searching the web.",
                                "default": "",
                            },
                            "urls": {
                                "type": "array",
                                "description": "Optional list of specific URLs to crawl in addition to search results",
                                "items": {"type": "string"},
                                "default": [],
                            },
                            "max_results": {
                                "type": "integer",
                                "description": "Maximum number of search results to crawl. Fewer results reduce token usage. Default uses valve setting (usually 20).",
                                "default": None,
                            },
                            "research_mode": {
                                "type": "boolean",
                                "description": "Enable deep crawling that follows links from the first results. Activate ONLY when the answer truly benefits from multiple in‑depth sources. Leave unset (null) to let the system auto‑decide based on query complexity. Setting to true costs many more tokens.",
                                "default": None,
                            },
                            "research_crawl_mode": {
                                "type": "string",
                                "description": "Crawling strategy if research_mode is true. Choose based on the nature of the topic...",
                                "default": None,
                            },
                        },
                    },
                },
            },
        ]

    def _as_tools(self) -> list[dict]:
        """OpenAI-style spec of this tool (informative; Open WebUI builds its own
        from the public methods and their docstrings, so this stays private)."""
        return self.tools

    # region ── Init helpers ──────────────────────────────────────────────────

    def _get_embedder(self):
        """Return the shared embedder singleton. Prefer shared_resources if available."""
        if _SHARED_RESOURCES_AVAILABLE:
            return _shared_get_embedder()
        global _EMBEDDER_INSTANCE
        if _EMBEDDER_INSTANCE is None:
            with _EMBEDDER_LOCK:
                if _EMBEDDER_INSTANCE is None:
                    try:
                        _EMBEDDER_INSTANCE = SentenceTransformer("all-MiniLM-L6-v2")
                        logger.info("Embedder model loaded (singleton)")
                    except Exception as e:
                        logger.error(f"Failed to load SentenceTransformer: {e}")
                        raise
        return _EMBEDDER_INSTANCE

    async def _embed(self, texts: List[str], max_chars: int = 0) -> np.ndarray:
        """Encode texts off the event loop.

        `encode` is CPU-bound and can take tens of seconds; called inline it
        freezes Open WebUI's event loop (every chat, not only this tool).
        `max_chars` > 0 truncates each text first, for callers that only need
        a coarse vector (e.g. near-duplicate detection on whole pages).
        """
        if max_chars > 0:
            texts = [t[:max_chars] for t in texts]
        embedder = self._get_embedder()
        return await asyncio.to_thread(embedder.encode, texts, convert_to_numpy=True)

    def _get_chroma_client(self):
        if _SHARED_RESOURCES_AVAILABLE:
            return _shared_get_chroma_client(self.valves.CHROMA_DB_PATH)
        if self._chroma_client is None:
            try:
                self._chroma_client = chromadb.PersistentClient(
                    path=self.valves.CHROMA_DB_PATH
                )
            except Exception as e:
                logger.error(f"Failed to initialize ChromaDB: {e}")
                raise
        return self._chroma_client

    def _get_cache_collection(self):
        # Chroma fixes one vector dimension per collection: lexical mode stores
        # 1-d placeholder vectors, so it gets a collection of its own. The name
        # is re-checked so toggling USE_EMBEDDINGS at runtime switches over.
        name = "page_cache" if self.valves.USE_EMBEDDINGS else "page_cache_lexical"
        if self._cache_collection is None or self._cache_collection.name != name:
            client = self._get_chroma_client()
            self._cache_collection = client.get_or_create_collection(
                name, embedding_function=None
            )
        return self._cache_collection

    def _get_excluded_collection(self):
        if self._excluded_collection is None:
            client = self._get_chroma_client()
            self._excluded_collection = client.get_or_create_collection(
                "excluded_urls", embedding_function=None
            )
        return self._excluded_collection

    async def _is_url_excluded(self, url: str) -> bool:
        try:
            col = self._get_excluded_collection()
            results = await anyio.to_thread.run_sync(
                lambda: col.get(where={"url": url})
            )
            if not results or not results["metadatas"]:
                return False
            ttl_seconds = self.valves.CACHE_TTL_HOURS * 3600
            now = time.time()
            for meta in results["metadatas"]:
                if now - meta.get("timestamp", 0) <= ttl_seconds:
                    return True
            await anyio.to_thread.run_sync(lambda: col.delete(ids=results["ids"]))
            return False
        except Exception as e:
            logger.error(f"Error checking exclusion for {url}: {e}")
            return False

    async def _mark_url_excluded(self, url: str) -> None:
        try:
            col = self._get_excluded_collection()
            existing = await anyio.to_thread.run_sync(
                lambda: col.get(where={"url": url})
            )
            if existing and existing["ids"]:
                await anyio.to_thread.run_sync(lambda: col.delete(ids=existing["ids"]))
            await anyio.to_thread.run_sync(
                lambda: col.add(
                    embeddings=[[0.0] * 384],
                    metadatas=[{"url": url, "timestamp": time.time()}],
                    ids=[f"excl_{url}"],
                )
            )
            logger.debug(f"URL excluded and marked: {url}")
        except Exception as e:
            logger.error(f"Error marking URL as excluded {url}: {e}")

    async def _clear_url_exclusion(self, url: str) -> None:
        try:
            col = self._get_excluded_collection()
            existing = await anyio.to_thread.run_sync(
                lambda: col.get(where={"url": url})
            )
            if existing and existing["ids"]:
                await anyio.to_thread.run_sync(lambda: col.delete(ids=existing["ids"]))
                logger.debug(f"Exclusion cleared for {url}")
        except Exception as e:
            logger.error(f"Error clearing exclusion for {url}: {e}")

    async def _get_validation_session(self) -> aiohttp.ClientSession:
        if self._validation_session is None or self._validation_session.closed:
            timeout = aiohttp.ClientTimeout(total=self.valves.PREFLIGHT_TIMEOUT)
            headers = {
                "User-Agent": self.valves.CRAWL4AI_USER_AGENT,
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            }
            self._validation_session = aiohttp.ClientSession(
                timeout=timeout, headers=headers
            )
        return self._validation_session

    async def _close_validation_session(self):
        if self._validation_session and not self._validation_session.closed:
            await self._validation_session.close()
            self._validation_session = None

    def _configure(self):
        in_docker = os.path.exists("/.dockerenv")
        if in_docker and self.valves.DEBUG:
            logger.info("Running in Docker environment")

        self._validate_url(self.valves.CRAWL4AI_BASE_URL, "CRAWL4AI_BASE_URL")
        self._validate_url(self.valves.SEARXNG_BASE_URL, "SEARXNG_BASE_URL")
        self._validate_url(self.valves.LLM_BASE_URL, "LLM_BASE_URL")

        self._validate_llm_provider()

        logger.info("Web Search and Crawl tool initialized with:")
        logger.info(f"  - Crawl4AI URL: {self.valves.CRAWL4AI_BASE_URL}")
        logger.info(f"  - LLM Provider: {self.valves.LLM_PROVIDER}")
        logger.info(f"  - LLM Base URL: {self.valves.LLM_BASE_URL}")
        logger.info(f"  - Native Search: {self.valves.USE_NATIVE_SEARCH}")
        logger.info(f"  - SearXNG: {self.valves.SEARCH_WITH_SEARXNG}")
        logger.info(f"  - Parallel batches: {self.valves.CRAWL4AI_PARALLEL_BATCHES}")
        logger.info(f"  - Semantic filter: {self.valves.USE_SEMANTIC_FILTER}")
        logger.info(
            f"  - Page cache: {self.valves.USE_PAGE_CACHE} (TTL: {self.valves.CACHE_TTL_HOURS}h)"
        )
        logger.info(f"  - ChromaDB path: {self.valves.CHROMA_DB_PATH}")

        if not self.valves.USE_EMBEDDINGS:
            logger.info(
                "  - Embeddings: off (lexical BM25; the embedder is never loaded)"
            )
        elif self.valves.PRELOAD_EMBEDDER:
            try:
                _ = self._get_embedder()
                logger.info("  - Embedder model preloaded successfully")
            except Exception as e:
                logger.warning(
                    f"Embedder model preload skipped (will load on first use): {e}"
                )
        else:
            logger.info("  - Embedder model preload disabled (will load on first use)")

    def _validate_url(self, url: str, name: str) -> None:
        if url and not url.startswith(("http://", "https://")):
            logger.warning(
                f"{name} is missing a protocol prefix (http:// or https://): '{url}'"
            )

    def _validate_llm_provider(self):
        provider = self.valves.LLM_PROVIDER
        if not provider:
            logger.warning("LLM_PROVIDER is not set.")
            return
        valid_prefixes = [
            "ollama/",
            "openai/",
            "openrouter/",
            "anthropic/",
            "azure/",
            "groq/",
            "cohere/",
        ]
        if any(provider.startswith(p) for p in valid_prefixes):
            return
        if (
            "11434" in self.valves.LLM_BASE_URL
            or "ollama" in self.valves.LLM_BASE_URL.lower()
        ):
            logger.warning(
                f"LLM_PROVIDER '{provider}' looks like an Ollama model but is missing the 'ollama/' prefix."
            )
        else:
            logger.warning(
                f"LLM_PROVIDER '{provider}' may be missing a provider prefix. Expected format: provider/model (e.g. openai/gpt-4o)"
            )

    # endregion

    # region ── Content Helpers ────────────────────────────────────────────────

    def _normalize_content(self, content_items: List[Any]) -> List[dict]:
        """Flatten crawled content into a list of {"topic", "summary"} items,
        keeping "source" when present; strings and nested lists are unwrapped.
        """
        normalized = []
        for item in content_items:
            if isinstance(item, dict):
                topic = item.get("topic", item.get("title", "Content"))
                summary = item.get("summary", item.get("content", ""))
                if isinstance(summary, list):
                    summary_texts = []
                    for s in summary:
                        if isinstance(s, dict):
                            sub_summary = s.get("summary", s.get("content", str(s)))
                            if isinstance(sub_summary, list):
                                for sub in sub_summary:
                                    if isinstance(sub, dict):
                                        summary_texts.append(
                                            sub.get("summary", str(sub))
                                        )
                                    else:
                                        summary_texts.append(str(sub))
                            else:
                                summary_texts.append(str(sub_summary))
                        else:
                            summary_texts.append(str(s))
                    summary = " ".join(summary_texts)
                elif isinstance(summary, dict):
                    summary = summary.get(
                        "summary", summary.get("content", str(summary))
                    )
                else:
                    summary = str(summary)
                entry = {"topic": str(topic), "summary": summary}
                if item.get("source"):
                    entry["source"] = str(item["source"])
                normalized.append(entry)
            elif isinstance(item, str):
                normalized.append({"topic": "Extracted information", "summary": item})
            elif isinstance(item, list):
                normalized.extend(self._normalize_content(item))
            else:
                normalized.append({"topic": "Content", "summary": str(item)})
        return normalized

    def _is_valid_crawl_url(self, url: str) -> bool:
        if not url or not isinstance(url, str):
            return False
        url_lower = url.lower()
        static_extensions = (
            ".css",
            ".js",
            ".json",
            ".xml",
            ".rss",
            ".atom",
            ".png",
            ".jpg",
            ".jpeg",
            ".gif",
            ".svg",
            ".webp",
            ".ico",
            ".pdf",
            ".zip",
            ".tar",
            ".gz",
            ".mp4",
            ".mp3",
            ".webm",
            ".woff",
            ".woff2",
            ".ttf",
            ".eot",
            ".map",
            ".txt",
        )
        wikipedia_exclude_patterns = (
            "/w/load.php",
            "/w/api.php",
            "/w/index.php?title=",
            "action=edit",
            "action=history",
            "action=raw",
            "action=info",
            "action=render",
            "action=submit",
            "action=delete",
            "action=protect",
            "action=unprotect",
            "action=move",
            "special:recentchanges",
            "special:whatlinkshere",
            "special:export",
            "special:permalink",
            "special:search",
            "special:userlogin",
            "special:createaccount",
            "special:upload",
            "oldid=",
            "diff=",
            "printable=yes",
            "mobileaction=",
            "veaction=edit",
            "section=",
            "#",
            ".wikipedia.org/wiki/special:",
            "simple.wikipedia.org",
            "m.wikipedia.org",
            "en.m.wikipedia.org",
            "es.m.wikipedia.org",
            "wikimedia.org",
        )
        reddit_exclude_patterns = (
            "/r/",
            "/user/",
            "/comments/",
            "/wiki/",
            "/message/",
            "/submit/",
            "/login/",
            "/register/",
            "/settings/",
            "/prefs/",
            "/r/all/",
            "/r/popular/",
            "?sort=",
            "?limit=",
            "?after=",
            "?before=",
            "?context=",
            "?depth=",
            "/api/",
            "/embed/",
            "/saved/",
            "/upvoted/",
            "/downvoted/",
            "/hidden/",
            "/gilded/",
            "/submitted/",
        )
        github_exclude_patterns = (
            "/raw/",
            "/blob/",
            "/commit/",
            "/commits/",
            "/issues/",
            "/pull/",
            "/pulls/",
            "/actions/",
            "/projects/",
            "/wiki/",
            "/releases/",
            "/tags/",
            "/branches/",
            "/insights/",
            "/settings/",
            "/security/",
            "/labels/",
            "/milestones/",
            "/discussions/",
            "/sponsor/",
            "/account/",
            "/orgs/",
            "/new/",
            "/edit/",
            "/delete/",
            ".patch",
            ".diff",
            "?tab=",
            "#readme",
        )
        general_exclude_patterns = (
            "/login",
            "/logout",
            "/signup",
            "/register",
            "/cart",
            "/checkout",
            "/wishlist",
            "/admin",
            "/dashboard",
            "/settings",
            "/preferences",
            "/api/",
            "/graphql",
            "/rest/",
            "/rpc/",
            "/feed",
            "/rss",
            "/atom",
            "/xmlrpc.php",
            "/cdn-cgi/",
            "/wp-json/",
            "/wp-content/",
            "?share=",
            "?utm_",
            "?ref=",
            "?source=",
            "javascript:",
            "mailto:",
            "tel:",
            "data:",
            ".git/",
            ".svn/",
            ".env/",
            ".idea/",
            "/amp/",
            "?format=amp",
            "/print/",
            "/mobile/",
            "/embed/",
            "/frame/",
            "/iframe/",
            "?iframe=",
            "/wiki/Wikipedia:",
            "/wiki/Portal:",
            "/wiki/Ayuda:",
            "/wiki/Especial:",
            "/wiki/Main_Page",
            "/wiki/Contents",
            "/wiki/Community_portal",
            "/wiki/Recent_changes",
            "/wiki/File:",
            "/wiki/Template:",
            "/wiki/Category:",
            "/wiki/Categor%C3%ADa",
            "/wiki/Help:",
            "/wiki/Special:",
        )
        if any(url_lower.endswith(ext) for ext in static_extensions):
            return False
        if "wikipedia.org" in url_lower:
            if any(pattern in url_lower for pattern in wikipedia_exclude_patterns):
                return False
            wiki_path = urlparse(url).path
            if not wiki_path.startswith("/wiki/") or len(wiki_path) < 7:
                return False
        if "reddit.com" in url_lower or "redd.it" in url_lower:
            if any(pattern in url_lower for pattern in reddit_exclude_patterns):
                return False
            if "/comments/" not in url_lower:
                return False
        if "github.com" in url_lower:
            if any(pattern in url_lower for pattern in github_exclude_patterns):
                return False
            if "/blob/" in url_lower:
                allowed_extensions = (".md", ".markdown", ".txt", ".rst", ".adoc")
                if not any(url_lower.endswith(ext) for ext in allowed_extensions):
                    return False
        if any(pattern in url_lower for pattern in general_exclude_patterns):
            return False
        if len(url) > 500:
            return False
        parsed_url = urlparse(url)
        if parsed_url.query:
            query_params = parse_qs(parsed_url.query)
            if len(query_params) > 10:
                return False
        return True

    async def _has_keywords(
        self,
        url: str,
        keywords: List[str],
        session: Optional[aiohttp.ClientSession] = None,
    ) -> bool:
        trusted_domains = ["wikipedia.org", "wikimedia.org"]
        for domain in trusted_domains:
            if domain in url:
                return True
        if "wikipedia.org" in url:
            invalid_patterns = [
                "/w/load.php",
                "action=edit",
                "action=history",
                "special:recentchanges",
            ]
            if any(pattern in url.lower() for pattern in invalid_patterns):
                return False
        try:
            if session is None:
                timeout = aiohttp.ClientTimeout(total=10)
                headers = {
                    "User-Agent": self.valves.CRAWL4AI_USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
                }
                async with aiohttp.ClientSession(timeout=timeout, headers=headers) as s:
                    async with s.get(url, allow_redirects=True) as resp:
                        if resp.status >= 400:
                            return False
                        content = await resp.content.read(
                            30 * 1024
                        )  # Reduced from 200 KB
                        html = content.decode("utf-8", errors="ignore").lower()
            else:
                async with session.get(url, allow_redirects=True) as resp:
                    if resp.status >= 400:
                        return False
                    content = await resp.content.read(30 * 1024)  # Reduced from 200 KB
                    html = content.decode("utf-8", errors="ignore").lower()
            title_match = re.search(r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE)
            title_text = title_match.group(1) if title_match else ""
            body_match = re.search(
                r"<body[^>]*>(.*?)</body>", html, re.IGNORECASE | re.DOTALL
            )
            body_text = ""
            if body_match:
                body_clean = re.sub(
                    r"<script[^>]*>.*?</script>",
                    "",
                    body_match.group(1),
                    flags=re.DOTALL | re.IGNORECASE,
                )
                body_clean = re.sub(
                    r"<style[^>]*>.*?</style>",
                    "",
                    body_clean,
                    flags=re.DOTALL | re.IGNORECASE,
                )
                body_text = re.sub(r"<[^>]+>", " ", body_clean)
                body_text = body_text[:5000]
            searchable_text = f"{title_text} {body_text}"
            matched = any(kw in searchable_text for kw in keywords)
            return matched
        except asyncio.TimeoutError:
            return True
        except Exception as e:
            return True

    def _is_html_url(self, url: str) -> bool:
        if not url or url.startswith(("javascript:", "mailto:", "tel:", "data:")):
            return False
        parsed = urlparse(url)
        path = parsed.path.rstrip("/")
        if not path or path == "/":
            return True
        last_segment = path.split("/")[-1]
        if "." not in last_segment:
            return True
        html_extensions = (
            ".html",
            ".htm",
            ".php",
            ".asp",
            ".aspx",
            ".jsp",
            ".jspx",
            ".do",
            ".action",
            ".cgi",
            ".pl",
            ".shtml",
            ".xhtml",
            ".cfm",
            ".phtml",
        )
        ext = "." + last_segment.split(".")[-1].lower()
        return ext in html_extensions

    async def _is_accessible_html(self, url: str) -> bool:
        if "wikipedia.org" in url:
            if self.valves.DEBUG:
                logger.debug(f"BYPASS: Wikipedia URL automatically accepted: {url}")
            return True
        try:
            session = await self._get_validation_session()
            # Use per‑request timeout to respect PREFLIGHT_TIMEOUT and sock_read
            per_request_timeout = aiohttp.ClientTimeout(
                total=self.valves.PREFLIGHT_TIMEOUT,
                sock_read=self.valves.PREFLIGHT_TIMEOUT // 2,
            )
            extra_headers = {
                "Accept-Language": "en-US,en;q=0.9",
                "Accept-Encoding": "gzip, deflate, br",
                "Connection": "keep-alive",
            }
            async with session.get(
                url,
                allow_redirects=True,
                timeout=per_request_timeout,
                headers=extra_headers,
            ) as resp:
                if resp.status >= 400:
                    if self.valves.DEBUG:
                        logger.debug(f"GET {url} -> status {resp.status}")
                    return False
                content_type = resp.headers.get("Content-Type", "").lower()
                if self.valves.DEBUG:
                    logger.debug(f"GET {url} -> Content-Type: {content_type}")
                if (
                    "text/html" in content_type
                    or "application/xhtml+xml" in content_type
                ):
                    return True
                chunk = b""
                async for data in resp.content.iter_chunked(1024):
                    chunk += data
                    if len(chunk) >= 10240:
                        break
                chunk_lower = chunk.lower()
                return (
                    b"<html" in chunk_lower
                    or b"<!doctype" in chunk_lower
                    or b"<?xml" in chunk_lower
                )
        except Exception as e:
            if self.valves.DEBUG:
                logger.debug(f"Error checking {url}: {str(e)}")
            return False

    async def _count_tokens(self, text: str, model: str = "gpt-4") -> int:
        return len(_get_enc(model).encode(text))

    async def _truncate_content(
        self, content: str, max_tokens: int, model: str = "gpt-4"
    ) -> str:
        """Truncate text to `max_tokens` tokens. Currently unused."""
        enc = _get_enc(model)
        tokens = enc.encode(content)
        if len(tokens) <= max_tokens:
            return content
        return (
            enc.decode(tokens[:max_tokens]) + "\n\n[Content truncated due to length...]"
        )

    def _fit_items_to_budget(self, items: List[dict], budget: int) -> List[dict]:
        """Cut the `summary` texts of `items` so their total stays within `budget` tokens.

        Earlier items keep their text first; each cut ends with a truncation
        marker, and items left without any budget are dropped. Truncating the
        texts (not the serialized JSON) keeps the result a valid item list.
        """
        enc = _get_enc("gpt-4")
        marker = "\n\n[Content truncated due to length...]"
        # Leave room for JSON keys, quotes and the other fields of each item.
        remaining = max(0, budget - 16 * len(items))
        fitted: List[dict] = []
        for item in items:
            text = item.get("summary", "")
            if not isinstance(text, str):
                fitted.append(item)
                continue
            if remaining <= 0:
                break
            ids = enc.encode(text)
            if len(ids) <= remaining:
                fitted.append(item)
                remaining -= len(ids)
                continue
            fitted.append({**item, "summary": enc.decode(ids[:remaining]) + marker})
            remaining = 0
        return fitted

    async def _estimate_llm_call_tokens(
        self, prompt: str, completion: str, model: str = "gpt-4"
    ) -> int:
        enc = _get_enc(model)
        return len(enc.encode(prompt)) + len(enc.encode(completion))

    # endregion

    # region ── Semantic Helpers (Chunking & Caching) ──────────────────────────

    _SENTENCE_END_RE = re.compile(r"(?<=[.!?¿¡…])\s+")

    def _chunk_text(self, text: str, max_tokens: int = 256) -> list:
        """Split `text` into chunks of at most `max_tokens` tokens.

        Sentences are packed greedily, as before. A sentence that exceeds the
        cap on its own -- typical of portal pages, whose headlines and menus
        carry no sentence punctuation -- is split by `_bounded_pieces`, so no
        chunk exceeds the cap. Unbounded chunks of thousands of tokens made
        each CPU embedding batch take tens of seconds.
        """
        enc = _get_enc("gpt-4")
        chunks: List[str] = []
        parts: List[str] = []
        used = 0
        for joiner, piece, n in self._bounded_pieces(text, max_tokens, enc):
            if parts:
                # The separator counts too once the piece is glued to the chunk.
                cost = len(enc.encode(joiner + piece)) if joiner else n
                if used + cost <= max_tokens:
                    parts.append(joiner + piece)
                    used += cost
                    continue
                chunks.append("".join(parts))
            parts, used = [piece], n
        if parts:
            chunks.append("".join(parts))
        return chunks

    def _bounded_pieces(
        self, text: str, max_tokens: int, enc: Any
    ) -> Iterator[Tuple[str, str, int]]:
        """Yield (joiner, piece, n_tokens) with every piece within `max_tokens`.

        Splits by sentence; an over-long sentence by line break; an over-long
        line by word; and a single over-long word (a giant URL or blob) into
        token windows. `joiner` is the separator that precedes the piece when
        it is packed after another one.
        """
        for sentence in self._SENTENCE_END_RE.split(text):
            n = len(enc.encode(sentence))
            if n <= max_tokens:
                if sentence.strip():
                    yield " ", sentence, n
                continue
            for line in sentence.split("\n"):
                n = len(enc.encode(line))
                if n <= max_tokens:
                    if line.strip():
                        yield "\n", line, n
                    continue
                for word in line.split():
                    ids = enc.encode(word)
                    if len(ids) <= max_tokens:
                        yield " ", word, len(ids)
                        continue
                    for i in range(0, len(ids), max_tokens):
                        window = ids[i : i + max_tokens]
                        yield "", enc.decode(window), len(window)

    _NOISE_KEYWORDS = {
        "cookie",
        "cookies",
        "analytics",
        "session",
        "ai_user",
        "ai_session",
        "google analytics",
        "microsoft clarity",
        "azure",
        "tracking",
        "gdpr",
        "consent",
        "banner",
        "popup",
        "subscribe",
        "newsletter",
        "advertisement",
        "sponsored",
        "marketing",
        "promotional",
        "footer",
        "sidebar",
        "navigation",
        "login",
        "signup",
        "register",
        "cart",
        "checkout",
        "wishlist",
        "privacidad",
        "términos",
        "condiciones",
        "uso de cookies",
    }

    def _get_query_words(self, query: str) -> set:
        words = re.findall(r"\w+", query.lower())
        return {w for w in words if len(w) > 2 and w not in _QUERY_STOPWORDS}

    def _is_noise_chunk(self, chunk: str, query_words: set) -> bool:
        if not query_words:
            return False
        lower = chunk.lower()
        has_noise = any(kw in lower for kw in self._NOISE_KEYWORDS)
        if not has_noise:
            return False
        has_query_words = any(qw in lower for qw in query_words)
        return not has_query_words

    async def _cache_page(
        self, url: str, markdown: Any, __event_emitter__: Callable[[dict], Any] = None
    ):
        """Store a crawled page in the page cache as chunks, all marked relevant.

        When CACHE_FILTER_ENABLED, also starts the cache filter for the page and
        returns its task (or None); the caller awaits it. Unchanged pages
        (same content hash) are not stored again.
        """
        if not isinstance(markdown, str):
            if isinstance(markdown, dict):
                for key in ("markdown", "raw_markdown", "fit_markdown", "text"):
                    if key in markdown and isinstance(markdown[key], str):
                        markdown = markdown[key]
                        break
                else:
                    logger.warning(
                        f"Skipping cache for {url}: markdown is dict without known text keys"
                    )
                    return None
            else:
                logger.warning(f"Skipping cache for {url}: markdown is not a string")
                return None
        if not markdown.strip():
            return None
        if self.valves.USE_EMBEDDINGS and not self._get_embedder():
            return None
        if not self._get_cache_collection():
            return None
        content_hash = hashlib.sha256(markdown.encode("utf-8")).hexdigest()
        filter_task = None
        try:
            existing = await anyio.to_thread.run_sync(
                lambda: self._get_cache_collection().get(where={"url": url})
            )
            if existing and existing["metadatas"]:
                if existing["metadatas"][0].get("content_hash") == content_hash:
                    logger.debug(f"Cache unchanged for {url}, skipping re‑cache")
                    return None
                await anyio.to_thread.run_sync(
                    lambda: self._get_cache_collection().delete(ids=existing["ids"])
                )
            chunks = self._chunk_text(markdown)
            if not chunks:
                return None
            if self.valves.CACHE_FILTER_ENABLED:
                # Throttle cache filter LLM calls to avoid overwhelming the model
                async with self._cache_filter_llm_sem:
                    # Check if we have too many pending filter tasks
                    async with self._pending_filter_lock:
                        if self._pending_filter_tasks >= self._max_pending_filter_tasks:
                            logger.debug(
                                f"Too many pending cache filter tasks, skipping filter for {url}"
                            )
                            should_filter = False
                        else:
                            self._pending_filter_tasks += 1
                            should_filter = True
                    if should_filter:
                        logger.info(f"Started cache filter for {url}")
                        filter_task = asyncio.create_task(
                            self._filter_and_update_cache(
                                url, chunks.copy(), __event_emitter__
                            )
                        )
                        filter_task.add_done_callback(
                            lambda _: self._decrement_filter_tasks()
                        )
                    else:
                        filter_task = None
            else:
                filter_task = None

            if self.valves.USE_EMBEDDINGS:
                embeddings = (await self._embed(chunks)).tolist()
            else:
                # Lexical mode ranks chunks with BM25 at lookup time; Chroma
                # still requires a vector per record, so store a placeholder.
                embeddings = [[0.0] for _ in chunks]
            now = time.time()
            ids = [f"{url}#{i}" for i in range(len(chunks))]
            metadatas = [
                {
                    "url": url,
                    "timestamp": now,
                    "chunk_index": i,
                    "content_hash": content_hash,
                    "source": "crawl4ai",
                    "relevant": True,
                }
                for i in range(len(chunks))
            ]
            lock = self._cache_locks.setdefault(url, asyncio.Lock())
            async with lock:
                await anyio.to_thread.run_sync(
                    lambda: self._get_cache_collection().add(
                        embeddings=embeddings,
                        documents=chunks,
                        metadatas=metadatas,
                        ids=ids,
                    )
                )
            logger.debug(f"Cached {len(chunks)} chunks for {url}")
        except Exception as e:
            logger.error(f"Error caching page {url}: {e}")
        finally:
            if url in self._cache_locks and not self._cache_locks[url].locked():
                del self._cache_locks[url]
        return filter_task

    def _decrement_filter_tasks(self):
        """Decrement the pending filter task counter when a filter task completes.

        Runs as a task done-callback, which cannot await; callbacks execute on
        the event loop thread, so the plain update needs no lock.
        """
        self._pending_filter_tasks = max(0, self._pending_filter_tasks - 1)

    async def _filter_and_update_cache(
        self,
        url: str,
        chunks: List[str],
        __event_emitter__: Callable[[dict], Any] = None,
    ):
        """Cache filter: ask the LLM which cached chunks of `url` are relevant and
        store the verdict in the chunk metadata.

        When no chunk is relevant, the URL is excluded: later searches skip it
        (_prepare_search_urls, _handle_cache_and_split). On an LLM error the chunks
        keep their default "relevant" mark.
        """
        try:
            # Throttle cache filter LLM calls to avoid overwhelming the model
            async with self._cache_filter_llm_sem:
                relevance = await self._filter_chunks_with_llm(chunks)
            if relevance is None or len(relevance) != len(chunks):
                logger.warning(
                    f"Cache filter for {url} returned invalid result; skipping update"
                )
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"⚠️ Cache filter skipped for {url} (LLM error)",
                                "done": False,
                            },
                        }
                    )
                return
            lock = self._cache_locks.get(url) or asyncio.Lock()
            self._cache_locks[url] = lock
            async with lock:
                col = self._get_cache_collection()
                existing = await anyio.to_thread.run_sync(
                    lambda: col.get(where={"url": url})
                )
                if not existing or not existing["ids"]:
                    return
                ids = existing["ids"]
                metadatas = existing["metadatas"]
                for idx, meta in enumerate(metadatas):
                    chunk_idx = meta.get("chunk_index", idx)
                    if chunk_idx < len(relevance):
                        meta["relevant"] = relevance[chunk_idx]
                await anyio.to_thread.run_sync(
                    lambda: col.update(ids=ids, metadatas=metadatas)
                )
                num_relevant = sum(
                    1 for meta in metadatas if meta.get("relevant", True)
                )
                if num_relevant == 0:
                    await self._mark_url_excluded(url)
                    msg = f"🧠❌ Rejected by LLM cache filter: {url}"
                    logger.info(msg)
                    if __event_emitter__ and self.valves.MORE_STATUS:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {"description": msg, "done": False},
                            }
                        )
                else:
                    await self._clear_url_exclusion(url)
                    msg = f"🧠✅ Accepted by LLM cache filter: {url}"
                    logger.info(msg)
                    if __event_emitter__ and self.valves.MORE_STATUS:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {"description": msg, "done": False},
                            }
                        )
            logger.info(f"Finished cache filter for {url}")
        except Exception as e:
            logger.error(f"Error in cache filter for {url}: {e}")
            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"⚠️ Cache filter failed for {url}",
                            "done": False,
                        },
                    }
                )

    async def _filter_chunks_with_llm(self, chunks: List[str]) -> Optional[List[bool]]:
        if not chunks:
            return []
        prompt = (
            "You are a quality filter for web page text fragments. "
            "For each fragment, decide if it contains useful information for future searches "
            "(true) or is just navigation, ads, cookie notices, or other noise (false). "
            "Return ONLY a JSON array of booleans, one per fragment.\n\nFragments:\n"
        )
        for i, chunk in enumerate(chunks):
            prompt += f"{i}: {chunk[:500]}\n"
        prompt += "\nJSON array (no other text):"
        try:
            provider = self.valves.FILTER_LLM_PROVIDER or self.valves.LLM_PROVIDER
            content = await self._call_llm(
                prompt=prompt,
                system="Return only a JSON array of booleans. No other text.",
                provider=provider,
                temperature=0.0,
                max_tokens=4000,
                timeout=60,
                response_format=_json_array_format(
                    {"type": "boolean"}, len(chunks), len(chunks)
                ),
                label="search.cache_filter",
                enable_thinking=False,
            )
            content = content.strip()
            if not content:
                logger.warning("Chunk filter LLM returned empty content")
                return [True] * len(chunks)
            array_match = re.search(r"\[.*\]", content, re.DOTALL)
            if array_match:
                extracted = array_match.group(0)
                logger.debug(f"Chunk filter extracted JSON array: {extracted[:200]}...")
                content = extracted
            try:
                arr = json.loads(content)
                if isinstance(arr, list):
                    if len(arr) != len(chunks):
                        logger.warning(
                            f"Chunk filter LLM: array length mismatch (got {len(arr)}, expected {len(chunks)}). Using all True as fallback."
                        )
                        return [True] * len(chunks)
                    return [bool(v) for v in arr]
                else:
                    logger.warning(
                        "Chunk filter LLM: response is not a list. Using all True."
                    )
                    return [True] * len(chunks)
            except json.JSONDecodeError:
                if not content.endswith("]"):
                    content += "]"
                try:
                    arr = json.loads(content)
                    if isinstance(arr, list):
                        result = [bool(v) for v in arr]
                        result.extend([True] * (len(chunks) - len(result)))
                        return result
                except:
                    pass
        except Exception as e:
            logger.warning(f"Chunk filter LLM error: {e}. Using all True as fallback.")
        return [True] * len(chunks)

    async def _get_cached_chunks(
        self, url: str, query: str, max_chunks: int = 3
    ) -> list:
        """Retrieve cached chunks without blocking the async event loop.
        All ChromaDB access and embedding computations run in a thread via anyio."""
        use_embeddings = self.valves.USE_EMBEDDINGS
        if use_embeddings and not self._get_embedder():
            return []
        if not self._get_cache_collection():
            return []

        def _sync_get_cached():
            col = self._get_cache_collection()
            include = ["documents", "metadatas"]
            if use_embeddings:
                include.append("embeddings")
            results = col.get(where={"url": url}, include=include)
            if not results or not results["ids"]:
                return None
            timestamps = [meta.get("timestamp", 0) for meta in results["metadatas"]]
            if not timestamps:
                return None
            max_ts = max(timestamps)
            ttl_seconds = self.valves.CACHE_TTL_HOURS * 3600
            if time.time() - max_ts > ttl_seconds:
                col.delete(ids=results["ids"])
                return None
            if not results["documents"]:
                return None

            query_words = self._get_query_words(query)
            docs = results["documents"]
            # chromadb returns a numpy array here, whose truth value is
            # ambiguous, so None is tested explicitly instead of `or []`.
            embeddings = results.get("embeddings")
            if embeddings is None:
                embeddings = []
            metadatas = results["metadatas"]

            relevant_indices = [
                i for i, meta in enumerate(metadatas) if meta.get("relevant", True)
            ]
            if not relevant_indices:
                return None

            filtered = [
                (docs[i], embeddings[i] if i < len(embeddings) else None)
                for i in relevant_indices
                if not self._is_noise_chunk(docs[i], query_words)
            ]
            if not filtered:
                return None

            filtered_docs, filtered_embs = zip(*filtered)
            if not use_embeddings:
                scores = _bm25_scores(
                    _lexical_terms(query), [_lexical_terms(d) for d in filtered_docs]
                )
                order = sorted(range(len(filtered_docs)), key=lambda i: -scores[i])
                return [filtered_docs[i] for i in order[:max_chunks]]
            if all(e is not None for e in filtered_embs):
                query_vec = self._get_embedder().encode([query], convert_to_numpy=True)[
                    0
                ]
                chunk_matrix = np.array(filtered_embs)
                q_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)
                norms = np.linalg.norm(chunk_matrix, axis=1, keepdims=True) + 1e-10
                c_norm = chunk_matrix / norms
                similarities = c_norm @ q_norm
            else:
                query_embedding = self._get_embedder().encode(
                    [query], convert_to_numpy=True
                )
                chunk_embeddings = self._get_embedder().encode(
                    list(filtered_docs), convert_to_numpy=True
                )
                query_vec = np.array(query_embedding[0])
                query_norm = query_vec / np.linalg.norm(query_vec)
                chunk_norms = chunk_embeddings / np.linalg.norm(
                    chunk_embeddings, axis=1, keepdims=True
                )
                similarities = np.dot(chunk_norms, query_norm)

            top_indices = np.argsort(similarities)[::-1][:max_chunks]
            return [filtered_docs[i] for i in top_indices]

        try:
            result = await anyio.to_thread.run_sync(_sync_get_cached)
            return result or []
        except Exception as e:
            logger.error(f"Error getting cached chunks for {url}: {e}")
            return []

    async def _handle_cache_and_split(
        self,
        gathered_urls: List[str],
        query: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> Tuple[List[dict], List[str], int, int]:
        """Split URLs into cache hits and URLs still to crawl.

        A hit contributes up to 3 chunks, the ones closest to the query. URLs on an
        excluded domain, or excluded earlier by the cache filter, are dropped here.
        Returns (cached items, uncached URLs, hit URL count, hit chunk count).
        """
        cached_results = []
        uncached_urls = []
        cache_hit_urls = 0
        cache_hit_chunks = 0

        if self.valves.USE_PAGE_CACHE:
            for url in gathered_urls:
                if self._is_domain_excluded(url):
                    continue
                if await self._is_url_excluded(url):
                    if self.valves.DEBUG:
                        logger.debug(f"URL excluded by LLM filter, ignored: {url}")
                    continue

                chunks = await self._get_cached_chunks(url, query, max_chunks=3)
                if chunks:
                    cache_hit_urls += 1
                    msg = f"📦 Serving from cache: {url}"
                    logger.info(msg)
                    if __event_emitter__ and self.valves.MORE_STATUS:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {"description": msg, "done": False},
                            }
                        )
                    for chunk in chunks:
                        cached_results.append(
                            {
                                "topic": f"From cache: {url}",
                                "summary": chunk,
                                "source": url,
                            }
                        )
                        cache_hit_chunks += 1
                else:
                    uncached_urls.append(url)

            if __event_emitter__ and self.valves.MORE_STATUS:
                if cache_hit_urls > 0:
                    msg = f"📦 Cache hits: {cache_hit_urls} URL(s) served ({cache_hit_chunks} chunks)."
                else:
                    msg = "📦 No cache hits for this query."
                await __event_emitter__(
                    {"type": "status", "data": {"description": msg, "done": False}}
                )

            logger.info(
                f"Cache summary – URLs served from cache: {cache_hit_urls}, chunks: {cache_hit_chunks}"
            )
        else:
            uncached_urls = gathered_urls
            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": "📦 Cache disabled, crawling all URLs.",
                            "done": False,
                        },
                    }
                )

        return cached_results, uncached_urls, cache_hit_urls, cache_hit_chunks

    async def _reindex_cache(self, __event_emitter__: Callable[[dict], Any] = None):
        col = self._get_cache_collection()
        if col is None:
            return
        try:
            all_data = await anyio.to_thread.run_sync(col.get)
            if not all_data or not all_data["ids"]:
                logger.info("Cache reindex: collection is empty, nothing to do")
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": "🔄 Cache reindex skipped (collection empty)",
                                "done": False,
                            },
                        }
                    )
                return

            url_to_metadatas = {}
            for i, meta in enumerate(all_data["metadatas"]):
                url = meta.get("url")
                if url:
                    url_to_metadatas.setdefault(url, []).append(i)

            total_urls = len(url_to_metadatas)
            processed = 0
            logger.info("Starting cache reindex (manual trigger)")
            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": "🔄 Reindexing cache with LLM filter...",
                            "done": False,
                        },
                    }
                )
            for url, indices in url_to_metadatas.items():
                chunks = [all_data["documents"][i] for i in indices]
                await self._filter_and_update_cache(url, chunks, __event_emitter__)
                processed += 1
                if processed % 10 == 0:
                    logger.info(
                        f"Cache reindex: processed {processed}/{total_urls} URLs"
                    )
            logger.info(f"Cache reindex complete: {processed} URLs re‑evaluated")

            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"✅ Cache reindex complete ({processed} URLs re‑evaluated)",
                            "done": False,
                        },
                    }
                )

            self.valves.CACHE_REINDEX = False
        except Exception as e:
            logger.error(f"Error during cache reindex: {e}")

    # endregion

    # region ── Crawl Helpers ──────────────────────────────────────────────────

    def _compute_token_budget(self, page_index: int, max_tokens: int) -> Optional[int]:
        """Token budget for the page at `page_index` (1-based rank).

        max_tokens / rank ** CRAWL4AI_TOKEN_DECAY_ALPHA: the top page may use the
        whole budget and later pages less, so secondary results can still add
        nuance. Returns None (page not crawled) when the budget is below
        CRAWL4AI_MIN_PAGE_TOKEN_BUDGET or max_tokens is 0.
        """
        if max_tokens <= 0:
            return None
        budget = int(
            max_tokens / max(1, (page_index) ** self.valves.CRAWL4AI_TOKEN_DECAY_ALPHA)
        )
        if budget < self.valves.CRAWL4AI_MIN_PAGE_TOKEN_BUDGET:
            return None
        return budget

    async def _emit_skip_budget_status(self, url: str, budget: int, __event_emitter__):
        if __event_emitter__ and self.valves.MORE_STATUS:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"⏭️ Skipping URL {url}: token budget {budget} below minimum {self.valves.CRAWL4AI_MIN_PAGE_TOKEN_BUDGET}.",
                        "done": False,
                    },
                }
            )

    async def _validate_and_mark_crawled(
        self, url: str, crawled_set: set, query: str, __event_emitter__
    ) -> bool:
        validated = await self._validate_url_pipeline(
            [url], query, check_keywords=False, __event_emitter__=__event_emitter__
        )
        if not validated:
            return False
        crawled_set.add(url)
        return True

    # endregion

    # region ── Semantic Filter (snippet level) ────────────────────────────────

    async def _semantic_filter_urls(
        self,
        search_results: List[dict],
        query: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> List[str]:
        """Rank search results by how well their title, snippet and URL match the query.

        Lexical mode (USE_EMBEDDINGS off) scores with BM25 over title, snippet and
        URL path; semantic mode uses embedding similarity. Returns the top URLs in
        score order, ties keeping the search engine's order. This reordering is
        what makes a page "rank N" for the token budget.
        """
        use_embeddings = self.valves.USE_EMBEDDINGS
        if not search_results:
            return []
        if use_embeddings and not self._get_embedder():
            return [r["url"] for r in search_results]
        kind = "semantic" if use_embeddings else "lexical"

        if __event_emitter__ and self.valves.MORE_STATUS:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"🧠 Running {kind} URL filter...",
                        "done": False,
                    },
                }
            )

        try:
            texts = [
                f"{r.get('title','')} {r.get('snippet','')}" for r in search_results
            ]
            if use_embeddings:
                doc_embeddings = await self._embed(texts)
                query_embedding = await self._embed([query])

                doc_norms = doc_embeddings / np.linalg.norm(
                    doc_embeddings, axis=1, keepdims=True
                )
                query_norm = query_embedding / np.linalg.norm(
                    query_embedding, axis=1, keepdims=True
                )
                similarities = np.dot(doc_norms, query_norm.T).flatten()
            else:
                # The URL path often carries the topic (e.g. /howto/free-threading).
                paths = [
                    re.sub(r"[/_.-]+", " ", urlparse(r.get("url", "")).path)
                    for r in search_results
                ]
                scores = _bm25_scores(
                    _lexical_terms(query),
                    [_lexical_terms(f"{t} {p}") for t, p in zip(texts, paths)],
                )
                top = max(scores) if scores else 0.0
                # Scaled to [0, 1] so the Wikipedia boost below keeps its meaning.
                similarities = np.array(
                    [s / top if top > 0 else 0.0 for s in scores], dtype=float
                )

            query_lower = query.lower()
            if "wikipedia" in query_lower or "wiki" in query_lower:
                BOOST = 0.15
                for i, r in enumerate(search_results):
                    url = r.get("url", "")
                    if "wikipedia.org" in url or "wiki" in url:
                        similarities[i] += BOOST
                        if similarities[i] > 1.0:
                            similarities[i] = 1.0
                if self.valves.DEBUG:
                    boosted = sum(
                        1 for r in search_results if "wikipedia.org" in r.get("url", "")
                    )
                    if boosted:
                        logger.debug(f"Wikipedia boost applied to {boosted} URLs")

            max_urls_limit = (
                self.user_valves.CRAWL4AI_MAX_URLS or self.valves.CRAWL4AI_MAX_URLS
            )
            semantic_max = self.valves.SEMANTIC_FILTER_MAX_URLS
            if semantic_max is None:
                semantic_max = max_urls_limit
            effective_top_k = max(semantic_max, max_urls_limit)
            top_k = min(effective_top_k, len(search_results))
            # Stable descending order: ties keep the search engine's own ranking.
            top_indices = np.argsort(-similarities, kind="stable")[:top_k]
            filtered_urls = [search_results[i]["url"] for i in top_indices]

            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"🎯 {kind.capitalize()} filter kept {len(filtered_urls)} relevant URLs.",
                            "done": False,
                        },
                    }
                )
            return filtered_urls
        except Exception as e:
            logger.error(f"{kind.capitalize()} URL filter failed: {e}")
            return [r["url"] for r in search_results]

    # endregion

    # region ── URL Validation Pipeline ────────────────────────────────────────

    def _is_domain_excluded(self, url: str) -> bool:
        try:
            parsed = urlparse(url)
            domain = parsed.netloc.lower()
            if domain.startswith("www."):
                domain = domain[4:]
        except Exception:
            return False

        for excluded in self.valves.CRAWL4AI_EXCLUDE_DOMAINS.split(","):
            excluded = excluded.strip().lower()
            if excluded and (domain == excluded or domain.endswith("." + excluded)):
                return True
        for excluded in self.valves.CRAWL4AI_EXCLUDE_SOCIAL_MEDIA_DOMAINS.split(","):
            excluded = excluded.strip().lower()
            if excluded and (domain == excluded or domain.endswith("." + excluded)):
                return True
        return False

    async def _deduplicate_wikipedia_search_results(
        self,
        search_results: List[dict],
        __user__: Optional[dict] = None,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> Tuple[List[dict], int]:
        from urllib.parse import unquote

        user_lang = "en"
        if __user__ and isinstance(__user__, dict):
            user_lang = __user__.get("language", "en") or "en"

        articles: dict[str, dict] = {}
        non_wikipedia = []
        for r in search_results:
            url = r.get("url", "")
            match = re.match(r"^https?://([a-z]+)\.wikipedia\.org/wiki/(.+)", url)
            if not match:
                non_wikipedia.append(r)
                continue
            lang = match.group(1)
            raw_title = match.group(2)
            title = unquote(raw_title).split("#")[0].split("?")[0].rstrip("/")
            if not title:
                non_wikipedia.append(r)
                continue
            if title not in articles:
                articles[title] = {"best": r, "best_lang": lang}
            else:
                if lang == user_lang and articles[title]["best_lang"] != user_lang:
                    articles[title] = {"best": r, "best_lang": lang}

        deduped = non_wikipedia.copy()
        for title, info in articles.items():
            deduped.append(info["best"])

        removed = len(search_results) - len(deduped)
        return deduped, removed

    async def _validate_url_pipeline(
        self,
        urls: List[str],
        query: Optional[str] = None,
        check_accessibility: bool = True,
        check_keywords: bool = True,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> List[str]:
        """Drop URLs that cannot or should not be crawled; keep the input order.

        Stage 0: excluded domains. Stage 1: static checks (_is_valid_crawl_url:
        scheme, file types, URL patterns). Stage 2, with check_accessibility: an
        HTTP request must return HTML. Stage 3, with check_keywords and
        STATIC_URL_VALIDATION: the page must contain the query keywords.
        """
        original_count = len(urls)

        excluded_domain_urls = [url for url in urls if self._is_domain_excluded(url)]
        urls = [url for url in urls if not self._is_domain_excluded(url)]
        if excluded_domain_urls and __event_emitter__ and self.valves.MORE_STATUS:
            for url in excluded_domain_urls:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"🛑 Excluded domain: {url}",
                            "done": False,
                        },
                    }
                )
        if self.valves.DEBUG and original_count != len(urls):
            logger.info(
                f"Validation stage 0: filtered out {original_count - len(urls)} excluded domain URLs"
            )
            original_count = len(urls)

        invalid_urls = [url for url in urls if not self._is_valid_crawl_url(url)]
        urls = [url for url in urls if self._is_valid_crawl_url(url)]
        if invalid_urls and __event_emitter__ and self.valves.MORE_STATUS:
            for url in invalid_urls:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"🛑 Invalid URL: {url}",
                            "done": False,
                        },
                    }
                )
        if self.valves.DEBUG and original_count != len(urls):
            logger.info(
                f"Validation stage 1: filtered out {original_count - len(urls)} invalid URLs"
            )

        if not urls:
            if __event_emitter__ and self.valves.MORE_STATUS:
                if self.valves.DEBUG:
                    logger.debug("No valid URLs to crawl after filtering")
            return []

        if check_accessibility:
            if self.valves.DEBUG:
                logger.info(
                    f"Validation stage 2: checking accessibility for {len(urls)} URLs..."
                )

            # Per‑request timeout to prevent a slow URL from blocking the whole validation
            async def _check_with_timeout(url: str) -> bool:
                try:
                    return await asyncio.wait_for(
                        self._is_accessible_html(url),
                        timeout=self.valves.PREFLIGHT_TIMEOUT,
                    )
                except asyncio.TimeoutError:
                    return False

            tasks = [_check_with_timeout(u) for u in urls]
            results = await asyncio.gather(*tasks)
            inaccessible_urls = [url for url, ok in zip(urls, results) if not ok]
            urls = [url for url, ok in zip(urls, results) if ok]
            if inaccessible_urls and __event_emitter__ and self.valves.MORE_STATUS:
                for url in inaccessible_urls:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"🛑 Not accessible: {url}",
                                "done": False,
                            },
                        }
                    )
            if self.valves.DEBUG:
                logger.info(f"Validation stage 2: {len(urls)} accessible HTML URLs")

        if not urls:
            return []

        if check_keywords and query and self.valves.STATIC_URL_VALIDATION:
            stopwords = {
                "de",
                "la",
                "el",
                "los",
                "las",
                "del",
                "en",
                "y",
                "o",
                "un",
                "una",
                "the",
                "of",
                "and",
                "or",
                "a",
                "an",
                "is",
                "que",
                "se",
                "su",
                "con",
                "por",
                "para",
                "al",
                "lo",
            }
            raw_keywords = [
                re.sub(r"[^\w]", "", kw).lower()
                for kw in query.split()
                if re.sub(r"[^\w]", "", kw)
            ]
            preflight_keywords = [
                kw for kw in raw_keywords if len(kw) > 3 and kw not in stopwords
            ]
            anchor_keywords = sorted(set(preflight_keywords), key=len, reverse=True)[:2]

            if preflight_keywords:
                if self.valves.DEBUG:
                    logger.info(
                        f"Validation stage 3: checking keywords {preflight_keywords} (anchors: {anchor_keywords}) for {len(urls)} URLs..."
                    )
                session = await self._get_validation_session()
                tasks = [
                    self._has_keywords(url, preflight_keywords, session=session)
                    for url in urls
                ]
                general_results = await asyncio.gather(*tasks)
                no_keyword_urls = [
                    url for url, ok in zip(urls, general_results) if not ok
                ]
                if no_keyword_urls and __event_emitter__ and self.valves.MORE_STATUS:
                    for url in no_keyword_urls:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {
                                    "description": f"🛑 No keywords found: {url}",
                                    "done": False,
                                },
                            }
                        )
                if anchor_keywords:
                    anchor_tasks = [
                        self._has_keywords(url, anchor_keywords, session=session)
                        for url in urls
                    ]
                    anchor_results = await asyncio.gather(*anchor_tasks)
                    strict_urls = [
                        url
                        for url, general_ok, anchor_ok in zip(
                            urls, general_results, anchor_results
                        )
                        if general_ok and anchor_ok
                    ]
                    MIN_STRICT_URLS = 3
                    if len(strict_urls) < MIN_STRICT_URLS:
                        urls = [url for url, ok in zip(urls, general_results) if ok]
                        if self.valves.DEBUG:
                            logger.info(
                                f"Anchor keyword check left only {len(strict_urls)} URLs (<{MIN_STRICT_URLS}); falling back to general keyword check only"
                            )
                    else:
                        urls = strict_urls
                else:
                    urls = [url for url, ok in zip(urls, general_results) if ok]

                if self.valves.DEBUG:
                    logger.info(
                        f"Validation stage 3: {len(urls)} URLs after keyword+anchor check"
                    )

        return urls

    # endregion

    # region ── LLM Helper ─────────────────────────────────────────────────────

    def _llm_api_token(self) -> str:
        """Bearer token for the inference server: the valve, else the
        LLM_API_TOKEN environment variable of the Open WebUI container (the
        same fallback as CRAWL4AI_API_TOKEN). Empty when neither is set."""
        return (
            self.valves.LLM_API_TOKEN or os.environ.get("LLM_API_TOKEN", "")
        ).strip()

    async def _call_llm(
        self,
        prompt: str,
        system: str = "",
        provider: str = "",
        temperature: float = 0.3,
        max_tokens: int = 700,
        timeout: int = 120,
        response_format: Optional[dict] = None,
        label: str = "",
        enable_thinking: bool = False,
    ) -> str:
        """Call the configured LLM and return its text reply.

        `response_format` (OpenAI style, e.g. from `_json_array_format`) lets
        llama.cpp constrain the output with a grammar; `label` tags the call
        in shared_resources logs. Reasoning is off unless `enable_thinking`
        asks for it, and the request says so either way: the server's own
        default (thinking on in Strata) never decides.
        """
        model_str = provider or self.valves.LLM_PROVIDER

        # Normalizar base URL (quita /v1 si está presente)
        base_url = self.valves.LLM_BASE_URL.rstrip("/")
        if base_url.endswith("/v1"):
            base_url = base_url[:-3].rstrip("/")

        is_ollama = "ollama" in base_url.lower() or ":11434" in base_url

        is_llamacpp = model_str.startswith("llamacpp/")
        if is_llamacpp:
            is_ollama = False

        # Extraer nombre real del modelo
        if "/" in model_str and (
            model_str.startswith("ollama/") or model_str.startswith("llamacpp/")
        ):
            model_name = model_str.split("/", 1)[1]
        else:
            model_name = model_str

        ep_type = "chat"
        if is_llamacpp:
            ep_type = self.valves.LLAMACPP_ENDPOINT_TYPE  # ← ajustado a mayúsculas

        if _SHARED_RESOURCES_AVAILABLE:
            from shared_resources import call_llm as _shared_call_llm

            try:
                return await _shared_call_llm(
                    prompt=prompt,
                    system=system,
                    base_url=self.valves.LLM_BASE_URL,
                    model=model_str,
                    api_token=self._llm_api_token(),
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    endpoint_type=ep_type,
                    response_format=response_format,
                    label=label,
                    enable_thinking=enable_thinking,
                )
            except Exception as e:
                logger.warning(f"shared call_llm failed: {e}, using fallback")

        # Fallback HTTP (sin bloqueos)
        import aiohttp

        api_token = self._llm_api_token() or None
        headers = {"Content-Type": "application/json"}
        if api_token:
            headers["Authorization"] = f"Bearer {api_token}"

        if is_ollama:
            url = f"{base_url}/api/generate"
            payload = {
                "model": model_name,
                "prompt": prompt,
                "system": system,
                "stream": False,
                "options": {"temperature": temperature, "num_predict": max_tokens},
            }
        else:
            if ep_type == "completion":
                url = f"{base_url}/v1/completions"
                payload = {
                    "model": model_name,
                    "prompt": prompt if not system else f"{system}\n\n{prompt}",
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                }
            else:
                url = f"{base_url}/v1/chat/completions"
                payload = {
                    "model": model_name,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "chat_template_kwargs": {"enable_thinking": enable_thinking},
                }
            if response_format is not None:
                payload["response_format"] = response_format

        session = await get_http_session(timeout)
        try:
            async with session.post(url, json=payload, headers=headers) as resp:
                if resp.status != 200:
                    text = await resp.text()
                    raise RuntimeError(f"LLM HTTP {resp.status}: {text[:200]}")
                data = await resp.json()
        except aiohttp.ClientError as exc:
            raise RuntimeError(f"LLM connection error: {exc}") from exc

        if is_ollama:
            content = data.get("response", "")
            if "error" in data:
                logger.error(f"Ollama model error: {data['error']}")
                return ""
        else:
            if ep_type == "completion":
                content = data["choices"][0].get("text", "")
            else:
                content = data["choices"][0]["message"]["content"]

        content = content.strip()
        if not content:
            logger.warning(f"LLM returned empty content for model '{model_name}'.")
        if self.valves.DEBUG:
            logger.debug(f"LLM raw response (first 300 chars): {content[:300]}")
        return content

    # endregion

    # region ── LLM Query Expansion & URL Filter ───────────────────────────────

    def _extract_homonyms_from_llm_response(self, content: str) -> List[str]:
        homonyms = []
        homonym_match = re.search(
            r"//\s*Homonyms to avoid:\s*(.+)", content, re.IGNORECASE
        )
        if homonym_match:
            raw = homonym_match.group(1).strip()
            homonyms = [
                h.strip().lower()
                for h in re.split(r"[,;]", raw)
                if h.strip()
                and h.strip().lower() not in ("none", "ninguno", "n/a", "-")
            ]
            if self.valves.DEBUG:
                logger.info(f"Extracted homonyms from response: {homonyms}")
        return homonyms

    async def _detect_homonyms_llm(
        self,
        query: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> List[str]:
        """Ask the LLM for other meanings of the query's terms that would pull in
        off-topic results (e.g. a library sharing a name with a film).

        Returns those terms, or [] when there are none; cached per query for
        _HOMONYM_CACHE_TTL. Only the LLM URL filter uses the result, to drop URLs
        whose slug names a homonym.
        """
        cache_key = _hashlib.sha256(query.lower().encode()).hexdigest()[:16]
        # Per-key lock: prevents two coroutines from calling LLM with the same query
        if cache_key not in _HOMONYM_CACHE_LOCKS:
            _HOMONYM_CACHE_LOCKS[cache_key] = asyncio.Lock()
        async with _HOMONYM_CACHE_LOCKS[cache_key]:
            # Double-check inside the lock
            cached = _HOMONYM_CACHE.get(cache_key)
            if cached:
                homonyms, cached_ts = cached
                if _time.time() - cached_ts < _HOMONYM_CACHE_TTL:
                    if self.valves.DEBUG:
                        logger.debug(f"Homonym cache HIT for: {query[:60]}")
                    homonyms_str = ", ".join(homonyms) if homonyms else "None"
                    if __event_emitter__ and self.valves.MORE_STATUS:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {
                                    "description": f"📦 Homonyms (cached): {homonyms_str}",
                                    "done": False,
                                },
                            }
                        )
                    return homonyms

            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": "🔍 Detecting homonyms to avoid...",
                            "done": False,
                        },
                    }
                )

            prompt = f"""List homonyms (alternative meanings) that must be avoided when searching for: "{query}"
Do NOT include the original query or its words. Only list terms whose meanings could be confused with the query.
If none, return an empty array.
Output ONLY a JSON array of strings. Example for query "fresa": ["fresadora", "fresa dental"]
"""
            system_msg = "Return only a JSON array of homonyms. No other text."

            try:
                provider = self.valves.FILTER_LLM_PROVIDER or self.valves.LLM_PROVIDER
                content = await self._call_llm(
                    prompt=prompt,
                    system=system_msg,
                    provider=provider,
                    temperature=0.2,
                    max_tokens=4000,
                    timeout=300,
                    response_format=_json_array_format({"type": "string"}, 0, 8),
                    label="search.homonyms",
                    enable_thinking=False,
                )
            except Exception as e:
                logger.error(f"Homonym detection error: {e}")
                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": "⚠️ Homonym detection failed, skipping pre-filter.",
                                "done": False,
                            },
                        }
                    )
                return []

            if content:
                content = re.sub(r"```(?:json)?\s*", "", content)
                content = re.sub(r"```", "", content)
                brace_idx = content.find("[")
                if brace_idx != -1:
                    content = content[brace_idx:]
                last_brace = content.rfind("]")
                if last_brace != -1:
                    content = content[: last_brace + 1]
                content = content.strip()

            if not content:
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": "🔍 Homonyms detected: None",
                                "done": False,
                            },
                        }
                    )
                _HOMONYM_CACHE[cache_key] = ([], _time.time())
                return []

            try:
                parsed = json.loads(content)
                if isinstance(parsed, list):
                    homonyms = [
                        h.strip().lower()
                        for h in parsed
                        if h.strip().lower() not in ("none", "ninguno", "n/a", "-")
                    ]
                else:
                    homonyms = parsed.get("homonyms", [])
            except json.JSONDecodeError:
                homonyms = self._extract_homonyms_from_llm_response(content)

            _HOMONYM_CACHE[cache_key] = (homonyms, _time.time())
            if len(_HOMONYM_CACHE) > 200:
                _HOMONYM_CACHE.popitem(last=False)  # remove oldest (FIFO)
            _HOMONYM_CACHE_LOCKS.pop(cache_key, None)

            homonyms_str = ", ".join(homonyms) if homonyms else "None"
            if self.valves.DEBUG:
                logger.info(f"Homonyms detected (stored in cache): {homonyms}")
            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"🔍 Homonyms detected: {homonyms_str}",
                            "done": False,
                        },
                    }
                )

            try:
                tokens_used = await self._estimate_llm_call_tokens(prompt, content)
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"🔍 Homonym detection used {tokens_used} tokens.",
                                "done": False,
                            },
                        }
                    )
            except Exception:
                pass

            return homonyms

    async def _expand_query_with_llm(
        self,
        query: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> List[str]:
        """Return the search queries for `query`: the query alone, or LLM variants of
        it when USE_QUERY_EXPANSION is on (cached per query).
        """
        if not self.valves.USE_QUERY_EXPANSION:
            return [query]

        cache_key = _hashlib.sha256(query.lower().encode()).hexdigest()[:16]
        # Per-key lock: prevents two coroutines from calling LLM with the same query
        if cache_key not in _EXPANSION_CACHE_LOCKS:
            _EXPANSION_CACHE_LOCKS[cache_key] = asyncio.Lock()
        async with _EXPANSION_CACHE_LOCKS[cache_key]:
            # Double-check inside the lock
            cached = _EXPANSION_CACHE.get(cache_key)
            if cached:
                cached_queries, cached_ts = cached
                if _time.time() - cached_ts < _EXPANSION_CACHE_TTL:
                    if self.valves.DEBUG:
                        logger.debug(f"Expansion cache HIT for: {query[:60]}")
                    if __event_emitter__ and self.valves.MORE_STATUS:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {
                                    "description": f"📦 Using cached expansion ({len(cached_queries)} terms).",
                                    "done": False,
                                },
                            }
                        )
                    return cached_queries

            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": "🧠 Generating related search terms...",
                            "done": False,
                        },
                    }
                )

            prompt = f"""You are a search query expander. Given the original query, generate {self.valves.MAX_EXPANDED_QUERIES} related search terms. Each term must stay under 10 words and include disambiguating context if the subject is ambiguous.

Original query: "{query}"

Output ONLY a JSON array of strings. Example: ["fresa fruta clasificación", "Fragaria ananassa taxonomía", "tipos de fresas especies"]

Now output your JSON array:
"""
            system_msg = "You only output a JSON array of strings. No other text."

            try:
                provider = (
                    self.valves.EXPANSION_LLM_PROVIDER or self.valves.LLM_PROVIDER
                )
                content = await self._call_llm(
                    prompt=prompt,
                    system=system_msg,
                    provider=provider,
                    temperature=0.2,
                    max_tokens=4000,
                    timeout=300,
                    response_format=_json_array_format(
                        {"type": "string"},
                        1,
                        max(1, self.valves.MAX_EXPANDED_QUERIES),
                    ),
                    label="search.expansion",
                    enable_thinking=False,
                )
            except Exception as e:
                logger.error(f"Query expansion error: {e}")
                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": "⚠️ Query expansion failed. Using original query.",
                                "done": False,
                            },
                        }
                    )
                return [query]

            if content:
                content = re.sub(r"```(?:json)?\s*", "", content)
                content = re.sub(r"```", "", content)
                brace_idx = content.find("[")
                if brace_idx != -1:
                    content = content[brace_idx:]
                last_brace = content.rfind("]")
                if last_brace != -1:
                    content = content[: last_brace + 1]
                content = content.strip()

            if not content:
                logger.warning(
                    "Query expansion: LLM returned empty content after cleaning."
                )
                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": "⚠️ Could not parse expanded queries. Using original query.",
                                "done": False,
                            },
                        }
                    )
                return [query]

            related_queries = None

            try:
                parsed = json.loads(content)
                if isinstance(parsed, list):
                    related_queries = parsed
                elif isinstance(parsed, dict) and "queries" in parsed:
                    related_queries = parsed["queries"]
            except json.JSONDecodeError:
                arr_match = re.search(r"\[.*\]", content, re.DOTALL)
                if arr_match:
                    try:
                        related_queries = json.loads(arr_match.group())
                    except json.JSONDecodeError:
                        pass

            if related_queries is None:
                logger.warning(
                    f"Query expansion: could not parse JSON. Raw (cleaned) first 500 chars: {content[:500]}"
                )
                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": "⚠️ Could not parse expanded queries. Using original query.",
                                "done": False,
                            },
                        }
                    )
                return [query]

            if isinstance(related_queries, list):
                related_queries = [
                    str(q).strip() for q in related_queries if q and str(q).strip()
                ]
                all_queries = [query]
                for q in related_queries[: self.valves.MAX_EXPANDED_QUERIES]:
                    if q and q.lower() != query.lower() and q not in all_queries:
                        all_queries.append(q)

                _EXPANSION_CACHE[cache_key] = (all_queries, _time.time())
                if len(_EXPANSION_CACHE) > 200:
                    _EXPANSION_CACHE.popitem(last=False)  # remove oldest (FIFO)
                _EXPANSION_CACHE_LOCKS.pop(cache_key, None)

                if self.valves.DEBUG:
                    logger.info(
                        f"Query expansion (stored in cache): {query} -> {all_queries}"
                    )

                try:
                    tokens_used = await self._estimate_llm_call_tokens(prompt, content)
                    if __event_emitter__ and self.valves.MORE_STATUS:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {
                                    "description": f"🧠 Query expansion used {tokens_used} tokens.",
                                    "done": False,
                                },
                            }
                        )
                except Exception:
                    pass

                if __event_emitter__ and self.valves.MORE_STATUS:
                    lines = [f"  • {q}" for q in all_queries]
                    expanded_list = "\n".join(lines)
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"🔍 Will search using {len(all_queries)} terms (including original):\n{expanded_list}",
                                "done": False,
                            },
                        }
                    )

                return all_queries

            logger.warning("Query expansion: extracted queries not a list")
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": "⚠️ Could not parse expanded queries. Using original query.",
                            "done": False,
                        },
                    }
                )
            return [query]

    async def _search_all_queries(
        self,
        queries: List[str],
        __event_emitter__: Callable[[dict], Any] = None,
        __user__: Optional[dict] = None,
    ) -> List[dict]:
        """Run every query through the enabled backends and merge the results.

        Results per query are cached (_SEARCH_RESULT_CACHE, empty lists excepted so a
        blocked engine is not remembered); URLs repeated across backends or queries
        are kept once, in first-seen order. Each result: {"url", "title", "snippet",
        "engines", ...}.
        """
        if __event_emitter__ and self.valves.MORE_STATUS:
            engine_names = []
            if self.valves.USE_NATIVE_SEARCH:
                engine_names.append("Native")
            if self.valves.SEARCH_WITH_SEARXNG:
                engine_names.append("SearXNG")
            engines_str = " & ".join(engine_names)
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"📡 Searching {len(queries)} terms with {engines_str}...",
                        "done": False,
                    },
                }
            )

        if self.valves.SEARCH_WITH_SEARXNG and self.valves.SEARXNG_BASE_URL:
            await self._refresh_searxng_inventory()
            engine_note = _ENGINE_HEALTH.status_note()
            if engine_note and __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {"description": f"⚠️ {engine_note}", "done": False},
                    }
                )

        async def search_query(q):
            _cache_flags = (
                f"{q.lower()}"
                f"|{self.valves.SEARXNG_MAX_RESULTS}"
                f"|native={int(self.valves.USE_NATIVE_SEARCH)}"
                f"|searxng={int(self.valves.SEARCH_WITH_SEARXNG)}"
            )
            ck = _hashlib.sha256(_cache_flags.encode()).hexdigest()[:16]
            async with _SEARCH_RESULT_CACHE_LOCK:
                cached = _SEARCH_RESULT_CACHE.get(ck)
                if cached:
                    results, ts = cached
                    if _time.time() - ts < _SEARCH_RESULT_CACHE_TTL:
                        if self.valves.DEBUG:
                            logger.debug(f"Search result cache HIT for: {q[:50]}")
                        return q, results

            rich_results = []
            tasks = []
            if self.valves.USE_NATIVE_SEARCH:
                tasks.append(self._search_native(q, __event_emitter__, __user__))
            if self.valves.SEARCH_WITH_SEARXNG:
                tasks.append(self._search_searxng(q, __event_emitter__))
            per_engine = await asyncio.gather(*tasks, return_exceptions=True)
            seen = set()
            for lst in per_engine:
                if isinstance(lst, list):
                    for item in lst:
                        url = item["url"]
                        if url not in seen:
                            seen.add(url)
                            rich_results.append(item)

            # An empty list can mean every engine was blocked; caching it would
            # hide results for the whole TTL after the engines recover.
            if rich_results:
                async with _SEARCH_RESULT_CACHE_LOCK:
                    _SEARCH_RESULT_CACHE[ck] = (rich_results, _time.time())
                    if len(_SEARCH_RESULT_CACHE) > 100:
                        _SEARCH_RESULT_CACHE.popitem(last=False)

            return q, rich_results

        per_query_tasks = [search_query(q) for q in queries]
        per_query_results = await asyncio.gather(
            *per_query_tasks, return_exceptions=True
        )

        all_rich = []
        for idx, item in enumerate(per_query_results, 1):
            if isinstance(item, Exception):
                logger.error(f"Error searching query {queries[idx-1]}: {item}")
                continue
            q, rich_list = item
            icon = "🎯" if idx == 1 else "🔄"
            by_engine = Counter(
                engine for r in rich_list for engine in (r.get("engines") or ["native"])
            )
            sources = ", ".join(
                f"{name} {count}" for name, count in by_engine.most_common()
            )
            logger.info(
                f'Search "{q}": {len(rich_list)} URLs ({sources or "no engine"})'
            )
            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f'{icon} Searching ({idx}/{len(queries)}): "{q}"',
                            "done": False,
                        },
                    }
                )
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"  → Found {len(rich_list)} URLs"
                            + (f" ({sources})" if sources else ""),
                            "done": False,
                        },
                    }
                )
            for r in rich_list:
                if r["url"] not in {x["url"] for x in all_rich}:
                    all_rich.append(r)

        if __event_emitter__ and self.valves.MORE_STATUS:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"📊 Total unique URLs found: {len(all_rich)}",
                        "done": False,
                    },
                }
            )

        return all_rich

    async def _filter_urls_with_llm(
        self,
        urls: List[str],
        query: str,
        min_urls: int = 0,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> List[str]:
        """Ask the LLM which URLs to keep, judging each by its URL and page title.

        URLs whose slug names a detected homonym are dropped first, without a call.
        The rest go in batches of 10 (one LLM call each); an unparsable or failed
        reply keeps the whole batch (fail-open). Rejected URLs are recorded in
        _url_filter_rejected for the no-results message. With
        CRAWL4AI_MAX_URLS_FORCE, rejected URLs are added back up to `min_urls`.
        """
        import json

        if not self.valves.USE_LLM_URL_FILTER or not urls:
            return urls

        if self._detected_homonyms is None:
            self._detected_homonyms = await self._detect_homonyms_llm(
                query, __event_emitter__
            )

        detected = self._detected_homonyms or []
        if detected:
            pre_filtered = []
            for url in urls:
                slug = urlparse(url).path.lower().replace("_", " ").replace("-", " ")
                if not any(
                    re.search(
                        rf"\b{re.escape(h.replace('_',' ').replace('-',' '))}\b", slug
                    )
                    for h in detected
                ):
                    pre_filtered.append(url)
            removed = len(urls) - len(pre_filtered)
            if removed > 0:
                if self.valves.DEBUG:
                    logger.info(
                        f"Pre-filter removed {removed} URLs by homonym slug match"
                    )
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"🧠 Pre-filter: removed {removed} URL{'s' if removed != 1 else ''} by homonym match.",
                                "done": False,
                            },
                        }
                    )
            urls = pre_filtered

        if not urls:
            return []

        BATCH_SIZE = 10  # Process URLs in batches to keep prompt within context window
        all_decisions = []
        all_titles: Dict[str, str] = {}

        async def _fetch_title(
            url: str, session: aiohttp.ClientSession
        ) -> tuple[str, str]:
            try:
                async with session.get(url, allow_redirects=True) as resp:
                    if resp.status == 200:
                        content = await resp.content.read(
                            8 * 1024
                        )  # 8 KB is enough for title
                        html = content.decode("utf-8", errors="ignore").lower()
                        title_match = re.search(
                            r"<title[^>]*>(.*?)</title>", html, re.IGNORECASE
                        )
                        if title_match:
                            return url, title_match.group(1).strip()[:200]
            except Exception as e:
                if self.valves.DEBUG:
                    logger.debug(f"Could not fetch title for {url}: {e}")
            return url, ""

        # Reuse the shared HTTP session for fetching titles
        title_session = await get_http_session(5)
        for i in range(0, len(urls), BATCH_SIZE):
            batch = urls[i : i + BATCH_SIZE]
            titles = dict(
                await asyncio.gather(*[_fetch_title(u, title_session) for u in batch])
            )
            all_titles.update(titles)

            homonym_context = ""
            if detected:
                homonym_list = ", ".join(detected)
                homonym_context = f"\nPre-detected homonyms (MUST REJECT pages about these): {homonym_list}\n"

            prompt = f"""You are a URL relevance filter. For each URL, decide KEEP or REJECT based on whether it is about the exact concept of the query.

Query: "{query}"
{homonym_context}
Rules:
- KEEP only if the URL is clearly about the intended meaning.
- REJECT if it's about a homonym, disambiguation page, category portal, or not clearly relevant.

Output ONLY a JSON array of decision objects. Example:
[{{"index":1,"decision":"KEEP"}},{{"index":2,"decision":"REJECT"}}]

Now evaluate these URLs:
"""
            for idx, url in enumerate(batch, 1):
                prompt += f"{idx}. {url} — Title: {titles.get(url, 'N/A')}\n"

            content = ""
            try:
                provider = self.valves.FILTER_LLM_PROVIDER or self.valves.LLM_PROVIDER
                content = await self._call_llm(
                    prompt=prompt,
                    system="Return only a JSON array of decisions. No other text.",
                    provider=provider,
                    temperature=0.2,
                    max_tokens=8000,
                    timeout=300,
                    response_format=_json_array_format(
                        {
                            "type": "object",
                            "properties": {
                                "index": {"type": "integer"},
                                "decision": {
                                    "type": "string",
                                    "enum": ["KEEP", "REJECT"],
                                },
                            },
                            "required": ["index", "decision"],
                            "additionalProperties": False,
                        },
                        len(batch),
                        len(batch),
                    ),
                    label="search.url_filter",
                    enable_thinking=False,
                )
            except Exception as e:
                logger.error(f"LLM URL filter error: {e}\n{traceback.format_exc()}")
                all_decisions.extend(
                    [
                        {"index": i + j + 1, "decision": "KEEP"}
                        for j in range(len(batch))
                    ]
                )
                continue

            if not content or not content.strip():
                logger.warning("LLM URL filter: empty response for batch, keeping all")
                all_decisions.extend(
                    [
                        {"index": i + j + 1, "decision": "KEEP"}
                        for j in range(len(batch))
                    ]
                )
                continue

            content = re.sub(r"```(?:json)?\s*", "", content)
            content = re.sub(r"```", "", content)
            brace_idx = content.find("[")
            if brace_idx != -1:
                content = content[brace_idx:]
            last_brace = content.rfind("]")
            if last_brace != -1:
                content = content[: last_brace + 1]

            try:
                batch_decisions = json.loads(content)
                if isinstance(batch_decisions, list):
                    for d in batch_decisions:
                        if isinstance(d, dict) and "decision" in d:
                            original_index = d.get("index", 0)
                            all_decisions.append(
                                {
                                    "index": original_index + i,
                                    "decision": d["decision"],
                                }
                            )
                else:
                    raise ValueError("Not a list")
            except (json.JSONDecodeError, ValueError):
                logger.warning("Could not parse LLM decision JSON, keeping all")
                all_decisions.extend(
                    [
                        {"index": i + j + 1, "decision": "KEEP"}
                        for j in range(len(batch))
                    ]
                )

        keep_indices = {
            d["index"] - 1
            for d in all_decisions
            if isinstance(d, dict) and d.get("decision") == "KEEP"
        }
        filtered_urls = [urls[i] for i in range(len(urls)) if i in keep_indices]
        llm_kept = len(filtered_urls)
        self._url_filter_rejected.extend(
            (urls[i], all_titles.get(urls[i], ""))
            for i in range(len(urls))
            if i not in keep_indices
        )

        # Re-populate if force flag and we have too few
        if (
            self.valves.CRAWL4AI_MAX_URLS_FORCE
            and min_urls > 0
            and len(filtered_urls) < min_urls
        ):
            original_kept = len(filtered_urls)
            rejected_indices = [i for i in range(len(urls)) if i not in keep_indices]
            needed = min_urls - len(filtered_urls)
            for i in rejected_indices[:needed]:
                filtered_urls.append(urls[i])
            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"🧠 LLM filter: kept {original_kept} relevant URLs, added {needed} from reject list to meet minimum.",
                            "done": False,
                        },
                    }
                )

        summary = f"🧠 LLM URL filter: kept {llm_kept}/{len(urls)} URLs."
        logger.info(summary)
        if __event_emitter__ and self.valves.MORE_STATUS:
            await __event_emitter__(
                {"type": "status", "data": {"description": summary, "done": False}}
            )

        return filtered_urls

    # endregion

    # region ── Image Validation ───────────────────────────────────────────────

    async def _validate_image_url(self, url: str) -> bool:
        async with self._image_validation_sem:
            try:
                if not self.valves.CRAWL4AI_VALIDATE_IMAGES:
                    return True

                url = url.strip()
                # Reuse the validation session to avoid creating a new session per image
                session = await self._get_validation_session()
                per_req_timeout = aiohttp.ClientTimeout(total=4)
                async with session.head(
                    url, allow_redirects=True, timeout=per_req_timeout
                ) as response:
                    if response.status != 200:
                        return False
                    content_type = response.headers.get("Content-Type", "").lower()
                    return content_type.startswith("image/")
            except Exception:
                return False

    # endregion

    # region ── Search ─────────────────────────────────────────────────────────

    async def _search_native(
        self,
        query: str,
        __event_emitter__: Callable[[dict], Any] = None,
        __user__: Optional[dict] = None,
    ) -> List[dict]:
        if not self.valves.USE_NATIVE_SEARCH:
            return []
        if not NATIVE_SEARCH_AVAILABLE:
            logger.warning("Native search not available")
            return []
        if __user__ is None:
            logger.error("User information required for native search")
            return []

        try:
            user = await Users.get_user_by_id(__user__["id"])
            if user is None:
                logger.error("User not found")
                return []
            form = SearchForm.model_validate({"queries": [query]})
            result = await process_web_search(
                request=Request(scope={"type": "http", "app": app}),
                form_data=form,
                user=user,
            )
            results = []
            for item in result.get("items", []):
                url = item.get("link")
                if url:
                    results.append(
                        {
                            "url": url,
                            "title": item.get("title", ""),
                            "snippet": item.get("snippet", "")
                            or item.get("description", ""),
                        }
                    )
            return results
        except Exception as e:
            logger.error(f"Error in native search: {str(e)}")
            return []

    _SPANISH_HINT_RE = re.compile(r"[áéíóúñü¿¡]", re.IGNORECASE)
    _SPANISH_WORDS = frozenset(
        {
            "de",
            "la",
            "el",
            "los",
            "las",
            "del",
            "que",
            "para",
            "con",
            "por",
            "una",
            "como",
            "qué",
            "cómo",
            "cuál",
            "es",
            "en",
            "y",
            "sobre",
        }
    )
    _ENGLISH_WORDS = frozenset(
        {
            "the",
            "of",
            "and",
            "to",
            "in",
            "for",
            "with",
            "how",
            "what",
            "is",
            "on",
            "vs",
            "best",
            "guide",
        }
    )

    def _query_language(self, query: str) -> str:
        """Guess the SearXNG language for `query`: 'es' or 'en'.

        Without an explicit language SearXNG's engines fall back to the
        server's region (Spain here), which returns Spanish dictionaries and
        namesakes for English technical queries. Spanish needs a clear signal
        (accents or more Spanish than English function words); anything else,
        including bare technical terms, is searched in English.
        """
        if self._SPANISH_HINT_RE.search(query):
            return "es"
        words = re.findall(r"\w+", query.lower())
        es = sum(w in self._SPANISH_WORDS for w in words)
        en = sum(w in self._ENGLISH_WORDS for w in words)
        return "es" if es > en else "en"

    def _searxng_is_only_backend(self) -> bool:
        """True when SearXNG is the only search backend, so its outage stops search."""
        return bool(
            self.valves.SEARCH_WITH_SEARXNG
            and self.valves.SEARXNG_BASE_URL
            and not self.valves.USE_NATIVE_SEARCH
        )

    def _searxng_root(self) -> str:
        """SearXNG root URL, derived from SEARXNG_BASE_URL (which targets /search)."""
        parsed = urlparse(self.valves.SEARXNG_BASE_URL)
        path = parsed.path or ""
        if path.endswith("/search"):
            path = path[: -len("/search")]
        return f"{parsed.scheme}://{parsed.netloc}{path.rstrip('/')}"

    async def _refresh_searxng_inventory(self) -> None:
        """Read the enabled engines of the searched category from SearXNG's /config.

        Runs at most every _ENGINE_INVENTORY_TTL seconds; /config is served by
        SearXNG itself and contacts no provider. Only engines enabled there are
        kept, because the "engines" query parameter overrides `disabled` in
        settings.yml.
        """
        if not _ENGINE_HEALTH.inventory_is_stale():
            return
        _, config_lock = _searxng_primitives()
        async with config_lock:
            if not _ENGINE_HEALTH.inventory_is_stale():
                return
            headers = {"Accept": "application/json"}
            if self.valves.SEARXNG_API_TOKEN:
                headers["Authorization"] = f"Bearer {self.valves.SEARXNG_API_TOKEN}"
            try:
                session = await get_http_session(self.valves.SEARXNG_TIMEOUT)
                async with session.get(
                    f"{self._searxng_root()}/config",
                    headers=headers,
                    timeout=aiohttp.ClientTimeout(total=self.valves.SEARXNG_TIMEOUT),
                ) as resp:
                    resp.raise_for_status()
                    config = await resp.json()
                names = [
                    str(engine["name"])
                    for engine in config.get("engines", [])
                    if engine.get("enabled")
                    and _ENGINE_CATEGORY in (engine.get("categories") or [])
                ]
            except Exception as e:
                logger.warning(
                    f"Could not read the SearXNG engine list from /config: {e}"
                )
                _ENGINE_HEALTH.postpone_inventory()
                return
            _ENGINE_HEALTH.set_inventory(names)

    async def _search_searxng(
        self,
        query: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> List[dict]:
        """Query SearXNG with the engines that are not blocked; return its results.

        Error texts are requested in English (`locale=en`) so the engine
        failures in the response can be classified. Returns [] without
        contacting SearXNG when every engine is blocked.
        """
        if not self.valves.SEARCH_WITH_SEARXNG or not self.valves.SEARXNG_BASE_URL:
            return []

        # ── Step 1: build the request ──
        language = self.valves.SEARXNG_LANGUAGE.strip() or self._query_language(query)
        url = self.valves.SEARXNG_BASE_URL.replace("<query>", quote_plus(query))
        url += ("&" if "?" in url else "?") + f"language={quote_plus(language)}"
        url += "&locale=en"
        headers = {
            "Accept": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
        }
        if self.valves.SEARXNG_API_TOKEN:
            headers["Authorization"] = f"Bearer {self.valves.SEARXNG_API_TOKEN}"

        timeout = aiohttp.ClientTimeout(total=self.valves.SEARXNG_TIMEOUT)

        # ── Step 2: query only the engines still available ──
        await self._refresh_searxng_inventory()
        slots, _ = _searxng_primitives()
        async with slots:
            # Chosen inside the slot, so a ban reported by an earlier query of
            # the same burst already excludes the engine.
            engines = _ENGINE_HEALTH.select()
            if engines is not None and not engines:
                return []
            form = {"q": query, "format": "json", "language": language, "locale": "en"}
            if engines:
                url += f"&engines={quote_plus(','.join(engines))}"
                form["engines"] = ",".join(engines)
            try:
                # Reuse the shared HTTP session instead of creating a new one each time
                session = await get_http_session(self.valves.SEARXNG_TIMEOUT)
                if self.valves.SEARXNG_METHOD == "POST":
                    async with session.post(url, data=form, timeout=timeout) as resp:
                        resp.raise_for_status()
                        data = await resp.json()
                else:
                    async with session.get(url, timeout=timeout) as resp:
                        resp.raise_for_status()
                        data = await resp.json()
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                _ENGINE_HEALTH.release(engines)
                logger.error(f"Error searching SearXNG: {str(e)}")
                return []
            except Exception as e:
                _ENGINE_HEALTH.release(engines)
                logger.error(f"Unexpected error in SearXNG search: {str(e)}")
                return []
            if not isinstance(data, dict):
                _ENGINE_HEALTH.release(engines)
                return []
            events = _ENGINE_HEALTH.record(engines, data)

        # ── Step 3: report engine changes, then parse the results ──
        for line in events:
            logger.warning(line)
            if __event_emitter__:
                await __event_emitter__(
                    {"type": "status", "data": {"description": line, "done": False}}
                )

        max_results = (
            self.user_valves.SEARXNG_MAX_RESULTS or self.valves.SEARXNG_MAX_RESULTS
        )
        results = []
        for r in data.get("results", [])[:max_results]:
            url = r.get("url")
            if url:
                results.append(
                    {
                        "url": url,
                        "title": r.get("title", ""),
                        "snippet": r.get("content", "") or r.get("snippet", ""),
                        "engines": list(
                            r.get("engines") or [r.get("engine") or "searxng"]
                        ),
                    }
                )
        return results

    # endregion

    # region ── Raw File Fetch ─────────────────────────────────────────────────

    def _is_raw_file_url(self, url: str) -> bool:
        """Whether `url` points at a raw source file to fetch as text instead of crawling."""
        if not url or not self.valves.RAW_FILE_FETCH_ENABLED:
            return False

        url_lower = url.lower()
        parsed = urlparse(url)
        netloc = parsed.netloc.lower()

        raw_hosts = [
            "raw.githubusercontent.com",
            "gist.githubusercontent.com",
            "raw.gitlab.com",
        ]
        if any(host in netloc for host in raw_hosts):
            return True

        if "gitlab.com" in netloc and "/-/raw/" in parsed.path:
            return True

        if "bitbucket.org" in netloc and "/raw/" in parsed.path:
            return True

        pastebin_raw_patterns = ["pastebin.com/raw/", "hastebin.com/raw/", "dpaste.com"]
        if any(p in url_lower for p in pastebin_raw_patterns):
            return True

        CODE_HOSTING_DOMAINS = (
            "github.com",
            "gitlab.com",
            "bitbucket.org",
            "codeberg.org",
            "sr.ht",
            "gist.github.com",
        )
        if not any(h in netloc for h in CODE_HOSTING_DOMAINS):
            return False

        extensions = [
            e.strip().lower()
            for e in self.valves.RAW_FILE_EXTENSIONS.split(",")
            if e.strip()
        ]
        path_only = parsed.path.rstrip("/").lower()
        if any(path_only.endswith(ext) for ext in extensions):
            return True
        if any(url_lower.endswith(ext) for ext in extensions):
            return True

        return False

    @staticmethod
    def _convert_blob_to_raw_url(url: str) -> Optional[str]:
        """Map a GitHub/GitLab "blob" page URL to its raw-file URL; None otherwise."""
        gh_pattern = re.compile(
            r"^https?://github\.com/([^/]+)/([^/]+)/blob/([^/]+)/(.+)$", re.IGNORECASE
        )
        m = gh_pattern.match(url)
        if m:
            user, repo, ref, path = m.groups()
            return f"https://raw.githubusercontent.com/{user}/{repo}/{ref}/{path}"

        gl_pattern = re.compile(
            r"^(https?://gitlab\.com/[^/]+/[^/]+)/-/blob/([^/]+)/(.+)$", re.IGNORECASE
        )
        m = gl_pattern.match(url)
        if m:
            base, ref, path = m.groups()
            return f"{base}/-/raw/{ref}/{path}"

        return None

    async def _fetch_raw_content(
        self,
        urls: List[str],
        query: str = "",
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> List[dict]:
        """Fetch raw source files (code, JSON, YAML, Markdown) over HTTP as text items.

        Items are {"topic": "Raw: <file>", "summary": "[KEEP] + fenced code",
        "source"}; they skip crawling and the relevance judge.
        """
        if not urls:
            return []

        if __event_emitter__ and self.valves.MORE_STATUS:
            url_list = ", ".join(urls[:3])
            if len(urls) > 3:
                url_list += f" and {len(urls)-3} more"
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"📄 Fetching raw files: {url_list}",
                        "done": False,
                    },
                }
            )

        max_size = self.valves.RAW_FILE_MAX_SIZE
        results = []

        async def fetch_one(url: str, session: aiohttp.ClientSession) -> Optional[dict]:
            try:
                headers = {
                    "User-Agent": self.valves.CRAWL4AI_USER_AGENT,
                    "Accept": "text/plain,text/*,application/octet-stream,*/*",
                }
                async with session.get(
                    url, headers=headers, timeout=aiohttp.ClientTimeout(total=30)
                ) as resp:
                    if resp.status >= 400:
                        logger.warning(
                            f"Raw fetch failed for {url}: HTTP {resp.status}"
                        )
                        return None

                    chunks = []
                    total = 0
                    async for chunk in resp.content.iter_chunked(8192):
                        total += len(chunk)
                        if max_size > 0 and total > max_size:
                            chunks.append(chunk[: max_size - (total - len(chunk))])
                            break
                        chunks.append(chunk)
                    raw_text = b"".join(chunks).decode("utf-8", errors="replace")

                    if max_size > 0 and total > max_size:
                        raw_text += (
                            "\n\n[Content truncated — file exceeds RAW_FILE_MAX_SIZE]"
                        )

                    path = urlparse(url).path.rstrip("/")
                    filename = path.split("/")[-1] if path else "raw file"
                    try:
                        filename = unquote(filename)
                    except Exception:
                        pass

                    ext = filename.rsplit(".", 1)[-1] if "." in filename else ""
                    lang = ext if ext and len(ext) <= 20 else ""

                    if __event_emitter__ and self.valves.MORE_STATUS:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {
                                    "description": f"📄 Fetched raw file: {filename} ({len(raw_text)} chars)",
                                    "done": False,
                                },
                            }
                        )

                    return {
                        "topic": f"Raw: {filename}",
                        "summary": f"[KEEP]\n```{lang}\n{raw_text}\n```",
                        "source": url,
                    }
            except asyncio.TimeoutError:
                logger.warning(f"Raw fetch timeout for {url}")
                return None
            except Exception as e:
                logger.error(f"Raw fetch error for {url}: {e}")
                return None

        connector = aiohttp.TCPConnector(limit_per_host=10)
        async with aiohttp.ClientSession(connector=connector) as session:
            tasks = [fetch_one(url, session) for url in urls]
            fetched = await asyncio.gather(*tasks, return_exceptions=True)

        for item in fetched:
            if isinstance(item, dict) and item is not None:
                results.append(item)
            elif isinstance(item, Exception):
                logger.error(f"Raw fetch exception: {item}")

        if results and __event_emitter__ and self.valves.MORE_STATUS:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"📄 Raw files fetched: {len(results)}/{len(urls)}",
                        "done": False,
                    },
                }
            )

        return results

    # endregion

    # region ── Unified Crawler (Cache + Batches) ─────────────────────────────

    async def _crawl_urls_with_cache(
        self,
        urls: List[str],
        query: str,
        max_tokens: int = 0,
        extract_links: bool = False,
        url_depths: Optional[List[int]] = None,
        total_remaining: Optional[int] = None,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> dict:
        """Crawl `urls` (in rank order), serving cached pages from the page cache.

        Returns {"content", "images", "videos", "links" or "links_with_depth",
        "pages_crawled", "tokens_used"}. Research strategies call this repeatedly;
        self.pages_crawled carries the rank across those calls, so later pages get
        smaller budgets.
        """
        crawl_results = []
        image_list = []
        video_list = []
        seen_images = set()
        seen_videos = set()
        total_tokens = 0
        all_links = []
        links_with_depth = []

        thumbnail_size = (
            self.user_valves.CRAWL4AI_THUMBNAIL_SIZE
            or self.valves.CRAWL4AI_THUMBNAIL_SIZE
            or 200
        )

        # ── Step 1: serve cache hits ──
        cached_results, uncached_urls, cache_hit_urls, cache_hit_chunks = (
            await self._handle_cache_and_split(urls, query, __event_emitter__)
        )

        total_processing = cache_hit_urls + len(uncached_urls)
        if __event_emitter__ and self.valves.MORE_STATUS:
            if total_remaining is not None:
                msg = f"🔍 Processing batch of {total_processing} URLs ({total_remaining} total remaining in this crawl)..."
            else:
                msg = f"🔍 Processing {total_processing} most relevant results ({cache_hit_urls} from cache, {len(uncached_urls)} to crawl)..."
            await __event_emitter__(
                {"type": "status", "data": {"description": msg, "done": False}}
            )

        if cached_results:
            async with self.stats_lock:
                self.content_counter += len(cached_results)
                crawl_results.extend(cached_results)

        # ── Step 2: budget per page by rank, then crawl in parallel batches ──
        if uncached_urls:
            max_parallel = self.valves.CRAWL4AI_PARALLEL_BATCHES
            sem = asyncio.Semaphore(max_parallel)
            batch_tasks = []
            batches = []
            # Token budget per page: pages already crawled in this search count
            # one rank each; within this call, every CRAWL4AI_FULL_BUDGET_PAGES
            # pages (in relevance order) share a rank, so the top group is read
            # in full before the budget decays. CRAWL4AI_BATCH only sets how many
            # pages are crawled in parallel. Pages whose budget falls below the
            # minimum are not crawled.
            group = self.valves.CRAWL4AI_FULL_BUDGET_PAGES
            page_budgets: Dict[str, int] = {}
            ranked_urls: List[str] = []
            for position, url in enumerate(uncached_urls):
                rank = self.pages_crawled + position // group + 1
                page_budget = self._compute_token_budget(rank, max_tokens)
                if page_budget is None:
                    logger.debug(f"Skipping {url}: rank {rank} budget below minimum")
                    if __event_emitter__ and self.valves.MORE_STATUS:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {
                                    "description": f"⏭️ Skipping {url}: token budget for rank {rank} below minimum.",
                                    "done": False,
                                },
                            }
                        )
                    continue
                page_budgets[url] = page_budget
                ranked_urls.append(url)

            for i in range(0, len(ranked_urls), self.valves.CRAWL4AI_BATCH):
                batch = ranked_urls[i : i + self.valves.CRAWL4AI_BATCH]
                batch_index = len(batches)
                budget = page_budgets[batch[0]]  # the largest in the batch
                batches.append(
                    (
                        batch,
                        batch_index,
                        budget,
                        {u.rstrip("/"): page_budgets[u] for u in batch},
                    )
                )

                async def process_batch(
                    batch=batch, budget=budget, batch_index=batch_index
                ):
                    async with sem:
                        urls_str = ", ".join(batch[:3])
                        if len(batch) > 3:
                            urls_str += f" and {len(batch)-3} more"
                        if __event_emitter__ and self.valves.MORE_STATUS:
                            smallest = page_budgets[batch[-1]]
                            span = (
                                f"{budget}"
                                if smallest == budget
                                else f"{budget} to {smallest}"
                            )
                            await __event_emitter__(
                                {
                                    "type": "status",
                                    "data": {
                                        "description": f"Batch {batch_index+1}: {span} tokens per page (base {max_tokens}, decayed by rank).",
                                        "done": False,
                                    },
                                }
                            )
                            await __event_emitter__(
                                {
                                    "type": "status",
                                    "data": {
                                        "description": f"Batch {batch_index+1}: Processing {len(batch)} URL(s): {urls_str}",
                                        "done": False,
                                    },
                                }
                            )
                        await asyncio.sleep(0.2)
                        return await self._crawl_url(
                            urls=batch,
                            query=query,
                            token_budget=budget,
                            extract_links=extract_links,
                            skip_validation=True,
                            __event_emitter__=__event_emitter__,
                        )

                batch_tasks.append(process_batch())

            # ── Step 3: cache, trim and collect the crawled pages ──
            results = await asyncio.gather(*batch_tasks, return_exceptions=True)
            total_tokens = await self._process_batch_results(
                results,
                batches,
                query,
                seen_images,
                seen_videos,
                image_list,
                video_list,
                crawl_results,
                thumbnail_size,
                __event_emitter__,
            )

            # ── Step 4: links for research strategies ──
            for batch_idx, crawled_batch in enumerate(results):
                if isinstance(crawled_batch, dict):
                    links = crawled_batch.get("links", [])
                    if url_depths and len(urls) == 1:
                        parent_depth = url_depths[0]
                        links_with_depth.extend(
                            [(link, parent_depth + 1) for link in links]
                        )
                    else:
                        all_links.extend(links)

        if url_depths and links_with_depth:
            return {
                "content": crawl_results,
                "images": image_list,
                "videos": video_list,
                "links_with_depth": links_with_depth,
                "pages_crawled": self.pages_crawled,
                "tokens_used": total_tokens,
            }
        else:
            return {
                "content": crawl_results,
                "images": image_list,
                "videos": video_list,
                "links": all_links,
                "pages_crawled": self.pages_crawled,
                "tokens_used": total_tokens,
            }

    # endregion

    # region ── Main Entry Point ───────────────────────────────────────────────

    async def _prepare_search_urls(
        self,
        query: str,
        urls: Optional[List[str]],
        __event_emitter__: Callable[[dict], Any],
        __user__: Optional[dict],
    ) -> Tuple[List[str], List[str]]:
        """Turn the query (plus optional `urls`) into the ordered list of URLs to crawl.

        Returns (urls, user_provided_urls). Order matters: it is the crawl rank, and
        the rank sets each page's token budget. User URLs come first and skip the
        search checks; the round loop in _search_and_crawl puts them first again
        after the LLM filter, so only the cache exclusion can drop them. Homonym
        detection runs in parallel with the search and feeds the LLM URL filter.
        """
        gathered_urls = []
        user_provided_urls = []

        # ── Step 1: URLs given by the model go first ──
        if urls:
            for url in urls:
                if not url.startswith("http"):
                    url = f"https://{url}"
                if self._is_html_url(url) and url not in gathered_urls:
                    gathered_urls.append(url)
                    user_provided_urls.append(url)

        # ── Step 2: search; homonym detection runs meanwhile ──
        expand_task = asyncio.create_task(
            self._expand_query_with_llm(query, __event_emitter__)
        )
        homonym_task = (
            asyncio.create_task(self._detect_homonyms_llm(query, __event_emitter__))
            if self.valves.USE_LLM_URL_FILTER
            else None
        )

        search_queries = await expand_task
        search_results = await self._search_all_queries(
            search_queries, __event_emitter__, __user__
        )

        # ── Step 3: domain, static and HTTP checks ──
        if search_results:
            all_urls = [r["url"] for r in search_results]
            valid_urls = await self._validate_url_pipeline(
                all_urls,
                query,
                check_accessibility=True,
                check_keywords=False,
                __event_emitter__=__event_emitter__,
            )
            valid_set = set(valid_urls)
            search_results = [r for r in search_results if r["url"] in valid_set]

        if not search_results:
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"No valid URLs found for query '{query}' after static validation.",
                            "done": True,
                        },
                    }
                )
            return [], []

        if homonym_task:
            self._detected_homonyms = await homonym_task

        # ── Step 4: one Wikipedia language per article ──
        if any("wikipedia.org" in r.get("url", "") for r in search_results):
            search_results, removed = await self._deduplicate_wikipedia_search_results(
                search_results, __user__=__user__, __event_emitter__=__event_emitter__
            )
            if removed > 0 and __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"🌐 Deduplicated Wikipedia URLs: removed {removed} duplicate language variant{'s' if removed != 1 else ''}.",
                            "done": False,
                        },
                    }
                )

        # ── Step 5: rank by match with the query (sets the crawl order) ──
        if self.valves.USE_SEMANTIC_FILTER and search_results:
            filtered_urls = await self._semantic_filter_urls(
                search_results, query, __event_emitter__
            )
            if len(filtered_urls) >= 2:
                search_urls = filtered_urls
            else:
                search_urls = [r["url"] for r in search_results]
        else:
            search_urls = [r["url"] for r in search_results]

        for url in search_urls:
            if url not in gathered_urls:
                gathered_urls.append(url)

        # ── Step 6: drop URLs the cache filter rejected before ──
        # URLs the cache filter rejected earlier are dropped before crawling
        # (_handle_cache_and_split); drop them here so the LLM URL filter does
        # not spend a judgement on them and its count matches what is crawled.
        if self.valves.USE_PAGE_CACHE and gathered_urls:
            kept_urls = []
            for url in gathered_urls:
                if await self._is_url_excluded(url):
                    logger.info(f"Rejected earlier by the cache filter: {url}")
                    if __event_emitter__ and self.valves.MORE_STATUS:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {
                                    "description": f"🛑 Rejected earlier by the cache filter: {url}",
                                    "done": False,
                                },
                            }
                        )
                    continue
                kept_urls.append(url)
            gathered_urls = kept_urls

        # ── Step 7: LLM URL filter ──
        if self.valves.USE_LLM_URL_FILTER and gathered_urls:
            max_urls_limit = (
                self.user_valves.CRAWL4AI_MAX_URLS or self.valves.CRAWL4AI_MAX_URLS
            )
            gathered_urls = await self._filter_urls_with_llm(
                gathered_urls,
                query,
                min_urls=max_urls_limit,
                __event_emitter__=__event_emitter__,
            )

        return gathered_urls, user_provided_urls

    async def _run_normal_crawl(
        self,
        gathered_urls: List[str],
        query: str,
        max_images: int,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> Tuple[List[dict], List[str], List[str], int]:
        """Normal mode: crawl the given URLs once, no link following.

        Returns (content items, images, videos, tokens used); on error, empty results.
        """
        if __event_emitter__ and self.valves.MORE_STATUS:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": "────────────── CRAWLING STARTS ──────────────",
                        "done": False,
                    },
                }
            )
        try:
            result = await self._crawl_urls_with_cache(
                urls=gathered_urls,
                query=query,
                max_tokens=self.valves.CRAWL4AI_MAX_TOKENS,
                extract_links=False,
                __event_emitter__=__event_emitter__,
            )
            return (
                result["content"],
                result["images"],
                result["videos"],
                result["tokens_used"],
            )
        except Exception as e:
            logger.error(f"Normal crawl failed: {e}\n{traceback.format_exc()}")
            return [], [], [], 0

    async def _process_batch_results(
        self,
        results: List[Any],
        batches: List[Tuple[List[str], int, Optional[int], Dict[str, int]]],
        query: str,
        seen_images: set,
        seen_videos: set,
        image_list: List[str],
        video_list: List[str],
        crawl_results: List[dict],
        thumbnail_size: int,
        __event_emitter__: Callable[[dict], Any],
    ) -> int:
        """Turn Crawl4AI batch results into content items; return the tokens kept.

        Per batch: cache each page (starting its cache filter task), collect valid
        images and videos. Then trim every page to its own budget
        (_process_single_page) and add it to `crawl_results`. The cache filter tasks
        are awaited before returning; they only decide what stays cached.
        """
        total_tokens = 0
        pages_attempted = sum(
            len(entry[0]) for entry in batches if entry[2] is not None
        )

        # ── Step 1: cache pages (starts cache filters), collect media ──
        filter_tasks = []
        for batch_idx, crawled_batch in enumerate(results):
            if isinstance(crawled_batch, Exception):
                logger.error(f"Batch crawl error: {crawled_batch}")
                continue
            if not isinstance(crawled_batch, dict):
                continue

            if self.valves.USE_PAGE_CACHE:
                for result_entry in crawled_batch.get("raw_results", []):
                    url = result_entry.get("url")
                    markdown = result_entry.get("markdown")
                    if url and markdown:
                        ft = await self._cache_page(url, markdown, __event_emitter__)
                        if ft is not None:
                            filter_tasks.append(ft)

            for img_url in crawled_batch.get("images", []):
                parsed_image = urlparse(img_url)
                base_image_url = (
                    f"{parsed_image.scheme}://{parsed_image.netloc}{parsed_image.path}"
                )
                if base_image_url in seen_images:
                    continue
                seen_images.add(base_image_url)
                thumbnail_url = f"https://images.weserv.nl/?url={quote(img_url)}&w={thumbnail_size}&h={thumbnail_size}&fit=inside"
                # Validate original and thumbnail in parallel
                ok_orig, ok_thumb = await asyncio.gather(
                    self._validate_image_url(img_url),
                    self._validate_image_url(thumbnail_url),
                )
                if ok_orig and ok_thumb:
                    image_list.append(img_url)

            for vid_url in crawled_batch.get("videos", []):
                parsed_video = urlparse(vid_url)
                base_video_url = (
                    f"{parsed_video.scheme}://{parsed_video.netloc}{parsed_video.path}"
                )
                if base_video_url in seen_videos:
                    continue
                seen_videos.add(base_video_url)
                video_list.append(vid_url)

        self.pages_crawled += pages_attempted

        # ── Step 2: trim each page to its budget and add it to the results ──
        page_tasks = []
        for batch_idx, crawled_batch in enumerate(results):
            if isinstance(crawled_batch, Exception) or not isinstance(
                crawled_batch, dict
            ):
                continue
            raw_results = crawled_batch.get("raw_results", [])
            for idx, page_data in enumerate(crawled_batch.get("content", [])):
                source_url = ""
                if idx < len(raw_results):
                    source_url = raw_results[idx].get("url", "")
                page_tasks.append(
                    self._process_single_page(
                        page_data, batch_idx, batches, source_url, return_batch_idx=True
                    )
                )

        per_batch_tokens = {}
        if page_tasks:
            processed = await asyncio.gather(*page_tasks)
            for batch_idx in set(b[1] for b in batches):
                per_batch_tokens[batch_idx] = 0
            for norm_content, token_count, batch_idx in processed:
                if norm_content:
                    async with self.stats_lock:
                        crawl_results.extend(norm_content)
                        total_tokens += token_count
                        self.crawl_counter += len(norm_content)
                        self.content_counter += 1
                per_batch_tokens[batch_idx] += token_count

        # ── Step 3: wait for the cache filters, report per batch ──
        if filter_tasks:
            await asyncio.gather(*filter_tasks, return_exceptions=True)

        if __event_emitter__ and self.valves.MORE_STATUS:
            for batch_urls, batch_index, *_ in batches:
                tokens_batch = per_batch_tokens.get(batch_index, 0)
                msg = (
                    f"Batch {batch_index+1} finished: Extracted {tokens_batch} tokens."
                )
                await __event_emitter__(
                    {"type": "status", "data": {"description": msg, "done": False}}
                )
                logger.info(msg)

        return total_tokens

    async def _process_single_page(
        self,
        page_data: dict,
        batch_idx: int,
        batches: List[tuple],
        source_url: str = "",
        return_batch_idx: bool = False,
    ) -> Union[Tuple[list, int], Tuple[list, int, int]]:
        """Normalise one crawled page, trim it to its token budget and tag its source.

        The budget is the page's own (batches[i][3], keyed by URL without trailing
        slash); a URL changed by a redirect falls back to the batch budget.
        Returns (items, tokens), plus batch_idx when return_batch_idx is set.
        """
        content_list = page_data.get("content", [])
        if not content_list:
            return ([], 0, batch_idx) if return_batch_idx else ([], 0)

        norm = self._normalize_content(content_list)
        if not norm:
            return ([], 0, batch_idx) if return_batch_idx else ([], 0)

        content_str = orjson.dumps(norm).decode("utf-8")
        tokens = await self._count_tokens(content_str)

        # This page's budget (see _compute_token_budget and the batching in
        # _crawl_urls_with_cache); entries without per-page budgets, or a URL
        # changed by a redirect, fall back to the batch budget.
        entry = batches[batch_idx]
        page_budget = entry[3].get(source_url.rstrip("/")) if len(entry) > 3 else None
        effective = page_budget or entry[2]
        if effective:
            if tokens > effective:
                norm = self._fit_items_to_budget(norm, effective)
                tokens = await self._count_tokens(orjson.dumps(norm).decode("utf-8"))

        if source_url:
            for item in norm:
                if isinstance(item, dict):
                    item["source"] = source_url

        if return_batch_idx:
            return norm, tokens, batch_idx
        return norm, tokens

    async def _run_research_crawl(
        self,
        gathered_urls: List[str],
        query: str,
        effective_crawl_mode: str,
        max_urls: int,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> Tuple[List[dict], List[str], List[str], int]:
        """Research mode: run the chosen link-following strategy (_research_crawl).

        Returns (content items, images, videos, tokens used).
        """
        crawl_results = []
        image_list = []
        video_list = []

        research_result = await self._research_crawl(
            urls=gathered_urls,
            query=query,
            mode=effective_crawl_mode,
            max_tokens=self.valves.CRAWL4AI_MAX_TOKENS,
            max_urls=max_urls,
            __event_emitter__=__event_emitter__,
        )

        if "content" in research_result:
            crawl_results.extend(research_result["content"])
            if self.valves.DEBUG:
                logger.info(
                    f"Research mode added {len(research_result['content'])} content items"
                )
        if "images" in research_result:
            image_list.extend(research_result["images"])
        if "videos" in research_result:
            video_list.extend(research_result["videos"])

        total_tokens = research_result.get("tokens_used", 0)
        return crawl_results, image_list, video_list, total_tokens

    async def _display_media(
        self,
        image_list: List[str],
        video_list: List[str],
        max_images: int,
        __event_emitter__: Callable[[dict], Any],
    ) -> None:
        """Show the collected images and videos in the chat, if media display is on."""
        if not __event_emitter__:
            return
        if not (
            self.user_valves.CRAWL4AI_DISPLAY_MEDIA
            or self.valves.CRAWL4AI_DISPLAY_MEDIA
        ):
            return

        thumbnail_size = (
            self.user_valves.CRAWL4AI_THUMBNAIL_SIZE
            or self.valves.CRAWL4AI_THUMBNAIL_SIZE
            or 200
        )

        max_items = self.valves.CRAWL4AI_MAX_MEDIA_ITEMS
        image_list = image_list[:max_images] if max_images > 0 else image_list
        video_list = video_list[:max_items] if max_items > 0 else video_list

        if image_list:
            image_markdown = ""
            for img_url in image_list:
                if (
                    self.user_valves.CRAWL4AI_DISPLAY_THUMBNAILS
                    or self.valves.CRAWL4AI_DISPLAY_THUMBNAILS
                ):
                    thumbnail_url = f"https://images.weserv.nl/?url={quote(img_url)}&w={thumbnail_size}&h={thumbnail_size}&fit=inside"
                else:
                    thumbnail_url = img_url
                image_markdown += f"[![image]({thumbnail_url})]({img_url})\n"
            await __event_emitter__(
                {"type": "message", "data": {"content": image_markdown}}
            )

        if video_list:
            video_markdown = "\n\n*Videos links:*\n"
            for idx, vid_url in enumerate(video_list, 1):
                video_markdown += f"{idx}. [{vid_url}]({vid_url})\n"
            await __event_emitter__(
                {"type": "message", "data": {"content": video_markdown}}
            )

    async def _emit_final_status(
        self,
        crawl_results: List[dict],
        start_time: float,
        __event_emitter__: Callable[[dict], Any],
        total_tokens: int = 0,
    ) -> None:
        """Emit the closing status lines: pages crawled, tokens extracted, elapsed time."""
        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": "────────────── FINISHED ──────────────",
                        "done": False,
                    },
                }
            )
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"Crawled {self.pages_crawled} web pages.",
                        "done": True,
                    },
                }
            )
            if self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"All batches finished: {total_tokens} tokens extracted in total",
                            "done": True,
                        },
                    }
                )

        elapsed = time.time() - start_time
        elapsed_str = (
            f"{elapsed:.2f} seconds" if elapsed < 60 else f"{elapsed/60:.2f} minutes"
        )
        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"⏱️ Elapsed time: {elapsed_str}",
                        "done": True,
                    },
                }
            )

    async def _deduplicate_content(self, items: List[dict]) -> List[dict]:
        """Drop near-duplicate items: word-shingle overlap (_deduplicate_lexical), or
        cosine similarity > 0.95 of the first 2000 characters with USE_EMBEDDINGS.
        """
        if len(items) <= 1:
            return items
        if not self.valves.USE_EMBEDDINGS:
            return self._deduplicate_lexical(items)
        try:
            embedder = self._get_embedder()
            if not embedder:
                return items
            summaries = [item.get("summary", "") for item in items]
            if not summaries:
                return items
            # Pages are now whole markdown documents; the first ~2000 chars
            # are enough to spot near-duplicates and keep encoding cheap.
            embeddings = await self._embed(summaries, max_chars=2000)
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms[norms == 0] = 1
            normalized = embeddings / norms
            sim_matrix = np.dot(normalized, normalized.T)
            keep_indices = []
            for i in range(len(items)):
                is_dup = False
                for j in keep_indices:
                    if sim_matrix[i, j] > 0.95:
                        is_dup = True
                        break
                if not is_dup:
                    keep_indices.append(i)
            deduped = [items[i] for i in keep_indices]
            if len(deduped) < len(items):
                logger.info(
                    f"Deduplication: kept {len(deduped)}/{len(items)} unique content items"
                )
            return deduped
        except Exception as e:
            logger.warning(f"Content deduplication failed: {e}")
            return items

    def _deduplicate_lexical(
        self, items: List[dict], threshold: float = 0.8
    ) -> List[dict]:
        """Drop near-duplicate pages by 3-word shingle Jaccard overlap.

        Lexical counterpart of the embedding check above: mirrors and URL
        variants of one page share almost all their shingles, distinct pages
        very few. Items without text are never treated as duplicates.
        """
        kept: List[int] = []
        kept_shingles: List[set] = []
        for i, item in enumerate(items):
            text = item.get("summary", "")
            shingles = _word_shingles(text[:20000]) if isinstance(text, str) else set()
            is_dup = bool(shingles) and any(
                other and len(shingles & other) / len(shingles | other) >= threshold
                for other in kept_shingles
            )
            if not is_dup:
                kept.append(i)
                kept_shingles.append(shingles)
        if len(kept) < len(items):
            logger.info(
                f"Deduplication: kept {len(kept)}/{len(items)} unique content items"
            )
        return [items[i] for i in kept]

    async def search_and_crawl(
        self,
        query: str = "",
        urls: Optional[List[str]] = None,
        max_results: Optional[int] = None,
        max_images: Optional[int] = None,
        research_mode: Optional[bool] = False,
        research_crawl_mode: Optional[str] = None,
        __event_emitter__: Callable[[dict], Any] = None,
        __user__: Optional[dict] = None,
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
    ) -> Union[list, str]:
        """
        Search the web and crawl the resulting pages, returning their extracted text with source URLs. Use it for current facts, documentation, news or anything outside your knowledge. If you already know the exact page that answers the question (official docs, a PEP, an RFC, a specification), pass it in `urls` with an empty `query` instead of searching. If the user gives URLs to raw source files (raw.githubusercontent.com, gist.githubusercontent.com, or paths ending in .py, .js, .ts, .json, .yaml, .md), call this with an empty query and all those URLs in `urls`. Do not mention the internal name of this tool in your answer.

        :param query: Web search query, ideally in the language of the expected sources (English for technical topics). Leave empty to only fetch the given `urls`.
        :param urls: Specific URLs to crawl, in addition to the search results (or instead of them when `query` is empty).
        :param max_results: Maximum number of pages to crawl; fewer pages cost fewer tokens. Leave unset for the default.
        :param max_images: Maximum number of images to show the user. Leave unset for the default.
        :param research_mode: Follow links from the first results for in-depth coverage. Costs much more time and tokens; use only when one page cannot answer the question.
        :param research_crawl_mode: Link-following strategy when research_mode is true: "bfs_deep" (breadth-first inside documentation sites such as docs or wikis), "pseudo_adaptive" (pages whose URLs contain the query words first), "research_filter" (a few query-matching links from each result) or "llm_guided" (keyword-scored links from the first pages). Leave unset to choose automatically from the result URLs.
        """
        # ── Step 1: turn ledger: refuse repeats and searches after the turn's budget ──
        max_fruitless = self.valves.SEARCH_TURN_MAX_FRUITLESS
        max_calls = self.valves.SEARCH_TURN_MAX_CALLS
        turn = _search_turn(__chat_id__, __message_id__)
        request = _turn_request_key(query, urls)
        has_query = bool(query and query.strip())
        if turn is not None:
            refusal = turn.admit(request, has_query, max_fruitless, max_calls)
            if refusal:
                message = _turn_refusal_message(refusal, max_fruitless, max_calls)
                logger.info(f"Call refused ({refusal}) for query '{query}' urls={urls}")
                if __event_emitter__:
                    labels = {
                        "duplicate": "🔁 Search already run in this turn; not repeated.",
                        "closed": f"🚫 Web search closed for this turn after {max_fruitless} searches without useful results.",
                        "limit": f"🚫 Limit of {max_calls} calls per turn reached.",
                    }
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {"description": labels[refusal], "done": True},
                        }
                    )
                return message

        # ── Step 2: run the call ──
        result = await self._search_and_crawl(
            query=query,
            urls=urls,
            max_results=max_results,
            max_images=max_images,
            research_mode=research_mode,
            research_crawl_mode=research_crawl_mode,
            __event_emitter__=__event_emitter__,
            __user__=__user__,
        )

        # ── Step 3: cite exactly the pages the model receives ──
        if __event_emitter__ and isinstance(result, list):
            await self._emit_sources(result, __event_emitter__)

        # ── Step 4: record the outcome ──
        if turn is not None:
            useful = isinstance(result, list) and bool(result)
            if turn.record(request, has_query, useful, max_fruitless) and isinstance(
                result, str
            ):
                result += (
                    f"\nWeb search is now closed for this turn ({max_fruitless} searches "
                    "found nothing useful): further searches will not run."
                )
        return result

    async def _emit_sources(
        self, items: List[dict], __event_emitter__: Callable[[dict], Any]
    ) -> None:
        """One citation per source URL among the returned items, in result order.

        Emitted once, after relevance filtering, so the sources Open WebUI lists
        are the pages the model read: crawled, cached or raw files alike.
        """
        cited = set()
        for item in items:
            if not isinstance(item, dict) or not item.get("source"):
                continue
            url = str(item["source"])
            if url in cited:
                continue
            cited.add(url)
            topic = str(item.get("topic") or "")
            raw_file = topic.startswith("Raw: ")
            name = url if (not topic or topic.startswith("From cache:")) else topic
            await __event_emitter__(
                {
                    "type": "citation",
                    "data": {
                        "document": [
                            (
                                item.get("summary", "")
                                if raw_file
                                else f"Content from {url}"
                            )
                        ],
                        "metadata": [{"source": url}],
                        "source": {"name": name},
                    },
                }
            )

    async def _search_and_crawl(
        self,
        query: str = "",
        urls: Optional[List[str]] = None,
        max_results: Optional[int] = None,
        max_images: Optional[int] = None,
        research_mode: Optional[bool] = False,
        research_crawl_mode: Optional[str] = None,
        __event_emitter__: Callable[[dict], Any] = None,
        __user__: Optional[dict] = None,
    ) -> Union[list, str]:
        """Body of search_and_crawl: one search (and/or fetch of `urls`) and crawl.

        Returns the content items ({"topic", "summary", "source"}) for the model, or
        a string explaining why nothing usable was found: a bare [] makes the model
        retry with new wording. The steps follow the stages in the class docstring.
        """
        # ── Step 1: defaults, opening status, embedder preload ──
        start_time = time.time()
        logger.info(f"Starting search and crawl for '{query}'")

        if not max_images:
            max_images = (
                self.user_valves.CRAWL4AI_MAX_MEDIA_ITEMS
                or self.valves.CRAWL4AI_MAX_MEDIA_ITEMS
            )

        if __event_emitter__ and str(self.valves.INITIAL_RESPONSE).strip() != "":
            await __event_emitter__(
                {
                    "type": "chat:message:delta",
                    "data": {"content": str(self.valves.INITIAL_RESPONSE).strip()},
                }
            )

        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": "────────────── SEARCH STARTS ──────────────",
                        "done": False,
                    },
                }
            )

        global _EMBEDDER_INSTANCE
        # Lexical mode (USE_EMBEDDINGS off) must never load the embedder.
        if self.valves.USE_EMBEDDINGS and _EMBEDDER_INSTANCE is None:

            async def preload_embedder():
                try:
                    await anyio.to_thread.run_sync(self._get_embedder)
                    logger.info("Embedder model preloaded successfully in background")
                except Exception:
                    pass

            asyncio.create_task(preload_embedder())

        # ── Step 2: every search engine blocked → answer at once ──
        # Every SearXNG engine blocked: answer at once instead of spending LLM
        # calls and SearXNG queries; URLs given by the model are still fetched.
        if query and query.strip() and self._searxng_is_only_backend():
            await self._refresh_searxng_inventory()
            unavailable = _ENGINE_HEALTH.unavailable_message()
            if unavailable:
                logger.warning(unavailable)
                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": "⛔ Web search unavailable: every SearXNG engine is blocked. "
                                + _ENGINE_HEALTH.status_note(),
                                "done": not urls,
                            },
                        }
                    )
                if not urls:
                    return unavailable
                query = ""

        # ── Step 3: no query → fetch the given URLs only and return ──
        if not query or not query.strip():
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": "No query provided, processing URLs directly...",
                            "done": False,
                        },
                    }
                )
            if not urls:
                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": "No query and no URLs provided.",
                                "done": True,
                            },
                        }
                    )
                return "No query and no URLs provided."

            gathered_urls = []
            for u in urls:
                if not u.startswith("http"):
                    u = f"https://{u}"
                if u not in gathered_urls:
                    gathered_urls.append(u)

            raw_urls = []
            normal_urls = []
            for url in gathered_urls:
                converted = self._convert_blob_to_raw_url(url)
                if converted and self._is_raw_file_url(converted):
                    raw_urls.append(converted)
                elif self._is_raw_file_url(url):
                    raw_urls.append(url)
                else:
                    normal_urls.append(url)

            raw_content = []
            if raw_urls:
                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"📄 Fetching {len(raw_urls)} raw file(s) directly...",
                                "done": False,
                            },
                        }
                    )
                raw_content = await self._fetch_raw_content(
                    raw_urls, "", __event_emitter__
                )

            normal_results = []
            normal_images = []
            normal_videos = []
            if normal_urls:
                if __event_emitter__:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"🌐 Crawling {len(normal_urls)} non‑raw URL(s)...",
                                "done": False,
                            },
                        }
                    )
                result = await self._crawl_urls_with_cache(
                    urls=normal_urls,
                    query="",
                    max_tokens=self.valves.CRAWL4AI_MAX_TOKENS,
                    extract_links=False,
                    __event_emitter__=__event_emitter__,
                )
                normal_results = result["content"]
                normal_images = result.get("images", [])
                normal_videos = result.get("videos", [])

            final_content = raw_content + normal_results
            final_content = self._normalize_content(final_content)
            final_content = await self._deduplicate_content(final_content)

            await self._display_media(
                normal_images, normal_videos, max_images, __event_emitter__
            )
            await self._emit_final_status(
                final_content, start_time, __event_emitter__, 0
            )
            return final_content

        # ── Step 4: search mode: reset the per-call state ──
        if __event_emitter__:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"🔍 Searching for '{query}'...",
                        "done": False,
                    },
                }
            )

        if self.valves.CACHE_REINDEX:
            logger.info("Cache reindex triggered by valve")
            asyncio.create_task(self._reindex_cache(__event_emitter__))
            self.valves.CACHE_REINDEX = False

        self.crawl_counter = 0
        self.content_counter = 0
        self.pages_crawled = 0
        self.total_urls = 0
        self._visited_urls.clear()
        self._previous_queries.clear()
        self._previous_queries.append(query)
        self._url_filter_rejected.clear()

        # ── Step 5: query → ordered URL list (search, checks, ranking, LLM filter) ──
        gathered_urls, user_provided_urls = await self._prepare_search_urls(
            query, urls, __event_emitter__, __user__
        )

        # ── Step 6: raw source files are fetched as text, not crawled ──
        raw_urls = []
        normal_urls = []
        for url in gathered_urls:
            converted = self._convert_blob_to_raw_url(url)
            if converted and self._is_raw_file_url(converted):
                raw_urls.append(converted)
            elif self._is_raw_file_url(url):
                raw_urls.append(url)
            else:
                normal_urls.append(url)

        raw_content = []
        if raw_urls:
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"📄 Fetching {len(raw_urls)} raw file(s) directly...",
                            "done": False,
                        },
                    }
                )
            raw_content = await self._fetch_raw_content(
                raw_urls, query, __event_emitter__
            )

        gathered_urls = normal_urls

        # ── Step 7: nothing to crawl → explain why ──
        if not gathered_urls and not raw_content:
            if __event_emitter__:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"Nothing found for query '{query}'.",
                            "done": True,
                        },
                    }
                )
            await self._emit_final_status([], start_time, __event_emitter__)
            logger.info(
                f"Search and crawl finished in {time.time() - start_time:.2f} seconds"
            )
            if self._searxng_is_only_backend() and _ENGINE_HEALTH.all_blocked():
                return _ENGINE_HEALTH.unavailable_message()
            return self._no_useful_results_message(query, [])

        # ── Step 8: round loop: crawl, judge relevance, optionally refine ──
        all_crawl_results = []
        all_image_list = []
        all_video_list = []
        total_tokens_accum = 0
        round_num = 1
        max_rounds = 1 + (
            self.valves.MAX_REFINEMENT_ROUNDS
            if self.valves.RELEVANCE_FILTER_ENABLED
            else 0
        )

        current_query = query
        search_blocked = False
        evaluated_items: List[dict] = []
        gathered_for_round = gathered_urls
        user_provided_for_round = user_provided_urls

        while round_num <= max_rounds:
            if round_num == 1:
                search_only_urls = [
                    url
                    for url in gathered_for_round
                    if url not in user_provided_for_round
                ]
                gathered_for_round = user_provided_for_round + search_only_urls

            # 8a: cap the URL count (user URLs first)
            max_urls = (
                self.user_valves.CRAWL4AI_MAX_URLS or self.valves.CRAWL4AI_MAX_URLS
            )
            if len(gathered_for_round) > max_urls:
                if self.valves.DEBUG:
                    logger.info(
                        f"Limiting URLs from {len(gathered_for_round)} to {max_urls}"
                    )
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"✂️ Limiting to {max_urls} URLs (from {len(gathered_for_round)} total). Prioritizing URLs provided by the user.",
                                "done": False,
                            },
                        }
                    )
                    await asyncio.sleep(0.3)
                gathered_for_round = gathered_for_round[:max_urls]

            # 8b: normal or research crawl, and which research strategy
            mode_policy = self.valves.RESEARCH_MODE_POLICY
            strategy_policy = self.valves.RESEARCH_STRATEGY_POLICY

            if mode_policy == "always":
                effective_research_mode = True
            elif mode_policy == "never":
                effective_research_mode = False
            else:
                if research_crawl_mode and research_crawl_mode in [
                    "pseudo_adaptive",
                    "llm_guided",
                    "bfs_deep",
                    "research_filter",
                ]:
                    effective_research_mode = True
                else:
                    effective_research_mode = (
                        research_mode or self.user_valves.RESEARCH_MODE
                    )

            use_research = bool(effective_research_mode and gathered_for_round)
            if strategy_policy != "auto":
                effective_crawl_mode = strategy_policy
            elif research_crawl_mode in [
                "pseudo_adaptive",
                "llm_guided",
                "bfs_deep",
                "research_filter",
            ]:
                effective_crawl_mode = research_crawl_mode
            elif use_research:
                effective_crawl_mode = self._auto_select_research_mode(
                    gathered_for_round, current_query
                )
            else:
                effective_crawl_mode = None

            self.total_urls = len(gathered_for_round)
            mode_line = (
                f"🧭 Round {round_num}/{max_rounds}: "
                + (
                    f"research mode, '{effective_crawl_mode}' strategy"
                    if use_research
                    else "normal crawl"
                )
                + f" (policy={mode_policy}, research_mode={research_mode}, "
                f"research_crawl_mode={research_crawl_mode or 'auto'}, query: '{current_query}')"
            )
            logger.info(mode_line)
            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {"description": mode_line, "done": False},
                    }
                )

            # 8c: crawl
            if use_research:
                round_crawl_results, round_images, round_videos, round_tokens = (
                    await self._run_research_crawl(
                        gathered_for_round,
                        current_query,
                        effective_crawl_mode,
                        max_urls,
                        __event_emitter__=__event_emitter__,
                    )
                )
            else:
                round_crawl_results, round_images, round_videos, round_tokens = (
                    await self._run_normal_crawl(
                        gathered_for_round,
                        current_query,
                        max_images,
                        __event_emitter__=__event_emitter__,
                    )
                )

            all_crawl_results.extend(round_crawl_results)
            all_image_list.extend(round_images)
            all_video_list.extend(round_videos)
            total_tokens_accum += round_tokens

            for url in gathered_for_round:
                self._visited_urls.add(url)

            # 8d: relevance judge; stop, or search again with a new query
            if self.valves.RELEVANCE_FILTER_ENABLED:
                evaluated_items = list(all_crawl_results)
                enough, filtered_content = await self._evaluate_content_relevance(
                    all_crawl_results, query, __event_emitter__
                )
                if enough:
                    all_crawl_results = filtered_content
                    break
                else:
                    if round_num >= max_rounds:
                        if (
                            max_rounds > 1
                            and __event_emitter__
                            and self.valves.MORE_STATUS
                        ):
                            await __event_emitter__(
                                {
                                    "type": "status",
                                    "data": {
                                        "description": "⚠️ Maximum refinement rounds reached. Proceeding with current content.",
                                        "done": False,
                                    },
                                }
                            )
                        all_crawl_results = filtered_content
                        break
                    if self._searxng_is_only_backend() and _ENGINE_HEALTH.all_blocked():
                        if __event_emitter__:
                            await __event_emitter__(
                                {
                                    "type": "status",
                                    "data": {
                                        "description": "⛔ Not refining the query: every SearXNG engine is blocked. "
                                        + _ENGINE_HEALTH.status_note(),
                                        "done": False,
                                    },
                                }
                            )
                        all_crawl_results = filtered_content
                        search_blocked = True
                        break
                    new_query = await self._reformulate_query(
                        query, all_crawl_results, __event_emitter__
                    )
                    if not new_query or new_query in self._previous_queries:
                        logger.warning(
                            "Refinement failed to generate new query; stopping."
                        )
                        all_crawl_results = filtered_content
                        break
                    current_query = new_query
                    self._previous_queries.append(current_query)
                    gathered_for_round, user_provided_for_round = (
                        await self._prepare_search_urls(
                            current_query, None, __event_emitter__, __user__
                        )
                    )
                    gathered_for_round = [
                        u for u in gathered_for_round if u not in self._visited_urls
                    ]
                    if not gathered_for_round:
                        logger.info("No new URLs found after refinement; stopping.")
                        all_crawl_results = filtered_content
                        search_blocked = (
                            self._searxng_is_only_backend()
                            and _ENGINE_HEALTH.all_blocked()
                        )
                        break
                    round_num += 1
            else:
                all_crawl_results = round_crawl_results
                break

        # ── Step 9: merge, normalise, deduplicate, show media, return ──
        crawl_results = raw_content + all_crawl_results
        crawl_results = self._normalize_content(crawl_results)
        crawl_results = await self._deduplicate_content(crawl_results)

        await self._display_media(
            all_image_list, all_video_list, max_images, __event_emitter__
        )
        await self._emit_final_status(
            crawl_results, start_time, __event_emitter__, total_tokens_accum
        )

        await self._close_validation_session()

        logger.info(
            f"Search and crawl finished in {time.time() - start_time:.2f} seconds"
        )
        if not crawl_results:
            # A bare [] gives the model nothing to act on, so it keeps retrying
            # the search with new wording; tell it what happened instead.
            unavailable = _ENGINE_HEALTH.unavailable_message() if search_blocked else ""
            return unavailable or self._no_useful_results_message(
                query, evaluated_items
            )
        return crawl_results

    # endregion

    # region ── Relevance Filter & Refinement Methods ─────────────────────────

    def _sample_pages(self, items: List[dict], limit: int) -> List[str]:
        """Up to `limit` lines '- url: "first 100 characters"', one per source."""
        samples, seen_sources = [], set()
        for item in items or []:
            if not isinstance(item, dict):
                continue
            source = str(item.get("source") or "")
            if not source or source in seen_sources:
                continue
            seen_sources.add(source)
            text = self._normalize_content([item])[0]["summary"]
            snippet = " ".join(text.split())[:100]
            samples.append(f'- {source}: "{snippet}"')
            if len(samples) == limit:
                break
        return samples

    def _no_useful_results_message(self, query: str, rejected: List[dict]) -> str:
        """Tool result for a search that ends without usable content.

        Lists the queries tried and a few of the rejected pages (or, when nothing
        was crawled, the search results the URL filter rejected), so the model
        can see why the search failed and switch to fetching known URLs or to
        answering from its own knowledge instead of searching again.
        """
        queries = list(dict.fromkeys(self._previous_queries or [query]))
        lines = [
            f'No useful web content was found for "{query}".',
            "Queries tried: " + "; ".join(f'"{q}"' for q in queries) + ".",
        ]
        samples = self._sample_pages(rejected, 5)
        if samples:
            lines.append(
                "Every page found was judged unrelated to the query, for example:"
            )
            lines.extend(samples)
        elif rejected:
            lines.append("Every page found was judged unrelated to the query.")
        elif self._url_filter_rejected:
            lines.append(
                "Every search result was judged unrelated to the query from its URL "
                "and title, so no page was read. For example:"
            )
            for url, title in self._url_filter_rejected[:5]:
                title = " ".join(title.split())[:100]
                lines.append(f'- {url}: "{title}"' if title else f"- {url}")
        else:
            lines.append("The search returned no page that could be fetched and read.")
        engine_note = (
            _ENGINE_HEALTH.status_note() if self.valves.SEARCH_WITH_SEARXNG else ""
        )
        if engine_note:
            lines.append(f"{engine_note} Results come only from the other engines.")
        lines.append(
            "Searching again with similar wording is unlikely to help. If you know the "
            "authoritative page for this topic (official documentation, a PEP, an RFC, a "
            "specification), call this tool with an empty query and that URL in `urls`. "
            "Otherwise answer from your own knowledge and tell the user that the web "
            "search did not return useful results."
        )
        return "\n".join(lines)

    async def _evaluate_content_relevance(
        self,
        content_items: List[dict],
        query: str,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> Tuple[bool, List[dict]]:
        """Relevance judge: the LLM labels each item RELEVANT or NOISE for the query.

        Items go in batches of 10 (one call each), each judged on a fragment: its title plus the passage that best
        matches the query (_relevance_fragment). Returns (enough, kept items);
        `enough` is kept/total >= RELEVANCE_THRESHOLD and only matters for extra
        refinement rounds. On an LLM error all items are kept.
        """
        if not content_items:
            return True, content_items

        fragments = [_relevance_fragment(item, query) for item in content_items]

        chunk_size = 10  # Increased from 4 to reduce LLM calls
        all_classifications = []
        for i in range(0, len(fragments), chunk_size):
            batch = fragments[i : i + chunk_size]
            prompt = (
                "You are a content relevance classifier. Each fragment below is one page: its title in "
                "brackets, then the passage of the page most related to the query. Decide if the page is "
                f'RELEVANT or NOISE with respect to the query: "{query}". RELEVANT means it provides useful '
                "information directly related to the query. "
                "Return ONLY a JSON array of strings, either 'RELEVANT' or 'NOISE', one per fragment.\n\nFragments:\n"
            )
            for idx, text in enumerate(batch):
                prompt += f"{idx}: {text}\n"
            prompt += "\nJSON array:"
            try:
                provider = (
                    self.valves.REFINEMENT_LLM_PROVIDER
                    or self.valves.FILTER_LLM_PROVIDER
                    or self.valves.LLM_PROVIDER
                )
                content = await self._call_llm(
                    prompt=prompt,
                    system="Return only a JSON array of strings. No other text.",
                    provider=provider,
                    temperature=0.0,
                    max_tokens=200,
                    timeout=30,
                    response_format=_json_array_format(
                        {"type": "string", "enum": ["RELEVANT", "NOISE"]},
                        len(batch),
                        len(batch),
                    ),
                    label="search.relevance",
                    enable_thinking=False,
                )
                content = content.strip()
                arr_match = re.search(r"\[.*\]", content, re.DOTALL)
                if arr_match:
                    content = arr_match.group(0)
                classifications = json.loads(content)
                if isinstance(classifications, list) and len(classifications) == len(
                    batch
                ):
                    all_classifications.extend(classifications)
                else:
                    logger.warning(
                        f"Relevance classification returned {len(classifications) if isinstance(classifications, list) else type(classifications).__name__} labels for {len(batch)} fragments; marking all as relevant"
                    )
                    all_classifications.extend(["RELEVANT"] * len(batch))
            except Exception as e:
                logger.warning(
                    f"Relevance classification error: {e}, marking all as relevant"
                )
                all_classifications.extend(["RELEVANT"] * len(batch))

        filtered_items = []
        for item, fragment, cls in zip(content_items, fragments, all_classifications):
            if cls == "RELEVANT":
                filtered_items.append(item)
            else:
                logger.info(
                    f"Relevance NOISE: {item.get('source') or item.get('topic', '')} | judged on: {fragment}"
                )

        total_tokens = await self._count_tokens(
            orjson.dumps([item["summary"] for item in content_items]).decode()
        )
        relevant_tokens = await self._count_tokens(
            orjson.dumps([item["summary"] for item in filtered_items]).decode()
        )
        ratio = relevant_tokens / total_tokens if total_tokens > 0 else 1.0

        if __event_emitter__ and self.valves.MORE_STATUS:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": f"🧠 Relevance: {relevant_tokens}/{total_tokens} tokens relevant ({ratio:.1%})",
                        "done": False,
                    },
                }
            )

        enough = ratio >= self.valves.RELEVANCE_THRESHOLD
        return enough, filtered_items

    async def _reformulate_query(
        self,
        original_query: str,
        current_content: List[dict],
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> str:
        """New search query for `original_query` (what the user asked).

        The model sees the queries already tried and samples of the pages they
        returned, all judged unrelated, so it can add the terms that pin down
        the intended meaning instead of rewording blindly.
        """
        previous_queries_str = "\n".join(f"- {q}" for q in self._previous_queries)
        returned = (
            "\n".join(self._sample_pages(current_content, 8)) or "- (no readable page)"
        )
        prompt = f"""The user is searching the web for: "{original_query}"
Queries already tried (do not repeat them or reword them slightly):
{previous_queries_str}

They returned pages judged unrelated to the user's search, for example:
{returned}

Write one new web search query for the user's search. Keep its subject, and add the terms that pin down the intended meaning so the search engine stops returning pages like those above (for an acronym or a word with other meanings, add the field, product or full name it belongs to).
Output ONLY the query string, nothing else."""
        if __event_emitter__ and self.valves.MORE_STATUS:
            await __event_emitter__(
                {
                    "type": "status",
                    "data": {
                        "description": "🔄 Reformulating query to improve relevance...",
                        "done": False,
                    },
                }
            )
        try:
            provider = (
                self.valves.REFINEMENT_LLM_PROVIDER
                or self.valves.FILTER_LLM_PROVIDER
                or self.valves.LLM_PROVIDER
            )
            new_query = await self._call_llm(
                prompt=prompt,
                system="You only output the new query string, no extra text.",
                provider=provider,
                temperature=0.3,
                max_tokens=80,
                timeout=30,
            )
            new_query = new_query.strip().strip('"').strip("'")
            if new_query and new_query != original_query:
                logger.info(f"Query reformulated: {original_query} -> {new_query}")
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"🔎 New query: {new_query}",
                                "done": False,
                            },
                        }
                    )
                return new_query
        except Exception as e:
            logger.error(f"Query reformulation error: {e}")
        return original_query

    # endregion

    # region ── Core Crawler ───────────────────────────────────────────────────

    @staticmethod
    def _markdown_text(markdown: Any) -> str:
        """Return page text from a Crawl4AI `markdown` field.

        The field is a plain string in some versions and a dict
        (MarkdownGenerationResult) in others; the filtered `fit_markdown`
        is preferred over the raw page.
        """
        if isinstance(markdown, str):
            return markdown.strip()
        if isinstance(markdown, dict):
            for key in ("fit_markdown", "raw_markdown", "markdown"):
                value = markdown.get(key)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return ""

    async def _crawl_url(
        self,
        urls: Union[list, str],
        query: Optional[str] = None,
        extract_links: bool = False,
        skip_validation: bool = False,
        token_budget: Optional[int] = None,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> dict:
        """Crawl a batch of URLs through the Crawl4AI /crawl endpoint.

        Page content is Crawl4AI's filtered markdown (fit_markdown); Crawl4AI >= 0.9
        rejects nested LLM extraction configs over the network. Returns {"content",
        "raw_results", "images", "videos", "links"}; "raw_results" holds the URL and
        markdown of each page, used for caching and for each page's source URL.
        """
        if isinstance(urls, str):
            urls = [urls]

        urls = [
            url if url.startswith(("http://", "https://")) else f"https://{url}"
            for url in urls
        ]

        if not skip_validation:
            urls = await self._validate_url_pipeline(
                urls, query, __event_emitter__=__event_emitter__
            )

        if not urls:
            return {
                "content": [],
                "images": [],
                "videos": [],
                "links": [],
                "raw_results": [],
            }

        base_url = self.valves.CRAWL4AI_BASE_URL.rstrip("/")
        endpoint = f"{base_url}/crawl"

        # Crawl4AI >= 0.9 accepts only declarative options over the network:
        # browser `headers`/`extra_args` and nested LLM configs (e.g. an
        # LLMExtractionStrategy) are rejected with HTTP 400. Page content is
        # therefore taken from the filtered markdown instead of LLM extraction.
        browser_config = BrowserConfig(
            headless=True,
            light_mode=True,
        )

        md_generator = DefaultMarkdownGenerator(
            content_filter=PruningContentFilter(),
            options={"ignore_links": True, "escape_html": False, "body_width": 80},
        )

        crawler_config = CrawlerRunConfig(
            markdown_generator=md_generator,
            table_extraction=DefaultTableExtraction(),
            exclude_external_links=not self.valves.CRAWL4AI_EXTERNAL_DOMAINS,
            exclude_social_media_domains=[
                d.strip()
                for d in self.valves.CRAWL4AI_EXCLUDE_SOCIAL_MEDIA_DOMAINS.split(",")
                if d.strip()
            ],
            exclude_domains=[
                d.strip()
                for d in self.valves.CRAWL4AI_EXCLUDE_DOMAINS.split(",")
                if d.strip()
            ],
            user_agent=self.valves.CRAWL4AI_USER_AGENT,
            stream=False,
            cache_mode=CacheMode.BYPASS,
            page_timeout=self.valves.CRAWL4AI_TIMEOUT * 1000,
            only_text=self.valves.CRAWL4AI_TEXT_ONLY,
            word_count_threshold=self.valves.CRAWL4AI_WORD_COUNT_THRESHOLD,
            exclude_all_images=self.valves.CRAWL4AI_EXCLUDE_IMAGES == "All",
            exclude_external_images=self.valves.CRAWL4AI_EXCLUDE_IMAGES == "External",
        )

        headers = {"Content-Type": "application/json"}
        crawl4ai_token = (
            self.valves.CRAWL4AI_API_TOKEN or os.environ.get("CRAWL4AI_API_TOKEN", "")
        ).strip()
        if crawl4ai_token:
            headers["Authorization"] = f"Bearer {crawl4ai_token}"
        payload = {
            "urls": urls,
            "browser_config": browser_config.dump(),
            "crawler_config": crawler_config.dump(),
        }

        # Cap total timeout to avoid blocking the batch for too long
        timeout = min(
            self.valves.CRAWL4AI_TIMEOUT * len(urls) + 60, 300  # 5 minutes max
        )
        try:
            async with aiohttp.ClientSession() as session:
                async with session.post(
                    endpoint, json=payload, headers=headers, timeout=timeout
                ) as resp:
                    if resp.status >= 400:
                        body = (await resp.text())[:500]
                        logger.error(
                            f"Crawl4AI rejected the request: HTTP {resp.status} "
                            f"at {endpoint}: {body}"
                        )
                        resp.raise_for_status()
                    data = await resp.json()

            results = []
            raw_results = []
            seen_images = set()
            seen_videos = set()
            all_images = []
            all_videos = []
            all_links = []

            for item in data.get("results", []):
                if item.get("success") is not True:
                    if self.valves.DEBUG:
                        logger.warning(
                            f"Crawl4AI failed for {item.get('url', '?')}: "
                            f"{item.get('error_message', 'unknown error')}"
                        )
                    continue

                url = item.get("url", "")
                parsed_url = urlparse(url)
                markdown = self._markdown_text(item.get("markdown"))

                if markdown:
                    raw_results.append({"url": url, "markdown": markdown})

                image_list = []
                for img in filter(
                    lambda x: x.get("score", 0) >= self.valves.CRAWL4AI_MIN_IMAGE_SCORE,
                    item.get("media", {}).get("images", []),
                ):
                    src = img.get("src")
                    if not src:
                        continue
                    if src.startswith("//"):
                        src = f"https:{src}"
                    elif not src.startswith("http"):
                        src = f"{parsed_url.scheme}://{parsed_url.netloc}/{src.lstrip('/')}"
                    parsed_image = urlparse(src)
                    key = f"{parsed_image.scheme}://{parsed_image.netloc}/{parsed_image.path}"
                    if key not in seen_images:
                        seen_images.add(key)
                        image_list.append(src)

                video_list = []
                for vid in filter(
                    lambda x: x.get("score", 0) >= 5,
                    item.get("media", {}).get("videos", []),
                ):
                    src = vid.get("src")
                    if not src:
                        continue
                    if src.startswith("//"):
                        src = f"https:{src}"
                    elif not src.startswith("http"):
                        src = f"{parsed_url.scheme}://{parsed_url.netloc}/{src.lstrip('/')}"
                    parsed_video = urlparse(src)
                    key = f"{parsed_video.scheme}://{parsed_video.netloc}/{parsed_video.path}"
                    if key not in seen_videos:
                        seen_videos.add(key)
                        video_list.append(src)

                if extract_links:
                    html_content = item.get("html", "")
                    for match in re.findall(r'href=["\'](.*?)["\']', html_content):
                        if not match or match.startswith(("#", "javascript:")):
                            continue
                        if not match.startswith("http"):
                            match = (
                                f"{parsed_url.scheme}://{parsed_url.netloc}{match}"
                                if match.startswith("/")
                                else f"{parsed_url.scheme}://{parsed_url.netloc}/{match}"
                            )
                        if not self._is_valid_crawl_url(match):
                            continue
                        if match.startswith("http") and self._is_html_url(match):
                            all_links.append(match)

                # Guard for __event_emitter__ to avoid TypeError when None
                if __event_emitter__:
                    await __event_emitter__(
                        {"type": "files", "data": {"files": image_list + video_list}}
                    )

                try:
                    extracted_content = item.get("extracted_content", "[]")
                    if isinstance(extracted_content, str):
                        tmp_content = orjson.loads(extracted_content)
                    else:
                        tmp_content = extracted_content

                    if not isinstance(tmp_content, list):
                        # None is the normal case: pages arrive as markdown, with no
                        # extraction strategy filling extracted_content.
                        if tmp_content is not None and self.valves.DEBUG:
                            logger.warning(
                                f"extracted_content is not a list: {type(tmp_content)}"
                            )
                        tmp_content = []

                    content_list = []
                    for content_item in tmp_content:
                        if (
                            isinstance(content_item, dict)
                            and content_item.get("error") is False
                        ):
                            content_list.append(
                                {
                                    "topic": content_item.get("topic", "Information"),
                                    "summary": content_item.get(
                                        "summary", str(content_item)
                                    ),
                                }
                            )
                        elif isinstance(content_item, str):
                            content_list.append(
                                {"topic": "Content", "summary": content_item}
                            )
                        elif isinstance(content_item, list):
                            for sub_item in content_item:
                                if isinstance(sub_item, dict):
                                    content_list.append(
                                        {
                                            "topic": sub_item.get(
                                                "topic", "Information"
                                            ),
                                            "summary": sub_item.get(
                                                "summary", str(sub_item)
                                            ),
                                        }
                                    )
                                else:
                                    content_list.append(
                                        {"topic": "Content", "summary": str(sub_item)}
                                    )
                except Exception as e:
                    logger.error(f"Error parsing extracted_content: {e}")
                    content_list = []

                if not content_list and markdown:
                    content_list.append(
                        {
                            "topic": item.get("metadata", {}).get("title") or url,
                            "summary": markdown,
                        }
                    )

                results.append(
                    {
                        "url": url,
                        "title": item.get("metadata", {}).get("title", ""),
                        "content": content_list,
                        "images": image_list,
                        "videos": video_list,
                    }
                )
                all_images.extend(image_list)
                all_videos.extend(video_list)

            if not results:
                if self.valves.DEBUG:
                    logger.debug(f"No content extracted from {urls}.")
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": "No content extracted of context.",
                                "done": False,
                            },
                        }
                    )

            if self.valves.DEBUG:
                logger.info(f"Successfully crawled {len(results)} URLs")

            normalized_results = []
            for result in results:
                r = result.copy()
                if "content" in r:
                    r["content"] = self._normalize_content(r["content"])
                normalized_results.append(r)

            return {
                "content": normalized_results,
                "images": all_images or [],
                "videos": all_videos or [],
                "links": all_links if extract_links else [],
                "raw_results": raw_results,
            }

        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            error_msg = f"Cannot connect to Crawl4AI at {endpoint}: {str(e)}"
            logger.error(error_msg)
            return {
                "error": error_msg,
                "content": [],
                "images": [],
                "videos": [],
                "raw_results": [],
            }
        except Exception as e:
            logger.error(f"Unexpected error: {str(e)}\n{traceback.format_exc()}")
            return {
                "content": [],
                "images": [],
                "videos": [],
                "links": [],
                "raw_results": [],
            }

    # endregion

    # region ── Research Crawl Router ──────────────────────────────────────────

    def _auto_select_research_mode(self, urls: List[str], query: str) -> str:
        """Pick a research strategy from the shape of the result URLs.

        Mostly one documentation or wiki domain -> bfs_deep; mostly descriptive
        slugs -> pseudo_adaptive; otherwise research_filter.
        """
        if not urls:
            return "pseudo_adaptive"

        from collections import Counter

        domains = [urlparse(u).netloc for u in urls if urlparse(u).netloc]
        if not domains:
            return "pseudo_adaptive"

        domain_counts = Counter(domains)
        most_common_domain, count = domain_counts.most_common(1)[0]
        domain_ratio = count / len(urls)

        knowledge_domains = {
            "wikipedia.org",
            "wikimedia.org",
            "wiki",
            "readthedocs.io",
            "github.com",
            "docs.python.org",
            "developer.mozilla.org",
        }
        is_knowledge_domain = any(kd in most_common_domain for kd in knowledge_domains)

        if domain_ratio > 0.5 and is_knowledge_domain:
            logger.info(
                f"Auto-selecting 'bfs_deep' (major knowledge domain: {most_common_domain})"
            )
            return "bfs_deep"

        descriptive_count = 0
        for url in urls:
            path = urlparse(url).path
            parts = [p for p in path.split("/") if p and not p.startswith("?")]
            if parts and any("-" in p or "_" in p for p in parts):
                descriptive_count += 1

        if descriptive_count > len(urls) * 0.5:
            logger.info(
                "Auto-selecting 'pseudo_adaptive' (URLs with descriptive slugs)"
            )
            return "pseudo_adaptive"

        logger.info("Auto-selecting 'research_filter' (no clear pattern)")
        return "research_filter"

    async def _research_crawl(
        self,
        urls: List[str],
        query: str,
        mode: str = "pseudo_adaptive",
        max_tokens: int = 0,
        max_urls: Optional[int] = None,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> dict:
        """Dispatch to a research strategy; unknown modes fall back to pseudo_adaptive.

        Every strategy crawls through _crawl_urls_with_cache, page by page or in
        small batches, and stops once the tokens collected reach `max_tokens`.
        """
        if max_urls is None:
            max_urls = (
                self.user_valves.CRAWL4AI_MAX_URLS or self.valves.CRAWL4AI_MAX_URLS
            )

        if mode == ResearchCrawlMode.PSEUDO_ADAPTIVE:
            return await self._pseudo_adaptive_crawl(
                urls, query, max_tokens, max_urls, __event_emitter__
            )
        elif mode == ResearchCrawlMode.LLM_GUIDED:
            return await self._llm_guided_crawl(
                urls, query, max_tokens, max_urls, __event_emitter__
            )
        elif mode == ResearchCrawlMode.BFS_DEEP:
            return await self._bfs_deep_crawl(
                urls, query, max_tokens, max_urls, __event_emitter__
            )
        elif mode == ResearchCrawlMode.RESEARCH_FILTER:
            return await self._research_filter_crawl(
                urls, query, max_tokens, max_urls, __event_emitter__
            )
        else:
            logger.warning(
                f"Unknown research crawl mode: {mode}, defaulting to pseudo_adaptive"
            )
            return await self._pseudo_adaptive_crawl(
                urls, query, max_tokens, max_urls, __event_emitter__
            )

    # endregion

    # region ── Research Crawl Strategies ─────────────────────────────────────

    async def _pseudo_adaptive_crawl(
        self,
        start_urls: List[str],
        query: str,
        max_tokens: int = 0,
        max_urls: Optional[int] = None,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> dict:
        """Research strategy: best-first link following.

        A queue of (url, depth, score) seeded with the start URLs; each step crawls
        up to RESEARCH_BATCH_SIZE pages, then queues their links (up to
        RESEARCH_MAX_DEPTH) scored by query words in the URL. A page is skipped when
        its rank budget falls below the minimum; the crawl stops once the tokens
        collected reach `max_tokens`.
        """
        from collections import deque

        if max_urls is None:
            max_urls = (
                self.user_valves.CRAWL4AI_MAX_URLS or self.valves.CRAWL4AI_MAX_URLS
            )

        max_pages = max_urls
        max_depth = self.user_valves.RESEARCH_MAX_DEPTH
        batch_size = self.user_valves.RESEARCH_BATCH_SIZE
        include_external = self.user_valves.RESEARCH_INCLUDE_EXTERNAL

        keywords = query.lower().split()
        crawled_pages = set()
        crawled_results = []
        all_images = []
        all_videos = []
        total_tokens = 0

        queue = deque()
        for url in start_urls[:max_urls]:
            if url not in crawled_pages:
                score = sum(1 for kw in keywords if kw in url.lower())
                queue.append((url, 0, score))

        self.total_urls = max_pages

        while (
            queue
            and len(crawled_pages) < max_pages
            and (max_tokens == 0 or total_tokens < max_tokens)
        ):
            batch = []
            current_depth = None
            for _ in range(min(batch_size, len(queue))):
                if queue:
                    item = queue.popleft()
                    batch.append(item)
                    if current_depth is None:
                        current_depth = item[1]

            batch.sort(key=lambda x: x[2], reverse=True)

            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"────────────── CRAWLING STARTS (Depth {current_depth+1}) ──────────────",
                            "done": False,
                        },
                    }
                )

            urls_to_crawl = []
            url_depths = []
            for url, depth, score in batch:
                if len(crawled_pages) >= max_pages or depth > max_depth:
                    continue
                if url in crawled_pages:
                    continue

                budget = self._compute_token_budget(len(crawled_pages) + 1, max_tokens)
                if budget is None:
                    await self._emit_skip_budget_status(url, 0, __event_emitter__)
                    continue

                if not await self._validate_and_mark_crawled(
                    url, crawled_pages, query, __event_emitter__
                ):
                    continue

                urls_to_crawl.append(url)
                url_depths.append(depth)

            if not urls_to_crawl:
                continue

            remaining = len(queue)

            result = await self._crawl_urls_with_cache(
                urls=urls_to_crawl,
                query=query,
                max_tokens=max_tokens,
                extract_links=True,
                url_depths=url_depths,
                total_remaining=remaining,
                __event_emitter__=__event_emitter__,
            )
            total_tokens += result["tokens_used"]
            crawled_results.extend(result["content"])
            all_images.extend(result["images"])
            all_videos.extend(result["videos"])

            if max_tokens > 0 and total_tokens >= max_tokens:
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"⏭️ Crawl stopped: total tokens ({total_tokens}) reached the maximum limit ({max_tokens}).",
                                "done": False,
                            },
                        }
                    )
                break

            for link, new_depth in result.get("links_with_depth", []):
                if new_depth > max_depth:
                    continue
                if link in crawled_pages:
                    continue
                if not self._is_valid_crawl_url(link):
                    continue
                link_score = sum(1 for kw in keywords if kw in link.lower())
                if link_score > 0:
                    queue.append((link, new_depth, link_score))

        if self.valves.DEBUG:
            logger.info(
                f"[Pseudo-Adaptive] Crawled {len(crawled_pages)} pages, used {total_tokens} tokens"
            )

        return {
            "content": crawled_results,
            "images": all_images,
            "videos": all_videos,
            "pages_crawled": len(crawled_pages),
            "tokens_used": total_tokens,
        }

    async def _llm_guided_crawl(
        self,
        start_urls: List[str],
        query: str,
        max_tokens: int = 0,
        max_urls: Optional[int] = None,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> dict:
        """Research strategy: one page at a time, following the 3 best links.

        Despite the name it makes no LLM call: links are scored by query words in
        the URL. Same budget rules as _pseudo_adaptive_crawl.
        """
        if max_urls is None:
            max_urls = (
                self.user_valves.CRAWL4AI_MAX_URLS or self.valves.CRAWL4AI_MAX_URLS
            )

        max_pages = max_urls
        include_external = self.user_valves.RESEARCH_INCLUDE_EXTERNAL

        crawled_pages = set()
        crawled_results = []
        all_images = []
        all_videos = []
        total_tokens = 0

        urls_to_process = list(start_urls)
        round_num = 0

        while (
            urls_to_process
            and len(crawled_pages) < max_pages
            and (max_tokens == 0 or total_tokens < max_tokens)
        ):
            round_num += 1
            current_url = urls_to_process.pop(0)

            if current_url in crawled_pages:
                continue

            budget = self._compute_token_budget(len(crawled_pages) + 1, max_tokens)
            if budget is None:
                await self._emit_skip_budget_status(current_url, 0, __event_emitter__)
                continue

            if not await self._validate_and_mark_crawled(
                current_url, crawled_pages, query, __event_emitter__
            ):
                continue

            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"────────────── CRAWLING STARTS (Round {round_num}) ──────────────",
                            "done": False,
                        },
                    }
                )

            remaining = len(urls_to_process)

            result = await self._crawl_urls_with_cache(
                urls=[current_url],
                query=query,
                max_tokens=max_tokens,
                extract_links=True,
                url_depths=[0],
                total_remaining=remaining,
                __event_emitter__=__event_emitter__,
            )
            total_tokens += result["tokens_used"]
            crawled_results.extend(result["content"])
            all_images.extend(result["images"])
            all_videos.extend(result["videos"])

            if max_tokens > 0 and total_tokens >= max_tokens:
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"⏭️ Crawl stopped: total tokens ({total_tokens}) reached the maximum limit ({max_tokens}).",
                                "done": False,
                            },
                        }
                    )
                break

            discovered_links = [
                link
                for link in result.get("links", [])
                if link not in crawled_pages and link not in urls_to_process
            ]
            if not discovered_links:
                continue

            discovered_links = [
                link for link in discovered_links if self._is_valid_crawl_url(link)
            ]

            if not include_external:
                parsed_current = urlparse(current_url)
                discovered_links = [
                    link
                    for link in discovered_links
                    if not urlparse(link).netloc
                    or urlparse(link).netloc == parsed_current.netloc
                ]

            if not discovered_links:
                continue

            keywords = query.lower().split()
            scored_links = []
            for link in discovered_links:
                score = sum(1 for kw in keywords if kw in link.lower())
                if score > 0:
                    scored_links.append((link, score))
            scored_links.sort(key=lambda x: x[1], reverse=True)

            for link, _ in scored_links[:3]:
                if link not in urls_to_process and link not in crawled_pages:
                    urls_to_process.append(link)

        if self.valves.DEBUG:
            logger.info(
                f"[LLM-Guided] Crawled {len(crawled_pages)} pages, used {total_tokens} tokens"
            )

        return {
            "content": crawled_results,
            "images": all_images,
            "videos": all_videos,
            "pages_crawled": len(crawled_pages),
            "tokens_used": total_tokens,
        }

    async def _bfs_deep_crawl(
        self,
        start_urls: List[str],
        query: str,
        max_tokens: int = 0,
        max_urls: Optional[int] = None,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> dict:
        """Research strategy: breadth-first, level by level, up to RESEARCH_MAX_DEPTH.

        Suited to documentation sites and wikis. Same budget rules as
        _pseudo_adaptive_crawl.
        """
        from collections import deque

        if max_urls is None:
            max_urls = (
                self.user_valves.CRAWL4AI_MAX_URLS or self.valves.CRAWL4AI_MAX_URLS
            )

        max_pages = max_urls
        max_depth = self.user_valves.RESEARCH_MAX_DEPTH
        batch_size = self.user_valves.RESEARCH_BATCH_SIZE
        include_external = self.user_valves.RESEARCH_INCLUDE_EXTERNAL

        crawled_pages = set()
        crawled_results = []
        all_images = []
        all_videos = []
        total_tokens = 0

        base_domain = urlparse(start_urls[0]).netloc if start_urls else ""

        queue = deque(
            (url, 0) for url in start_urls[:max_urls] if url not in crawled_pages
        )
        self.total_urls = max_pages

        while (
            queue
            and len(crawled_pages) < max_pages
            and (max_tokens == 0 or total_tokens < max_tokens)
        ):
            level_batch = [queue.popleft() for _ in range(min(batch_size, len(queue)))]
            if level_batch:
                current_depth = level_batch[0][1]
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"────────────── CRAWLING STARTS (Depth {current_depth+1}) ──────────────",
                                "done": False,
                            },
                        }
                    )

            urls_to_crawl = []
            url_depths = []
            for url, depth in level_batch:
                if (
                    len(crawled_pages) >= max_pages
                    or depth > max_depth
                    or url in crawled_pages
                ):
                    continue

                budget = self._compute_token_budget(len(crawled_pages) + 1, max_tokens)
                if budget is None:
                    await self._emit_skip_budget_status(url, 0, __event_emitter__)
                    continue

                if not await self._validate_and_mark_crawled(
                    url, crawled_pages, query, __event_emitter__
                ):
                    continue

                urls_to_crawl.append(url)
                url_depths.append(depth)

            if not urls_to_crawl:
                continue

            remaining = len(queue)

            result = await self._crawl_urls_with_cache(
                urls=urls_to_crawl,
                query=query,
                max_tokens=max_tokens,
                extract_links=True,
                url_depths=url_depths,
                total_remaining=remaining,
                __event_emitter__=__event_emitter__,
            )
            total_tokens += result["tokens_used"]
            crawled_results.extend(result["content"])
            all_images.extend(result["images"])
            all_videos.extend(result["videos"])

            if max_tokens > 0 and total_tokens >= max_tokens:
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"⏭️ Crawl stopped: total tokens ({total_tokens}) reached the maximum limit ({max_tokens}).",
                                "done": False,
                            },
                        }
                    )
                break

            for link, new_depth in result.get("links_with_depth", []):
                if new_depth > max_depth:
                    continue
                if link in crawled_pages:
                    continue
                if not self._is_valid_crawl_url(link):
                    continue
                parsed_link = urlparse(link)
                if (
                    not include_external
                    and parsed_link.netloc
                    and parsed_link.netloc != base_domain
                ):
                    continue
                queue.append((link, new_depth))

        if self.valves.DEBUG:
            logger.info(
                f"[BFS-Deep] Crawled {len(crawled_pages)} pages, used {total_tokens} tokens"
            )

        return {
            "content": crawled_results,
            "images": all_images,
            "videos": all_videos,
            "pages_crawled": len(crawled_pages),
            "tokens_used": total_tokens,
        }

    async def _research_filter_crawl(
        self,
        start_urls: List[str],
        query: str,
        max_tokens: int = 0,
        max_urls: Optional[int] = None,
        __event_emitter__: Callable[[dict], Any] = None,
    ) -> dict:
        """Research strategy: each start URL, then up to 3 of its first 15 links that
        match the query words. Same budget rules as _pseudo_adaptive_crawl.
        """
        if max_urls is None:
            max_urls = (
                self.user_valves.CRAWL4AI_MAX_URLS or self.valves.CRAWL4AI_MAX_URLS
            )

        max_pages = max_urls
        include_external = self.user_valves.RESEARCH_INCLUDE_EXTERNAL
        keywords = query.lower().split()

        results = {
            "content": [],
            "images": [],
            "videos": [],
            "total_pages": 0,
            "tokens_used": 0,
        }

        total_tokens = 0
        round_num = 0

        for source_url in start_urls[:max_urls]:
            round_num += 1
            validated = await self._validate_url_pipeline(
                [source_url],
                query,
                check_keywords=False,
                __event_emitter__=__event_emitter__,
            )
            if not validated:
                continue

            if results["total_pages"] >= max_pages:
                break

            if __event_emitter__ and self.valves.MORE_STATUS:
                await __event_emitter__(
                    {
                        "type": "status",
                        "data": {
                            "description": f"────────────── CRAWLING STARTS (Round {round_num}) ──────────────",
                            "done": False,
                        },
                    }
                )

            results["total_pages"] += 1
            remaining = max_pages - results["total_pages"]

            crawl_result = await self._crawl_urls_with_cache(
                urls=[source_url],
                query=query,
                max_tokens=max_tokens,
                extract_links=True,
                url_depths=[0],
                total_remaining=remaining,
                __event_emitter__=__event_emitter__,
            )
            total_tokens += crawl_result["tokens_used"]
            results["content"].extend(crawl_result["content"])
            results["images"].extend(crawl_result["images"])
            results["videos"].extend(crawl_result["videos"])

            if max_tokens > 0 and total_tokens >= max_tokens:
                if __event_emitter__ and self.valves.MORE_STATUS:
                    await __event_emitter__(
                        {
                            "type": "status",
                            "data": {
                                "description": f"⏭️ Crawl stopped: total tokens ({total_tokens}) reached the maximum limit ({max_tokens}).",
                                "done": False,
                            },
                        }
                    )
                break

            scored_links = []
            for link in crawl_result.get("links", [])[:15]:
                if not self._is_valid_crawl_url(link):
                    continue
                if results["total_pages"] >= max_pages:
                    break
                score = sum(1 for kw in keywords if kw in link.lower())
                if score > 0:
                    scored_links.append((link, score))

            scored_links.sort(key=lambda x: x[1], reverse=True)

            crawled_links_from_source = 0
            for link, _ in scored_links:
                if (
                    results["total_pages"] >= max_pages
                    or crawled_links_from_source >= 3
                ):
                    break
                if not include_external:
                    parsed_link = urlparse(link)
                    parsed_source = urlparse(source_url)
                    if (
                        parsed_link.netloc
                        and parsed_link.netloc != parsed_source.netloc
                    ):
                        continue

                validated_link = await self._validate_url_pipeline(
                    [link],
                    query,
                    check_keywords=False,
                    __event_emitter__=__event_emitter__,
                )
                if not validated_link:
                    continue

                results["total_pages"] += 1
                remaining = max_pages - results["total_pages"]

                link_result = await self._crawl_urls_with_cache(
                    urls=[link],
                    query=query,
                    max_tokens=max_tokens,
                    extract_links=False,
                    total_remaining=remaining,
                    __event_emitter__=__event_emitter__,
                )
                total_tokens += link_result["tokens_used"]
                results["content"].extend(link_result["content"])
                results["images"].extend(link_result["images"])
                results["videos"].extend(link_result["videos"])
                crawled_links_from_source += 1

                if max_tokens > 0 and total_tokens >= max_tokens:
                    if __event_emitter__ and self.valves.MORE_STATUS:
                        await __event_emitter__(
                            {
                                "type": "status",
                                "data": {
                                    "description": f"⏭️ Crawl stopped: total tokens ({total_tokens}) reached the maximum limit ({max_tokens}).",
                                    "done": False,
                                },
                            }
                        )
                    break

        results["content"] = self._normalize_content(results["content"])
        results["content"].sort(
            key=lambda x: sum(
                1 for kw in keywords if kw in x.get("summary", "").lower()
            ),
            reverse=True,
        )
        results["tokens_used"] = total_tokens

        if self.valves.DEBUG:
            logger.info(
                f"[Research-Filter] Crawled {results['total_pages']} pages, used {total_tokens} tokens"
            )

        return results

    # endregion
