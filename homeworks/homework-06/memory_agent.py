"""Validated customer preferences and bounded dialogue context for the HW4 agent."""

from __future__ import annotations

import json
import re
import sqlite3
import sys
import time
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "homework-04"))

from agent import AgentResult, FaultProvider, ScenarioModel, run_agent  # noqa: E402


ALLOWED_VALUES = {
    "contact_channel": {"chat", "email", "phone"},
    "reply_language": {"ru", "en"},
}
CHANNEL_LABELS = {"chat": "чат", "email": "электронная почта", "phone": "телефон"}
LANGUAGE_LABELS = {"ru": "русский", "en": "английский"}


def estimate_tokens(value: Any) -> int:
    """Stable offline approximation; live API usage remains the source of exact tokens."""
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return max(1, (len(text) + 3) // 4)


def _validate_id(value: str, prefix: str) -> None:
    if not re.fullmatch(rf"{prefix}\d{{3}}", value):
        raise ValueError(f"Expected ID like {prefix}001")


@dataclass(frozen=True)
class MemoryRecord:
    user_id: str
    key: str
    value: str
    source: str
    updated_at: str


class MemoryStore:
    """Persistent semantic memory. Only explicit, allowlisted preferences may be stored."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.execute("""CREATE TABLE IF NOT EXISTS preferences (
                user_id TEXT NOT NULL, key TEXT NOT NULL, value TEXT NOT NULL,
                source TEXT NOT NULL, updated_at TEXT NOT NULL,
                PRIMARY KEY (user_id, key))""")

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=5)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def remember(self, user_id: str, key: str, value: str, *, explicit_consent: bool) -> str:
        _validate_id(user_id, "C")
        if not explicit_consent:
            raise ValueError("Explicit user request is required before saving memory")
        if key not in ALLOWED_VALUES or value not in ALLOWED_VALUES[key]:
            raise ValueError("Only approved preference keys and values may be stored")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as db:
            old = db.execute("SELECT value FROM preferences WHERE user_id=? AND key=?", (user_id, key)).fetchone()
            if old and old["value"] == value:
                return "duplicate"
            db.execute("""INSERT INTO preferences (user_id,key,value,source,updated_at)
                VALUES (?,?,?,?,?) ON CONFLICT(user_id,key) DO UPDATE SET
                value=excluded.value, source=excluded.source, updated_at=excluded.updated_at""",
                (user_id, key, value, "explicit_user_preference", now))
        return "updated" if old else "created"

    def forget(self, user_id: str, key: str) -> bool:
        _validate_id(user_id, "C")
        if key not in ALLOWED_VALUES:
            raise ValueError("Unknown preference key")
        with self._connect() as db:
            return db.execute("DELETE FROM preferences WHERE user_id=? AND key=?", (user_id, key)).rowcount > 0

    def relevant(self, user_id: str, query: str) -> list[MemoryRecord]:
        _validate_id(user_id, "C")
        q = query.lower()
        keys = []
        if any(term in q for term in ("канал", "связ", "отправить ответ", "способ ответа")):
            keys.append("contact_channel")
        if any(term in q for term in ("язык", "языке", "language")):
            keys.append("reply_language")
        if not keys:
            return []
        with self._connect() as db:
            rows = db.execute("SELECT * FROM preferences WHERE user_id=?", (user_id,)).fetchall()
        return [MemoryRecord(**dict(row)) for row in rows if row["key"] in keys]


class MemoryScenarioModel:
    """Deterministic model double for testing memory wiring, not LLM quality."""

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        last_user = max(i for i, item in enumerate(messages) if item["role"] == "user")
        current_turn = messages[last_user:]
        response = ScenarioModel().complete(current_turn, tools)
        query = str(messages[last_user]["content"]).lower()
        if not response.tool_calls:
            context = next((str(m["content"]) for m in messages if m["role"] == "system" and
                            str(m["content"]).startswith("Проверенные предпочтения клиента:")), "")
            channel = re.search(r"contact_channel=(chat|email|phone)", context)
            language = re.search(r"reply_language=(ru|en)", context)
            suffix = []
            if "канал" in query or "связ" in query:
                suffix.append("Канал ответа: " + (CHANNEL_LABELS[channel.group(1)] if channel else "не указан"))
            if "язык" in query:
                suffix.append("Язык ответа: " + (LANGUAGE_LABELS[language.group(1)] if language else "не указан"))
            if suffix:
                response.content = (response.content + " " + "; ".join(suffix) + ".").strip()
        response.prompt_tokens = estimate_tokens(messages) + estimate_tokens(tools)
        response.completion_tokens = estimate_tokens(response.content or [c.name for c in response.tool_calls])
        return response


class _TrackingModel:
    def __init__(self, delegate: Any) -> None:
        self.delegate = delegate
        self.first_input_tokens_est = 0

    def complete(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> Any:
        if not self.first_input_tokens_est:
            self.first_input_tokens_est = estimate_tokens(messages) + estimate_tokens(tools)
        return self.delegate.complete(messages, tools)


@dataclass
class MemoryAnswer:
    status: str
    answer: str
    memory_keys: list[str]
    context_tokens_est: int
    history_tokens_est: int
    llm_calls: int
    tool_calls: int
    model_tokens_est: int
    latency_s: float


class MemoryAgent:
    def __init__(self, store: MemoryStore, *, use_memory: bool, history_mode: str = "window",
                 max_history_tokens: int = 180, model: Any | None = None) -> None:
        if history_mode not in {"full", "window"} or max_history_tokens < 1:
            raise ValueError("Invalid history strategy")
        self.store = store
        self.use_memory = use_memory
        self.history_mode = history_mode
        self.max_history_tokens = max_history_tokens
        self.model = model or MemoryScenarioModel()
        self.sessions: dict[tuple[str, str], list[tuple[str, str]]] = {}

    def _history(self, user_id: str, session_id: str) -> list[dict[str, str]]:
        turns = self.sessions.get((user_id, session_id), [])
        if self.history_mode == "window":
            chosen: list[tuple[str, str]] = []
            for user, assistant in reversed(turns):
                candidate = [(user, assistant), *chosen]
                messages = [message for u, a in candidate for message in
                            ({"role": "user", "content": u}, {"role": "assistant", "content": a})]
                if estimate_tokens(messages) > self.max_history_tokens:
                    break
                chosen = candidate
            turns = chosen
        return [message for user, assistant in turns for message in
                ({"role": "user", "content": user}, {"role": "assistant", "content": assistant})]

    def ask(self, user_id: str, session_id: str, query: str, *,
            provider: Callable[[], FaultProvider] = FaultProvider,
            observe: Callable[..., None] | None = None,
            finish: Callable[[AgentResult], AgentResult] | None = None,
            model: Any | None = None) -> MemoryAnswer:
        _validate_id(user_id, "C")
        _validate_id(session_id, "S")
        if not 3 <= len(query) <= 500:
            raise ValueError("Query length must be 3..500")
        started = time.perf_counter()
        stage_start = time.perf_counter()
        records = self.store.relevant(user_id, query) if self.use_memory else []
        if observe:
            observe("memory", stage_start, "ok", records=len(records))
        context = "Проверенные предпочтения клиента: " + "; ".join(
            f"{item.key}={item.value}" for item in records) if records else ""
        stage_start = time.perf_counter()
        history = self._history(user_id, session_id)
        if observe:
            observe("history", stage_start, "ok", messages=len(history))
        tracked_model = _TrackingModel(self.model if model is None else model)
        result = run_agent(query, tracked_model, provider(), context=context, prior_messages=history)
        if finish:
            result = finish(result)
        if result.status in {"success", "insufficient_data"}:
            self.sessions.setdefault((user_id, session_id), []).append((query, result.answer))
        return MemoryAnswer(result.status, result.answer, [x.key for x in records],
                            tracked_model.first_input_tokens_est,
                            estimate_tokens(history), result.llm_calls, result.tool_calls,
                            result.tokens, time.perf_counter() - started)
