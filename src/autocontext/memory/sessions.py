"""In-memory conversation sessions.

Sessions live only in process memory: nothing is written to disk, so conversations are not
stored permanently. Each session has a random id, a bounded number of turns, and expires
after a period of inactivity. Sessions never read each other's turns.
"""

from __future__ import annotations

import secrets
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field


class SessionNotFound(KeyError):
    """Unknown or expired session id."""


@dataclass(frozen=True)
class Turn:
    question: str
    retrieval_query: str
    answer: str
    status: str
    cited_doc_ids: tuple[str, ...]
    carried_terms: tuple[str, ...]


@dataclass
class Session:
    id: str
    max_turns: int
    created: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    turns: deque[Turn] = field(init=False)

    def __post_init__(self) -> None:
        self.turns = deque(maxlen=self.max_turns)

    def add(self, turn: Turn) -> None:
        self.turns.append(turn)
        self.last_used = time.time()

    def recent(self, n: int) -> list[Turn]:
        return list(self.turns)[-n:] if n > 0 else []


class SessionStore:
    def __init__(self, max_sessions: int = 500, ttl_seconds: int = 3600, max_turns: int = 6):
        self.max_sessions = max_sessions
        self.ttl = ttl_seconds
        self.max_turns = max_turns
        self._sessions: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()

    def create(self) -> Session:
        with self._lock:
            self._evict_expired()
            while len(self._sessions) >= self.max_sessions:
                self._sessions.popitem(last=False)  # least recently used
            session = Session(id=secrets.token_hex(16), max_turns=self.max_turns)
            self._sessions[session.id] = session
            return session

    def get(self, session_id: str) -> Session:
        with self._lock:
            session = self._sessions.get(session_id)
            if session is None or time.time() - session.last_used > self.ttl:
                self._sessions.pop(session_id, None)
                raise SessionNotFound(session_id)
            self._sessions.move_to_end(session_id)
            return session

    def get_or_create(self, session_id: str | None) -> Session:
        if session_id:
            try:
                return self.get(session_id)
            except SessionNotFound:
                pass
        return self.create()

    def reset(self, session_id: str) -> Session:
        session = self.get(session_id)
        with self._lock:
            session.turns.clear()
        return session

    def delete(self, session_id: str) -> bool:
        with self._lock:
            return self._sessions.pop(session_id, None) is not None

    def __len__(self) -> int:
        return len(self._sessions)

    def _evict_expired(self) -> None:
        now = time.time()
        for sid in [s for s, v in self._sessions.items() if now - v.last_used > self.ttl]:
            del self._sessions[sid]
