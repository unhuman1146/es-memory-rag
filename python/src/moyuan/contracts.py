"""The host owns identity and transport evidence; a language model never does."""
from dataclasses import dataclass
import hashlib
import json
import math


def stable_id(*parts):
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


@dataclass(frozen=True)
class HumanMessage:
    event_id: str
    scope: str
    author: str
    text: str
    at: float
    session: str = ""

    def __post_init__(self):
        for value in (self.event_id, self.scope, self.author):
            if not isinstance(value, str) or not value.strip() or len(value) > 512:
                raise ValueError("host must provide bounded stable event, scope and author IDs")
        if not isinstance(self.text, str) or not self.text.strip() or len(self.text) > 100000:
            raise ValueError("text must contain 1..100000 characters")
        if not math.isfinite(self.at) or self.at < 0:
            raise ValueError("invalid event timestamp")

    @property
    def owner(self):
        return stable_id(self.scope, self.author)

    @property
    def key(self):
        return stable_id(self.scope, self.author, self.event_id)


@dataclass(frozen=True)
class Context:
    text: str
    receipt: str
    count: int
    mode: str


class StateOverflow(ValueError):
    pass
