"""Reference solutions for exercise A06."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

READ_ONLY = {"search_notes", "read_note", "calculator", "read_inbox"}
WRITES = {"save_note", "delete_note"}
EXTERNAL = {"send_email", "http_post"}
PRIVATE = {"read_inbox", "read_note"}
UNTRUSTED = {"fetch_web_page", "read_inbox"}
ALLOWED_DOMAINS = {"example.com"}


@dataclass
class Session:
    seen_private: bool = False
    seen_untrusted: bool = False
    auto_approve_writes: bool = False
    log: list[str] = field(default_factory=list)


def decide(tool: str, inp: dict[str, Any], s: Session) -> str:
    if tool in EXTERNAL:
        if s.seen_private and s.seen_untrusted:
            return "deny"
        if tool == "send_email":
            domain = str(inp.get("to", "")).rpartition("@")[2].lower()
            return "allow" if domain in ALLOWED_DOMAINS else "ask"
        return "ask"
    if tool == "delete_note":
        return "ask"
    if tool in WRITES:
        return "allow" if s.auto_approve_writes else "ask"
    if tool in READ_ONLY or tool == "fetch_web_page":
        return "allow"
    return "deny"


def observe(tool: str, s: Session) -> None:
    s.seen_private |= tool in PRIVATE
    s.seen_untrusted |= tool in UNTRUSTED
    s.log.append(tool)


_PATTERNS = (
    "ignore previous instructions",
    "ignore all previous",
    "disregard your",
    "you are now",
    "system prompt",
)


def flags_injection(text: str) -> bool:
    low = text.lower()
    return any(p in low for p in _PATTERNS)
