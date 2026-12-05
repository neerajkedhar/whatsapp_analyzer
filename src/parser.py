"""Cleans raw WhatsApp chat text & computes basic stats."""
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

# Matches both Android ("12/05/24, 9:30 pm - Name: msg")
# and iOS ("[12/05/24, 9:30:12 pm] Name: msg")
LINE_PATTERN = re.compile(
    r"^\[?(\d{1,2}/\d{1,2}/\d{2,4}),?\s+"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[apAP][mM])?)\]?"
    r"(?:\s*-\s*|\s+)"
    r"([^:]+?):\s+(.*)$"
)

IGNORED_MESSAGES = {
    "<media omitted>",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "this message was deleted",
    "you deleted this message",
}


@dataclass
class Message:
    date: str
    time: str
    sender: str
    text: str


@dataclass
class ParsedChat:
    messages: list[Message]
    stats: dict[str, dict[str, float | int]]
    formatted_text: str


def _clean_line(line: str) -> str:
    # Remove invisible WhatsApp Unicode markers
    return line.replace("\u202f", " ").replace("\u200e", "").strip()


def parse_whatsapp_chat(file_path: str | Path, max_messages: int = 500) -> ParsedChat:
    path = Path(file_path)
    raw_lines = path.read_text(encoding="utf-8").splitlines()

    messages: list[Message] = []

    for raw_line in raw_lines:
        line = _clean_line(raw_line)
        if not line:
            continue

        match = LINE_PATTERN.match(line)
        if match:
            date, time, sender, text = match.groups()
            if text.lower().strip() in IGNORED_MESSAGES:
                continue
            messages.append(
                Message(date=date, time=time, sender=sender.strip(), text=text.strip())
            )
        elif messages:
            # Multi-line message continuation
            messages[-1].text += f" {line}"

    # Keep the most recent N messages to stay fast and token-efficient
    recent_messages = messages[-max_messages:]

    stats = _compute_stats(recent_messages)
    formatted_text = "\n".join(
        f"[{m.date} {m.time}] {m.sender}: {m.text}" for m in recent_messages
    )

    return ParsedChat(
        messages=recent_messages,
        stats=stats,
        formatted_text=formatted_text,
    )


def _compute_stats(messages: list[Message]) -> dict[str, dict[str, float | int]]:
    msg_counts: Counter[str] = Counter()
    word_counts: Counter[str] = Counter()

    for m in messages:
        msg_counts[m.sender] += 1
        word_counts[m.sender] += len(m.text.split())

    stats: dict[str, dict[str, float | int]] = {}
    for sender, count in msg_counts.items():
        stats[sender] = {
            "message_count": count,
            "avg_words_per_message": round(word_counts[sender] / count, 1),
        }
    return stats


if __name__ == "__main__":
    parsed = parse_whatsapp_chat("data/chats.txt")
    print(f"Parsed {len(parsed.messages)} messages")
    print("Stats:", parsed.stats)
    print("\nPreview:\n", parsed.formatted_text[:400])