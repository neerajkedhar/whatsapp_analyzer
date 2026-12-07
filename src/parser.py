"""Cleans raw WhatsApp chat text, computes stats and weekly/monthly/yearly message counts."""
import json
import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import date as Date, datetime, timedelta
from pathlib import Path

# Matches Android ("28/08/25, 5:13 pm - Name: msg") and iOS ("[28/08/25, 5:13:12 pm] Name: msg").
# The text after "Name:" is optional: attachments/stickers exported without media appear as "Name:" alone.
LINE_PATTERN = re.compile(
    r"^\[?(\d{1,2}/\d{1,2}/\d{2,4}),?\s+"
    r"(\d{1,2}:\d{2}(?::\d{2})?(?:\s?[apAP][mM])?)\]?"
    r"(?:\s*-\s*|\s+)"
    r"([^:]+?):(?:\s+(.*))?$"
)

DELETED_MESSAGES = {"this message was deleted", "you deleted this message"}
MEDIA_MESSAGES = {
    "<media omitted>",
    "image omitted",
    "video omitted",
    "audio omitted",
    "sticker omitted",
    "gif omitted",
    "document omitted",
}


@dataclass
class Message:
    date: str
    time: str
    sender: str
    text: str
    day: Date | None = None  # parsed calendar date, used for the timelines
    is_media: bool = False  # photo/sticker/attachment with no text


@dataclass
class ParsedChat:
    messages: list[Message]  # last `max_messages` TEXT messages (what you send to the LLM)
    stats: dict[str, dict[str, float | int]]  # computed on the FULL chat
    formatted_text: str
    timeline: dict[str, list[dict]] = field(default_factory=dict)
    user_mapping: dict[str, str] = field(default_factory=dict)  # {"user1": real name, ...}


def _clean_line(line: str) -> str:
    # Remove invisible WhatsApp Unicode markers (narrow no-break space, LTR mark)
    return line.replace("\u202f", " ").replace("\u200e", "").strip()


def _parse_day(date_str: str, dayfirst: bool) -> Date | None:
    formats = ("%d/%m/%y", "%d/%m/%Y") if dayfirst else ("%m/%d/%y", "%m/%d/%Y")
    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt).date()
        except ValueError:
            continue
    return None


# ----------------------------------------------------------------------
# Timelines: weekly / monthly / yearly message counts per user
# ----------------------------------------------------------------------
def _pick_users(messages: list[Message], user1_name: str | None = None) -> dict[str, str]:
    """Map the two most active senders to user1/user2 (by first appearance, or user1_name first)."""
    top_two = {s for s, _ in Counter(m.sender for m in messages).most_common(2)}
    ordered: list[str] = []
    for m in messages:
        if m.sender in top_two and m.sender not in ordered:
            ordered.append(m.sender)
    if user1_name in ordered:
        ordered.remove(user1_name)
        ordered.insert(0, user1_name)
    return {f"user{i + 1}": name for i, name in enumerate(ordered)}


def _week_start(d: Date) -> Date:
    return d - timedelta(days=d.weekday())  # Monday


def _next_month(d: Date) -> Date:
    return Date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def _build_timeline(
    messages: list[Message], user_mapping: dict[str, str], include_media: bool = True
) -> dict[str, list[dict]]:
    name_to_key = {name: key for key, name in user_mapping.items()}
    # (day, "userN") pairs; the `is not None` check lets type checkers narrow m.day to Date
    dated: list[tuple[Date, str]] = [
        (m.day, name_to_key[m.sender])
        for m in messages
        if m.day is not None and m.sender in name_to_key and (include_media or not m.is_media)
    ]
    if not dated:
        return {"weekly": [], "monthly": [], "yearly": []}

    weekly: Counter = Counter()
    monthly: Counter = Counter()
    yearly: Counter = Counter()
    for day, u in dated:
        weekly[(_week_start(day), u)] += 1
        monthly[(day.replace(day=1), u)] += 1
        yearly[(day.year, u)] += 1

    first = min(d for d, _ in dated)
    last = max(d for d, _ in dated)
    keys = list(user_mapping)

    def row(label_key: str, label: str, counter: Counter, period) -> dict:
        return {label_key: label, **{k: counter[(period, k)] for k in keys}}

    # Fill gaps with zeros so graphs have a continuous x-axis
    weekly_rows, w = [], _week_start(first)
    while w <= last:
        weekly_rows.append(row("week", f"{w.day} {w:%b %Y}", weekly, w))
        w += timedelta(weeks=1)

    monthly_rows, mth = [], first.replace(day=1)
    while mth <= last:
        monthly_rows.append(row("month", f"{mth:%b %Y}", monthly, mth))
        mth = _next_month(mth)

    yearly_rows = [row("year", str(y), yearly, y) for y in range(first.year, last.year + 1)]

    return {"weekly": weekly_rows, "monthly": monthly_rows, "yearly": yearly_rows}


# ----------------------------------------------------------------------
# Parsing
# ----------------------------------------------------------------------
def parse_whatsapp_text(
    raw_text: str,
    max_messages: int = 500,
    dayfirst: bool = True,
    include_media: bool = True,
    user1_name: str | None = None,
) -> ParsedChat:
    """
    dayfirst:      True for DD/MM/YY exports (India/UK), False for MM/DD/YY (US).
    include_media: count photos/stickers/attachments in message counts and timelines.
    user1_name:    real name that should become "user1" (default: whoever speaks first).
    max_messages:  only limits the transcript for the LLM, not stats or timelines.
    """
    messages: list[Message] = []
    current: Message | None = None

    for raw_line in raw_text.splitlines():
        line = _clean_line(raw_line)
        if not line:
            continue

        match = LINE_PATTERN.match(line)
        if match:
            date_str, time, sender, text = match.groups()
            text = (text or "").strip()
            if text.lower() in DELETED_MESSAGES:
                current = None  # drop deleted messages entirely
                continue
            current = Message(
                date=date_str,
                time=time,
                sender=sender.strip(),
                text=text,
                day=_parse_day(date_str, dayfirst),
            )
            messages.append(current)
        elif current:
            current.text = f"{current.text} {line}".strip()  # multi-line message

    for m in messages:
        m.is_media = m.text == "" or m.text.lower() in MEDIA_MESSAGES

    user_mapping = _pick_users(messages, user1_name)
    timeline = _build_timeline(messages, user_mapping, include_media)
    stats = _compute_stats(messages, include_media)

    recent_text = [m for m in messages if not m.is_media][-max_messages:]
    formatted_text = "\n".join(f"[{m.date} {m.time}] {m.sender}: {m.text}" for m in recent_text)

    return ParsedChat(
        messages=recent_text,
        stats=stats,
        formatted_text=formatted_text,
        timeline=timeline,
        user_mapping=user_mapping,
    )


def parse_whatsapp_chat(file_path: str | Path, **kwargs) -> ParsedChat:
    raw_text = Path(file_path).read_text(encoding="utf-8")
    return parse_whatsapp_text(raw_text, **kwargs)


def _compute_stats(messages: list[Message], include_media: bool = True) -> dict[str, dict[str, float | int]]:
    totals: Counter[str] = Counter()
    text_counts: Counter[str] = Counter()
    media_counts: Counter[str] = Counter()
    word_counts: Counter[str] = Counter()

    for m in messages:
        if m.is_media:
            media_counts[m.sender] += 1
        else:
            text_counts[m.sender] += 1
            word_counts[m.sender] += len(m.text.split())
        if include_media or not m.is_media:
            totals[m.sender] += 1

    return {
        sender: {
            "message_count": total,
            "media_count": media_counts[sender],
            "avg_words_per_message": round(word_counts[sender] / text_counts[sender], 1)
            if text_counts[sender] else 0.0,
        }
        for sender, total in totals.items()
    }


if __name__ == "__main__":
    parsed = parse_whatsapp_chat("data/chats.txt", user1_name="Neeraj kedhara")
    print(f"LLM transcript: {len(parsed.messages)} text messages")
    print("Stats:", json.dumps(parsed.stats, indent=2))
    print("Users:", parsed.user_mapping)
    print(json.dumps(parsed.timeline["monthly"], indent=2))
    print(json.dumps(parsed.timeline["weekly"][:3], indent=2))
    print(json.dumps(parsed.timeline["yearly"], indent=2))