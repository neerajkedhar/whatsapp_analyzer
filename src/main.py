"""CLI entry point to test the full flow."""
import json
import sys
from pathlib import Path

from src.chain import analyze_chat
from src.parser import parse_whatsapp_chat


def main() -> None:
    file_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("data/chats.txt")

    if not file_path.exists():
        print(f"Error: File not found at {file_path}")
        sys.exit(1)

    parsed = parse_whatsapp_chat(file_path)

    if not parsed.messages:
        print("Error: No valid WhatsApp messages found. Check the export format.")
        sys.exit(1)

    print(f"Analyzing {len(parsed.messages)} messages from {file_path}...\n")
    analysis = analyze_chat(parsed)

    output = {
        "stats": parsed.stats,
        "timeline": parsed.timeline,
        "llm_analysis": analysis.model_dump(),
    }

    print(json.dumps(output, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()