#!/usr/bin/env python3
"""Poll Signal for incoming board photos and reply with FEN + best move.

Runs `signal-cli receive` once, looks for image attachments in new
messages, feeds each one to `chess_recognition.py`, and sends the result
back to the sender via `signal-cli send`. Intended to be invoked on a
timer (e.g. a launchd job every 20-30 seconds) rather than run as a
long-lived daemon.

Setup:
    1. Install signal-cli (`brew install signal-cli`).
    2. Link it to your existing Signal account:
           signal-cli link -n "chess-bot"
       and scan the printed QR/URI from Signal on your phone
       (Settings > Linked Devices > Link New Device).
    3. Set SIGNAL_NUMBER below to the E.164 number linked (e.g. "+15551234567").
    4. Confirm the attachments directory matches ATTACHMENTS_DIR (run
       `signal-cli -a <number> receive` once with a test photo and check
       where it lands if unsure).

Usage:
    uv run signal_chess_listener.py

Send a board photo to your linked Signal number. Include the word
"black" in the message text if it's Black's move; otherwise White's
move next is assumed.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

SIGNAL_NUMBER = "+15551234567"  # TODO: set to your linked Signal number
PROJECT_DIR = Path(__file__).resolve().parent
ATTACHMENTS_DIR = Path.home() / ".local" / "share" / "signal-cli" / "attachments"
INBOX_DIR = PROJECT_DIR / "signal_inbox"
SEEN_FILE = PROJECT_DIR / ".signal_seen_ids"


def load_seen_ids() -> set[str]:
    """Return attachment IDs already processed, to avoid double replies."""
    if not SEEN_FILE.exists():
        return set()
    return set(SEEN_FILE.read_text().splitlines())


def save_seen_id(attachment_id: str) -> None:
    """Append an attachment ID to the seen-ids file."""
    with SEEN_FILE.open("a") as f:
        f.write(f"{attachment_id}\n")


def receive_messages() -> list[dict]:
    """Fetch pending Signal messages as parsed JSON envelopes."""
    result = subprocess.run(
        ["signal-cli", "-a", SIGNAL_NUMBER, "receive", "--json"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    envelopes = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            envelopes.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return envelopes


def extract_image_jobs(envelopes: list[dict], seen: set[str]) -> list[tuple[str, str, Path]]:
    """Return (sender, turn, image_path) jobs for unseen image attachments."""
    jobs = []
    for envelope in envelopes:
        data_message = envelope.get("envelope", {}).get("dataMessage")
        if not data_message:
            continue
        sender = envelope.get("envelope", {}).get("sourceNumber")
        body = (data_message.get("message") or "").lower()
        turn = "black" if "black" in body else "white"
        for attachment in data_message.get("attachments", []):
            content_type = attachment.get("contentType", "")
            attachment_id = attachment.get("id", "")
            if not content_type.startswith("image/") or not attachment_id:
                continue
            if attachment_id in seen:
                continue
            src = ATTACHMENTS_DIR / attachment_id
            if not src.exists():
                continue
            jobs.append((sender, turn, src, attachment_id))
    return jobs


def run_recognition(image_path: Path, turn: str) -> str:
    """Run chess_recognition.py on an image and return its stdout."""
    result = subprocess.run(
        [
            "uv",
            "run",
            "chess_recognition.py",
            str(image_path),
            "--turn",
            turn,
            "--best-move",
        ],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
        timeout=60,
    )
    output = result.stdout.strip()
    if result.returncode != 0 or not output:
        error = result.stderr.strip() or "unknown error"
        return f"Couldn't read the board: {error}"
    return output


def send_reply(recipient: str, text: str) -> None:
    """Send a text reply back to the sender via signal-cli."""
    subprocess.run(
        ["signal-cli", "-a", SIGNAL_NUMBER, "send", recipient, "-m", text],
        capture_output=True,
        text=True,
        timeout=30,
    )


def main() -> int:
    seen = load_seen_ids()
    envelopes = receive_messages()
    jobs = extract_image_jobs(envelopes, seen)

    for sender, turn, image_path, attachment_id in jobs:
        reply = run_recognition(image_path, turn)
        send_reply(sender, reply)
        save_seen_id(attachment_id)
        print(f"replied to {sender}: {reply}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
