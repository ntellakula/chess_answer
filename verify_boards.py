#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "opencv-python>=4.8",
#     "numpy>=1.24",
#     "openpyxl>=3.1",
# ]
# ///
"""Check `chess_recognition` output against the labelled FENs in the xlsx.

Runs the recognizer on every image referenced in `board_fens.xlsx` and
compares the produced FEN piece-placement field to the expected one. Only
the placement field is compared, since active color, castling rights, en
passant, and move counters cannot be inferred from a static board image.

Usage:
    uv run verify_boards.py
"""

from __future__ import annotations

from pathlib import Path

import openpyxl

import chess_recognition as cr

BOARDS_DIR = Path("boards")
FENS_FILE = Path("board_fens.xlsx")


def load_expected(path: Path) -> dict[str, str]:
    """Read {image_name: fen} pairs from the labelled spreadsheet."""
    workbook = openpyxl.load_workbook(path)
    sheet = workbook.active
    return {
        row[0]: row[1]
        for row in sheet.iter_rows(min_row=2, values_only=True)
        if row[0] and row[1]
    }


def predicted_placement(image_path: Path) -> str:
    """Return the recognizer's FEN placement field for one image."""
    board_image = cr.extract_board_image(cr.load_image(image_path))
    grid = cr.recognize_board(board_image)
    flip = cr.detect_black_on_bottom(grid)
    return cr.board_to_fen_placement(grid, flip=flip)


def main() -> int:
    expected = load_expected(FENS_FILE)
    passed = 0
    total = 0
    for name, fen in expected.items():
        image_path = BOARDS_DIR / name
        if not image_path.exists():
            print(f"{name}: SKIP (image not found)")
            continue
        total += 1
        want = fen.split()[0]
        got = predicted_placement(image_path)
        if got == want:
            passed += 1
            print(f"{name}: PASS  {got}")
        else:
            print(f"{name}: FAIL")
            print(f"    expected {want}")
            print(f"    got      {got}")
    print(f"\n{passed}/{total} placements match")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
