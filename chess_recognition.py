#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "opencv-python>=4.8",
#     "numpy>=1.24",
#     "python-chess>=1.10",
# ]
# ///
"""Recognize chess pieces in a screenshot and output FEN notation.

Handles both clean digital boards (chess.com / lichess style, uniform
two-color squares) and photographed or wood-textured boards with any color
scheme, choosing the foreground-extraction method automatically per image.

Pipeline:
    1. Locate the chessboard in the screenshot and warp it to a
       normalized square image (`extract_board_image`).
    2. Determine the two board-square colors globally by clustering the
       corner pixels of every cell (`estimate_board_colors`). Corners are
       almost always background, so this is robust even when pieces fill
       most of a square.
    3. For each of the 64 squares, build a piece silhouette. Flat boards
       use the pixels matching neither global board color
       (`piece_silhouette`); textured boards, detected via a poor
       two-color fit (`board_color_fit_residual`), instead use per-cell
       local-background deviation (`textured_silhouette`).
    4. Decide occupancy from silhouette area, piece color from the dark
       (outline vs. fill) ratio, and piece type from geometric shape
       features via a decision tree (`classify_piece_type`).
    5. Infer board orientation (which color is on the bottom) from where
       each army sits, rotating 180 degrees when the image is drawn from
       Black's side (`detect_black_on_bottom`).
    6. Assemble the classified grid into a full FEN string.

The color and occupancy stages are strong across piece-set styles because
they rely on the black outlines that digital sets share. Piece-type uses a
geometric heuristic tuned on a standard set; swap in a trained model via
`PieceTypeClassifier` for higher accuracy on unusual styles.

Limitations:
    - Castling rights, en passant target, and move counters cannot be
      inferred from a single image; they default to placeholders and can be
      overridden via CLI flags.
    - Orientation is detected automatically; `--orientation` forces it when
      a position is too sparse or symmetric to infer reliably.

Usage:
    uv run chess_recognition.py board.png
    uv run chess_recognition.py board.png --orientation black-bottom
    uv run chess_recognition.py board.png --turn black --best-move

With `--best-move`, the recognized FEN (including whose turn it is, from
`--turn`) is sent to the chess-api.com Stockfish engine, which returns the
best move for that side. This step needs network access; without it the FEN
is still printed and only the engine lookup is skipped.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

try:
    import chess
except ImportError:
    chess = None


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------
BOARD_SIZE = 8
WARP_SIZE = 800

CORNER_FRACTION = 0.10  # cell-corner patch size, as a fraction of the cell
INNER_MARGIN = 0.05  # trimmed border when reading a cell's interior
COLOR_DISTANCE = 45.0  # BGR distance beyond which a pixel is "not board"
NUM_COLOR_CLUSTERS = 6  # k for board-color clustering; top 2 are the board

OCCUPANCY_SILHOUETTE_RATIO = 0.10  # min silhouette area to call a square filled
DARK_FILL_LUMINANCE = 90  # grayscale below this counts as "dark" (outline/fill)
BLACK_PIECE_DARK_RATIO = 0.50  # dark-pixel share above this means a black piece

# Texture routing: flat digital boards fit the two-color model almost
# perfectly; photographed/wood boards do not. When the fit residual is high
# we switch to a per-cell local-background method (see textured_silhouette).
TEXTURE_RESIDUAL_THRESHOLD = 10.0
TEXTURED_RING_FRACTION = 0.09  # border-ring width for local background estimate
TEXTURED_COLOR_DISTANCE = 45.0  # deviation from local background => piece pixel
TEXTURED_OCCUPANCY_RATIO = 0.06  # slender wood pieces need a lower area floor

# Piece-type thresholds, tuned to cover both flat digital and textured wood
# piece styles (whose bishops, for instance, differ in waist width).
KNIGHT_MIN_ASYMMETRY = 0.18  # only the knight lacks left-right symmetry
KNIGHT_MIN_SOLIDITY = 0.75
KNIGHT_MIN_MID_WIDTH = 0.85
ROOK_MAX_ASYMMETRY = 0.16
ROOK_MIN_TOP_TO_MID = 0.85  # flat crenellated top as wide as the waist
KING_MIN_MID_WIDTH = 0.93  # widest waist (the arms); wider than the queen
KING_MAX_TOP_WIDTH = 0.45
KING_MAX_ASYMMETRY = 0.12
QUEEN_MIN_MID_WIDTH = 0.75
QUEEN_MIN_CROWN_PEAKS = 4  # crown balls; a king's cross yields fewer
QUEEN_MIN_TOP_WIDTH = 0.42  # a broad crown even when peaks are blurred out
BISHOP_MIN_HEIGHT_RATIO = 0.86
BISHOP_MAX_TOP_WIDTH = 0.40  # narrow, pointed mitre
BISHOP_NARROW_MID_WIDTH = 0.68  # flat-set bishop: narrow waist, low solidity
BISHOP_NARROW_MAX_SOLIDITY = 0.78
BISHOP_WIDE_MIN_MID_WIDTH = 0.72  # wood-set bishop: wide waist, high solidity
BISHOP_WIDE_MIN_SOLIDITY = 0.82

PIECE_LETTERS = {
    "pawn": "p",
    "knight": "n",
    "bishop": "b",
    "rook": "r",
    "queen": "q",
    "king": "k",
}


@dataclass
class ShapeFeatures:
    """Geometric descriptors of a piece silhouette within one square."""

    silhouette_ratio: float  # silhouette area / cell area
    dark_ratio: float  # dark pixels / silhouette pixels (color cue)
    height_ratio: float  # silhouette height / cell height
    width_ratio: float  # silhouette width / cell width
    asymmetry: float  # left-right mismatch fraction
    solidity: float  # area / convex-hull area
    top_width: float  # filled width of the top strip (flat-top cue)
    mid_width: float  # filled width at mid-height (waist cue)
    crown_peaks: int  # bumps along the top edge (queen crown vs king cross)


@dataclass
class SquareContent:
    """Classification result for a single board square."""

    occupied: bool
    color: str | None = None  # "white" | "black"
    piece_type: str | None = None  # "pawn", "knight", "bishop", ...


# --------------------------------------------------------------------------
# Board detection & warping
# --------------------------------------------------------------------------


SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}


def load_image(image_path: Path) -> np.ndarray:
    """Load a PNG or JPG board image from disk as a BGR array."""
    if image_path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES))
        raise ValueError(
            f"Unsupported image format '{image_path.suffix}'; use one of: {supported}"
        )
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not decode image: {image_path}")
    return image


def order_corners(points: np.ndarray) -> np.ndarray:
    """Order four points as top-left, top-right, bottom-right, bottom-left."""
    sums = points.sum(axis=1)
    diffs = np.diff(points, axis=1).flatten()
    return np.array(
        [
            points[np.argmin(sums)],
            points[np.argmin(diffs)],
            points[np.argmax(sums)],
            points[np.argmax(diffs)],
        ],
        dtype=np.float32,
    )


def find_board_corners(image: np.ndarray) -> np.ndarray | None:
    """Find the four outer corners of the chessboard, if detectable.

    Returns a (4, 2) array of ordered corner points, or None when no
    convincing quadrilateral covering a large fraction of the image is
    found (common for tightly cropped board screenshots).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 40, 120)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=2)

    contours, _ = cv2.findContours(
        edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    image_area = image.shape[0] * image.shape[1]
    best_quad, best_area = None, 0.0

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 0.5 * image_area:
            continue
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and area > best_area:
            best_area = area
            best_quad = approx.reshape(4, 2).astype(np.float32)

    return order_corners(best_quad) if best_quad is not None else None


def warp_to_square(
    image: np.ndarray, corners: np.ndarray, size: int = WARP_SIZE
) -> np.ndarray:
    """Perspective-warp the board region defined by `corners` to a square."""
    destination = np.array(
        [[0, 0], [size - 1, 0], [size - 1, size - 1], [0, size - 1]],
        dtype=np.float32,
    )
    matrix = cv2.getPerspectiveTransform(corners, destination)
    return cv2.warpPerspective(image, matrix, (size, size))


def extract_board_image(image: np.ndarray, size: int = WARP_SIZE) -> np.ndarray:
    """Locate and normalize the chessboard within a screenshot.

    Falls back to resizing the whole image when no quadrilateral is
    detected, which suits tightly cropped screenshots that contain
    nothing but the board.
    """
    corners = find_board_corners(image)
    if corners is None:
        return cv2.resize(image, (size, size))
    return warp_to_square(image, corners, size)


def iter_cells(board_image: np.ndarray):
    """Yield (row, col, cell_image) for each of the 64 squares.

    Row 0 / column 0 is the top-left square of the image.
    """
    step = board_image.shape[0] / BOARD_SIZE
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            y0, y1 = int(row * step), int((row + 1) * step)
            x0, x1 = int(col * step), int((col + 1) * step)
            yield row, col, board_image[y0:y1, x0:x1]


# --------------------------------------------------------------------------
# Board-color estimation & silhouette extraction
# --------------------------------------------------------------------------


def estimate_board_colors(board_image: np.ndarray) -> np.ndarray:
    """Estimate the two board-square colors from every cell's corners.

    Corner patches are almost always board background rather than piece,
    so clustering them and taking the two most populous centers recovers
    the light- and dark-square colors robustly, even when pieces cover
    the middle of many squares.

    Returns a (2, 3) array of BGR colors.
    """
    cv2.setRNGSeed(0)  # deterministic k-means results across runs
    patches = []
    for _, _, cell in iter_cells(board_image):
        height, width = cell.shape[:2]
        size = max(3, int(min(height, width) * CORNER_FRACTION))
        for y, x in [
            (0, 0),
            (0, width - size),
            (height - size, 0),
            (height - size, width - size),
        ]:
            patches.append(cell[y : y + size, x : x + size].reshape(-1, 3))

    pixels = np.concatenate(patches).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centers = cv2.kmeans(
        pixels, NUM_COLOR_CLUSTERS, None, criteria, 8, cv2.KMEANS_PP_CENTERS
    )
    counts = np.bincount(labels.flatten(), minlength=NUM_COLOR_CLUSTERS)
    two_most_common = np.argsort(-counts)[:2]
    return centers[two_most_common]


def cell_interior(cell: np.ndarray) -> np.ndarray:
    """Return the cell with its outer border trimmed away."""
    height, width = cell.shape[:2]
    margin = int(min(height, width) * INNER_MARGIN)
    return cell[margin : height - margin, margin : width - margin]


def piece_silhouette(cell: np.ndarray, board_colors: np.ndarray) -> np.ndarray:
    """Build a clean piece-silhouette mask for one cell.

    A pixel belongs to the piece when it is farther than `COLOR_DISTANCE`
    from both board-square colors. The mask is opened and closed to remove
    speckle, then reduced to its largest connected component so that
    anti-aliasing along square edges does not leak in.
    """
    interior = cell_interior(cell).astype(np.float32)
    distances = [np.linalg.norm(interior - color, axis=2) for color in board_colors]
    mask = (np.minimum(*distances) > COLOR_DISTANCE).astype(np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8)
    return mask


def _largest_component(mask: np.ndarray) -> np.ndarray:
    """Reduce a binary mask to its largest connected component."""
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mask = (labels == largest).astype(np.uint8)
    return mask


def board_color_fit_residual(
    board_image: np.ndarray, board_colors: np.ndarray
) -> float:
    """Median distance from each cell's background to the nearer board color.

    Near zero for flat digital boards (every square is one of two solid
    colors) and large for photographed or wood-textured boards, so it is a
    reliable switch between the flat and textured recognition paths.
    """
    residuals = []
    for _, _, cell in iter_cells(board_image):
        background = local_background(cell)
        residuals.append(
            float(min(np.linalg.norm(background - color) for color in board_colors))
        )
    return float(np.median(residuals))


def local_background(cell: np.ndarray) -> np.ndarray:
    """Estimate a cell's background color from the median of its border ring.

    The ring is almost always board surface rather than piece, so this
    works on textured wood squares where a single global color does not.
    """
    height, width = cell.shape[:2]
    band = max(3, int(min(height, width) * TEXTURED_RING_FRACTION))
    ring = np.concatenate(
        [
            cell[:band, :].reshape(-1, 3),
            cell[-band:, :].reshape(-1, 3),
            cell[:, :band].reshape(-1, 3),
            cell[:, -band:].reshape(-1, 3),
        ]
    )
    return np.median(ring, axis=0)


def textured_silhouette(cell: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Piece silhouette on a textured board via local-background deviation.

    A pixel is part of the piece when it differs from the cell's own
    background color by more than `TEXTURED_COLOR_DISTANCE`. Estimating the
    background per cell (rather than from two global colors) tolerates wood
    grain, last-move highlights, and squares of many shades.
    """
    interior = cell_interior(cell).astype(np.float32)
    distance = np.linalg.norm(interior - background, axis=2)
    mask = (distance > TEXTURED_COLOR_DISTANCE).astype(np.uint8)
    return _largest_component(mask)


def textured_piece_color(
    cell: np.ndarray, mask: np.ndarray, background: np.ndarray
) -> str:
    """Classify piece color by brightness relative to the local background.

    On textured boards the pieces are lighter (white set) or darker (black
    set) than the wood beneath them, so comparing the silhouette's median
    luminance to the background's separates them regardless of board color.
    """
    interior = cv2.cvtColor(cell_interior(cell), cv2.COLOR_BGR2GRAY)
    background_luminance = float(
        0.114 * background[0] + 0.587 * background[1] + 0.299 * background[2]
    )
    piece_pixels = interior[mask.astype(bool)]
    median = float(np.median(piece_pixels)) if piece_pixels.size else background_luminance
    return "white" if median > background_luminance else "black"


# --------------------------------------------------------------------------
# Feature extraction, occupancy & color
# --------------------------------------------------------------------------


def count_crown_peaks(crop: np.ndarray) -> int:
    """Count bumps along the top edge of a tightly-cropped silhouette.

    Builds a top-edge height profile (how high the silhouette reaches in
    each column), smooths it, and counts well-separated local maxima near
    the top. A queen's crown yields several balls; a king's cross yields
    at most a couple. Works on filled (black) and outlined (white) pieces
    alike because it reads the outer boundary, not the interior.
    """
    crop_height, crop_width = crop.shape
    if crop_width < 4:
        return 0

    top_rows = np.where(crop.any(axis=0), crop.argmax(axis=0), crop_height)
    heights = crop_height - top_rows

    window = max(1, crop_width // 30)
    kernel = np.ones(2 * window + 1) / (2 * window + 1)
    smoothed = np.convolve(heights, kernel, mode="same")

    threshold = smoothed.max() - 0.15 * crop_height
    min_spacing = max(1, crop_width // 12)
    peaks, index = 0, 1
    while index < crop_width - 1:
        is_local_max = (
            smoothed[index] >= smoothed[index - 1]
            and smoothed[index] > smoothed[index + 1]
        )
        if is_local_max and smoothed[index] >= threshold:
            peaks += 1
            index += min_spacing
        else:
            index += 1
    return peaks


def mirror_asymmetry(crop: np.ndarray) -> float:
    """Left-right asymmetry of a silhouette, tolerant of centering errors.

    Compares the mask against its mirror image over a small range of
    horizontal shifts and keeps the best (lowest) mismatch, so a piece
    whose bounding box is off-center by a few pixels is not falsely judged
    asymmetric. The knight is the only chess piece without bilateral
    symmetry, so this cleanly isolates knights from bishops, rooks,
    queens, and kings.

    Returns 1 - IoU at the best mirror axis; 0.0 means perfectly symmetric.
    """
    width = crop.shape[1]
    flipped = np.fliplr(crop)
    max_shift = max(1, int(width * 0.12))
    best = 1.0
    for shift in range(-max_shift, max_shift + 1):
        candidate = np.roll(flipped, shift, axis=1)
        if shift > 0:
            candidate[:, :shift] = 0
        elif shift < 0:
            candidate[:, shift:] = 0
        union = np.logical_or(crop, candidate).sum()
        intersection = np.logical_and(crop, candidate).sum()
        iou = intersection / union if union else 0.0
        best = min(best, 1.0 - iou)
    return float(best)


def compute_shape_features(
    cell: np.ndarray, mask: np.ndarray
) -> ShapeFeatures | None:
    """Compute geometric descriptors of a silhouette, or None if empty."""
    rows = np.where(mask.any(axis=1))[0]
    cols = np.where(mask.any(axis=0))[0]
    if not rows.size or not cols.size:
        return None

    gray_interior = cv2.cvtColor(cell_interior(cell), cv2.COLOR_BGR2GRAY)
    piece_pixels = gray_interior[mask.astype(bool)]
    dark_ratio = float((piece_pixels < DARK_FILL_LUMINANCE).mean())

    crop = mask[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
    crop_height, crop_width = crop.shape
    asymmetry = mirror_asymmetry(crop)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    largest = max(contours, key=cv2.contourArea)
    hull_area = cv2.contourArea(cv2.convexHull(largest))
    solidity = cv2.contourArea(largest) / hull_area if hull_area > 0 else 0.0

    top_strip = crop[: max(1, int(crop_height * 0.12)), :]
    top_width = float(top_strip.any(axis=0).sum()) / crop_width
    mid_strip = crop[int(crop_height * 0.4) : int(crop_height * 0.6), :]
    mid_width = float(mid_strip.any(axis=0).sum()) / crop_width

    return ShapeFeatures(
        silhouette_ratio=float(mask.mean()),
        dark_ratio=dark_ratio,
        height_ratio=(rows.max() - rows.min() + 1) / mask.shape[0],
        width_ratio=(cols.max() - cols.min() + 1) / mask.shape[1],
        asymmetry=asymmetry,
        solidity=solidity,
        top_width=top_width,
        mid_width=mid_width,
        crown_peaks=count_crown_peaks(crop),
    )


def piece_color(features: ShapeFeatures) -> str:
    """Classify piece color from the dark-pixel share of its silhouette.

    Black pieces are largely dark-filled; white pieces are light with only
    thin dark outlines, so the dark ratio separates them cleanly and
    independently of the board's own colors.
    """
    return "black" if features.dark_ratio > BLACK_PIECE_DARK_RATIO else "white"


# --------------------------------------------------------------------------
# Piece-type classification
# --------------------------------------------------------------------------


def classify_piece_type(features: ShapeFeatures) -> str:
    """Classify piece type from silhouette shape via an ordered decision tree.

    Tests are ordered most-distinctive first and use ratios that hold
    across piece styles (validated on both flat digital and wood sets):

    - knight: the only bilaterally asymmetric piece; also solid and wide.
    - rook: highly symmetric with a flat top nearly as wide as its waist.
    - king: the widest waist of all (its arms), narrow top, symmetric.
    - queen: a broad waist plus a crown (multiple top peaks or a wide top).
    - bishop: tall with a narrow pointed mitre; its waist is either narrow
      with low solidity (flat set) or wide with high solidity (wood set).
    - pawn: the small, short remainder.
    """
    top_to_mid = features.top_width / features.mid_width if features.mid_width else 0.0

    if (
        features.asymmetry > KNIGHT_MIN_ASYMMETRY
        and features.solidity > KNIGHT_MIN_SOLIDITY
        and features.mid_width > KNIGHT_MIN_MID_WIDTH
    ):
        return "knight"
    if features.asymmetry < ROOK_MAX_ASYMMETRY and top_to_mid > ROOK_MIN_TOP_TO_MID:
        return "rook"
    if (
        features.mid_width > KING_MIN_MID_WIDTH
        and features.top_width < KING_MAX_TOP_WIDTH
        and features.asymmetry < KING_MAX_ASYMMETRY
    ):
        return "king"
    if features.mid_width > QUEEN_MIN_MID_WIDTH and (
        features.crown_peaks >= QUEEN_MIN_CROWN_PEAKS
        or features.top_width > QUEEN_MIN_TOP_WIDTH
    ):
        return "queen"
    narrow_waist = (
        features.mid_width < BISHOP_NARROW_MID_WIDTH
        and features.solidity < BISHOP_NARROW_MAX_SOLIDITY
    )
    wide_waist = (
        features.mid_width > BISHOP_WIDE_MIN_MID_WIDTH
        and features.solidity > BISHOP_WIDE_MIN_SOLIDITY
    )
    if (
        features.height_ratio > BISHOP_MIN_HEIGHT_RATIO
        and features.top_width < BISHOP_MAX_TOP_WIDTH
        and (narrow_waist or wide_waist)
    ):
        return "bishop"
    return "pawn"


class PieceTypeClassifier:
    """Pluggable piece-type classifier; default is the geometric heuristic.

    To use a trained model instead, subclass this and override `predict`,
    then pass an instance to `recognize_board`.
    """

    def predict(self, cell: np.ndarray, features: ShapeFeatures) -> str:
        return classify_piece_type(features)


# --------------------------------------------------------------------------
# Board-level recognition
# --------------------------------------------------------------------------


def recognize_board(
    board_image: np.ndarray,
    classifier: PieceTypeClassifier | None = None,
) -> list[list[SquareContent]]:
    """Classify every square of a normalized board image.

    Two foreground-extraction paths are used depending on the board style,
    chosen automatically: a fast global two-color model for flat digital
    boards, and a per-cell local-background model for photographed or
    wood-textured boards where two solid colors do not fit.
    """
    classifier = classifier or PieceTypeClassifier()
    board_colors = estimate_board_colors(board_image)
    textured = board_color_fit_residual(board_image, board_colors) > (
        TEXTURE_RESIDUAL_THRESHOLD
    )

    results = [
        [SquareContent(occupied=False) for _ in range(BOARD_SIZE)]
        for _ in range(BOARD_SIZE)
    ]
    for row, col, cell in iter_cells(board_image):
        if textured:
            background = local_background(cell)
            mask = textured_silhouette(cell, background)
            occupied = mask.mean() > TEXTURED_OCCUPANCY_RATIO
        else:
            mask = piece_silhouette(cell, board_colors)
            occupied = mask.mean() > OCCUPANCY_SILHOUETTE_RATIO
        if not occupied:
            continue
        features = compute_shape_features(cell, mask)
        if features is None:
            continue
        color = (
            textured_piece_color(cell, mask, background)
            if textured
            else piece_color(features)
        )
        results[row][col] = SquareContent(
            occupied=True,
            color=color,
            piece_type=classifier.predict(cell, features),
        )
    return results


def detect_black_on_bottom(grid: list[list[SquareContent]]) -> bool:
    """Decide whether Black's army occupies the bottom of the image.

    Boards can be shown from either player's side. Because a FEN is always
    written from White's perspective (rank 8 first), an image drawn from
    Black's point of view must be rotated 180 degrees before encoding. The
    side a color sits on is found by comparing the average image row of the
    white and black pieces: the color lower in the image (larger mean row)
    is the one on the bottom. Returns True when that color is Black, meaning
    the board should be flipped.
    """
    white_rows = [r for r, row in enumerate(grid) for s in row if s.color == "white"]
    black_rows = [r for r, row in enumerate(grid) for s in row if s.color == "black"]
    if not white_rows or not black_rows:
        return False
    mean_white = sum(white_rows) / len(white_rows)
    mean_black = sum(black_rows) / len(black_rows)
    return mean_black > mean_white


# --------------------------------------------------------------------------
# FEN assembly
# --------------------------------------------------------------------------


def square_to_fen_char(square: SquareContent) -> str | None:
    """Map a classified square to its FEN piece letter, or None if empty."""
    if not square.occupied or square.piece_type is None:
        return None
    letter = PIECE_LETTERS[square.piece_type]
    return letter.upper() if square.color == "white" else letter


def board_to_fen_placement(grid: list[list[SquareContent]], flip: bool) -> str:
    """Convert the classified 8x8 grid into a FEN piece-placement field.

    Use `flip=True` when image row 0 is rank 1 (screenshot shown from
    Black's point of view) rather than rank 8.
    """
    rows = grid[::-1] if flip else grid
    rank_strings = []
    for row in rows:
        cells = row[::-1] if flip else row
        rank_string, empty_run = "", 0
        for square in cells:
            fen_char = square_to_fen_char(square)
            if fen_char is None:
                empty_run += 1
                continue
            if empty_run:
                rank_string += str(empty_run)
                empty_run = 0
            rank_string += fen_char
        if empty_run:
            rank_string += str(empty_run)
        rank_strings.append(rank_string)
    return "/".join(rank_strings)


def build_fen(
    grid: list[list[SquareContent]],
    flip: bool = False,
    active_color: str = "w",
    castling: str = "-",
    en_passant: str = "-",
    halfmove_clock: int = 0,
    fullmove_number: int = 1,
) -> str:
    """Assemble a full FEN string from classified squares plus game state.

    Screenshots carry no castling, en passant, or move-counter information,
    so those default to placeholders and can be overridden via CLI flags.
    """
    placement = board_to_fen_placement(grid, flip)
    return (
        f"{placement} {active_color} {castling} {en_passant} "
        f"{halfmove_clock} {fullmove_number}"
    )


def validate_fen(fen: str) -> str | None:
    """Return a warning string if `python-chess` finds the FEN invalid."""
    if chess is None:
        return None
    try:
        chess.Board(fen)
    except ValueError as error:
        return str(error)
    return None


# --------------------------------------------------------------------------
# Best-move lookup (chess-api.com Stockfish engine)
# --------------------------------------------------------------------------

CHESS_API_URL = "https://chess-api.com/v1"
API_DEFAULT_DEPTH = 12
API_TIMEOUT_SECONDS = 60  # POST blocks until the engine reaches the target depth
API_MAX_ATTEMPTS = 3


def _is_timeout(error: Exception) -> bool:
    """Whether an exception represents a read/connection timeout."""
    if isinstance(error, TimeoutError):
        return True
    reason = getattr(error, "reason", None)
    return isinstance(reason, TimeoutError) or "timed out" in str(error).lower()


def request_best_move(
    fen: str,
    depth: int = API_DEFAULT_DEPTH,
    url: str = CHESS_API_URL,
    timeout: int = API_TIMEOUT_SECONDS,
    attempts: int = API_MAX_ATTEMPTS,
) -> dict:
    """Query chess-api.com (Stockfish) for the best move in a position.

    The side to move is taken from the FEN's active-color field, so the
    engine analyses whichever player's turn it is. A POST blocks until the
    engine reaches the requested depth, which can be slow under load, so
    timeouts are retried up to `attempts` times before giving up. Returns
    the parsed JSON response and raises `RuntimeError` on any unrecoverable
    network, HTTP, or engine error so callers can report it cleanly.
    """
    payload = json.dumps(
        {"fen": fen, "depth": depth, "maxThinkingTime": 100}
    ).encode("utf-8")
    request = urllib.request.Request(
        url, data=payload, headers={"Content-Type": "application/json"}
    )

    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                body = response.read().decode("utf-8")
            break
        except (urllib.error.URLError, TimeoutError, OSError) as error:
            last_error = error
            if _is_timeout(error) and attempt < attempts:
                continue
            raise RuntimeError(f"could not reach chess API: {error}") from error
    else:  # pragma: no cover - loop always breaks or raises
        raise RuntimeError(f"could not reach chess API: {last_error}")

    data = json.loads(body)
    if data.get("type") == "error" or "move" not in data:
        detail = data.get("text", data)
        raise RuntimeError(f"chess API returned no move: {detail}")
    return data


def format_best_move(response: dict) -> str:
    """Build a human-readable summary of a best-move API response."""
    mover = "White" if response.get("color") == "w" else "Black"
    move = response.get("san") or response.get("move", "?")
    summary = [f"Best move for {mover}: {move} ({response.get('from')}->{response.get('to')})"]

    mate = response.get("mate")
    evaluation = response.get("eval")
    if mate is not None:
        side = "White" if mate > 0 else "Black"
        summary.append(f"forced mate for {side} in {abs(mate)}")
    elif evaluation is not None:
        summary.append(f"evaluation {evaluation:+.2f}")

    depth = response.get("depth")
    if depth is not None:
        summary.append(f"(depth {depth})")
    return " | ".join(summary)


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recognize chess pieces in a screenshot and output FEN."
    )
    parser.add_argument("image", type=Path, help="Path to the chessboard screenshot.")
    parser.add_argument(
        "--orientation",
        choices=["auto", "white-bottom", "black-bottom"],
        default="auto",
        help=(
            "Board orientation. 'auto' (default) infers which color is on "
            "the bottom from piece positions; the others force it."
        ),
    )
    parser.add_argument(
        "--turn",
        choices=["white", "black"],
        default="white",
        help="Whose move is next; sets the FEN active color (default white).",
    )
    parser.add_argument(
        "--best-move",
        action="store_true",
        help="Query chess-api.com (Stockfish) for the best move for --turn.",
    )
    parser.add_argument(
        "--api-depth",
        type=int,
        default=API_DEFAULT_DEPTH,
        help=f"chess API search depth (max 18, default {API_DEFAULT_DEPTH}).",
    )
    parser.add_argument(
        "--api-timeout",
        type=int,
        default=API_TIMEOUT_SECONDS,
        help=f"chess API read timeout in seconds (default {API_TIMEOUT_SECONDS}).",
    )
    parser.add_argument("--castling", default="-", help='e.g. "KQkq" or "-"')
    parser.add_argument("--en-passant", default="-", help='e.g. "e3" or "-"')
    parser.add_argument("--halfmove-clock", type=int, default=0)
    parser.add_argument("--fullmove-number", type=int, default=1)
    parser.add_argument(
        "--debug-image",
        type=Path,
        default=None,
        help="Optional path to save an annotated image of the detected grid.",
    )
    return parser.parse_args(argv)


def save_debug_image(
    board_image: np.ndarray, grid: list[list[SquareContent]], path: Path
) -> None:
    """Draw grid lines and predicted FEN letters over the normalized board."""
    annotated = board_image.copy()
    step = annotated.shape[0] // BOARD_SIZE
    for i in range(BOARD_SIZE + 1):
        cv2.line(
            annotated, (0, i * step), (annotated.shape[1], i * step), (0, 255, 0), 1
        )
        cv2.line(
            annotated, (i * step, 0), (i * step, annotated.shape[0]), (0, 255, 0), 1
        )
    for row in range(BOARD_SIZE):
        for col in range(BOARD_SIZE):
            fen_char = square_to_fen_char(grid[row][col])
            if fen_char is None:
                continue
            origin = (col * step + 4, row * step + 22)
            cv2.putText(
                annotated,
                fen_char,
                origin,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 255),
                2,
            )
    cv2.imwrite(str(path), annotated)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    image = load_image(args.image)
    board_image = extract_board_image(image)
    grid = recognize_board(board_image)

    if args.orientation == "auto":
        flip = detect_black_on_bottom(grid)
    else:
        flip = args.orientation == "black-bottom"

    active_color = "w" if args.turn == "white" else "b"
    fen = build_fen(
        grid,
        flip=flip,
        active_color=active_color,
        castling=args.castling,
        en_passant=args.en_passant,
        halfmove_clock=args.halfmove_clock,
        fullmove_number=args.fullmove_number,
    )
    print(fen)

    warning = validate_fen(fen)
    if warning:
        print(f"warning: FEN may be inaccurate ({warning})", file=sys.stderr)

    if args.debug_image:
        save_debug_image(board_image, grid, args.debug_image)
        print(f"debug grid image written to {args.debug_image}", file=sys.stderr)

    if args.best_move:
        try:
            response = request_best_move(
                fen, depth=args.api_depth, timeout=args.api_timeout
            )
            print(format_best_move(response))
        except RuntimeError as error:
            print(f"warning: {error}", file=sys.stderr)
            return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
