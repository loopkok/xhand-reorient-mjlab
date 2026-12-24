#!/usr/bin/env python3
"""Generate 1:1 millimeter-exact A4 printable ArUco + AprilTag sticker sheet & cube_tags.json.

Strict alignment with XHAND_RIGHT_REORIENT_RL_MASTER.md §5.2 & ADR-005 / ADR-007:
  - Cube (58.0 mm, R3.0 mm fillet -> 52.0 x 52.0 mm flat faces):
      6 cut-out face stickers (51.0 x 51.0 mm each) with 4 x DICT_4X4_50 tags per face
      in cross layout (tag_size = 13.5 mm black outer edge, center offset = 16.5 mm,
      giving a full 2.25 mm = 1.0-bit white quiet zone on all 4 sides and 3.0 mm inner gap).
      IDs: TOP 0-3, RIGHT 4-7, BOTTOM 8-11, LEFT 12-15, BACK 16-19, FRONT 20-23.
  - Wrist / Stand World Reference Tag:
      AprilTag tag36h11 ID=0 in two size options (50.0 mm primary + 40.0 mm compact backup).
  - Calibration Ruler:
      Exact 100.0 mm & 50.0 mm verification bar to check printer 100% scale with a caliper.

Outputs under assets/objects/cube/tags/:
  - xhand_reorient_tags_A4_1to1.pdf     (pure vector 210 x 297 mm A4 PDF)
  - xhand_reorient_tags_A4_600dpi.png   (600 DPI exact A4 raster for print shops)
  - xhand_reorient_tags_preview.png     (150 DPI quick preview)
  - cube_tags.json                      (3D corners in meters for M6 cv2.aruco.Board)

Automated self-checks:
  1. OpenCV DICT_4X4_50 detection verifies all 24/24 IDs (0..23) + exact 13.50 mm size & 33.00 mm spacing.
  2. OpenCV DICT_APRILTAG_36h11 detection verifies both 50.0 mm and 40.0 mm ID=0 wrist tags.
  3. Virtual-camera multi-face cv2.solvePnP verifies cube_tags.json 3D pose error < 0.01 mm / 0.01 deg.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, Rectangle
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "assets" / "objects" / "cube" / "tags"

# A4 dimensions in millimeters
A4_W_MM = 210.0
A4_H_MM = 297.0

# Cube & tag physical dimensions (mm)
CUBE_EDGE_MM = 58.0
FACE_STICKER_MM = 51.0   # fits cleanly inside 52.0 mm flat face (58 - 2*3.0 fillet)
CUBE_TAG_SIZE_MM = 13.5  # black outer edge (6x6 cells -> 2.25 mm/bit)
CUBE_TAG_OFFSET_MM = 16.5  # cross center offset -> outer black at 23.25 mm -> 2.25 mm white quiet zone

WRIST_TAG_PRIMARY_MM = 50.0
WRIST_CUT_PRIMARY_MM = 64.0
WRIST_TAG_COMPACT_MM = 40.0
WRIST_CUT_COMPACT_MM = 52.0

# Cross tag centers (u_right, v_up) in each face frame: [Top, Right, Bottom, Left]
CROSS_OFFSETS_MM = (
    (0.0, +CUBE_TAG_OFFSET_MM),
    (+CUBE_TAG_OFFSET_MM, 0.0),
    (0.0, -CUBE_TAG_OFFSET_MM),
    (-CUBE_TAG_OFFSET_MM, 0.0),
)

# 6 cube faces with right-handed (u_right, v_up, n_outward) basis (u x v == n)
# Strictly matches Master Doc §5.2 ID assignment:
#   TOP: 0-3, RIGHT: 4-7, BOTTOM: 8-11, LEFT: 12-15, BACK: 16-19, FRONT: 20-23
CUBE_FACES = (
    {
        "name": "TOP",
        "axis_label": "+Z",
        "up_hint": "BACK (+Y)",
        "right_hint": "RIGHT (+X)",
        "ids": [0, 1, 2, 3],
        "n": (0.0, 0.0, 1.0),
        "u": (1.0, 0.0, 0.0),
        "v": (0.0, 1.0, 0.0),
    },
    {
        "name": "RIGHT",
        "axis_label": "+X",
        "up_hint": "TOP (+Z)",
        "right_hint": "BACK (+Y)",
        "ids": [4, 5, 6, 7],
        "n": (1.0, 0.0, 0.0),
        "u": (0.0, 1.0, 0.0),
        "v": (0.0, 0.0, 1.0),
    },
    {
        "name": "BOTTOM",
        "axis_label": "-Z",
        "up_hint": "FRONT (-Y)",
        "right_hint": "RIGHT (+X)",
        "ids": [8, 9, 10, 11],
        "n": (0.0, 0.0, -1.0),
        "u": (1.0, 0.0, 0.0),
        "v": (0.0, -1.0, 0.0),
    },
    {
        "name": "LEFT",
        "axis_label": "-X",
        "up_hint": "TOP (+Z)",
        "right_hint": "FRONT (-Y)",
        "ids": [12, 13, 14, 15],
        "n": (-1.0, 0.0, 0.0),
        "u": (0.0, -1.0, 0.0),
        "v": (0.0, 0.0, 1.0),
    },
    {
        "name": "BACK",
        "axis_label": "+Y",
        "up_hint": "TOP (+Z)",
        "right_hint": "LEFT (-X)",
        "ids": [16, 17, 18, 19],
        "n": (0.0, 1.0, 0.0),
        "u": (-1.0, 0.0, 0.0),
        "v": (0.0, 0.0, 1.0),
    },
    {
        "name": "FRONT",
        "axis_label": "-Y",
        "up_hint": "TOP (+Z)",
        "right_hint": "RIGHT (+X)",
        "ids": [20, 21, 22, 23],
        "n": (0.0, -1.0, 0.0),
        "u": (1.0, 0.0, 0.0),
        "v": (0.0, 0.0, 1.0),
    },
)


def _marker_grid(dict_id: int, marker_id: int, grid_cells: int) -> np.ndarray:
    """Return binary (grid_cells, grid_cells) array where 0 = black, 1 = white (row 0 = top)."""
    d = cv2.aruco.getPredefinedDictionary(dict_id)
    img = cv2.aruco.generateImageMarker(d, int(marker_id), int(grid_cells))
    return (img > 127).astype(np.uint8)


def _draw_vector_marker(
    ax: plt.Axes,
    grid: np.ndarray,
    cx_mm: float,
    cy_mm: float,
    size_mm: float,
) -> None:
    """Draw a razor-sharp vector marker centered at (cx_mm, cy_mm) with exact black outer size_mm."""
    n = grid.shape[0]
    cell = size_mm / float(n)
    x0 = cx_mm - size_mm / 2.0
    y0 = cy_mm - size_mm / 2.0

    # Solid black base rectangle (eliminates any hairline anti-alias gaps between adjacent black cells!)
    ax.add_patch(
        Rectangle(
            (x0, y0),
            size_mm,
            size_mm,
            facecolor="#000000",
            edgecolor="none",
            linewidth=0.0,
            antialiased=False,
            zorder=4,
        )
    )
    # Overlay pure white cells (row 0 in OpenCV image is TOP = highest y in matplotlib!)
    for r in range(n):
        for c in range(n):
            if grid[r, c] == 1:
                rx = x0 + c * cell
                ry = y0 + (n - 1 - r) * cell
                ax.add_patch(
                    Rectangle(
                        (rx, ry),
                        cell,
                        cell,
                        facecolor="#FFFFFF",
                        edgecolor="none",
                        linewidth=0.0,
                        antialiased=False,
                        zorder=5,
                    )
                )


def _draw_ruler(ax: plt.Axes, x0_mm: float, y0_mm: float, length_mm: float = 100.0) -> None:
    """Draw an exact 100.0 mm calibration ruler with 1 mm / 5 mm / 10 mm ticks."""
    ax.plot([x0_mm, x0_mm + length_mm], [y0_mm, y0_mm], color="#111111", linewidth=0.9, zorder=5)
    for mm in range(int(length_mm) + 1):
        x = x0_mm + mm
        if mm % 10 == 0:
            h = 3.6
            lw = 0.8
            ax.text(x, y0_mm + h + 0.8, f"{mm}", ha="center", va="bottom", fontsize=6.0, color="#111111")
        elif mm % 5 == 0:
            h = 2.4
            lw = 0.6
        else:
            h = 1.4
            lw = 0.4
        ax.plot([x, x], [y0_mm, y0_mm + h], color="#111111", linewidth=lw, zorder=5)
    ax.text(
        x0_mm + length_mm + 2.5,
        y0_mm + 1.5,
        "mm  (CHECK WITH CALIPER BEFORE CUTTING: MUST BE 100.0 +/- 0.3 mm)",
        ha="left",
        va="center",
        fontsize=6.2,
        fontweight="bold",
        color="#B00020",
    )


def _draw_cube_net(ax: plt.Axes, x0_mm: float, y0_mm: float, cell_mm: float = 15.0) -> None:
    """Draw unfolded cube net guide showing exact face placement & UP arrow directions."""
    ax.text(
        x0_mm + 2.0 * cell_mm,
        y0_mm + 3.25 * cell_mm,
        "6-Face Assembly Net (Arrow = Sticker UP)",
        ha="center",
        va="bottom",
        fontsize=6.6,
        fontweight="bold",
        color="#222222",
    )
    # Net grid positions (col, row):
    #         TOP(1,2)
    # LEFT(0,1) FRONT(1,1) RIGHT(2,1) BACK(3,1)
    #         BOTTOM(1,0)
    net_cells = [
        (1, 2, "TOP\n+Z\n0-3", "up"),
        (0, 1, "LEFT\n-X\n12-15", "up"),
        (1, 1, "FRONT\n-Y\n20-23", "up"),
        (2, 1, "RIGHT\n+X\n4-7", "up"),
        (3, 1, "BACK\n+Y\n16-19", "up"),
        (1, 0, "BOT\n-Z\n8-11", "up"),
    ]
    for col, row, txt, _ in net_cells:
        rx = x0_mm + col * cell_mm
        ry = y0_mm + row * cell_mm
        ax.add_patch(
            Rectangle(
                (rx, ry),
                cell_mm,
                cell_mm,
                facecolor="#F7F8FA",
                edgecolor="#444444",
                linewidth=0.7,
                zorder=3,
            )
        )
        # Small UP arrow at top of each net square
        ax.annotate(
            "",
            xy=(rx + cell_mm * 0.5, ry + cell_mm * 0.92),
            xytext=(rx + cell_mm * 0.5, ry + cell_mm * 0.72),
            arrowprops=dict(arrowstyle="->", color="#B00020", lw=0.8),
            zorder=4,
        )
        ax.text(
            rx + cell_mm * 0.5,
            ry + cell_mm * 0.36,
            txt,
            ha="center",
            va="center",
            fontsize=5.2,
            color="#222222",
            linespacing=1.1,
            zorder=4,
        )
    ax.text(
        x0_mm + 2.0 * cell_mm,
        y0_mm - 2.2,
        "Fold faces AWAY from you into cube:\nFRONT/RIGHT/BACK/LEFT arrows -> TOP;\nTOP arrow -> BACK; BOT arrow -> FRONT.",
        ha="center",
        va="top",
        fontsize=5.3,
        color="#444444",
        linespacing=1.25,
    )


def build_cube_tags_json() -> dict:
    """Compute exact 3D corner coordinates (meters) for all 24 tags in cube frame."""
    half_cube_m = (CUBE_EDGE_MM / 2.0) / 1000.0
    half_tag_m = (CUBE_TAG_SIZE_MM / 2.0) / 1000.0

    tags = {}
    for face in CUBE_FACES:
        n = np.array(face["n"], dtype=np.float64)
        u = np.array(face["u"], dtype=np.float64)
        v = np.array(face["v"], dtype=np.float64)
        assert np.allclose(np.cross(u, v), n), f"Non-right-handed basis on face {face['name']}"

        face_center = half_cube_m * n
        for tag_id, (cu_mm, cv_mm) in zip(face["ids"], CROSS_OFFSETS_MM):
            cu_m = cu_mm / 1000.0
            cv_m = cv_mm / 1000.0
            c3 = face_center + cu_m * u + cv_m * v
            # OpenCV ArUco canonical corner order: TL, TR, BR, BL (when looking at face from outside)
            corners = [
                (c3 - half_tag_m * u + half_tag_m * v).tolist(),  # TL
                (c3 + half_tag_m * u + half_tag_m * v).tolist(),  # TR
                (c3 + half_tag_m * u - half_tag_m * v).tolist(),  # BR
                (c3 - half_tag_m * u - half_tag_m * v).tolist(),  # BL
            ]
            tags[str(tag_id)] = {
                "id": int(tag_id),
                "face": face["name"],
                "center_uv_mm": [cu_mm, cv_mm],
                "corners_3d_m": [[round(x, 7) for x in pt] for pt in corners],
            }

    return {
        "schema": "xhand_reorient_cube_tags_v1",
        "cube_edge_mm": CUBE_EDGE_MM,
        "cube_fillet_mm": 3.0,
        "face_sticker_mm": FACE_STICKER_MM,
        "cube_aruco_dict": "DICT_4X4_50",
        "cube_tag_size_mm": CUBE_TAG_SIZE_MM,
        "cube_tag_offset_mm": CUBE_TAG_OFFSET_MM,
        "wrist_apriltag_dict": "DICT_APRILTAG_36h11",
        "wrist_tag_id": 0,
        "wrist_tag_size_primary_mm": WRIST_TAG_PRIMARY_MM,
        "wrist_tag_size_compact_mm": WRIST_TAG_COMPACT_MM,
        "corner_order": ["TL", "TR", "BR", "BL"],
        "tags": tags,
    }


def generate_sheet(out_dir: Path) -> tuple[Path, Path, Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    pdf_path = out_dir / "xhand_reorient_tags_A4_1to1.pdf"
    png_600_path = out_dir / "xhand_reorient_tags_A4_600dpi.png"
    png_prev_path = out_dir / "xhand_reorient_tags_preview.png"
    json_path = out_dir / "cube_tags.json"

    fig = plt.figure(figsize=(A4_W_MM / 25.4, A4_H_MM / 25.4), facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, A4_W_MM)
    ax.set_ylim(0.0, A4_H_MM)
    ax.set_aspect("equal")
    ax.axis("off")

    # Header & Print Scale Warning
    ax.text(
        14.0,
        286.5,
        "XHand Right Cube Reorient — 1:1 A4 Sticker Sheet (58 mm Cube + Wrist Benchmark Tag)",
        ha="left",
        va="top",
        fontsize=10.5,
        fontweight="bold",
        color="#111111",
    )
    ax.text(
        14.0,
        280.8,
        "PRINT AT 100% ACTUAL SIZE (NO FIT-TO-PAGE) ON MATTE ADHESIVE PAPER (NO GLOSS LAMINATION!)",
        ha="left",
        va="top",
        fontsize=7.6,
        fontweight="bold",
        color="#B00020",
    )
    _draw_ruler(ax, x0_mm=14.0, y0_mm=269.0, length_mm=100.0)

    # Section 1: 6 Cube Face Stickers (51.0 x 51.0 mm each, 3 cols x 2 rows)
    ax.text(
        14.0,
        262.0,
        f"1. Cube Face Stickers (6 x {FACE_STICKER_MM:.0f}x{FACE_STICKER_MM:.0f} mm) — DICT_4X4_50 IDs 0-23 "
        f"(Tag = {CUBE_TAG_SIZE_MM:.1f} mm black outer, Cross Offset = {CUBE_TAG_OFFSET_MM:.1f} mm)",
        ha="left",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color="#222222",
    )

    gap_x = 12.0
    gap_y = 14.0
    grid_w = 3 * FACE_STICKER_MM + 2 * gap_x  # 177 mm -> centered at x_start = 16.5 mm
    x_start = (A4_W_MM - grid_w) / 2.0
    row_top_y = [206.0, 206.0 - FACE_STICKER_MM - gap_y]  # bottom-left y of row 0 & row 1

    for idx, face in enumerate(CUBE_FACES):
        row, col = divmod(idx, 3)
        fx = x_start + col * (FACE_STICKER_MM + gap_x)
        fy = row_top_y[row]
        fcx = fx + FACE_STICKER_MM / 2.0
        fcy = fy + FACE_STICKER_MM / 2.0

        # Outer 51.0 x 51.0 mm cut outline (light grey dashed so it never confuses ArUco detector)
        ax.add_patch(
            Rectangle(
                (fx, fy),
                FACE_STICKER_MM,
                FACE_STICKER_MM,
                facecolor="#FFFFFF",
                edgecolor="#888888",
                linewidth=0.6,
                linestyle="--",
                zorder=2,
            )
        )

        # Draw 4 x DICT_4X4_50 markers in exact cross layout
        for tag_id, (cu_mm, cv_mm) in zip(face["ids"], CROSS_OFFSETS_MM):
            grid = _marker_grid(cv2.aruco.DICT_4X4_50, tag_id, 6)
            _draw_vector_marker(ax, grid, fcx + cu_mm, fcy + cv_mm, CUBE_TAG_SIZE_MM)

        # Subtle center orientation marker (well inside 19.5 x 19.5 mm center clear zone, >= 4 mm from tags)
        ax.annotate(
            "",
            xy=(fcx, fcy + 5.6),
            xytext=(fcx, fcy + 2.2),
            arrowprops=dict(arrowstyle="->", color="#B8B8B8", lw=0.9),
            zorder=3,
        )
        ax.text(
            fcx,
            fcy - 0.5,
            f"{face['name']} ({face['axis_label']})",
            ha="center",
            va="center",
            fontsize=5.8,
            fontweight="bold",
            color="#A0A0A0",
            zorder=3,
        )
        ax.text(
            fcx,
            fcy - 3.6,
            f"UP -> {face['up_hint']}",
            ha="center",
            va="center",
            fontsize=4.6,
            color="#B0B0B0",
            zorder=3,
        )
        # External caption outside cut line
        ax.text(
            fcx,
            fy - 2.2,
            f"{face['name']} ({face['axis_label']}) | IDs {face['ids'][0]}-{face['ids'][3]} | UP->{face['up_hint']}",
            ha="center",
            va="top",
            fontsize=6.0,
            color="#333333",
        )

    # Divider line
    ax.plot([14.0, A4_W_MM - 14.0], [129.0, 129.0], color="#CCCCCC", linewidth=0.7, linestyle=":")

    # Section 2: Wrist / Stand World Reference Tags (tag36h11 ID=0) + Assembly Net
    ax.text(
        14.0,
        122.0,
        "2. Stand / Wrist World Reference Tag — AprilTag tag36h11 (ID = 0)  [Stick ONLY ONE on flat desktop stand]",
        ha="left",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color="#222222",
    )

    april_grid = _marker_grid(cv2.aruco.DICT_APRILTAG_36h11, 0, 8)

    # 2A: Primary 50.0 mm wrist tag (64 x 64 mm white cut box)
    p_x, p_y = 16.0, 50.0
    p_cx, p_cy = p_x + WRIST_CUT_PRIMARY_MM / 2.0, p_y + WRIST_CUT_PRIMARY_MM / 2.0
    ax.add_patch(
        Rectangle(
            (p_x, p_y),
            WRIST_CUT_PRIMARY_MM,
            WRIST_CUT_PRIMARY_MM,
            facecolor="#FFFFFF",
            edgecolor="#888888",
            linewidth=0.6,
            linestyle="--",
            zorder=2,
        )
    )
    _draw_vector_marker(ax, april_grid, p_cx, p_cy, WRIST_TAG_PRIMARY_MM)
    ax.text(
        p_cx,
        p_y - 2.5,
        f"PRIMARY: tag36h11 ID=0\nBlack Square = {WRIST_TAG_PRIMARY_MM:.1f} mm\n(Cut Box = {WRIST_CUT_PRIMARY_MM:.0f}x{WRIST_CUT_PRIMARY_MM:.0f} mm)",
        ha="center",
        va="top",
        fontsize=6.3,
        fontweight="bold",
        color="#111111",
    )

    # 2B: Compact Backup 40.0 mm wrist tag (52 x 52 mm white cut box)
    c_x, c_y = 89.0, 56.0
    c_cx, c_cy = c_x + WRIST_CUT_COMPACT_MM / 2.0, c_y + WRIST_CUT_COMPACT_MM / 2.0
    ax.add_patch(
        Rectangle(
            (c_x, c_y),
            WRIST_CUT_COMPACT_MM,
            WRIST_CUT_COMPACT_MM,
            facecolor="#FFFFFF",
            edgecolor="#888888",
            linewidth=0.6,
            linestyle="--",
            zorder=2,
        )
    )
    _draw_vector_marker(ax, april_grid, c_cx, c_cy, WRIST_TAG_COMPACT_MM)
    ax.text(
        c_cx,
        c_y - 2.5,
        f"COMPACT BACKUP: tag36h11 ID=0\nBlack Square = {WRIST_TAG_COMPACT_MM:.1f} mm\n(Use if stand flat pad < 64 mm)",
        ha="center",
        va="top",
        fontsize=6.0,
        color="#444444",
    )

    # 2C: Cube Net Diagram on bottom right
    _draw_cube_net(ax, x0_mm=147.0, y0_mm=60.0, cell_mm=13.5)

    # Footer notes
    ax.text(
        14.0,
        18.0,
        "Checklist after printing:\n"
        "  1) Measure top calibration ruler: must read 100.0 +/- 0.3 mm (and primary wrist black square = 50.0 +/- 0.2 mm).\n"
        "  2) Cut along dashed grey lines; stick each 51x51 mm square centered on its 52x52 mm flat cube face following the assembly net.\n"
        "  3) Companion 3D geometry table for M6 OpenCV aruco.Board is saved in cube_tags.json (zero manual coordinate entry needed).",
        ha="left",
        va="bottom",
        fontsize=6.3,
        color="#333333",
        linespacing=1.4,
    )

    # Save exact vector PDF, exact 600 DPI PNG, and quick preview PNG
    fig.savefig(pdf_path, format="pdf")
    fig.savefig(png_600_path, format="png", dpi=600)
    fig.savefig(png_prev_path, format="png", dpi=150)
    plt.close(fig)

    # Save cube_tags.json
    cube_meta = build_cube_tags_json()
    json_path.write_text(json.dumps(cube_meta, indent=2, ensure_ascii=False))

    return pdf_path, png_600_path, png_prev_path, json_path


def verify_generated_artifacts(png_600_path: Path, json_path: Path) -> None:
    """Run automated OpenCV detection, millimeter metrology, and virtual solvePnP verification."""
    img = cv2.imread(str(png_600_path), cv2.IMREAD_GRAYSCALE)
    assert img is not None, f"Failed to read {png_600_path}"
    h_px, w_px = img.shape
    px_per_mm_x = w_px / A4_W_MM
    px_per_mm_y = h_px / A4_H_MM
    px_per_mm = 0.5 * (px_per_mm_x + px_per_mm_y)
    print(f"\n=== 1. RASTER RESOLUTION CHECK ===")
    print(f"  600 DPI PNG: {w_px} x {h_px} px ({px_per_mm_x:.3f} x {px_per_mm_y:.3f} px/mm)")
    assert abs(px_per_mm_x - 600.0 / 25.4) < 0.05 and abs(px_per_mm_y - 600.0 / 25.4) < 0.05

    # 2. Verify all 24 DICT_4X4_50 cube tags
    print("\n=== 2. OPENCV DICT_4X4_50 DETECTION & METROLOGY CHECK ===")
    d4 = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    det4 = cv2.aruco.ArucoDetector(d4, params)
    corners4, ids4, _ = det4.detectMarkers(img)
    assert ids4 is not None, "No DICT_4X4_50 tags detected!"
    found_ids = sorted(int(i) for i in ids4.flatten())
    print(f"  Detected IDs ({len(found_ids)}/24): {found_ids}")
    assert found_ids == list(range(24)), f"Expected 0..23, got {found_ids}"

    centers_mm = {}
    edge_errs = []
    for c_arr, tid in zip(corners4, ids4.flatten()):
        pts = c_arr[0]  # (4, 2)
        edges_mm = [
            float(np.linalg.norm(pts[(k + 1) % 4] - pts[k])) / px_per_mm
            for k in range(4)
        ]
        edge_errs.extend([abs(e - CUBE_TAG_SIZE_MM) for e in edges_mm])
        centers_mm[int(tid)] = pts.mean(axis=0) / px_per_mm

    max_edge_err = max(edge_errs)
    spacing_errs = []
    for face in CUBE_FACES:
        i0, i1, i2, i3 = face["ids"]
        d_tb = float(np.linalg.norm(centers_mm[i0] - centers_mm[i2]))
        d_rl = float(np.linalg.norm(centers_mm[i1] - centers_mm[i3]))
        spacing_errs.extend([abs(d_tb - 2 * CUBE_TAG_OFFSET_MM), abs(d_rl - 2 * CUBE_TAG_OFFSET_MM)])
    max_spacing_err = max(spacing_errs)
    print(f"  Max tag edge error    : {max_edge_err:.4f} mm (target {CUBE_TAG_SIZE_MM:.2f} mm, gate < 0.15 mm)")
    print(f"  Max cross span error  : {max_spacing_err:.4f} mm (target {2*CUBE_TAG_OFFSET_MM:.2f} mm, gate < 0.15 mm)")
    assert max_edge_err < 0.15, f"Tag edge metrology error too large: {max_edge_err}"
    assert max_spacing_err < 0.15, f"Cross spacing error too large: {max_spacing_err}"

    # 3. Verify both AprilTag 36h11 ID=0 wrist tags
    print("\n=== 3. OPENCV APRILTAG_36h11 WRIST TAG DETECTION CHECK ===")
    da = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    deta = cv2.aruco.ArucoDetector(da, params)
    corners_a, ids_a, _ = deta.detectMarkers(img)
    assert ids_a is not None and len(ids_a) == 2, f"Expected 2 tag36h11 tags, got {ids_a}"
    assert all(int(i) == 0 for i in ids_a.flatten()), f"Expected all ID=0, got {ids_a.flatten()}"
    wrist_sizes = sorted(
        float(np.mean([np.linalg.norm(c[0][(k + 1) % 4] - c[0][k]) for k in range(4)])) / px_per_mm
        for c in corners_a
    )
    print(f"  Detected tag36h11 ID=0 measured sizes: {[round(s, 3) for s in wrist_sizes]} mm")
    assert abs(wrist_sizes[0] - WRIST_TAG_COMPACT_MM) < 0.15
    assert abs(wrist_sizes[1] - WRIST_TAG_PRIMARY_MM) < 0.15

    # 4. Synthetic virtual-camera multi-face cv2.solvePnP test on cube_tags.json
    print("\n=== 4. CUBE_TAGS.JSON VIRTUAL CAMERA SOLVEPNP CHECK ===")
    meta = json.loads(json_path.read_text())
    K = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    dist = np.zeros(5, dtype=np.float64)
    rvec_gt = np.array([0.45, -0.35, 0.60], dtype=np.float64)
    tvec_gt = np.array([0.02, -0.01, 0.42], dtype=np.float64)

    # Project TOP (0..3) and FRONT (20..23) tags and solvePnP back
    obj_pts = []
    for tid in [0, 1, 2, 3, 20, 21, 22, 23]:
        obj_pts.append(np.array(meta["tags"][str(tid)]["corners_3d_m"], dtype=np.float64))
    obj_pts_np = np.concatenate(obj_pts, axis=0)
    img_pts, _ = cv2.projectPoints(obj_pts_np, rvec_gt, tvec_gt, K, dist)
    ok, rvec_est, tvec_est = cv2.solvePnP(obj_pts_np, img_pts, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    assert ok, "solvePnP failed!"
    R_gt, _ = cv2.Rodrigues(rvec_gt)
    R_est, _ = cv2.Rodrigues(rvec_est)
    rot_err_deg = math.degrees(math.acos(np.clip((np.trace(R_gt.T @ R_est) - 1.0) / 2.0, -1.0, 1.0)))
    pos_err_mm = float(np.linalg.norm(tvec_est.reshape(3) - tvec_gt)) * 1000.0
    print(f"  Multi-face solvePnP recovery error: pos={pos_err_mm:.6f} mm, rot={rot_err_deg:.6f} deg")
    assert pos_err_mm < 0.01 and rot_err_deg < 0.01
    print("\nALL TAG STICKER & METROLOGY CHECKS PASSED!")


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate 1:1 A4 printable tag stickers + cube_tags.json.")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()

    pdf_path, png_600_path, png_prev_path, json_path = generate_sheet(args.out_dir)
    print(f"Generated:\n  PDF     : {pdf_path}\n  PNG 600 : {png_600_path}\n  Preview : {png_prev_path}\n  JSON    : {json_path}")
    verify_generated_artifacts(png_600_path, json_path)


if __name__ == "__main__":
    main()
