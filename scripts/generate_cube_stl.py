#!/usr/bin/env python3
"""Generate a CAD-grade, 100% watertight rounded-edge cube STL for 3D printing.

Default matches ADR-007 in MORLA/docs/XHAND_RIGHT_REORIENT_RL_MASTER.md:
  - Edge length: 58.0 mm (flat face = 52.0 x 52.0 mm, fits 4 x 13.5 mm ArUco tags cleanly)
  - Edge/corner fillet radius: 3.0 mm (exact Minkowski sum of inner box + sphere)
  - Target printed mass: 60 g (achieved in slicer via 3 walls + ~11% Gyroid infill in PLA)

Usage:
  /opt/anaconda3/bin/python3 scripts/generate_cube_stl.py
  /opt/anaconda3/bin/python3 scripts/generate_cube_stl.py --edge-mm 58 --fillet-mm 3.0
"""
from __future__ import annotations

import argparse
import math
import struct
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = REPO_ROOT / "assets" / "objects" / "cube" / "xhand_cube_58mm_r3.stl"


def _axis_samples(half_edge: float, fillet: float, n_fillet: int = 10, n_flat: int = 8) -> np.ndarray:
    """1D coordinates on [-half_edge, +half_edge] dense in fillet zones and exact at +/-a."""
    a = half_edge - fillet
    if a <= 0.0:
        raise ValueError(f"fillet ({fillet}) must be < half_edge ({half_edge})")
    left = np.linspace(-half_edge, -a, n_fillet + 1)[:-1]
    mid = np.linspace(-a, a, n_flat + 1)
    right = np.linspace(a, half_edge, n_fillet + 1)[1:]
    return np.concatenate([left, mid, right])


def build_rounded_cube_mesh(
    edge_mm: float = 58.0,
    fillet_mm: float = 3.0,
    n_fillet: int = 10,
    n_flat: int = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (vertices_mm [V,3], faces [F,3]) of a watertight rounded cube centered at origin.

    Constructed as the exact Minkowski sum of [-a, a]^3 and a sphere of radius ``fillet_mm``,
    mapped bijectively from a topologically shared boundary grid of [-B, B]^3 so every shared
    edge and corner has a single unified vertex and consistent outward winding.
    """
    B = edge_mm / 2.0
    r = fillet_mm
    a = B - r
    coords = _axis_samples(B, r, n_fillet=n_fillet, n_flat=n_flat)
    M = len(coords) - 1  # grid indices 0..M

    # Map every boundary grid index (ix, iy, iz) -> unique vertex ID
    vert_map: dict[tuple[int, int, int], int] = {}
    verts_list: list[np.ndarray] = []

    def get_vid(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        vid = vert_map.get(key)
        if vid is not None:
            return vid
        p = np.array([coords[ix], coords[iy], coords[iz]], dtype=np.float64)
        q = np.clip(p, -a, a)
        d = p - q
        norm = float(np.linalg.norm(d))
        if norm > 1e-12:
            v = q + (r / norm) * d
        else:
            v = p
        vid = len(verts_list)
        vert_map[key] = vid
        verts_list.append(v)
        return vid

    faces: list[tuple[int, int, int]] = []

    def add_quad(v00: int, v10: int, v11: int, v01: int, flip: bool) -> None:
        if not flip:
            faces.append((v00, v10, v11))
            faces.append((v00, v11, v01))
        else:
            faces.append((v00, v11, v10))
            faces.append((v00, v01, v11))

    # 6 cube faces with outward-pointing right-hand winding:
    # +X (ix=M): (iy, iz) -> +Y x +Z = +X (flip=False)
    # -X (ix=0): (iy, iz) -> flip=True
    for ix, flip in ((M, False), (0, True)):
        for iy in range(M):
            for iz in range(M):
                add_quad(
                    get_vid(ix, iy, iz),
                    get_vid(ix, iy + 1, iz),
                    get_vid(ix, iy + 1, iz + 1),
                    get_vid(ix, iy, iz + 1),
                    flip,
                )

    # +Y (iy=M): (iz, ix) -> +Z x +X = +Y (flip=False)
    # -Y (iy=0): (iz, ix) -> flip=True
    for iy, flip in ((M, False), (0, True)):
        for iz in range(M):
            for ix in range(M):
                add_quad(
                    get_vid(ix, iy, iz),
                    get_vid(ix, iy, iz + 1),
                    get_vid(ix + 1, iy, iz + 1),
                    get_vid(ix + 1, iy, iz),
                    flip,
                )

    # +Z (iz=M): (ix, iy) -> +X x +Y = +Z (flip=False)
    # -Z (iz=0): (ix, iy) -> flip=True
    for iz, flip in ((M, False), (0, True)):
        for ix in range(M):
            for iy in range(M):
                add_quad(
                    get_vid(ix, iy, iz),
                    get_vid(ix + 1, iy, iz),
                    get_vid(ix + 1, iy + 1, iz),
                    get_vid(ix, iy + 1, iz),
                    flip,
                )

    verts = np.asarray(verts_list, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int32)
    return verts, tris


def verify_watertight(verts: np.ndarray, tris: np.ndarray) -> dict[str, float]:
    """Verify manifoldness, outward winding, exact volume, surface area, and AABB."""
    # Check directed half-edges: every edge (u,v) must appear once, with matching (v,u)
    directed = set()
    undirected = set()
    for a, b, c in tris:
        for u, v in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            assert (u, v) not in directed, f"Duplicate half-edge {(u, v)} (non-manifold / bad winding)!"
            directed.add((u, v))
            undirected.add((min(u, v), max(u, v)))
    unmatched = [e for e in directed if (e[1], e[0]) not in directed]
    assert len(unmatched) == 0, f"Open boundary edges found: {len(unmatched)}"

    V = len(verts)
    E = len(undirected)
    F = len(tris)
    euler = V - E + F
    assert euler == 2, f"Expected Euler characteristic 2 (closed genus-0), got {euler}"

    # Signed volume & surface area
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    area_mm2 = 0.5 * float(np.linalg.norm(cross, axis=1).sum())
    vol_mm3 = float(np.einsum("ij,ij->i", v0, np.cross(v1, v2)).sum()) / 6.0
    assert vol_mm3 > 0.0, f"Inverted normals! Signed volume = {vol_mm3}"

    extents = verts.max(axis=0) - verts.min(axis=0)
    return {
        "vertices": V,
        "edges": E,
        "faces": F,
        "euler": euler,
        "extents_x_mm": float(extents[0]),
        "extents_y_mm": float(extents[1]),
        "extents_z_mm": float(extents[2]),
        "surface_area_cm2": area_mm2 / 100.0,
        "volume_cm3": vol_mm3 / 1000.0,
    }


def write_binary_stl(path: Path, verts: np.ndarray, tris: np.ndarray, header_text: str) -> None:
    """Write standard binary STL (in millimeters, compatible with all 3D slicers)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b"\x00")
    v0 = verts[tris[:, 0]]
    v1 = verts[tris[:, 1]]
    v2 = verts[tris[:, 2]]
    normals = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, np.maximum(norms, 1e-12))

    # Build structured binary buffer cleanly
    dtype = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("v0", "<f4", (3,)),
            ("v1", "<f4", (3,)),
            ("v2", "<f4", (3,)),
            ("attr", "<u2"),
        ]
    )
    buf = np.zeros(len(tris), dtype=dtype)
    buf["normal"] = normals.astype(np.float32)
    buf["v0"] = v0.astype(np.float32)
    buf["v1"] = v1.astype(np.float32)
    buf["v2"] = v2.astype(np.float32)
    buf["attr"] = 0

    with path.open("wb") as f:
        f.write(header)
        f.write(struct.pack("<I", len(tris)))
        f.write(buf.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate watertight rounded cube STL for XHand Reorient.")
    ap.add_argument("--edge-mm", type=float, default=58.0, help="Outer cube edge length in mm (default: 58.0)")
    ap.add_argument("--fillet-mm", type=float, default=3.0, help="Edge/corner fillet radius in mm (default: 3.0)")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="Output binary STL path")
    ap.add_argument("--n-fillet", type=int, default=10, help="Subdivisions per fillet arc")
    ap.add_argument("--n-flat", type=int, default=8, help="Subdivisions across flat face")
    args = ap.parse_args()

    verts, tris = build_rounded_cube_mesh(
        edge_mm=args.edge_mm,
        fillet_mm=args.fillet_mm,
        n_fillet=args.n_fillet,
        n_flat=args.n_flat,
    )
    stats = verify_watertight(verts, tris)

    # Shift Z up so bottom rests cleanly on z=0 build plate (convenient for slicers!)
    verts_plate = verts.copy()
    verts_plate[:, 2] += args.edge_mm / 2.0

    header = f"XHand Cube {args.edge_mm:.1f}mm R{args.fillet_mm:.1f}mm (units=mm, watertight)"
    write_binary_stl(args.out, verts_plate, tris, header)

    # Analytical reference volume of Minkowski sum(inner cube [-a,a]^3, sphere r)
    a = args.edge_mm / 2.0 - args.fillet_mm
    r = args.fillet_mm
    vol_exact_cm3 = (
        (2 * a) ** 3
        + 6.0 * (2 * a) ** 2 * r
        + 3.0 * math.pi * (2 * a) * r**2
        + (4.0 / 3.0) * math.pi * r**3
    ) / 1000.0

    # Estimate PLA mass (rho = 1.24 g/cm^3) for 3 walls (1.2 mm shell) + infill %
    rho_pla = 1.24
    shell_t_cm = 0.12  # ~3 perimeters x 0.4 mm nozzle (top/bottom ~1.0-1.2 mm)
    shell_vol_cm3 = stats["surface_area_cm2"] * shell_t_cm
    inner_vol_cm3 = max(0.0, stats["volume_cm3"] - shell_vol_cm3)

    print(f"Generated watertight binary STL: {args.out}")
    print(
        f"  Topology : V={stats['vertices']} E={stats['edges']} F={stats['faces']} "
        f"(Euler={stats['euler']}, PASS)"
    )
    print(
        f"  Extents  : {stats['extents_x_mm']:.3f} x {stats['extents_y_mm']:.3f} x "
        f"{stats['extents_z_mm']:.3f} mm (flat face = {args.edge_mm - 2*args.fillet_mm:.1f} mm)"
    )
    print(
        f"  Volume   : {stats['volume_cm3']:.2f} cm^3 (exact analytical = {vol_exact_cm3:.2f} cm^3) "
        f"| Surface area = {stats['surface_area_cm2']:.2f} cm^2"
    )
    print("\n  PLA (1.24 g/cm^3) mass estimate with 3 walls (1.2 mm) + 5 top/bottom layers (1.0 mm):")
    for infill in (8, 10, 12, 15, 20):
        mass_g = rho_pla * (shell_vol_cm3 + inner_vol_cm3 * (infill / 100.0))
        mark = "  <-- TARGET (60 g)" if 57.0 <= mass_g <= 63.0 else ""
        print(f"    Gyroid {infill:2d}% infill -> ~{mass_g:5.1f} g{mark}")


if __name__ == "__main__":
    main()
