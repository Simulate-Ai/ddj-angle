#!/usr/bin/env python3
"""
Back-sweep deformation for the knife2 blender blade (Git-angle.stp).

Applies a spanwise twist about the shaft (+Y) axis to the two blade arms only:

    phi' = phi + theta(r),   theta(r) = delta * smootherstep((r - R0) / (RT - R0))
    theta(r) = 0 for r <= R0 (hub plate and arm roots stay untouched)
    theta(r) = delta for r >= RT (full lag reached at the tip circle)

delta > 0 displaces the tips toward +phi.  For a rotor that turns
counter-clockwise viewed from above, material moves toward -phi, so delta > 0
= trailing tips = backsweep.

Method
------
1. Convert the whole B-rep to NURBS (BRepBuilderAPI_NurbsConvert) so every
   surface/curve is a Geom_BSpline* whose poles can be moved.
2. Classify faces/edges by *material* radius (triangulation / sampled curve),
   not by pole-hull radius: pole hulls of trimmed faces can extend past the
   material and would drag frozen geometry along.
3. Densify (knot insertion, geometry-preserving) so each pole only influences
   ~SPAN mm of surface.  Pointwise pole mapping is then consistent between an
   edge curve and the faces sharing it: points near r=R0 are influenced only
   by poles within SPAN of them, which stay frozen below R0.
4. Move poles point-wise with the twist map; move vertices with the same map.
5. ShapeFix + SameParameter, then validate: volume drift, BRepCheck, and a
   direct edge-curve vs face-surface gap measurement.
6. Write AP214 STEP (product name "knife2").

Usage:
    python tools/twist_blade.py <in.stp> <out.stp> <delta_deg> [--span mm]
"""

from __future__ import annotations

import argparse
import math
import os
import sys

from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepBuilderAPI import BRepBuilderAPI_NurbsConvert
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.Geom import Geom_BSplineCurve, Geom_BSplineSurface
from OCP.Interface import Interface_Static
from OCP.STEPControl import STEPControl_Reader, STEPControl_Writer, STEPControl_StepModelType
from OCP.ShapeFix import ShapeFix_Shape
from OCP.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_VERTEX
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS
from OCP.collections import Array1_double, Array1_int

# Configuration
R0 = 14.0            # frozen zone radius: theta = 0 for r <= R0  (plate max r = 12.59)
T_CLASS = 13.0       # face/edge enters the twist set if material radius > T_CLASS
DEFAULT_SPAN = 0.2   # knot-insertion spacing along a surface/curve [mm]


# ---------------------------------------------------------------------------
def read_step(path: str):
    from OCP.IFSelect import IFSelect_ReturnStatus
    r = STEPControl_Reader()
    status = r.ReadFile(path)
    try:
        done = int(status) == int(IFSelect_ReturnStatus.IFSelect_RetDone)
    except Exception:
        done = str(status).endswith("RetDone")
    if not done:
        raise RuntimeError(f"cannot read {path}: {status}")
    r.TransferRoots()
    return r.OneShape()


def face_list(shape):
    out, seen = [], []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face(exp.Current())
        if not any(f.IsSame(x) for x in seen):
            seen.append(f)
            out.append(f)
        exp.Next()
    return out


def edge_list(shape):
    out, seen = [], []
    exp = TopExp_Explorer(shape, TopAbs_EDGE)
    while exp.More():
        e = TopoDS.Edge(exp.Current())
        if not any(e.IsSame(x) for x in seen):
            seen.append(e)
            out.append(e)
        exp.Next()
    return out


def vertex_list(shape):
    out, seen = [], []
    exp = TopExp_Explorer(shape, TopAbs_VERTEX)
    while exp.More():
        v = TopoDS.Vertex(exp.Current())
        if not any(v.IsSame(x) for x in seen):
            seen.append(v)
            out.append(v)
        exp.Next()
    return out


def face_material_max_r(face) -> float:
    """Max radius (from the Y axis) of the triangulated face material."""
    loc = TopLoc_Location()
    tri = BRep_Tool.Triangulation_s(face, loc)
    if tri is None:
        return 0.0
    trsf = loc.Transformation()
    mx = 0.0
    for i in range(1, tri.NbNodes() + 1):
        p = tri.Node(i).Transformed(trsf)
        mx = max(mx, math.hypot(p.X(), p.Z()))
    return mx


def edge_sampled_max_r(edge) -> float:
    """Max radius of the edge curve over its parametric range (material)."""
    c = BRep_Tool.Curve_s(edge, 0.0, 0.0)
    if c is None:
        return 0.0
    f0, l0 = BRep_Tool.Range_s(edge)
    mx = 0.0
    n = 32
    for k in range(n + 1):
        p = c.Value(f0 + (l0 - f0) * k / n)
        mx = max(mx, math.hypot(p.X(), p.Z()))
    return mx


def compute_rt(shape) -> float:
    """Tip radius from triangulation nodes and vertices."""
    mx = 0.0
    for v in vertex_list(shape):
        p = BRep_Tool.Pnt_s(v)
        mx = max(mx, math.hypot(p.X(), p.Z()))
    for f in face_list(shape):
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is None:
            continue
        trsf = loc.Transformation()
        for i in range(1, tri.NbNodes() + 1):
            p = tri.Node(i).Transformed(trsf)
            mx = max(mx, math.hypot(p.X(), p.Z()))
    return mx


# ---------------------------------------------------------------------------
def _smootherstep(x: float) -> float:
    x = min(1.0, max(0.0, x))
    return x * x * x * (x * (x * 6.0 - 15.0) + 10.0)


class Twister:
    def __init__(self, delta_deg: float, r0: float, rt: float):
        self.delta = math.radians(delta_deg)
        self.r0 = r0
        self.rt = rt

    def theta(self, r: float) -> float:
        if r <= self.r0:
            return 0.0
        if r >= self.rt:
            return self.delta
        return self.delta * _smootherstep((r - self.r0) / (self.rt - self.r0))

    def map_pnt(self, p):
        x, y, z = p.X(), p.Y(), p.Z()
        r = math.hypot(x, z)
        th = self.theta(r)
        if th == 0.0:
            return p
        c, s = math.cos(th), math.sin(th)
        # phi' = phi + th  (x' = x cos - z sin, z' = x sin + z cos)
        return type(p)(x * c - z * s, y, x * s + z * c)


# ---------------------------------------------------------------------------
def _surf_key(s: Geom_BSplineSurface):
    poles = []
    for iu in range(1, s.NbUPoles() + 1):
        for iv in range(1, s.NbVPoles() + 1):
            p = s.Pole(iu, iv)
            poles.append((round(p.X(), 9), round(p.Y(), 9), round(p.Z(), 9)))
    return (
        s.UDegree(), s.VDegree(),
        tuple(round(s.UKnot(i), 12) for i in range(1, s.NbUKnots() + 1)),
        tuple(s.UMultiplicity(i) for i in range(1, s.NbUKnots() + 1)),
        tuple(round(s.VKnot(i), 12) for i in range(1, s.NbVKnots() + 1)),
        tuple(s.VMultiplicity(i) for i in range(1, s.NbVKnots() + 1)),
        tuple(poles),
    )


def _curve_key(c: Geom_BSplineCurve):
    poles = []
    for i in range(1, c.NbPoles() + 1):
        p = c.Pole(i)
        poles.append((round(p.X(), 9), round(p.Y(), 9), round(p.Z(), 9)))
    return (
        c.Degree(),
        tuple(round(c.Knot(i), 12) for i in range(1, c.NbKnots() + 1)),
        tuple(c.Multiplicity(i) for i in range(1, c.NbKnots() + 1)),
        tuple(poles),
    )


def _to_array(values) -> Array1_double:
    a = Array1_double(1, len(values))
    for i, v in enumerate(values, start=1):
        a.SetValue(i, v)
    return a


def _to_int_array(values) -> Array1_int:
    a = Array1_int(1, len(values))
    for i, v in enumerate(values, start=1):
        a.SetValue(i, v)
    return a


def densify_surface(s: Geom_BSplineSurface, span_mm: float) -> None:
    """Insert knots so adjacent poles are ~span_mm apart (geometry unchanged)."""
    du = dv = 1.0
    if s.NbUPoles() > 1:
        p0, p1 = s.Pole(1, 1), s.Pole(s.NbUPoles(), 1)
        du = math.hypot(p1.X() - p0.X(), p1.Z() - p0.Z()) / (
            s.UKnot(s.NbUKnots()) - s.UKnot(1)
        )
    if s.NbVPoles() > 1:
        p0, p1 = s.Pole(1, 1), s.Pole(1, s.NbVPoles())
        dv = math.hypot(p1.X() - p0.X(), p1.Z() - p0.Z()) / (
            s.VKnot(s.NbVKnots()) - s.VKnot(1)
        )
    du = max(du, 1e-6)
    dv = max(dv, 1e-6)
    u1, u2 = s.UKnot(1), s.UKnot(s.NbUKnots())
    v1, v2 = s.VKnot(1), s.VKnot(s.NbVKnots())
    step_u = span_mm / du
    step_v = span_mm / dv
    n_u = max(2, int((u2 - u1) / step_u))
    n_v = max(2, int((v2 - v1) / step_v))
    ku = [u1 + (u2 - u1) * i / n_u for i in range(1, n_u)]
    kv = [v1 + (v2 - v1) * i / n_v for i in range(1, n_v)]
    if ku:
        s.InsertUKnots(_to_array(ku), _to_int_array([1] * len(ku)), 1e-9, True)
    if kv:
        s.InsertVKnots(_to_array(kv), _to_int_array([1] * len(kv)), 1e-9, True)


def densify_curve(c: Geom_BSplineCurve, span_mm: float) -> None:
    f0, l0 = c.FirstParameter(), c.LastParameter()
    # control-polygon length approximates curve length well enough for spacing
    length = 0.0
    prev = c.Pole(1)
    for i in range(2, c.NbPoles() + 1):
        length += c.Pole(i).Distance(prev)
        prev = c.Pole(i)
    mm_per_par = max(length / max(l0 - f0, 1e-12), 1e-9)
    step = span_mm / mm_per_par
    n = max(2, int((l0 - f0) / step))
    knots = [f0 + (l0 - f0) * i / n for i in range(1, n)]
    if knots:
        c.InsertKnots(_to_array(knots), _to_int_array([1] * len(knots)), 1e-9, True)


def twist_surface(s: Geom_BSplineSurface, map_pnt) -> None:
    for iu in range(1, s.NbUPoles() + 1):
        for iv in range(1, s.NbVPoles() + 1):
            s.SetPole(iu, iv, map_pnt(s.Pole(iu, iv)))


def twist_curve(c: Geom_BSplineCurve, map_pnt) -> None:
    for i in range(1, c.NbPoles() + 1):
        c.SetPole(i, map_pnt(c.Pole(i)))


# ---------------------------------------------------------------------------
def edge_face_gaps(shape, sample: int = 12) -> float:
    """Max |curve3d(t) - surface(pcurve(t))| over every edge/face pair."""
    max_gap = 0.0
    for f in face_list(shape):
        srf = BRep_Tool.Surface_s(f)
        exp = TopExp_Explorer(f, TopAbs_EDGE)
        while exp.More():
            e = TopoDS.Edge(exp.Current())
            exp.Next()
            try:
                pc = BRep_Tool.CurveOnSurface_s(e, f, 0.0, 0.0)
            except Exception:
                pc = None
            if pc is None:
                continue
            c3 = BRep_Tool.Curve_s(e, 0.0, 0.0)
            if c3 is None:
                continue
            f0, l0 = BRep_Tool.Range_s(e)
            for k in range(sample + 1):
                t = f0 + (l0 - f0) * k / sample
                uv = pc.Value(t)
                pa = srf.Value(uv.X(), uv.Y())
                pb = c3.Value(t)
                g = pa.Distance(pb)
                if g > max_gap:
                    max_gap = g
    return max_gap


def volume_of(shape) -> float:
    props = GProp_GProps()
    try:
        BRepGProp.VolumeProperties_s(shape, props, 1e-7)
    except Exception:
        BRepGProp.VolumeProperties_s(shape, props)
    return props.Mass()


def report_brepcheck(shape) -> None:
    """Print failing sub-shapes and their check statuses."""
    from OCP.TopAbs import TopAbs_SHELL, TopAbs_WIRE, TopAbs_COMPOUND
    analyzer = BRepCheck_Analyzer(shape)
    if analyzer.IsValid():
        print("    (all valid)")
        return
    kinds = (
        (TopAbs_SHELL, TopoDS.Shell, "SHELL"),
        (TopAbs_WIRE, TopoDS.Wire, "WIRE"),
        (TopAbs_FACE, TopoDS.Face, "FACE"),
        (TopAbs_EDGE, TopoDS.Edge, "EDGE"),
        (TopAbs_VERTEX, TopoDS.Vertex, "VERTEX"),
    )
    n_bad = 0
    for kind, cast, name in kinds:
        for sub in _explore_unique(shape, kind, cast):
            try:
                if analyzer.IsValid(sub):
                    continue
            except Exception:
                pass
            try:
                res = analyzer.Result(sub)
                sts = [str(s) for s in res.Status()]
            except Exception as ex:
                sts = [f"<Result failed: {ex}>"]
            bad = [s for s in sts if "NoError" not in s]
            n_bad += 1
            if n_bad <= 30:
                print(f"    {name}: invalid, statuses={bad or sts}")
    print(f"    total invalid sub-shapes: {n_bad}")


def _explore_unique(shape, kind, cast):
    out, seen = [], []
    exp = TopExp_Explorer(shape, kind)
    while exp.More():
        s = cast(exp.Current())
        if not any(s.IsSame(x) for x in seen):
            seen.append(s)
            out.append(s)
        exp.Next()
    return out


# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("inp")
    ap.add_argument("out")
    ap.add_argument("delta", type=float,
                    help="tip lag angle in degrees (>0 = backsweep for CCW-from-top rotation)")
    ap.add_argument("--span", type=float, default=DEFAULT_SPAN)
    args = ap.parse_args()

    print(f"[1] read {args.inp}", flush=True)
    occ = read_step(args.inp)
    v0 = volume_of(occ)
    print(f"    volume = {v0:.6f} mm^3", flush=True)

    print("[2] NURBS-convert", flush=True)
    occ = BRepBuilderAPI_NurbsConvert(occ, False).Shape()

    print("[3] mesh for material classification", flush=True)
    BRepMesh_IncrementalMesh(occ, 0.1, False, 0.3, True)

    rt = compute_rt(occ)
    print(f"    RT (tip radius) = {rt:.4f} mm, R0 = {R0} mm, "
          f"delta = {args.delta} deg, span = {args.span} mm", flush=True)

    twist_faces = [f for f in face_list(occ) if face_material_max_r(f) > T_CLASS]
    twist_edges = [e for e in edge_list(occ) if edge_sampled_max_r(e) > T_CLASS]
    print(f"    twist set: {len(twist_faces)} faces, {len(twist_edges)} edges", flush=True)

    print("[4] collect unique surfaces/curves (keys taken BEFORE densify)", flush=True)
    surfs, seen = [], set()
    for f in twist_faces:
        s = BRep_Tool.Surface_s(f)
        if isinstance(s, Geom_BSplineSurface):
            k = _surf_key(s)
            if k not in seen:
                seen.add(k)
                surfs.append(s)
        else:
            print(f"    WARN: twist face surface is {type(s).__name__}, not bspline")
    curves, seen_c = [], set()
    n_non_bspline = 0
    for e in twist_edges:
        c = BRep_Tool.Curve_s(e, 0.0, 0.0)
        if isinstance(c, Geom_BSplineCurve):
            k = _curve_key(c)
            if k not in seen_c:
                seen_c.add(k)
                curves.append(c)
        else:
            n_non_bspline += 1
    if n_non_bspline:
        print(f"    WARN: {n_non_bspline} twist edges have non-bspline curves")
    print(f"    {len(surfs)} unique surfaces, {len(curves)} unique curves", flush=True)

    print(f"[5] densify to ~{args.span} mm control spacing", flush=True)
    for s in surfs:
        densify_surface(s, args.span)
    for c in curves:
        densify_curve(c, args.span)

    print("[6] twist poles + vertices", flush=True)
    tw = Twister(args.delta, R0, rt)
    for s in surfs:
        twist_surface(s, tw.map_pnt)
    for c in curves:
        twist_curve(c, tw.map_pnt)
    builder = BRep_Builder()
    n_v = 0
    for v in vertex_list(occ):
        p = BRep_Tool.Pnt_s(v)
        np_ = tw.map_pnt(p)
        if np_ is not p:
            builder.UpdateVertex(v, np_, BRep_Tool.Tolerance_s(v))
            n_v += 1
    print(f"    moved {n_v} vertices", flush=True)

    print("[7] ShapeFix + SameParameter", flush=True)
    fixer = ShapeFix_Shape(occ)
    fixer.SetPrecision(1e-5)
    fixer.SetMaxTolerance(5e-3)
    fixer.Perform()
    occ = fixer.Shape()
    try:
        from OCP.BRepLib import BRepLib
        BRepLib.SameParameter_s(occ, 1e-4, True)
        print("    SameParameter(shape, forced) done")
    except Exception as exc:
        print(f"    SameParameter skipped: {exc}")
    try:
        from OCP.BRepLib import BRepLib
        BRepLib.UpdateTolerances_s(occ, True)
        print("    UpdateTolerances done")
    except Exception as exc:
        print(f"    UpdateTolerances skipped: {exc}")

    print("[8] in-memory checks", flush=True)
    v1 = volume_of(occ)
    dv = abs(v1 - v0) / v0 * 100.0
    print(f"    volume = {v1:.6f} mm^3   drift = {dv:.6f} %", flush=True)
    analyzer = BRepCheck_Analyzer(occ)
    print(f"    BRepCheck valid = {analyzer.IsValid()}", flush=True)
    if not analyzer.IsValid():
        report_brepcheck(occ)
    gap = edge_face_gaps(occ)
    print(f"    max edge/surface gap = {gap:.6f} mm", flush=True)

    print(f"[9] write {args.out} (AP214, product knife2)", flush=True)
    Interface_Static.SetCVal_s("write.step.schema", "AP214IS")
    Interface_Static.SetCVal_s("write.step.product.name", "knife2")
    w = STEPControl_Writer()
    w.Transfer(occ, STEPControl_StepModelType.STEPControl_AsIs)
    status = w.Write(args.out)
    size = os.path.getsize(args.out)
    print(f"    status={status} size={size / 1e6:.2f} MB")

    print("[10] re-read written file and validate", flush=True)
    back = read_step(args.out)
    v2 = volume_of(back)
    dv2 = abs(v2 - v0) / v0 * 100.0
    ok_vol = dv2 < 0.05
    print(f"    volume = {v2:.6f} mm^3   drift vs original = {dv2:.6f} %   "
          f"{'OK' if ok_vol else 'FAIL'}", flush=True)
    ok_brep = BRepCheck_Analyzer(back).IsValid()
    print(f"    BRepCheck valid = {ok_brep}   {'OK' if ok_brep else 'FAIL'}", flush=True)
    gap2 = edge_face_gaps(back)
    ok_gap = gap2 < 5e-3
    print(f"    max edge/surface gap = {gap2:.6f} mm   {'OK' if ok_gap else 'FAIL'}",
          flush=True)
    if not (ok_vol and ok_brep and ok_gap):
        print("RE-READ VALIDATION FAILED - removing output")
        try:
            os.remove(args.out)
        except OSError:
            pass
        return 1
    print("ALL CHECKS PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
