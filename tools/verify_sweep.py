"""Verify the back-swept model: phi_c(r), chord(r), Y(r) vs original, sweep angle."""
import math
import sys

import numpy as np

sys.path.insert(0, "/tmp/cadenv/lib/python3.11/site-packages")

from OCP.BRep import BRep_Tool
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS


def mesh_shape(path, defl=0.05):
    r = STEPControl_Reader()
    r.ReadFile(path)
    r.TransferRoots()
    shape = r.OneShape()
    BRepMesh_IncrementalMesh(shape, defl, False, 0.2, True)
    verts, tris = [], []
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        f = TopoDS.Face(exp.Current())
        exp.Next()
        loc = TopLoc_Location()
        tri = BRep_Tool.Triangulation_s(f, loc)
        if tri is None:
            continue
        trsf = loc.Transformation()
        base = len(verts)
        for i in range(1, tri.NbNodes() + 1):
            p = tri.Node(i).Transformed(trsf)
            verts.append((p.X(), p.Y(), p.Z()))
        rev = f.Orientation() == TopAbs_REVERSED
        for i in range(1, tri.NbTriangles() + 1):
            t = tri.Triangle(i)
            a, b, c = t.Get()
            if rev:
                a, c = c, a
            tris.append((base + a - 1, base + b - 1, base + c - 1))
    return np.array(verts), np.array(tris)


def scan(V, F):
    tris = V[F]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    keep = np.abs(n[:, 1]) > 1e-9
    T = tris[keep]
    A = T[:, 0][:, [0, 2]]
    B = T[:, 1][:, [0, 2]]
    C = T[:, 2][:, [0, 2]]

    def sample_y(x, z):
        v0 = B - A
        v1 = C - A
        v2 = np.array([x, z]) - A
        den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
        ok = np.abs(den) > 1e-12
        a = np.where(ok, (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / np.where(ok, den, 1), -1)
        b = np.where(ok, (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / np.where(ok, den, 1), -1)
        m = ok & (a >= -1e-9) & (b >= -1e-9) & (a + b <= 1 + 1e-9)
        if not m.any():
            return None
        return T[m, 0, 1] + a[m] * (T[m, 1, 1] - T[m, 0, 1]) + b[m] * (T[m, 2, 1] - T[m, 0, 1])

    rows = []
    for r in np.arange(10.0, 23.01, 1.0):
        row = {"r": r}
        for tag, sector in (("a1", -45), ("a2", 135)):
            phis = np.arange(sector - 40, sector + 40.1, 0.5)
            inside = []
            for phi in phis:
                x = r * np.cos(np.radians(phi))
                z = r * np.sin(np.radians(phi))
                ys = sample_y(x, z)
                if ys is not None and len(ys) > 0:
                    inside.append((phi, ys.max()))
            if inside:
                p0, p1 = inside[0][0], inside[-1][0]
                row[tag] = ((p0 + p1) / 2, (p1 - p0) * np.pi / 180 * r,
                            max(i[1] for i in inside))
            else:
                row[tag] = None
        rows.append(row)
    return rows


def show(name, rows):
    print(f"=== {name} ===")
    print("  r    arm1: phi_c  chord   ytop | arm2: phi_c  chord   ytop")
    for row in rows:
        line = f"{row['r']:4.1f}"
        for tag in ("a1", "a2"):
            v = row[tag]
            if v:
                line += f" | {v[0]:8.2f} {v[1]:6.2f} {v[2]:6.3f}"
            else:
                line += " |      ---"
        print(line)


def main():
    orig = sys.argv[1] if len(sys.argv) > 1 else "Git-angle.stp"
    new = sys.argv[2] if len(sys.argv) > 2 else "Git-angle_sweep22_CCW.stp"

    Vo, Fo = mesh_shape(orig)
    Vn, Fn = mesh_shape(new)
    ro = scan(Vo, Fo)
    rn = scan(Vn, Fn)
    show(f"ORIGINAL {orig}", ro)
    show(f"MODIFIED {new}", rn)

    # sweep angle from arm1 root (r=12.6 assumed root on plate edge) to tip
    print("\n=== deltas (new - original) ===")
    for ro_, rn_ in zip(ro, rn):
        if ro_["a1"] and rn_["a1"]:
            dphi = rn_["a1"][0] - ro_["a1"][0]
            dch = rn_["a1"][1] - ro_["a1"][1]
            dy = rn_["a1"][2] - ro_["a1"][2]
            print(f"r={ro_['r']:4.1f}  dphi={dphi:7.3f} deg  dchord={dch:+.3f} mm  dytop={dy:+.4f} mm")

    # chord sweep angle arm1: root at r=12.6 (plate edge), tip = last row with data
    root_r, root_phi = 12.6, -45.0
    tip = [r for r in rn if r["a1"]][-1]
    tip_r, tip_phi = tip["r"], tip["a1"][0]
    dphi = math.radians(tip_phi - root_phi)
    num = tip_r * math.sin(dphi)
    den = tip_r * math.cos(dphi) - root_r
    lam = math.degrees(math.atan2(num, den))
    print(f"\narm1 chord sweep angle: root(r={root_r}, phi={root_phi}) -> "
          f"tip(r={tip_r:.2f}, phi={tip_phi:.2f}) = {lam:.2f} deg")
    root2, tip2 = 135.0, [r for r in rn if r["a2"]][-1]
    dphi2 = math.radians(tip2["a2"][0] - root2)
    lam2 = math.degrees(math.atan2(tip2["r"] * math.sin(dphi2),
                                   tip2["r"] * math.cos(dphi2) - root_r))
    print(f"arm2 chord sweep angle: {lam2:.2f} deg")

    # bounding box comparison
    for name, V in (("original", Vo), ("modified", Vn)):
        print(f"{name} bbox: X[{V[:,0].min():.3f},{V[:,0].max():.3f}] "
              f"Y[{V[:,1].min():.3f},{V[:,1].max():.3f}] "
              f"Z[{V[:,2].min():.3f},{V[:,2].max():.3f}]  "
              f"maxr={np.hypot(V[:,0],V[:,2]).max():.4f}")


if __name__ == "__main__":
    main()
