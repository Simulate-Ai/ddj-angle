"""Render before/after comparison: plan views, centerline overlay, iso views."""
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

sys.path.insert(0, "/tmp/cadenv/lib/python3.11/site-packages")
sys.path.insert(0, "tools")
from verify_sweep import mesh_shape, scan  # noqa: E402


def plan_panel(ax, V, F, title):
    tris = V[F]
    tc = tris[:, :, [0, 2]]
    pc = PolyCollection(tc, array=tris[:, :, 1].mean(1), cmap="viridis",
                        edgecolors="none")
    ax.add_collection(pc)
    ax.set_xlim(-21, 21)
    ax.set_ylim(-21, 21)
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("X mm")
    ax.set_ylabel("Z mm")
    ax.grid(alpha=0.25)
    return pc


def iso_panel(ax, V, F, title):
    tris = V[F]
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    ln = np.linalg.norm(n, axis=1)
    ln[ln == 0] = 1
    n = n / ln[:, None]
    shd = np.clip(n @ np.array([0.3, 0.8, 0.5]), 0, 1)
    pc = Poly3DCollection(tris, facecolors=plt.cm.terrain(0.2 + 0.6 * shd),
                          edgecolors="none")
    ax.add_collection3d(pc)
    ax.set_xlim(-21, 21)
    ax.set_ylim(10, 26)
    ax.set_zlim(-21, 21)
    ax.set_box_aspect((42, 16, 42))
    ax.view_init(elev=22, azim=-60)
    ax.set_title(title, fontsize=11)


def main():
    orig = sys.argv[1] if len(sys.argv) > 1 else "Git-angle.stp"
    new = sys.argv[2] if len(sys.argv) > 2 else "Git-angle_sweep22_CCW.stp"
    out = sys.argv[3] if len(sys.argv) > 3 else "sweep_compare.png"

    Vo, Fo = mesh_shape(orig)
    Vn, Fn = mesh_shape(new)
    ro = scan(Vo, Fo)
    rn = scan(Vn, Fn)

    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(2, 2, 1)
    pc = plan_panel(ax, Vo, Fo, "(a) Original: backsweep 0° (radial arms)")
    plt.colorbar(pc, ax=ax, label="Y mm", fraction=0.046)
    ax = fig.add_subplot(2, 2, 2)
    pc = plan_panel(ax, Vn, Fn, "(b) Modified: chord sweep 22° (CCW rotor)")
    plt.colorbar(pc, ax=ax, label="Y mm", fraction=0.046)

    # centerline overlay + rotation arrow
    ax = fig.add_subplot(2, 2, 3)
    for rows, style, label in ((ro, "--", "original centerline"),
                               (rn, "-", "swept centerline")):
        for tag, color in (("a1", "tab:red"), ("a2", "tab:blue")):
            pts = [(r["r"] * np.cos(np.radians(r[tag][0])),
                    r["r"] * np.sin(np.radians(r[tag][0])))
                   for r in rows if r[tag]]
            pts = np.array(pts)
            ax.plot(pts[:, 0], pts[:, 1], style, color=color,
                    lw=2 if style == "-" else 1.4,
                    label=label if tag == "a1" else None)
    # plate hexagon hint + rotation arrow (CCW from top = clockwise on this
    # XZ plot because screen-up is -Z when viewed from +Y ... draw explicitly)
    th = np.linspace(0, 2 * np.pi, 200)
    ax.plot(12.59 * np.cos(th), 12.59 * np.sin(th), ":", color="gray", lw=1)
    # arrow: rotor turns phi-decreasing (material moves toward -phi)
    a0 = np.radians(60)
    aa = np.linspace(a0, a0 - np.radians(50), 40)
    ax.plot(17.5 * np.cos(aa), 17.5 * np.sin(aa), "-", color="green", lw=2)
    ax.annotate("", xy=(17.5 * np.cos(aa[-1]), 17.5 * np.sin(aa[-1])),
                xytext=(17.5 * np.cos(aa[-2]), 17.5 * np.sin(aa[-2])),
                arrowprops=dict(arrowstyle="-|>", color="green", lw=2))
    ax.text(13.5, 12.5, "rotation\n(CCW from top)", color="green", fontsize=9)
    ax.annotate("22°", xy=(16, -11), fontsize=14, color="darkred", weight="bold")
    ax.set_xlim(-21, 21)
    ax.set_ylim(-21, 21)
    ax.set_aspect("equal")
    ax.grid(alpha=0.25)
    ax.set_title("(c) Arm centerlines: original (dashed) vs swept (solid)",
                 fontsize=11)
    ax.set_xlabel("X mm")
    ax.set_ylabel("Z mm")
    ax.legend(loc="lower left", fontsize=9)

    ax = fig.add_subplot(2, 2, 4, projection="3d")
    iso_panel(ax, Vn, Fn, "(d) Modified, isometric")

    plt.tight_layout()
    plt.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
