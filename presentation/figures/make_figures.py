"""Create the figures for the slides (slides.typ).

Most figures are small 1D toy computations done right here with numpy (only numpy and matplotlib
needed):
    python figures/make_figures.py

The Chladni figures (chladni_gallery.png, chladni_single.png, plate_3d_and_sand.png) come from the
deal.II simulation of the free plate in Mauro Morini's repo MauroMorini/chladni-plate-simulation
(cpp/parameters/eigenmodes_free.prm, results in cpp/build/output/eigenmodes_free/). To regenerate
them, copy this folder to presentation/ in that repo and run from there:
    (cd ../cpp/build && ./chladni ../parameters/eigenmodes_free.prm)
    uv run --project ../python python figures/make_figures.py --chladni

Colour code of the whole talk: everything about TIME (speed, acceleration, d/dt) is red, everything
about SPACE (slope, curvature, d/dx) is blue. First derivatives use the light shade.
"""

import dataclasses
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import blended_transform_factory

HERE = Path(__file__).parent
SIMULATION = HERE.parent.parent / "cpp" / "build" / "output"

# Colors, matching slides.typ
DARK = "#2D373C"
MINT = "#A5D7D2"
RED = "#D20537"  # time
RED_LIGHT = "#E8708A"  # first derivative in time (speed)
BLUE = "#1F6F8B"  # space
BLUE_LIGHT = "#5FA3BC"  # first derivative in space (slope)
GREEN = "#3A9A8F"  # displacement up in colour maps (red and blue are taken)
PURPLE = "#7B4FA0"  # second space direction (north) in the map
GRAY = "#9AA5AA"

plt.rcParams.update(
    {
        "font.family": "Inter",
        "font.size": 13,
        "mathtext.fontset": "cm",
        "axes.edgecolor": DARK,
        "axes.labelcolor": DARK,
        "xtick.color": DARK,
        "ytick.color": DARK,
        "text.color": DARK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.5,
        "savefig.transparent": True,
    }
)


def axis_arrows(fig):
    """Arrow heads at the ends of the visible left and bottom spines (not on maps, images or 3D axes)."""
    for ax in fig.axes:
        if not ax.axison or ax.images or hasattr(ax, "zaxis"):
            continue
        style = dict(color=DARK, markersize=9, clip_on=False, zorder=5)
        if ax.spines["bottom"].get_visible():
            ax.plot(1, 0, ">", transform=blended_transform_factory(ax.transAxes, ax.spines["bottom"].get_spine_transform()), **style)
        if ax.spines["left"].get_visible():
            ax.plot(0, 1, "^", transform=blended_transform_factory(ax.spines["left"].get_spine_transform(), ax.transAxes), **style)


def save(fig, name):
    axis_arrows(fig)
    fig.savefig(HERE / name, bbox_inches="tight")
    plt.close(fig)
    print(f"saved figures/{name}")


def bare_axes(ax):
    """Axes without ticks, only the two arrows-like spines."""
    ax.set_xticks([])
    ax.set_yticks([])


# ---------------------------------------------------------------------------------------------
# Part 1: derivatives and the wave equation
# ---------------------------------------------------------------------------------------------


def echolocation():
    """Bat (photo) sends out sound waves; the echo comes back from an insect."""
    from matplotlib.patches import Arc, Ellipse

    photo = plt.imread(HERE.parent / "images" / "bat.jpg")
    fig, ax = plt.subplots(figsize=(6, 3.6))
    fig.patch.set_facecolor("black")
    ax.set_facecolor("black")
    ax.imshow(photo[120:560, 0:560], extent=(0, 4.2, 0, 3.3), zorder=1)
    mouth = np.array([2.2, 1.55])  # head of the bat in the photo
    moth = np.array([8.6, 2.1])
    direction = np.degrees(np.arctan2(*(moth - mouth)[::-1]))
    for r in np.arange(0.9, 5.6, 0.8):  # emitted waves
        ax.add_patch(Arc(mouth, 2 * r, 2 * r, theta1=direction - 22, theta2=direction + 22, color=MINT, lw=2.5, zorder=2))
    for r in np.arange(0.5, 2.6, 0.7):  # echo
        ax.add_patch(Arc(moth, 2 * r, 2 * r, theta1=direction + 180 - 25, theta2=direction + 180 + 25,
                         color="#F2C14E", lw=2.5, zorder=2))
    # a simple moth: body and four wings
    for dx, dy, w, h, a in [(-0.12, 0.13, 0.42, 0.26, 35), (-0.12, -0.13, 0.42, 0.26, -35),
                            (0.08, 0.12, 0.3, 0.2, 60), (0.08, -0.12, 0.3, 0.2, -60)]:
        ax.add_patch(Ellipse(moth + [dx, dy], w, h, angle=a, color="#C9B79C", zorder=3))
    ax.add_patch(Ellipse(moth, 0.45, 0.11, color="#7A6A55", zorder=4))
    ax.text(5.2, 3.15, "ausgesendete Schallwellen", color=MINT, fontsize=13, ha="center")
    ax.text(7.3, 0.55, "Echo", color="#F2C14E", fontsize=13, ha="center")
    ax.set_xlim(0, 9.4)
    ax.set_ylim(0, 3.3)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.savefig(HERE / "echolocation.png", dpi=250, bbox_inches="tight", facecolor="black")
    plt.close(fig)
    print("saved figures/echolocation.png")


def seismic():
    """Marine seismics: a ship sends sound into the ground, the layers reflect it back to the hydrophones."""
    from matplotlib.patches import Polygon

    fig, ax = plt.subplots(figsize=(6, 3.6))
    width, sea_level, seabed = 10.0, 5.0, 3.6
    ax.add_patch(plt.Rectangle((0, seabed), width, sea_level - seabed, color="#BFE3E8", zorder=0))
    ax.add_patch(plt.Rectangle((0, sea_level), width, 1.0, color="white", zorder=0))
    layers = [(seabed, 2.7, "#E8D3A2"), (2.7, 1.7, "#C9A26B"), (1.7, 0.9, "#A07850"), (0.9, 0.0, "#7A5A3E")]
    x = np.linspace(0, width, 200)
    bends = []
    for k, (top, bottom, color) in enumerate(layers):
        upper = top + (0.15 * np.sin(0.6 * x + k) if k else 0 * x)
        lower = bottom + (0.15 * np.sin(0.6 * x + k + 1) if bottom > 0 else 0 * x)
        ax.fill_between(x, lower, upper, color=color, zorder=1, lw=0)
        bends.append(lower)
    # ship
    ax.add_patch(Polygon([[1.0, 5.0], [3.0, 5.0], [3.3, 5.45], [0.8, 5.45]], color=DARK, zorder=3))
    ax.add_patch(plt.Rectangle((1.4, 5.45), 0.9, 0.35, color=DARK, zorder=3))
    # streamer with hydrophones behind the ship
    hydrophones = np.linspace(4.0, 9.5, 7)
    ax.plot([2.0, 4.0, 9.5], [4.95, 4.8, 4.8], color=GRAY, lw=1.5, zorder=3)
    ax.plot(hydrophones, np.full_like(hydrophones, 4.8), "o", color=DARK, ms=5, zorder=4)
    # rays: source -> reflection on the second interface -> hydrophone
    source = np.array([2.2, 4.85])
    for h in hydrophones[1::2]:
        xr = (source[0] + h) / 2
        yr = np.interp(xr, x, bends[1])
        ax.plot([source[0], xr, h], [source[1], yr, 4.8], color="#F2A93B", lw=1.8, zorder=2)
    ax.text(5.0, 5.35, "Schiff mit Schallquelle und Mikrofonen", fontsize=12, ha="left")
    ax.text(0.2, 3.05, "Gesteinsschichten werfen den Schall zurück", fontsize=12, color=DARK)
    ax.set_xlim(0, width)
    ax.set_ylim(0, 6.0)
    ax.axis("off")
    fig.savefig(HERE / "seismic.png", dpi=250, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved figures/seismic.png")


def temperature_day():
    """An ordinary function of time: temperature over one day."""
    t = np.linspace(0, 24, 300)
    temperature = 12 + 7 * np.sin(2 * np.pi * (t - 9) / 24)
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(t, temperature, color=DARK, lw=3)
    ax.set_xlabel("Zeit $t$", color=RED)
    ax.set_ylabel("Temperatur $T(t)$")
    ax.set_xticks([0, 6, 12, 18, 24])
    ax.set_xlim(0, 24)
    ax.set_ylim(0, 22)
    save(fig, "temperature_day.svg")


def mountain(x, y):
    """A small mountain range: three smooth hills (heights in km)."""
    return (1.6 * np.exp(-((x - 0.3) ** 2 + (y - 0.2) ** 2) / 0.5)
            + 1.1 * np.exp(-((x + 1.0) ** 2 + (y + 0.7) ** 2) / 0.35)
            + 0.8 * np.exp(-((x - 1.1) ** 2 + (y + 1.0) ** 2) / 0.25))


TERRAIN = matplotlib.colors.LinearSegmentedColormap.from_list(
    "terrain_muted", ["#7FB069", "#C8D5A0", "#C9A26B", "#8C6A4F", "#F4F1EC"])


def mountain_3d():
    """A function of two variables as a 3D surface: the height of a landscape h(x, y)."""
    x = np.linspace(-2, 2, 160)
    X, Y = np.meshgrid(x, x)
    H = mountain(X, Y)
    fig = plt.figure(figsize=(6, 4.4))
    ax = fig.add_subplot(projection="3d")
    ax.plot_surface(X, Y, H, cmap=TERRAIN, rstride=2, cstride=2, linewidth=0, antialiased=True)
    ax.set_xlabel("$x$ (Osten)")
    ax.set_ylabel("$y$ (Norden)")
    ax.set_zlabel("Höhe $h(x, y)$")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_zticks([])
    ax.view_init(elev=32, azim=-55)
    ax.set_box_aspect((1, 1, 0.45))
    fig.savefig(HERE / "mountain_3d.png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved figures/mountain_3d.png")


def road(x):
    """Height profile of a mountain road (km over km)."""
    return 1.2 + 0.8 * np.sin(0.9 * x) + 0.25 * x


def road_derivative(x):
    return 0.72 * np.cos(0.9 * x) + 0.25


def hiking_profile():
    """Slope of a curve = slope of its tangent, on the profile of a mountain road."""
    x = np.linspace(0, 8, 400)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.fill_between(x, 0, road(x), color=MINT, alpha=0.5, lw=0)
    ax.plot(x, road(x), color=BLUE, lw=3)
    for x0, label in [(0.6, "steil"), (2.06, "flach"), (4.0, "bergab")]:
        mask = np.abs(x - x0) < 0.7
        ax.plot(x[mask], road(x0) + road_derivative(x0) * (x[mask] - x0), color=DARK, lw=1.8, ls="--")
        ax.plot([x0], [road(x0)], "o", color=DARK, ms=7)
        ax.text(x0, road(x0) + 0.35, label, ha="center", fontsize=13)
    ax.set_xlabel("Strecke $x$")
    ax.set_ylabel("Höhe $f(x)$")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 3.6)
    save(fig, "hiking_profile.svg")


def tangent_notation():
    """One point on the road profile, its tangent and the slope of the tangent: df/dx = f'(x)."""
    x = np.linspace(0, 8, 400)
    x0 = 6.2
    slope = road_derivative(x0)
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.fill_between(x, 0, road(x), color=MINT, alpha=0.5, lw=0)
    ax.plot(x, road(x), color=BLUE, lw=3)
    line = np.array([x0 - 1.6, x0 + 1.5])
    ax.plot(line, road(x0) + slope * (line - x0), color=DARK, lw=2)
    # slope triangle on the tangent: 1 to the right, slope up
    ax.plot([x0, x0 + 1, x0 + 1], [road(x0), road(x0), road(x0) + slope], color=DARK, lw=1.3, ls="--")
    ax.text(x0 + 0.5, road(x0) - 0.25, "1", ha="center", fontsize=14)
    ax.text(x0 + 1.08, road(x0) + slope / 2, f"{slope:.2f}", va="center", fontsize=14, color=BLUE)
    ax.plot([x0], [road(x0)], "o", color=DARK, ms=9, zorder=5)
    ax.text(x0 - 1.65, road(x0) - 1.6 * slope + 0.15, "Tangente", ha="right", va="center", fontsize=13)
    ax.set_ylabel("$f(x)$")
    ax.set_xticks([x0], ["$x$"])
    ax.set_yticks([])
    ax.set_xlim(0, 8)
    ax.set_ylim(0, 3.6)
    save(fig, "tangent_notation.svg")


def delta_steps():
    """Secant with slope triangle Δf/Δx for shrinking Δx; the last panel is the tangent df/dx."""
    x = np.linspace(0, 5, 400)
    x0 = 0.5
    for k, dx in enumerate([2.2, 0.9, None], start=1):
        fig, ax = plt.subplots(figsize=(3.8, 3.2))
        ax.plot(x, road(x), color=BLUE, lw=3)
        ax.plot([x0], [road(x0)], "o", color=DARK, ms=7, zorder=5)
        if dx is not None:
            x1 = x0 + dx
            slope = (road(x1) - road(x0)) / dx
            line = np.array([x0 - 0.8, x1 + 0.6])
            ax.plot(line, road(x0) + slope * (line - x0), color=BLUE_LIGHT, lw=2)
            ax.plot([x1], [road(x1)], "o", color=DARK, ms=7, zorder=5)
            ax.plot([x0, x1, x1], [road(x0), road(x0), road(x1)], color=DARK, lw=1.3, ls="--")
            ax.text((x0 + x1) / 2, road(x0) - 0.28, r"$\Delta x$", ha="center", fontsize=15)
            ax.text(x1 + 0.08, (road(x0) + road(x1)) / 2, r"$\Delta f$", va="center", fontsize=15)
            ax.set_title(rf"$\dfrac{{\Delta f}}{{\Delta x}} = {slope:.2f}$", fontsize=17, color=BLUE)
        else:
            line = np.array([x0 - 1.2, x0 + 1.5])
            ax.plot(line, road(x0) + road_derivative(x0) * (line - x0), color=DARK, lw=2)
            ax.set_title(rf"$\dfrac{{df}}{{dx}} = {road_derivative(x0):.2f}$", fontsize=17, color=BLUE)
        ax.set_xlim(0, 4.5)
        ax.set_ylim(0.6, 3.4)
        ax.set_xticks([])
        ax.set_yticks([])
        save(fig, f"delta_{k}.svg")


def x_squared():
    """f(x) = x^2 and its tangents: the slope at x is 2x."""
    x = np.linspace(-2.2, 2.2, 300)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(x, x**2, color=BLUE, lw=3)
    for x0, (dx, dy, ha) in [(-1, (0.2, 0.05, "left")), (0, (0.0, 0.35, "center")), (1.5, (0.25, -0.35, "left"))]:
        line = np.linspace(x0 - 0.8, x0 + 0.8, 2)
        ax.plot(line, x0**2 + 2 * x0 * (line - x0), color=DARK, lw=1.8, ls="--")
        ax.plot([x0], [x0**2], "o", color=DARK, ms=7)
        ax.text(x0 + dx, x0**2 + dy, f"Steigung {2 * x0:g}", fontsize=12, color=BLUE, ha=ha)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.axvline(0, color=GRAY, lw=0.8)
    ax.set_ylim(-0.8, 4.8)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$f(x) = x^2$")
    ax.set_yticks([])
    save(fig, "x_squared.svg")


def higher_derivatives():
    """f(x) = (x^3 - 3x)/3 and its first three derivatives in a 2x2 grid (the tangents are in the animation)."""
    x = np.linspace(-2.2, 2.2, 300)
    funcs = [lambda x: (x**3 - 3 * x) / 3, lambda x: x**2 - 1, lambda x: 2 * x, lambda x: 2 + 0 * x]
    titles = [
        r"Funktion   $f(x)$",
        r"Ableitung   $\dfrac{df}{dx} = f^{\prime}(x)$",
        r"zweite Ableitung   $\dfrac{d^2 f}{dx^2} = f^{\prime\prime}(x)$",
        r"dritte Ableitung   $\dfrac{d^3 f}{dx^3} = f^{\prime\prime\prime}(x)$",
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.4), layout="constrained")
    for k, ax in enumerate(axes.flat):
        ax.plot(x, funcs[k](x), color=BLUE, lw=4)
        ax.set_title(titles[k], fontsize=22, color=BLUE, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        lo, hi = funcs[k](x).min(), funcs[k](x).max()
        pad = 0.2 * max(hi - lo, 2)
        ax.set_ylim(min(lo, 0) - pad, max(hi, 0) + pad)
    axis_arrows(fig)
    fig.savefig(HERE / "higher_derivatives.svg", bbox_inches="tight", pad_inches=0.15)  # extra pad: the tight box cuts the top of \dfrac
    plt.close(fig)


def throws():
    """Many solutions of h''(t) = -9.81: throws with different start height and speed."""
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    t = np.linspace(0, 3.2, 400)
    for h0, v0 in [(0, 8), (0, 12), (5, 4), (10, 0), (2, 14), (15, 6)]:
        h = h0 + v0 * t - 4.905 * t**2
        mask = h >= 0
        ax.plot(t[mask], h[mask], color=GRAY, lw=2)
    h = 2 + 10 * t - 4.905 * t**2
    mask = h >= 0
    ax.plot(t[mask], h[mask], color=DARK, lw=4)
    ax.set_xlabel("Zeit $t$ [s]", color=RED, fontsize=16)
    ax.set_ylabel("Höhe $h(t)$ [m]", fontsize=16)
    ax.set_xlim(0, 3.2)
    ax.set_ylim(0, 20)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.tick_params(labelsize=14)
    ax.spines[["top", "right"]].set_visible(False)
    save(fig, "throws.svg")


def topo_map():
    """The mountain as a map with contour lines; partial derivatives = slope towards east / north."""
    x = np.linspace(-2, 2, 300)
    X, Y = np.meshgrid(x, x)
    H = mountain(X, Y)
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    ax.imshow(H, extent=(-2, 2, -2, 2), origin="lower", cmap=TERRAIN)
    ax.contour(X, Y, H, levels=np.arange(0.1, 2.0, 0.15), colors=DARK, linewidths=0.6)
    p = np.array([-0.2, -0.3])
    ax.annotate("", xy=p + [0.9, 0], xytext=p, arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=3))
    ax.annotate("", xy=p + [0, 0.9], xytext=p, arrowprops=dict(arrowstyle="-|>", color=PURPLE, lw=3))
    ax.plot(*p, "o", color=DARK, ms=9)
    ax.text(p[0] + 0.95, p[1] - 0.05, r"$\partial h/\partial x$", color=BLUE, fontsize=16, va="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    ax.text(p[0] - 0.1, p[1] + 1.0, r"$\partial h/\partial y$", color=PURPLE, fontsize=16, ha="center",
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1))
    ax.set_xlabel("$x$ (Osten)")
    ax.set_ylabel("$y$ (Norden)")
    ax.set_xticks([])
    ax.set_yticks([])
    save(fig, "topo_map.svg")


def function_graph():
    """Reminder: a function is a graph. The string at one moment is the graph of u(x)."""
    x = np.linspace(0, 1, 300)
    u = 0.8 * np.sin(np.pi * x) + 0.3 * np.sin(3 * np.pi * x + 0.4) * np.sin(np.pi * x)
    x0 = 0.32
    u0 = np.interp(x0, x, u)

    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.plot(x, u, color=BLUE, lw=3)
    ax.plot([0, 1], [0, 0], "o", color=DARK, ms=9)
    ax.axhline(0, color=GRAY, lw=0.8, ls="--")
    ax.plot([x0, x0], [0, u0], color=DARK, lw=1.2, ls=":")
    ax.plot([x0], [u0], "o", color=BLUE, ms=9)
    ax.text(x0 + 0.02, u0 + 0.08, "$u(x)$", color=BLUE, fontsize=15)
    ax.text(0.0, -0.17, "eingespannt", ha="center", fontsize=11)
    ax.text(1.0, -0.17, "eingespannt", ha="center", fontsize=11)
    ax.set_xticks([x0], ["$x$"])
    ax.set_yticks([])
    ax.set_xlabel("Ort auf der Saite")
    ax.set_ylabel("Auslenkung")
    ax.set_ylim(-0.3, 1.25)
    save(fig, "function_graph.svg")


def line_slope():
    """Slope of a straight line from two points: rise over run."""
    x = np.linspace(0, 6, 10)
    m, b = 0.5, 0.5
    x1, x2 = 1.5, 4.5

    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(x, m * x + b, color=BLUE_LIGHT, lw=3)
    ax.plot([x1, x2], [m * x1 + b, m * x2 + b], "o", color=DARK, ms=9, zorder=5)
    ax.plot([x1, x2, x2], [m * x1 + b, m * x1 + b, m * x2 + b], color=DARK, lw=1.5, ls="--")
    ax.text((x1 + x2) / 2, m * x1 + b - 0.3, "nach rechts: 3", ha="center")
    ax.text(x2 + 0.12, m * (x1 + x2) / 2 + b, "nach oben: 1.5", va="center")
    ax.fill([x1, x2, x2], [m * x1 + b, m * x1 + b, m * x2 + b], color=MINT, alpha=0.45, lw=0)
    ax.text(x2 - 0.15, m * x1 + b + 0.25, "Steigungsdreieck", ha="right", fontsize=12)
    ax.set_xlim(0, 6.5)
    ax.set_ylim(0, 4)
    ax.set_xticks([])
    ax.set_yticks([])
    save(fig, "line_slope.svg")


def derivative_slope():
    """First derivative = slope of the tangent."""
    x = np.linspace(0, 6, 400)
    u = lambda x: 1.5 + np.sin(x) + 0.15 * x
    du = lambda x: np.cos(x) + 0.15

    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(x, u(x), color=BLUE, lw=3)
    for x0 in [0.8, 1.72, 3.5]:
        mask = np.abs(x - x0) < 0.5
        ax.plot(x[mask], u(x0) + du(x0) * (x[mask] - x0), color=DARK, lw=1.8, ls="--")
        ax.plot([x0], [u(x0)], "o", color=DARK, ms=7)
    ax.text(1.0, 1.55, "steigt: $u' > 0$", color=BLUE, fontsize=13)
    ax.text(1.72, 3.05, "flach: $u' = 0$", color=BLUE, fontsize=13, ha="center")
    ax.text(3.75, 2.2, "fällt: $u' < 0$", color=BLUE, fontsize=13)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u(x)$")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_ylim(0, 3.6)
    save(fig, "derivative_slope.svg")


def derivative_motion():
    """Position, velocity, acceleration of a ball thrown upwards."""
    t = np.linspace(0, 2, 200)
    v0, g = 9.81, 9.81
    position = v0 * t - g * t**2 / 2
    velocity = v0 - g * t
    acceleration = -g * np.ones_like(t)

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.0), layout="constrained")
    data = [
        (position, "Höhe  $h(t)$", "m"),
        (velocity, "Geschwindigkeit  $h'(t)$", "m/s"),
        (acceleration, "Beschleunigung  $h''(t)$", "m/s²"),
    ]
    for ax, (values, title, unit), color in zip(axes, data, [DARK, RED_LIGHT, RED]):
        ax.plot(t, values, color=color)
        ax.axhline(0, color=GRAY, lw=0.8)
        ax.set_title(title, fontsize=13, color=color)
        ax.set_xlabel("Zeit $t$ [s]")
        ax.set_ylabel(unit)
        ax.set_ylim(-11, 11)
    save(fig, "derivative_motion.svg")


def curvature():
    """Second derivative = curvature: hill (u'' < 0) and valley (u'' > 0)."""
    x = np.linspace(0, 2 * np.pi, 600)
    u = np.sin(x)

    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    ax.plot(x, u, color=BLUE, lw=3.5)
    ax.axhline(0, color=GRAY, lw=0.8)
    ax.text(np.pi / 2, 1.12, r"Hügel: biegt nach unten, $u'' < 0$", ha="center", color=BLUE)
    ax.text(3 * np.pi / 2, -1.3, r"Tal: biegt nach oben, $u'' > 0$", ha="center", color=BLUE)
    ax.text(np.pi + 0.15, 0.25, r"gerade: $u'' = 0$", color=BLUE, fontsize=12)
    ax.set_ylim(-1.5, 1.4)
    ax.set_xlabel("$x$")
    ax.set_ylabel("$u(x)$")
    bare_axes(ax)
    save(fig, "curvature.svg")


def string_shape(x, t):
    """A small superposition of two standing waves on [0, 1], used for the u(x, t) figures."""
    return 0.8 * np.sin(np.pi * x) * np.cos(np.pi * t) + 0.3 * np.sin(3 * np.pi * x) * np.cos(3 * np.pi * t + 0.6)


def partial_derivatives():
    """u(x, t): a photo at fixed t versus one point followed over time."""
    x = np.linspace(0, 1, 300)
    t = np.linspace(0, 4, 600)
    t0, x0 = 0.25, 0.3

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    left.plot(x, string_shape(x, t0), color=BLUE)
    left.plot([x0], [string_shape(x0, t0)], "o", color=DARK, ms=8)
    left.axhline(0, color=GRAY, lw=0.8)
    left.set_title(r"Foto: Zeit $t_0$ fest, Ort $x$ variiert", fontsize=13, color=BLUE)
    left.set_xlabel("Ort $x$")
    left.set_ylabel("$u(x, t_0)$")

    right.plot(t, string_shape(x0, t), color=RED)
    right.axhline(0, color=GRAY, lw=0.8)
    right.set_title(r"Ein Punkt $x_0$ im Lauf der Zeit", fontsize=13, color=RED)
    right.set_xlabel("Zeit $t$")
    right.set_ylabel("$u(x_0, t)$")
    for ax in (left, right):
        ax.set_ylim(-1.2, 1.2)
        ax.set_yticks([])
        ax.set_xticks([])
    save(fig, "partial_derivatives.svg")


def space_time():
    """u(x, t) as a map over the (x, t) plane: a row is a photo, a column is one point over time."""
    x = np.linspace(0, 1, 300)
    t = np.linspace(0, 4, 400)
    t0, x0 = 0.25, 0.3
    values = string_shape(x[None, :], t[:, None])

    colormap = matplotlib.colors.LinearSegmentedColormap.from_list("updown", [DARK, "white", GREEN])
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    image = ax.imshow(values, extent=[0, 1, 0, 4], origin="lower", aspect="auto", cmap=colormap, vmin=-1.1, vmax=1.1)
    ax.axhline(t0, color=BLUE, lw=3)
    ax.axvline(x0, color=RED, lw=3, ls="--")
    ax.plot([x0], [t0], "o", color=DARK, ms=8)
    ax.text(0.98, t0 + 0.12, r"Foto ($t = t_0$ fest): $\partial u / \partial x$", ha="right", fontsize=13, color=BLUE,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    ax.text(x0 + 0.02, 3.75, r"Punkt ($x = x_0$ fest): $\partial u / \partial t$", fontsize=13, color=RED,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    ax.set_xlabel("Ort $x$")
    ax.set_ylabel("Zeit $t$")
    ax.set_xticks([])
    ax.set_yticks([])
    colorbar = fig.colorbar(image, ax=ax, ticks=[-1, 0, 1], shrink=0.8)
    colorbar.ax.set_yticklabels(["unten", "0", "oben"])
    colorbar.set_label("Auslenkung $u$")
    save(fig, "space_time.svg")


def wave_equation_forces():
    """Acceleration (red) of each piece of string is proportional to the curvature (blue)."""
    x = np.linspace(0, 1, 400)
    u = np.exp(-((x - 0.5) / 0.12) ** 2)
    uxx = np.gradient(np.gradient(u, x), x)

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(x, u, color=BLUE, lw=3)
    ax.axhline(0, color=GRAY, lw=0.8, ls="--")
    scale = 0.45 / np.abs(uxx).max()
    for xi in np.linspace(0.26, 0.74, 17):
        i = np.argmin(np.abs(x - xi))
        ax.annotate(
            "",
            xy=(x[i], u[i] + scale * uxx[i]),
            xytext=(x[i], u[i]),
            arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.8),
        )
    ax.text(0.5, 1.12, "Hügel → Beschleunigung nach unten", ha="center", color=RED)
    ax.text(0.02, -0.42, "Tal → Beschleunigung nach oben", color=RED, fontsize=12)
    ax.set_ylim(-0.6, 1.3)
    ax.set_xlabel("Ort $x$")
    ax.set_ylabel("Auslenkung $u$")
    bare_axes(ax)
    save(fig, "wave_equation_forces.svg")


# ---------------------------------------------------------------------------------------------
# Part 2: computer simulation
# ---------------------------------------------------------------------------------------------


def discretization():
    """Continuous curve versus values on grid points."""
    x = np.linspace(0, 1, 400)
    u = lambda x: np.sin(2 * np.pi * x) * np.exp(-x) + 0.4 * x
    grid = np.linspace(0, 1, 11)

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 3.2), layout="constrained", sharey=True)
    left.plot(x, u(x), color=DARK)
    left.set_title("Kontinuum: unendlich viele Werte", fontsize=13)
    right.plot(grid, u(grid), color=GRAY, lw=1, ls="--")
    right.plot(grid, u(grid), "o", color=BLUE, ms=8)
    right.set_title("Computer: endlich viele Werte $u_0, u_1, \\dots, u_N$", fontsize=13)
    right.annotate("", xy=(grid[4], -0.75), xytext=(grid[5], -0.75), arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.5))
    right.text((grid[4] + grid[5]) / 2, -0.68, "$h$", ha="center")
    for ax in (left, right):
        ax.set_xlabel("$x$")
        ax.set_ylim(-0.85, 1.0)
        bare_axes(ax)
    save(fig, "discretization.svg")


def secants():
    """Difference quotients approach the derivative as h gets smaller."""
    x = np.linspace(-0.2, 3.3, 400)
    u = lambda x: 0.3 + 0.4 * x**2
    du = lambda x: 0.8 * x
    x0 = 0.5

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(x, u(x), color=BLUE, lw=3)
    for h, alpha in [(2.5, 0.35), (1.5, 0.55), (0.75, 0.75), (0.25, 0.95)]:
        slope = (u(x0 + h) - u(x0)) / h
        line_x = np.array([x0 - 0.5, x0 + h + 0.3])
        ax.plot(line_x, u(x0) + slope * (line_x - x0), color=BLUE_LIGHT, lw=1.5, alpha=alpha)
        ax.plot([x0 + h], [u(x0 + h)], "o", color=BLUE_LIGHT, alpha=alpha, ms=6)
        if h > 1:
            ax.text(x0 + h + 0.1, u(x0 + h) - 0.15, f"$h = {h:g}$", color=BLUE_LIGHT, fontsize=12, alpha=max(alpha, 0.7))
    line_x = np.array([x0 - 0.5, x0 + 2.8])
    ax.plot(line_x, u(x0) + du(x0) * (line_x - x0), color=DARK, lw=2)
    ax.plot([x0], [u(x0)], "o", color=DARK, ms=8)
    ax.text(x0 + 2.85, u(x0) + du(x0) * 2.8, "Tangente", color=DARK, va="center")
    # the slopes approach u'(x0) = 0.4
    table = "\n".join(f"$h = {h:<4g}$:  Steigung {(u(x0 + h) - u(x0)) / h:.2f}" for h in [2.5, 1.5, 0.75, 0.25, 0.01])
    ax.text(0.02, 0.97, table, transform=ax.transAxes, va="top", color=BLUE_LIGHT, fontsize=12)
    ax.text(0.02, 0.53, f"Tangente:  Steigung {du(x0):.2f}", transform=ax.transAxes, va="top", color=DARK, fontsize=12)
    ax.set_xticks([x0], ["$x$"])
    ax.set_yticks([])
    ax.set_xlim(-0.3, 4.1)
    ax.set_ylim(0, 5)
    save(fig, "secants.svg")



def leapfrog(n_cells, length, c, dt, n_steps, initial, left_boundary=None):
    """Simulate u_tt = c^2 u_xx on [0, length] with the explicit finite difference scheme

        u_i^{n+1} = 2 u_i^n - u_i^{n-1} + (c dt / h)^2 (u_{i-1}^n - 2 u_i^n + u_{i+1}^n).

    Both ends are fixed (u = 0), unless left_boundary(t) is given. Returns x and all time levels.
    """
    x = np.linspace(0, length, n_cells + 1)
    h = x[1] - x[0]
    courant2 = (c * dt / h) ** 2
    previous = initial(x)
    current = previous.copy()  # starts at rest
    history = [current.copy()]
    for n in range(1, n_steps + 1):
        new = np.zeros_like(current)
        new[1:-1] = 2 * current[1:-1] - previous[1:-1] + courant2 * (current[:-2] - 2 * current[1:-1] + current[2:])
        if left_boundary is not None:
            new[0] = left_boundary(n * dt)
        previous, current = current, new
        history.append(current.copy())
    return x, np.array(history)



def refinement():
    """Accuracy of the driven string for different mesh sizes H."""
    length, c, end_time = 10.0, 1.0, 6.0
    drive = lambda t: np.sin(2 * np.pi * t)
    x_fine = np.linspace(0, length, 2000)
    exact = np.where(x_fine < c * end_time, np.sin(2 * np.pi * (end_time - x_fine / c)), 0.0)

    fig, axes = plt.subplots(2, 2, figsize=(11, 5.2), layout="constrained", sharex=True, sharey=True)
    for ax, h in zip(axes.flat, [1.0, 0.25, 0.1, 0.025]):
        dt = min(0.5 * h, 0.01)
        n_steps = round(end_time / dt)
        x, history = leapfrog(round(length / h), length, c, dt, n_steps, np.zeros_like, left_boundary=drive)
        ax.plot(x_fine, exact, color=MINT, lw=4, label="exakte Lösung")
        ax.plot(x, history[-1], "-o", color=BLUE, lw=1.2, ms=4 if h > 0.05 else 0, label="Simulation")
        ax.set_title(f"$H = {h:g}$   ({len(x)} Punkte)", fontsize=13)
        ax.set_ylim(-1.6, 1.6)
        ax.set_yticks([])
    for ax in axes[1]:
        ax.set_xlabel("Ort $x$")
    axes[0, 0].legend(loc="upper right", fontsize=11, frameon=False)
    save(fig, "refinement.svg")


def fem_guitar():
    """A triangle mesh of a guitar body, to show what a finite element mesh looks like."""
    import matplotlib.tri as mtri

    spacing = 0.09

    def body(px, py):
        """> 0 inside the body: a smooth union of a big (lower) and a small (upper) circle."""
        lower = 1 - (px**2 + py**2)
        upper = 1 - (px**2 + (py - 1.35) ** 2) / 0.78**2
        return np.log(np.exp(8 * lower) + np.exp(8 * upper)) / 8

    hole_center, hole_radius = np.array([0.0, 0.95]), 0.25

    def resample(curve, step):
        """Points with (roughly) equal distance `step` along a closed curve."""
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))])
        s = np.linspace(0, arc[-1], int(arc[-1] / step), endpoint=False)
        return np.column_stack([np.interp(s, arc, curve[:, 0]), np.interp(s, arc, curve[:, 1])])

    gx, gy = np.meshgrid(np.linspace(-1.2, 1.2, 400), np.linspace(-1.2, 2.3, 600))
    contour = plt.contour(gx, gy, body(gx, gy), levels=[0])
    outline = max(contour.allsegs[0], key=len)
    plt.close()
    phi = np.linspace(0, 2 * np.pi, 200)
    hole = hole_center + hole_radius * np.column_stack([np.cos(phi), np.sin(phi)])
    boundary = np.vstack([resample(outline, spacing), resample(hole, spacing * 0.8)])

    rng = np.random.default_rng(1)
    gx, gy = np.meshgrid(np.arange(-1.2, 1.2, spacing), np.arange(-1.2, 2.3, spacing * 0.87))
    gx = gx + 0.5 * spacing * (np.arange(gx.shape[0])[:, None] % 2)  # staggered rows give nicer triangles
    interior = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0, 0.1 * spacing, (gx.size, 2))
    distance_to_hole = np.linalg.norm(interior - hole_center, axis=1)
    interior = interior[(body(interior[:, 0], interior[:, 1]) > 0.6 * spacing) & (distance_to_hole > hole_radius + 0.6 * spacing)]
    points = np.vstack([boundary, interior])

    triangulation = mtri.Triangulation(points[:, 0], points[:, 1])
    centers = points[triangulation.triangles].mean(axis=1)
    outside = (body(centers[:, 0], centers[:, 1]) < 0) | (np.linalg.norm(centers - hole_center, axis=1) < hole_radius)
    triangulation.set_mask(outside)

    fig, ax = plt.subplots(figsize=(4, 5.5))
    ax.triplot(triangulation, color=DARK, lw=0.6)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "fem_guitar.svg")


# ---------------------------------------------------------------------------------------------
# Part 3: standing waves, Chladni
# ---------------------------------------------------------------------------------------------


def standing_waves():
    """The first four standing waves of a string, with their nodes."""
    x = np.linspace(0, 1, 400)
    fig, axes = plt.subplots(4, 1, figsize=(7, 5.2), sharex=True, layout="constrained")
    for n, ax in enumerate(axes, start=1):
        for phase in np.linspace(0, np.pi, 7):
            ax.plot(x, np.sin(n * np.pi * x) * np.cos(phase), color=BLUE, lw=1.2, alpha=0.35)
        ax.plot(x, np.sin(n * np.pi * x), color=DARK, lw=2.5)
        nodes = np.arange(n + 1) / n
        ax.plot(nodes, np.zeros_like(nodes), "o", color=RED, ms=7, zorder=5)
        ax.set_ylim(-1.25, 1.25)
        ax.set_yticks([])
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ax.text(1.04, 0, f"{n} Bauch" if n == 1 else f"{n} Bäuche", va="center", fontsize=14)
        ax.text(1.30, 0, f"$f_{n} = {n}\\cdot f_1$", va="center", fontsize=14)
    axes[-1].set_xticks([])
    save(fig, "standing_waves.svg")


def neighbours():
    """Discrete curvature: bead i is pulled towards the average of its two neighbours.

    (u_{i-1} + u_{i+1}) / 2 - u_i is h^2 / 2 times the second difference quotient, i.e. the
    curvature u_xx of the wave equation on the grid."""
    beads_x = np.arange(7)
    beads_u = np.array([0.3, 0.9, 1.9, 2.5, 1.9, 0.9, 0.3])
    i = 3
    average = (beads_u[i - 1] + beads_u[i + 1]) / 2

    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(beads_x, beads_u, color=GRAY, lw=1.5, zorder=1)
    ax.plot(beads_x, beads_u, "o", color=BLUE, ms=13, zorder=3)
    ax.plot([beads_x[i - 1], beads_x[i + 1]], [beads_u[i - 1], beads_u[i + 1]], color=DARK, lw=1.2, ls="--")
    ax.plot([beads_x[i]], [average], "x", color=DARK, ms=12, mew=2.5)
    ax.annotate("", xy=(beads_x[i], average + 0.08), xytext=(beads_x[i], beads_u[i] - 0.12),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=3))
    ax.text(beads_x[i] + 0.15, (beads_u[i] + average) / 2 + 0.05, "Beschleunigung", color=RED, va="center")
    ax.text(beads_x[i], average - 0.55, "Mittelwert\nder Nachbarn", color=DARK, ha="center", va="center", fontsize=12)
    ax.text(beads_x[i], beads_u[i] + 0.25, "$u_i$", ha="center", fontsize=16, color=BLUE)
    ax.text(beads_x[i - 1] - 0.25, beads_u[i - 1] - 0.15, "$u_{i-1}$", ha="right", fontsize=16, color=BLUE)
    ax.text(beads_x[i + 1] + 0.25, beads_u[i + 1] - 0.15, "$u_{i+1}$", ha="left", fontsize=16, color=BLUE)
    ax.set_ylim(0, 3.1)
    ax.set_xlim(-0.5, 6.5)
    ax.set_xlabel("Ort")
    ax.set_ylabel("Auslenkung")
    bare_axes(ax)
    save(fig, "neighbours.svg")


def mode_files():
    """All eigenmode *_top.csv files of the free plate with their frequency, sorted by frequency."""
    from chladni_viz.io import frequency_from_filename, sorted_by_frequency

    files = sorted_by_frequency((SIMULATION / "eigenmodes_free").glob("mode_*_top.csv"))
    return [(frequency_from_filename(f), f) for f in files]


def aligned_surfaces():
    """(frequency, surface) of all modes; pairs with equal frequency are turned into the parallel
    line patterns seen on the real plate (as chladni-plot --align-pairs does)."""
    from chladni_viz.io import load_top_surface
    from chladni_viz.plot_pattern import align_pairs

    modes = mode_files()
    frequencies = [frequency for frequency, _ in modes]
    surfaces = [load_top_surface(filename) for _, filename in modes]
    align_pairs(surfaces, frequencies)
    return list(zip(frequencies, surfaces))


def closest_mode(modes, target):
    return min(modes, key=lambda mode: abs(mode[0] - target))


def quadratic_interpolation(n_nodes, per_cell):
    """Matrix that evaluates the piecewise quadratic finite element function (FE_Q(2): three nodes
    per cell) given by its n_nodes values on per_cell points per cell.

    The *_top.csv files contain exactly these nodal values (65 x 65 for 32 cells). Showing them as
    an image directly gives the pixelated look; this evaluates the actual solution in between."""
    rows = []
    for cell in range((n_nodes - 1) // 2):
        for s in np.arange(per_cell) / per_cell:
            row = np.zeros(n_nodes)
            row[2 * cell : 2 * cell + 3] = [2 * (s - 0.5) * (s - 1), -4 * s * (s - 1), 2 * s * (s - 0.5)]
            rows.append(row)
    row = np.zeros(n_nodes)
    row[-1] = 1
    return np.array(rows + [row])


def refine(surface, per_cell=16):
    """The surface on a grid with per_cell points per cell instead of 2."""
    rows = quadratic_interpolation(surface.uz.shape[0], per_cell)
    columns = quadratic_interpolation(surface.uz.shape[1], per_cell)
    fine = lambda values: rows @ values @ columns.T
    return dataclasses.replace(surface, x=fine(surface.x), y=fine(surface.y), uz=fine(surface.uz), von_mises=None)


def sand(surface, width=0.06):
    """Where the sand ends up: bright where |u_z| is small (relative to its maximum)."""
    relative = np.abs(surface.uz) / np.abs(surface.uz).max()
    return np.exp(-((relative / width) ** 2))


def draw_sand(ax, surface):
    ax.imshow(sand(refine(surface)), cmap="gray", origin="lower", vmin=0, vmax=1, interpolation="antialiased")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def save_png(fig, name):
    fig.savefig(HERE / name, dpi=250, bbox_inches="tight", transparent=False, facecolor="white")
    plt.close(fig)
    print(f"saved figures/{name}")


def chladni_gallery(frequencies, name, columns=4, title=True):
    """Sand patterns of the eigenmodes closest to the given frequencies."""
    modes = aligned_surfaces()
    rows = int(np.ceil(len(frequencies) / columns))
    fig, axes = plt.subplots(rows, columns, figsize=(2.6 * columns, 2.9 * rows), layout="constrained", squeeze=False)
    for ax, target in zip(axes.flat, frequencies):
        frequency, surface = closest_mode(modes, target)
        draw_sand(ax, surface)
        if title:
            ax.set_title(f"{frequency:.0f} Hz", fontsize=15)
    for ax in axes.flat[len(frequencies):]:
        ax.axis("off")
    save_png(fig, name)


def plate_3d_and_sand(target=529.0):
    """One eigenmode: vibrating plate in 3D next to the sand pattern."""
    from chladni_viz.view3d import surface_colors

    frequency, surface = closest_mode(aligned_surfaces(), target)
    fine = refine(surface, per_cell=4)

    fig = plt.figure(figsize=(11, 4.6))
    ax3d = fig.add_subplot(1, 2, 1, projection="3d")
    side = fine.x.max() - fine.x.min()
    height = 0.15 * side / np.abs(fine.uz).max() * fine.uz
    ax3d.plot_surface(fine.x, fine.y, height, facecolors=surface_colors(fine, "uz"), rstride=1, cstride=1,
                      linewidth=0, antialiased=True, shade=False)
    ax3d.set_zlim(1.2 * height.min(), 1.2 * height.max())
    ax3d.set_box_aspect((1, 1, 0.35), zoom=1.3)
    ax3d.set_axis_off()
    ax3d.view_init(elev=30, azim=-60)
    ax3d.set_title("rot = nach oben, blau = nach unten", fontsize=13)

    ax2d = fig.add_subplot(1, 2, 2)
    draw_sand(ax2d, surface)
    ax2d.set_title("Sand sammelt sich auf den Knotenlinien", fontsize=13)
    save_png(fig, "plate_3d_and_sand.png")


if __name__ == "__main__":
    echolocation()
    seismic()
    function_graph()
    temperature_day()
    mountain_3d()
    hiking_profile()
    tangent_notation()
    delta_steps()
    x_squared()
    higher_derivatives()
    throws()
    topo_map()
    line_slope()
    derivative_slope()
    derivative_motion()
    curvature()
    partial_derivatives()
    space_time()
    wave_equation_forces()
    discretization()
    secants()
    neighbours()
    refinement()
    fem_guitar()
    standing_waves()
    if "--chladni" in sys.argv:
        chladni_gallery([82.9, 105.1, 293.8, 529.0, 722.8, 924.8, 1281.6, 2010.1], "chladni_gallery.png")
        # the mode that matches the photo images/sand_pattern_photo.png (four loops and a cross)
        chladni_gallery([924.8], "chladni_single.png", columns=1)
        plate_3d_and_sand()
