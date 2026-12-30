"""Illustration: a swarm at one distance from its star and a swarm at three distances, and the light that each gives.

The star is a blackbody with the size and temperature of the Sun. Both swarms take a tenth of its light on
average, are black, and radiate all the power they absorb evenly in all directions. A collector at distance d
then has the temperature 278.3 K (d / au)^-0.5. The drawings are not to scale, the spectra are calculated.
"""
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle

from .style import GREY, INK, plt, save, use

STAR_TEMPERATURE = 5772.0
AT_ONE_AU = 278.3  # K
COLOUR = {800: "#b2182b", 300: "#e08214", 130: "#2166ac"}
# temperature: (share of the starlight taken, drawn radius of the belt, number of drawn collectors)
ONE = {300: (0.10, 1.15, 420)}
SEVERAL = {800: (0.02, 0.52, 110), 300: (0.04, 1.15, 210), 130: (0.04, 1.95, 330)}
LABEL = {800: (0.85, 0.66), 130: (1.35, 0.57)}  # place of the label relative to the peak, clear of other curves


def distance(temperature):
    """Distance in au at which a black collector has this temperature."""
    return (AT_ONE_AU / temperature) ** 2


def power(wavelength, temperature):
    """nu L_nu of a blackbody with a total luminosity of one; the wavelength is in micron."""
    x = np.minimum(14387.77 / (wavelength * temperature), 600)
    return 15 / np.pi**4 * x**4 / np.expm1(x)


def spectrum(wavelength, swarm):
    """The dimmed star and the parts of the swarm, in units of the luminosity of the star."""
    taken = sum(share for share, *_ in swarm.values())
    return (1 - taken) * power(wavelength, STAR_TEMPERATURE), {t: share * power(wavelength, t) for t, (share, *_) in swarm.items()}


def shade(colour, light):
    """The colour mixed with white (light > 0) or black (light < 0)."""
    c = np.array(to_rgb(colour))
    return c + (1 - c) * light if light > 0 else c * (1 + light)


def panels(radius, number, rng):
    """Centres and corners of square collectors that face the star, seen from 24 degrees above the belt."""
    a, tilt, node = rng.uniform(0, 2 * np.pi, number), np.radians(9) * np.clip(rng.normal(0, 1, number), -1.6, 1.6), rng.uniform(0, 2 * np.pi, number)
    r = radius * (1 + 0.035 * np.clip(rng.normal(0, 1, number), -2, 2))
    centre = np.stack([r * np.cos(a), r * np.sin(a), r * np.sin(tilt) * np.sin(a - node)], 1)
    outward = centre / np.linalg.norm(centre, axis=1)[:, None]
    side = np.cross([0, 0, 1.0], outward)
    side /= np.linalg.norm(side, axis=1)[:, None]
    up, h = np.cross(outward, side), 0.036
    corners = np.stack([centre + h * (i * side + j * up) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))], 1)
    e = np.radians(24)
    turn = np.array([[1, 0, 0], [0, np.sin(e), np.cos(e)], [0, -np.cos(e), np.sin(e)]])  # to the right, up, towards the reader
    return centre @ turn.T, corners @ turn.T, outward @ turn.T


def drawing(axis, swarm, rng):
    shapes, colours, depths = [], [], []
    for temperature, (_, radius, number) in swarm.items():
        centre, corners, outward = panels(radius, number, rng)
        for c, k, o in zip(centre, corners, outward):
            shapes.append(k[:, :2] * (1 + 0.10 * c[2]))
            # in front of the star we see the dark back of a collector, behind it the lit face
            colours.append(shade(COLOUR[temperature], -0.12 * o[2] if o[2] > 0 else 0.55 * -o[2]))
            depths.append(c[2])
    order = np.argsort(depths)
    shapes, colours, depths = [shapes[i] for i in order], [colours[i] for i in order], np.sort(depths)
    behind = np.searchsorted(depths, 0)
    axis.add_collection(PolyCollection(shapes[:behind], facecolors=colours[:behind], linewidths=0, zorder=2))
    for r, alpha in ((0.42, 0.10), (0.34, 0.16), (0.28, 0.25)):
        axis.add_patch(Circle((0, 0), r, color="#fdc02f", alpha=alpha, lw=0, zorder=3))
    for r in np.linspace(0.21, 0.02, 24):
        axis.add_patch(Circle((0, 0), r, color=shade("#f7a81b", 0.75 * (1 - r / 0.21)), lw=0, zorder=4))
    axis.add_collection(PolyCollection(shapes[behind:], facecolors=colours[behind:], linewidths=0, zorder=5))
    axis.set(xlim=(-2.5, 2.5), ylim=(-1.42, 1.72), aspect="equal")
    axis.axis("off")


def main():
    use(9)
    figure = plt.figure(figsize=(7.1, 5.0), layout="constrained")
    grid = figure.add_gridspec(2, 2, height_ratios=(1.0, 1.25))
    wavelength = np.geomspace(0.25, 80, 1500)
    shared = None
    for column, (title, swarm, seed) in enumerate((("Single-temperature swarm", ONE, 3), ("Multi-temperature swarm", SEVERAL, 8))):
        axis = figure.add_subplot(grid[0, column])
        drawing(axis, swarm, np.random.default_rng(seed))
        axis.set_title(f"({'ab'[column]}) {title}", fontsize=10, loc="left")
        for t, x in zip(swarm, (0.5,) if len(swarm) == 1 else (0.14, 0.5, 0.86)):
            axis.text(x, 1.0, f"{t} K", color=COLOUR[t], fontsize=9.5, weight="bold", ha="center", va="top", transform=axis.transAxes)
            axis.text(x, 0.915, f"{distance(t):.1f} au", color=INK, fontsize=8.5, ha="center", va="top", transform=axis.transAxes)
        axis = figure.add_subplot(grid[1, column], sharey=shared)
        star, parts = spectrum(wavelength, swarm)
        for low, high, name in ((0.75, 5.0, "SPHEREx"), (7.5, 16.5, "W3"), (19.8, 27.5, "W4")):
            axis.axvspan(low, high, color="#ececec", lw=0, zorder=0)
            axis.text(np.sqrt(low * high), 1.35, name, ha="center", va="center", fontsize=8, color="#555555")
        axis.plot(wavelength, star, c=GREY, lw=1.1, ls="--", zorder=2)
        for t, part in parts.items():
            axis.plot(wavelength, part, c=COLOUR[t], lw=1.3, zorder=3)
            peak = part.argmax()
            across, down = LABEL.get(t, (1, 0.80))
            axis.text(wavelength[peak] * across, part[peak] * down, f"{t} K", color=COLOUR[t], fontsize=8.5, weight="bold", ha="center", va="top")
        axis.plot(wavelength, star + sum(parts.values()), c=INK, lw=1.7, zorder=4)
        axis.set(xscale="log", yscale="log", xlim=(0.3, 60), ylim=(4e-4, 2.2), xlabel=r"Wavelength ($\mu$m)")
        axis.set_xticks([0.5, 1, 2, 5, 10, 20, 50], ["0.5", "1", "2", "5", "10", "20", "50"])
        axis.minorticks_off()
        axis.set_title(f"({'cd'[column]}) Model SED", fontsize=10, loc="left")
        axis.text(13.2, 5.6e-4, "star", color="#555555", fontsize=8.5, ha="right")
        if column:
            axis.tick_params(labelleft=False)
        else:
            axis.set_ylabel(r"$\nu L_\nu / L_\star$")
            shared = axis
        axis.annotate("star + swarm", (6.2, float(np.interp(6.2, wavelength, star + sum(parts.values())))), (1.7, 2.2e-2),
                      fontsize=8.5, color=INK, ha="center", arrowprops=dict(arrowstyle="-", lw=0.6, color=INK, shrinkB=1))
    save(figure, "swarms")


if __name__ == "__main__":
    main()
