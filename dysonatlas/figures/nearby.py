"""Offsets and absolute magnitudes of the nearby stars with an excess against the prediction for background galaxies (technical document).

The plotted values were counted in the full survey, which is not part of this repository.
"""
from .style import BLUE, INK, ORANGE, plt, save, table, use


def centre(low, high):
    """Centre and half width of the bins."""
    return (low + high) / 2, (high - low) / 2


def main():
    use(8.5)
    figure, axes = plt.subplots(1, 2, figsize=(3.4, 1.95), layout="constrained")
    for axis, t, low, high in ((axes[0], table("nearby_offsets"), "offset_from", "offset_to"), (axes[1], table("nearby_magnitudes"), "absolute_g_from", "absolute_g_to")):
        edges = [*t[low], t[high].iloc[-1]]
        axis.stairs(t.background_galaxies, edges, color=BLUE, lw=1.3, label="background")
        if "if_all_on_star" in t:
            axis.stairs(t.if_all_on_star, edges, color=ORANGE, lw=1.1, ls="--", label="centred")
        axis.errorbar(centre(t[low], t[high])[0], t.observed, t.observed**0.5, fmt="o", ms=3, c=INK, lw=0.8, label="observed")
        axis.set_xlim(edges[0], edges[-1])
    axes[0].set(xlabel="Offset (arcsec)", ylabel="Stars per 0.5 arcsec", ylim=(0, 78))
    axes[1].set(xlabel=r"$M_G$", ylabel="Stars per magnitude", ylim=(0, 78))
    axes[0].legend(fontsize=7, frameon=False, loc="upper right", handlelength=1.5, labelspacing=0.25, borderaxespad=0.2)
    save(figure, "nearby")

if __name__ == "__main__":
    main()
