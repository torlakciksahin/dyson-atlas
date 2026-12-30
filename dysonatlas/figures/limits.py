"""Upper limits on the occurrence of Dyson spheres. Needs the results of dysonatlas.limits."""
import pandas as pd

from ..config import earlier
from .style import plt, save, use

BLUE, ORANGE, GREEN, PURPLE = "#0072B2", "#D55E00", "#009E73", "#8a4f7d"  # Okabe and Ito, distinct for colour-blind readers
SUAZO_2022 = 90, 20  # per cent of the light, stars per million; 300 K, within 100 pc


def main():
    use(9, axes_linewidth=0.7, xtick_top=True, ytick_right=True)
    near = pd.read_csv(earlier("limits/near_limits.csv"))
    far, old = pd.read_csv(earlier("limits/far_limits.csv")), pd.read_csv(earlier("limits/known_age_limits.csv"))
    near["share"], old["share"] = (100 * t.ratio / (1 + t.ratio) for t in (near, old))
    figure, (left, right) = plt.subplots(1, 2, figsize=(7.06, 3.1), sharex=True, sharey=True)
    figure.subplots_adjust(left=0.075, right=0.99, bottom=0.145, top=0.93, wspace=0.05)

    for t, colour, marker, line in ((150, PURPLE, "v", "-."), (200, BLUE, "s", "-"), (300, ORANGE, "o", "-"), (400, "0.35", "D", ":"), (600, GREEN, "^", "--")):
        q = near[(near["T"] == t) & (near.within_pc == 300)]
        left.plot(q.share, q.limit_per_million, color=colour, marker=marker, ls=line, lw=1.4, ms=4.5, label=f"{t} K")
    left.legend(title="Dyson sphere temperature", frameon=False, loc="upper right", ncol=2, handlelength=2.6, columnspacing=1.2)
    left.set_title("Within 300 pc", fontsize=9.5)

    q = near[(near["T"] == 300) & (near.within_pc == 300)]
    right.plot(q.share, q.limit_per_million, color=ORANGE, marker="o", lw=1.4, ms=4.5, label="Within 300 pc, 300 K")
    q = near[(near["T"] == 300) & (near.within_pc == 100)]
    right.plot(q.share, q.limit_per_million, color=ORANGE, marker="o", mfc="white", ls=":", lw=1.2, ms=4.5, label="Within 100 pc, 300 K")
    q = far[far.holds_for == "up to 70 per cent"]
    right.plot(100 * q.intercepted_share, q.limit_per_million, color=BLUE, marker="s", lw=1.4, ms=4.5, label="300\N{EN DASH}1500 pc, 150\N{EN DASH}500 K")
    q = old[(old.ratio == 0.1) & (old["T"] == 300)]
    right.plot(q.share, 1e6 / q.one_star_in_with_doubtful, color=PURPLE, marker="D", ls="none", ms=6, label="Old stars, 200–450 K")
    right.plot(*SUAZO_2022, "*", color="black", ms=9, ls="none", label="Suazo et al. (2022), 100 pc")
    right.legend(frameon=False, loc="upper right", handlelength=2.6, bbox_to_anchor=(1.0, 1.0))
    right.set_title("Comparison of samples", fontsize=9.5)

    left.set(xscale="log", yscale="log", xlim=(8, 105), ylim=(0.25, 700), ylabel="Upper limit (per million stars)")
    left.set_xticks([10, 20, 30, 50, 90], ["0.1", "0.2", "0.3", "0.5", "0.9"])
    left.set_xticks([], minor=True)
    left.set_yticks([0.3, 1, 3, 10, 30, 100], ["0.3", "1", "3", "10", "30", "100"])
    for axis in (left, right):
        axis.set_xlabel(r"Covering fraction $\gamma$")
    save(figure, "limits")


if __name__ == "__main__":
    main()
