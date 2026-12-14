import numpy as np
import matplotlib.pyplot as plt
import pickle
from matplotlib.ticker import AutoMinorLocator

plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["axes.unicode_minus"] = False


# Load the PARC prediction results
with open("esn_prediction_results_GS.pkl", "rb") as f:
    esn_results = pickle.load(f)

# Load the HR model results
with open("hr_model_results.pkl", "rb") as f:
    hr_results = pickle.load(f)

I_scatter_esn = esn_results["I_scatter_esn"]
ISI_scatter_esn = esn_results["ISI_scatter_esn"]
bifurcation_data_hr = hr_results["bifurcation_data_hr"]
I_ext_range = hr_results["I_ext_range"]


# ----------- plot -----------
fig_width = 3
fig_height = 2

label_font = 13
tick_font = 11
text_font = 11
line_w = 0.7

a_values = [2.0, 2.5, 3.1, 3.6]
posi = [-22, -12, -22, -12]

# ----------- Figure 1: ESN prediction results -----------
fig1, ax1 = plt.subplots(
    figsize=(fig_width, fig_height),
    dpi=600
)

ax1.scatter(
    I_scatter_esn,
    ISI_scatter_esn,
    s=1,
    c="#CE181E",
    alpha=1,
    rasterized=True,
    edgecolors="none",
    linewidths=0,
    label="reconstructed sequence"
)

ax1.set_xlabel(r"$\beta$", fontsize=label_font)
ax1.set_ylabel(r"$\mathrm{ISI}$", fontsize=label_font)
ax1.set_xlim(1.9, 4)
ax1.set_ylim(-22, 150)
ax1.set_yticks([0, 50, 100, 150])
ax1.set_xticks([2, 3, 4])

ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
ax1.yaxis.set_minor_locator(AutoMinorLocator(2))

ax1.tick_params(
    axis="both",
    which="both",
    labelsize=tick_font,
    direction="out",
    length=3
)
ax1.grid(
    True,
    alpha=0.3,
    linestyle="-",
    linewidth=0.5
)

for i, a_val in enumerate(a_values):
    ax1.axvline(
        a_val,
        color="black",
        linestyle="--",
        linewidth=line_w
    )


    ax1.text(
        a_val,
        posi[i],
        f"β={a_val}",
        fontsize=9,
        color="black",
        ha="left",
        va="bottom"
    )

fig1.tight_layout()


# ----------- Figure 2: Ground-truth HR model results -----------
fig2, ax2 = plt.subplots(
    figsize=(fig_width, fig_height),
    dpi=600
)

valid_hr_data = bifurcation_data_hr[
    ~np.isnan(bifurcation_data_hr[:, 1])
]

ax2.scatter(
    valid_hr_data[:, 0],
    valid_hr_data[:, 1],
    s=1,
    c="#0B3B5A",
    alpha=1,
    rasterized=True,
    edgecolors="none",
    linewidths=0
)

ax2.set_xlabel(r"$\beta$", fontsize=label_font)
ax2.set_ylabel(r"$\mathrm{ISI}$", fontsize=label_font)
ax2.set_xlim(1.9, 4)
ax2.set_ylim(-22, 150)
ax2.set_yticks([0, 50, 100, 150])
ax2.set_xticks([2, 3, 4])


ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
ax2.yaxis.set_minor_locator(AutoMinorLocator(2))

ax2.tick_params(
    axis="both",
    which="both",
    labelsize=tick_font,
    direction="out",
    length=3
)
ax2.grid(
    True,
    alpha=0.3,
    linestyle="-",
    linewidth=0.5
)

for i, a_val in enumerate(a_values):
    ax2.axvline(
        a_val,
        color="black",
        linestyle="--",
        linewidth=line_w
    )

    ax2.text(
        a_val,
        posi[i],
        f"β={a_val}",
        fontsize=9,
        color="black",
        ha="left",
        va="bottom"
    )

fig2.tight_layout()

plt.show()
