import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

# ===================== Plot settings =====================
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== Data loading =====================
train_df = pd.read_excel(
    "Rulkov_neuron_data_standardized.xlsx",
    sheet_name="Training Set"
)
traindata = train_df[["x_current", "gamma_ext"]].values.T

eig_rho = 0.9
W_in_a = 1.5
leak = 0.3
reg = 1e-04
density = 0.1

resSize = 500
initLen = 1000
trainLen = traindata.shape[1] - 1
inSize = 2
outSize = 1
nonlinear_num = 2

np.random.seed(1)


Win = (2.0 * np.random.rand(resSize, inSize) - 1.0) * W_in_a
WW = np.zeros((resSize, resSize))

for i in range(resSize):
    for j in range(i, resSize):
        if np.random.rand() < density:
            val = 2.0 * np.random.rand() - 1.0
            WW[i, j] = val
            WW[j, i] = val
rhoW = max(abs(np.linalg.eigvals(WW)))
W = WW * (eig_rho / rhoW)


indata = traindata
all_X_parts = []
all_Yt_parts = []

for j in range(5):
    u_r = np.zeros((inSize, 1))
    x_r = 2 * np.random.rand(resSize, 1) - 1

    for _ in range(initLen):
        x_r = (
            (1 - leak) * x_r
            + leak * np.tanh(np.dot(Win, u_r) + np.dot(W, x_r))
        )

    x = x_r

    X_j = np.zeros((nonlinear_num * resSize + 1, trainLen // 5))

    for t in range(trainLen // 5):
        u = indata[:, j * (trainLen // 5) + t].reshape(-1, 1)
        x = (
            (1 - leak) * x
            + leak * np.tanh(np.dot(Win, u) + np.dot(W, x))
        )
        X_j[:, t] = np.vstack(([1], x, x ** 2)).flatten()

    X_j_sliced = X_j[:, initLen:-1]
    Yt_j_sliced = indata[
        0:outSize,
        j * (trainLen // 5) + initLen + 1:
        (j + 1) * (trainLen // 5)
    ]

    all_X_parts.append(X_j_sliced)
    all_Yt_parts.append(Yt_j_sliced)


X = np.hstack(all_X_parts)
Yt = np.hstack(all_Yt_parts)

idx = np.random.permutation(X.shape[1])
X = X[:, idx]
Yt = Yt[:, idx]

X_T = X.T
Wout = (Yt @ X_T @ np.linalg.inv(
        X @ X_T + reg * np.eye(nonlinear_num * resSize + 1)))

# ===================== Bifurcation prediction using the PARC =====================
gamma_values = np.arange(-2.85, 1, 0.01)
n_gamma = len(gamma_values)
testLen = 1000
transient_remove = 500
x_state = x
bifurcation_data_pred = []

for k in range(n_gamma):

    y = Wout @ np.vstack(([1], x_state, x_state ** 2))
    u = np.zeros((2, 1))
    u[0, 0] = y[0, 0]
    u[1, 0] = gamma_values[k]
    warmup_steps = 100

    for _ in range(warmup_steps):
        x_state = (
            (1 - leak) * x_state
            + leak * np.tanh(np.dot(Win, u) + np.dot(W, x_state))
        )

        y = Wout @ np.vstack(([1], x_state, x_state ** 2))
        u[0, 0] = y[0, 0]
        u[1, 0] = gamma_values[k]

    Y_pred = np.zeros((outSize, testLen))

    for t_step in range(testLen):
        x_state = (
            (1 - leak) * x_state
            + leak * np.tanh(np.dot(Win, u) + np.dot(W, x_state))
        )

        y = Wout @ np.vstack(([1], x_state, x_state ** 2))
        Y_pred[:, t_step] = y[:, 0]
        u[0, 0] = y[0, 0]
        u[1, 0] = gamma_values[k]

    for t_step in range(transient_remove, testLen):
        bifurcation_data_pred.append(
            [gamma_values[k], Y_pred[0, t_step]]
        )

bifurcation_data_pred = np.array(bifurcation_data_pred)

# ===================== Ground-truth bifurcation diagram =====================
gamma_range = np.arange(-2.85, 1, 0.01)
alpha = 4.1
total_time = 1500
transient = 1000

bifurcation_data_real = []

for gamma in gamma_range:
    x = np.zeros(total_time)
    x[0] = np.random.rand() * 0.1

    for t in range(total_time - 1):
        x[t + 1] = alpha / (1 + x[t] ** 2) + gamma

    for x_val in x[transient:]:
        x_val_standardized = x_val
        bifurcation_data_real.append([gamma, x_val_standardized])

bifurcation_data_real = np.array(bifurcation_data_real)

# ===================== Plot =====================

fig_width = 3
fig_height = 2.25

label_font = 13
tick_font = 11
text_font = 11
line_w = 0.7

a_values = [-2.3, -1.6, -0.7, 0.1, 0.95]
posi = [-3.6, -2.5, -3.6, -2.5, -3.6]

fig1, ax1 = plt.subplots(
    figsize=(fig_width, fig_height),
    dpi=600
)

ax1.scatter(
    bifurcation_data_real[:, 0],
    bifurcation_data_real[:, 1],
    s=0.5,
    c="#0B3B5A",
    alpha=1,
    rasterized=True,
    edgecolors="none",
    linewidths=0,
    marker="o"
)

ax1.set_xlabel(r"$\beta$", fontsize=label_font)
ax1.set_ylabel(r"$x$", fontsize=label_font)
ax1.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)
ax1.set_xlim(-2.9, 1)
ax1.set_ylim(-4, 5)
ax1.set_yticks([-4, -2, 0, 2, 4])
ax1.set_xticks([-3, -2, -1, 0, 1])
ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
ax1.tick_params(
    axis="both",
    which="both",
    labelsize=tick_font,
    direction="out",
    length=3
)
ax1.tick_params(axis="both", labelsize=tick_font)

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
        ha="right",
        va="bottom"
    )

fig1.subplots_adjust(
    left=0.19,
    right=0.9,
    bottom=0.20,
    top=0.9
)



fig2, ax2 = plt.subplots(
    figsize=(fig_width, fig_height),
    dpi=600
)

ax2.scatter(
    bifurcation_data_pred[:, 0],
    bifurcation_data_pred[:, 1],
    s=0.5,
    c="#CE181E",
    alpha=1,
    rasterized=True,
    edgecolors="none",
    linewidths=0,
    marker="o"
)

ax2.set_xlabel(r"$\beta$", fontsize=label_font)
ax2.set_ylabel(r"$x$", fontsize=label_font)
ax2.set_xlim(-2.9, 1)
ax2.set_ylim(-4, 5)
ax2.set_yticks([-4, -2, 0, 2, 4])
ax2.set_xticks([-3, -2, -1, 0, 1])
ax2.xaxis.set_minor_locator(AutoMinorLocator(2))
ax2.yaxis.set_minor_locator(AutoMinorLocator(2))
ax2.tick_params(
    axis="both",
    which="both",
    labelsize=tick_font,
    direction="out",
    length=3
)
ax2.grid(True, alpha=0.3, linestyle="-", linewidth=0.5)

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
        ha="right",
        va="bottom"
    )

fig2.subplots_adjust(
    left=0.19,
    right=0.9,
    bottom=0.20,
    top=0.9
)

plt.show()

