import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from sklearn.preprocessing import StandardScaler

# Configure the plotting font
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["axes.unicode_minus"] = False

# Load the training data
train_df = pd.read_excel(
    "Rulkov_neuron_data_standardized.xlsx",
    sheet_name="Training Set"
)

traindata = train_df[["x_current", "gamma_ext"]].values.T


# ===================== Parameter settings =====================
# # #optnew2
eig_rho = 0.9      # Spectral radius
W_in_a = 1.5       # Input-weight range
leak = 0.3         # Leakage rate
reg = 1e-04        # Regularization coefficient
density = 0.1      # Hidden-layer sparsity

resSize = 500
initLen = 1000
trainLen = traindata.shape[1] - 1
inSize = 2
outSize = 1
nonlinear_num = 2
drive_num = 100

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


def fun_Rulkov(n_points, npd, gamma, alpha=4.1):
    np.random.seed(1)
    x = np.zeros(n_points)
    x[0] = np.random.rand() * 0.1

    for t in range(n_points - 1):
        x[t + 1] = alpha / (1 + x[t] ** 2) + gamma

    return x[npd:]


testLen = 500
total_time = 500
de_time = 1000
n_points = total_time + de_time

x = fun_Rulkov(n_points, de_time, gamma=0.12)
data_hr_x_normalized = x[:testLen]
Y_pre_normalized = []
gamma_values = [0.12]

for k in range(len(gamma_values)):
    x_reservoir_test = 2 * np.random.rand(resSize, 1) - 1
    predictions_x_normalized = []

    u = np.zeros((2, 1))
    u[0, 0] = data_hr_x_normalized[0]
    u[1, 0] = gamma_values[k]

    for t in range(testLen):
        # Update the reservoir state
        x_reservoir_test = (
            (1 - leak) * x_reservoir_test
            + leak
            * np.tanh(
                np.dot(Win, u) + np.dot(W, x_reservoir_test)
            )
        )

        # Predict the output
        y_pred = (
            Wout
            @ np.vstack(
                ([1], x_reservoir_test, x_reservoir_test ** 2)
            )
        ).flatten()

        if t < drive_num and t + 1 < len(data_hr_x_normalized):
            u[0, 0] = data_hr_x_normalized[t + 1]
        else:
            u[0, 0] = y_pred[0]

        if t + 1 < len(data_hr_x_normalized):
            u[1, 0] = gamma_values[k]

        predictions_x_normalized.append(y_pred[0])

    Y_pre_normalized.append(np.array(predictions_x_normalized))

X_true_normalized = data_hr_x_normalized[0:testLen]


X_pred_normalized = Y_pre_normalized[0]


# ===================== Plot =====================
fig_width = 2
fig_height = 1.5

label_font = 13
tick_font = 11
text_font = 11
line_w = 0.7

fig, ax = plt.subplots(
    1, 1,
    figsize=(fig_width, fig_height),
    dpi=600
)

ax.plot(
    X_true_normalized[drive_num:],
    "-",
    color="#0B3B5A",
    lw=line_w,
    alpha=1
)
ax.plot(
    X_true_normalized[drive_num:],
    "o",
    color="#0B3B5A",
    label="true",
    lw=line_w,
    markersize=0.8,
    alpha=1
)
ax.plot(
    X_pred_normalized[drive_num - 1:-1],
    "-",
    color="#CE181E",
    lw=line_w,
    alpha=1
)
ax.plot(
    X_pred_normalized[drive_num - 1:-1],
    "o",
    color="#CE181E",
    label="predicted",
    lw=line_w,
    markersize=0.8,
    alpha=1
)

ax.spines["right"].set_visible(False)
ax.spines["top"].set_visible(False)
ax.set_xlabel(r"$k$", fontsize=label_font)
ax.set_ylabel(r"$x$", fontsize=label_font)

ax.legend(
    fontsize=8,
    loc="lower right",
    bbox_to_anchor=(1.0, -0.05),
    handletextpad=0.05,
    labelspacing=0.1,
    borderpad=0.05,
    frameon=False
)

ax.set_xlim(-1, 50)
ax.set_ylim(-2.1, 4)
ax.set_yticks([-2, 1, 4])
ax.set_xticks([0, 25, 50])
ax.xaxis.set_minor_locator(AutoMinorLocator(2))
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax.tick_params(
    axis="both",
    which="both",
    labelsize=tick_font,
    direction="out",
    length=3
)

plt.tight_layout()
plt.show()


fig, ax1 = plt.subplots(
    1, 1,
    figsize=(fig_width, fig_height),
    dpi=600
)

ax1.plot(
    X_true_normalized[drive_num - 1:-1],
    X_true_normalized[drive_num:],
    "o",
    color="#0B3B5A",
    label="true",
    markersize=0.8,
    alpha=1
)

ax1.plot(
    X_pred_normalized[drive_num - 2:-2],
    X_pred_normalized[drive_num - 1:-1],
    "o",
    color="#CE181E",
    label="predicted",
    markersize=0.8,
    alpha=1
)

ax1.set_xlabel(r"$x\,(\mathrm{k})$", fontsize=label_font)
ax1.set_ylabel(r"$x\,(\mathrm{k+1})$", fontsize=label_font)
ax1.spines["right"].set_visible(False)
ax1.spines["top"].set_visible(False)

ax1.legend(
    fontsize=8,
    loc="lower left",
    handletextpad=0.05,
    labelspacing=0.1,
    borderpad=0.05,
    frameon=False
)

ax1.set_xlim(-2, 4)
ax1.set_ylim(-2, 4)
ax1.set_yticks([-2, 1, 4])
ax1.set_xticks([-2, 1, 4])
ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
ax1.tick_params(
    axis="both",
    which="both",
    labelsize=tick_font,
    direction="out",
    length=3
)

plt.tight_layout()
plt.show()

