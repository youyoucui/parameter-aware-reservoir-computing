import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from sklearn.preprocessing import StandardScaler

# Configure the plotting font
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== Load the training data =====================
train_df = pd.read_excel(
    "chay_neuron_data_standardized.xlsx",
    sheet_name="Training Set (Standardized)"
)

X_train = train_df[
    ["v_current", "n_current", "c_current", "vc"]
].values.T

Y_train = train_df[
    ["v_next", "n_next", "c_next"]
].values.T


df = pd.read_excel("normalization_params.xlsx")

# Extract the standardization parameters
v_mean = df["v.mean"].iloc[0]
v_scale = df["v.scale"].iloc[0]
n_mean = df["n.mean"].iloc[0]
n_scale = df["n.scale"].iloc[0]
c_mean = df["c.mean"].iloc[0]
c_scale = df["c.scale"].iloc[0]

# ===================== Parameter settings =====================
eig_rho = 0.1
W_in_a = 0.5
leak = 0.3
reg = 10 ** (-6)
density = 0.15

resSize = 1000
initLen = 1000
trainLen = X_train.shape[1]
inSize = 4
outSize = 3
nonliner_num = 2

drive_num = 200

np.random.seed(5)

Win = (
    2.0 * np.random.rand(resSize, inSize) - 1.0
) * W_in_a

WW = np.zeros((resSize, resSize))
for i in range(resSize):
    for j in range(i, resSize):
        if np.random.rand() < density:
            val = 2.0 * np.random.rand() - 1.0
            WW[i, j] = val
            WW[j, i] = val
rhoW = max(abs(np.linalg.eigvals(WW)))
W = WW * (eig_rho / rhoW)

num_segments = 6
segment_length = trainLen // num_segments

all_X_parts = []
all_Yt_parts = []

print("Starting segmented training...")

for seg in range(num_segments):
    print(
        f"Processing segment {seg + 1}/{num_segments}..."
    )

    u_r = np.zeros((inSize, 1))
    x_r = 2 * np.random.rand(resSize, 1) - 1

    for _ in range(initLen):
        x_r = (
            (1 - leak) * x_r
            + leak
            * np.tanh(
                np.dot(Win, u_r)
                + np.dot(W, x_r)
            )
        )

    x = x_r

    X_seg = np.zeros(
        (nonliner_num * resSize + 1, segment_length)
    )

    for t in range(segment_length):
        u = X_train[
            :, seg * segment_length + t
        ].reshape(-1, 1)

        x = (
            (1 - leak) * x
            + leak
            * np.tanh(
                np.dot(Win, u)
                + np.dot(W, x)
            )
        )

        X_seg[:, t] = np.vstack(
            ([1], x, x ** 2)
        ).flatten()

    X_seg_sliced = X_seg[:, initLen:]

    Yt_seg_sliced = Y_train[
        0:outSize,
        seg * segment_length + initLen:
        (seg + 1) * segment_length
    ]

    all_X_parts.append(X_seg_sliced)
    all_Yt_parts.append(Yt_seg_sliced)


X = np.hstack(all_X_parts)
Yt = np.hstack(all_Yt_parts)

idx = np.random.permutation(X.shape[1])
X = X[:, idx]
Yt = Yt[:, idx]

X_T = X.T
Wout = (
    Yt
    @ X_T
    @ np.linalg.inv(
        X @ X_T
        + reg * np.eye(nonliner_num * resSize + 1)
    )
)

# ===================== Chay model =====================
def chay_rhs(
    v,
    n,
    c,
    Vc,
    gi=1800,
    gkv=1700,
    gkc=17,
    gl=7,
    Vi=100,
    Vk=-75,
    Vl=-40,
    lambda_n=221,
    tao_c=0.27,
    kc=33 / 180
):
    an = (0.01 * (20 + v)) / (
        1 - np.exp(-0.1 * v - 2)
    )
    am = (0.1 * (25 + v)) / (
        1 - np.exp(-0.1 * v - 2.5)
    )
    ah = 0.07 * np.exp(-0.05 * v - 2.5)

    bn = 0.125 * np.exp(-(v + 30) / 80)
    bm = 4 * np.exp(-(v + 50) / 18)
    bh = 1 / (1 + np.exp(-0.1 * v - 2))

    tao_n = 1 / (lambda_n * (an + bn))
    n_inf = an / (an + bn)
    m_inf = am / (am + bm)
    h_inf = ah / (ah + bh)

    dv = (
        gi * m_inf ** 3 * h_inf * (Vi - v)
        + gkv * n ** 4 * (Vk - v)
        + gkc * (Vk - v) * (c / (1 + c))
        + gl * (Vl - v)
    )

    dn = (n_inf - n) / tao_n

    dc = tao_c * (
        m_inf ** 3 * h_inf * (Vc - v)
        - kc * c
    )

    return dv, dn, dc


# ===================== Chay model: RK4 =====================
def chay_model_rk4(
    n_points,
    npd,
    dt,
    Vc,
    gi=1800,
    gkv=1700,
    gkc=17,
    gl=7,
    Vi=100,
    Vk=-75,
    Vl=-40,
    lambda_n=221,
    tao_c=0.27,
    kc=33 / 180
):
    v = np.zeros(n_points)
    n = np.zeros(n_points)
    c = np.zeros(n_points)

    v[0] = -40
    n[0] = 0.3
    c[0] = 0.1

    for i in range(n_points - 1):
        vi = v[i]
        ni = n[i]
        ci = c[i]

        k1v, k1n, k1c = chay_rhs(
            vi,
            ni,
            ci,
            Vc,
            gi,
            gkv,
            gkc,
            gl,
            Vi,
            Vk,
            Vl,
            lambda_n,
            tao_c,
            kc
        )

        k2v, k2n, k2c = chay_rhs(
            vi + 0.5 * dt * k1v,
            ni + 0.5 * dt * k1n,
            ci + 0.5 * dt * k1c,
            Vc,
            gi,
            gkv,
            gkc,
            gl,
            Vi,
            Vk,
            Vl,
            lambda_n,
            tao_c,
            kc
        )

        k3v, k3n, k3c = chay_rhs(
            vi + 0.5 * dt * k2v,
            ni + 0.5 * dt * k2n,
            ci + 0.5 * dt * k2c,
            Vc,
            gi,
            gkv,
            gkc,
            gl,
            Vi,
            Vk,
            Vl,
            lambda_n,
            tao_c,
            kc
        )

        k4v, k4n, k4c = chay_rhs(
            vi + dt * k3v,
            ni + dt * k3n,
            ci + dt * k3c,
            Vc,
            gi,
            gkv,
            gkc,
            gl,
            Vi,
            Vk,
            Vl,
            lambda_n,
            tao_c,
            kc
        )

        v[i + 1] = vi + dt * (
            k1v + 2 * k2v + 2 * k3v + k4v
        ) / 6

        n[i + 1] = ni + dt * (
            k1n + 2 * k2n + 2 * k3n + k4n
        ) / 6

        c[i + 1] = ci + dt * (
            k1c + 2 * k2c + 2 * k3c + k4c
        ) / 6

    return v[npd:], n[npd:], c[npd:]


# ===================== Test-data generation =====================
testLen = 3200
print("Generating Chay model test data...")

dt = 0.001
de_time = 50000
total_time = testLen * 10 + 1000
n_points = de_time + total_time

test_Vc = 57

v_chay, n_chay, c_chay = chay_model_rk4(
    n_points=n_points,
    npd=de_time,
    dt=dt,
    Vc=test_Vc
)

downsample_rate = 10

v_chay_downsampled = v_chay[::downsample_rate]
n_chay_downsampled = n_chay[::downsample_rate]
c_chay_downsampled = c_chay[::downsample_rate]


# ===================== Standardize the test data =====================
v = (v_chay_downsampled - v_mean) / v_scale
n = (n_chay_downsampled - n_mean) / n_scale
c = (c_chay_downsampled - c_mean) / c_scale

data_chay_v_normalized = v[:testLen]
data_chay_n_normalized = n[:testLen]
data_chay_c_normalized = c[:testLen]

# ===================== Prediction =====================
V_pre_normalized = []
N_pre_normalized = []
C_pre_normalized = []

Vc_values = [0.01 * test_Vc]

for k in range(len(Vc_values)):
    x_reservoir_test = (
        2 * np.random.rand(resSize, 1) - 1
    )

    predictions_v_normalized = []
    predictions_n_normalized = []
    predictions_c_normalized = []

    u = np.zeros((4, 1))
    u[0, 0] = data_chay_v_normalized[0]
    u[1, 0] = data_chay_n_normalized[0]
    u[2, 0] = data_chay_c_normalized[0]
    u[3, 0] = Vc_values[k]

    for t in range(testLen):
        x_reservoir_test = (
            (1 - leak) * x_reservoir_test
            + leak
            * np.tanh(
                np.dot(Win, u)
                + np.dot(W, x_reservoir_test)
            )
        )

        y_pred = (
            Wout
            @ np.vstack(
                (
                    [1],
                    x_reservoir_test,
                    x_reservoir_test ** 2
                )
            )
        ).flatten()

        if (
            t < drive_num
            and t + 1 < len(data_chay_v_normalized)
        ):
            u[0, 0] = data_chay_v_normalized[t + 1]
            u[1, 0] = data_chay_n_normalized[t + 1]
            u[2, 0] = data_chay_c_normalized[t + 1]

        else:
            u[0, 0] = y_pred[0]
            u[1, 0] = y_pred[1]
            u[2, 0] = y_pred[2]

        u[3, 0] = Vc_values[k]

        predictions_v_normalized.append(y_pred[0])
        predictions_n_normalized.append(y_pred[1])
        predictions_c_normalized.append(y_pred[2])

    V_pre_normalized.append(
        np.array(predictions_v_normalized)
    )
    N_pre_normalized.append(
        np.array(predictions_n_normalized)
    )
    C_pre_normalized.append(
        np.array(predictions_c_normalized)
    )

V_true = v_chay_downsampled[:testLen]
N_true = n_chay_downsampled[:testLen]
C_true = c_chay_downsampled[:testLen]

V_pred = V_pre_normalized[0] * v_scale + v_mean
N_pred = N_pre_normalized[0] * n_scale + n_mean
C_pred = C_pre_normalized[0] * c_scale + c_mean


# ===================== Plotting =====================
fig_width = 2.5
fig_height = 2.5

label_font = 13
tick_font = 11
text_font = 11
line_w = 0.7

fig, axes = plt.subplots(
    3, 1,
    figsize=(fig_width, fig_height),
    dpi=600,
    sharex=True
)

t_true = (
    np.array(range(len(V_true))) * 0.01
    - drive_num * 0.01
)
t_pred = (
    np.array(range(drive_num, len(V_pred))) * 0.01
    - drive_num * 0.01
)

axes[0].plot(
    t_pred,
    V_true[drive_num:],
    "-",
    color="#0B3B5A",
    label="true",
    lw=line_w,
    alpha=1
)

axes[0].plot(
    t_pred,
    V_pred[drive_num - 1:-1],
    "-",
    color="#CE181E",
    label="predicted",
    lw=line_w,
    alpha=1
)

axes[0].set_ylabel(
    r"$V\,(\mathrm{mV})$",
    fontsize=label_font
)
axes[0].set_ylim(-63, -15)

axes[1].plot(
    t_pred,
    N_true[drive_num:],
    "-",
    color="#0B3B5A",
    label="true",
    lw=line_w,
    alpha=1
)

axes[1].plot(
    t_pred,
    N_pred[drive_num - 1:-1],
    "-",
    color="#CE181E",
    label="predicted",
    lw=line_w,
    alpha=1
)

axes[1].set_ylabel(r"$n$", fontsize=label_font)

axes[2].plot(
    t_pred,
    C_true[drive_num:],
    "-",
    color="#0B3B5A",
    label="true",
    lw=line_w,
    alpha=1
)

axes[2].plot(
    t_pred,
    C_pred[drive_num - 1:-1],
    "-",
    color="#CE181E",
    label="predicted",
    lw=line_w,
    alpha=1
)

axes[2].set_yticks([0.25, 0.26])
axes[2].set_ylabel(r"$C$", fontsize=label_font)
axes[2].set_xlabel(
    r"$t\,(\mathrm{s})$",
    fontsize=label_font
)
axes[2].set_xticks([0, 10, 20, 30])
axes[2].set_xlim(-1, 30)


for ax in axes:
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    ax.tick_params(
        axis="both",
        which="both",
        labelsize=tick_font,
        direction="out",
        length=3
    )

handles, labels = axes[0].get_legend_handles_labels()

fig.legend(
    handles,
    labels,
    loc="upper center",
    bbox_to_anchor=(0.7, 1.02),
    ncol=2,
    fontsize=8,
    handletextpad=0.3,
    columnspacing=1.0,
    frameon=False
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()


fig = plt.figure(
    figsize=(fig_width, fig_height),
    dpi=600,
    facecolor="white"
)

ax1 = fig.add_subplot(111, projection="3d")

fig.patch.set_facecolor("white")
ax1.set_facecolor("white")

ax1.xaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
ax1.yaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))
ax1.zaxis.set_pane_color((1.0, 1.0, 1.0, 1.0))

ax1.grid(True)

ax1.xaxis._axinfo["grid"]["color"] = (
    0.75, 0.75, 0.75, 1
)
ax1.yaxis._axinfo["grid"]["color"] = (
    0.75, 0.75, 0.75, 1
)
ax1.zaxis._axinfo["grid"]["color"] = (
    0.75, 0.75, 0.75, 1
)

ax1.xaxis._axinfo["grid"]["linewidth"] = 0.5
ax1.yaxis._axinfo["grid"]["linewidth"] = 0.5
ax1.zaxis._axinfo["grid"]["linewidth"] = 0.5

ax1.xaxis._axinfo["grid"]["linestyle"] = "-"
ax1.yaxis._axinfo["grid"]["linestyle"] = "-"
ax1.zaxis._axinfo["grid"]["linestyle"] = "-"

ax1.plot(
    V_true,
    N_true,
    C_true,
    color="#0B3B5A",
    label="true",
    lw=line_w,
    alpha=1
)

ax1.plot(
    V_pred[drive_num - 1:-1],
    N_pred[drive_num - 1:-1],
    C_pred[drive_num - 1:-1],
    color="#CE181E",
    label="predicted",
    lw=line_w,
    alpha=1
)

ax1.set_xlabel(
    r"$V\,(\mathrm{mV})$",
    fontsize=label_font,
    labelpad=-6
)
ax1.set_ylabel(
    r"$n$",
    fontsize=label_font,
    labelpad=-6
)
ax1.set_zlabel(
    r"$C$",
    fontsize=label_font,
    labelpad=-3
)

ax1.tick_params(
    axis="x",
    labelsize=tick_font,
    pad=-4
)
ax1.tick_params(
    axis="y",
    labelsize=tick_font,
    pad=-4
)
ax1.tick_params(
    axis="z",
    labelsize=tick_font,
    pad=0
)

ax1.legend(
    fontsize=8,
    loc="lower left",
    bbox_to_anchor=(0.05, 0.6),
    handletextpad=0.05,
    labelspacing=0.1,
    borderpad=0.05,
    frameon=False
)

ax1.view_init(elev=20, azim=45)

fig.subplots_adjust(
    left=0.2,
    right=0.95,
    bottom=0.1,
    top=0.95
)

plt.show()

