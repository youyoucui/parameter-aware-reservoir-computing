import numpy as np
import pandas as pd
import time
import pickle
import matplotlib.pyplot as plt

# ===================== Plot settings =====================
plt.rcParams["font.sans-serif"] = ["Arial"]
plt.rcParams["axes.unicode_minus"] = False

# ===================== ESN section =====================
print("Starting ESN computation...")

# Load the data
train_df = pd.read_excel(
    "hr_neuron_data_standardized.xlsx",
    sheet_name="Training Set (Standardized)"
)

traindata = train_df[
    ["x_current", "y_current", "z_current", "I_ext"]
].values.T

df = pd.read_excel("normalization_params.xlsx")

# Extract the standardization parameters
x_mean = df["x.mean"].iloc[0]
x_scale = df["x.scale"].iloc[0]
y_mean = df["y.mean"].iloc[0]
y_scale = df["y.scale"].iloc[0]
z_mean = df["z.mean"].iloc[0]
z_scale = df["z.scale"].iloc[0]

# ===================== Parameter settings =====================

eig_rho = 0.7
W_in_a = 0.1
leak = 0.3
reg = 10 ** (-2)
density = 0.2


resSize = 1000
initLen = 1000
trainLen = traindata.shape[1] - 1
inSize = 4
outSize = 3
nonliner_num = 2
num_segments = 4
segment_length = trainLen // num_segments

np.random.seed(1)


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



indata = traindata
all_X_parts = []
all_Yt_parts = []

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
                np.dot(Win, u_r) + np.dot(W, x_r)
            )
        )

    x = x_r

    X_seg = np.zeros(
        (nonliner_num * resSize + 1, segment_length)
    )

    for t in range(segment_length):
        u = indata[
            :, seg * segment_length + t
        ].reshape(-1, 1)

        x = (
            (1 - leak) * x
            + leak
            * np.tanh(
                np.dot(Win, u) + np.dot(W, x)
            )
        )

        X_seg[:, t] = np.vstack(
            ([1], x, x ** 2)
        ).flatten()

    if segment_length > initLen:
        X_seg_sliced = X_seg[:, initLen:-1]
    else:
        X_seg_sliced = X_seg[:, :-1]

    if segment_length > initLen + 1:
        Yt_seg_sliced = indata[
            0:outSize,
            seg * segment_length + initLen + 1:
            (seg + 1) * segment_length
        ]
    else:
        Yt_seg_sliced = indata[
            0:outSize,
            seg * segment_length:
            (seg + 1) * segment_length
        ]

    all_X_parts.append(X_seg_sliced)
    all_Yt_parts.append(Yt_seg_sliced)



X = np.hstack(all_X_parts)
Yt = np.hstack(all_Yt_parts)

idx = np.random.permutation(X.shape[1])
X = X[:, idx]
Yt = Yt[:, idx]

# Train the output weights
X_T = X.T
Wout = (
    Yt
    @ X_T
    @ np.linalg.inv(
        X @ X_T
        + reg * np.eye(nonliner_num * resSize + 1)
    )
)

# ===================== Bifurcation prediction and ISI calculation =====================

predicted_bif = []
isi_values = []

x_predictions = []

I_values = np.arange(1.95, 4, 0.01)
n_I = len(I_values)
testLen = 25000

x = 2 * np.random.rand(resSize, 1) - 1
y = Wout @ np.vstack(([1], x, x ** 2))
start_time = time.time()

for k in range(n_I):
    if (k + 1) % 500 == 0:
        print(
            f"Processing progress: {k + 1}/{n_I} "
            f"({(k + 1) / n_I * 100:.1f}%)"
        )

    u = np.zeros((4, 1))
    u[0:3, 0] = y[:, 0]
    u[3, 0] = I_values[k]

    Y = np.zeros((outSize, testLen))

    warmup_steps = 200

    for warm_step in range(warmup_steps):
        x = (
            (1 - leak) * x
            + leak
            * np.tanh(
                np.dot(Win, u) + np.dot(W, x)
            )
        )

        y = Wout @ np.vstack(([1], x, x ** 2))
        Y[:, warm_step % testLen] = y.flatten()

        u[0, 0] = y[0, 0]
        u[1, 0] = y[1, 0]
        u[2, 0] = y[2, 0]
        u[3, 0] = I_values[k]

    for t in range(testLen):
        x = (
            (1 - leak) * x
            + leak
            * np.tanh(
                np.dot(Win, u) + np.dot(W, x)
            )
        )

        y = Wout @ np.vstack(([1], x, x ** 2))
        Y[:, t] = y[:, 0]

        u[0, 0] = y[0, 0]
        u[1, 0] = y[1, 0]
        u[2, 0] = y[2, 0]
        u[3, 0] = I_values[k]

    transient_remove = 5000
    stable_data = Y[:, transient_remove:]

    # Convert the normalized predictions to physical values
    XY = Y[0, :] * x_scale + x_mean
    predicted_bif.append(stable_data.flatten())

    # Save the predicted x values
    x_predictions.append({
        "I_ext": I_values[k],
        "x_predicted": XY,  # Complete predicted x sequence
        "x_stable": XY[transient_remove:]  # Predicted x after transients
    })

    sig = XY[transient_remove:]
    t_sig = np.arange(transient_remove, testLen)
    spike_times = []

    for i in range(len(sig) - 1):
        if sig[i] <= 0.5 and sig[i + 1] > 0.5:
            t1 = t_sig[i]
            t2 = t_sig[i + 1]
            spike_times.append(0.1 * t1)

    if len(spike_times) >= 2:
        isi = np.diff(spike_times)
        isi_values.append(isi)
    else:
        isi_values.append(np.array([]))


I_scatter_esn, ISI_scatter_esn = [], []

for i, isi_list in enumerate(isi_values):
    if len(isi_list) > 0:
        I_scatter_esn.extend(
            [I_values[i]] * len(isi_list)
        )
        ISI_scatter_esn.extend(isi_list)

print("ESN computation complete.")

# Save the ESN prediction results
esn_results = {
    "I_scatter_esn": I_scatter_esn,
    "ISI_scatter_esn": ISI_scatter_esn,
    "I_values": I_values,
    "isi_values": isi_values,
    "x_predictions": x_predictions,
}

with open("esn_prediction_results_GS.pkl", "wb") as f:
    pickle.dump(esn_results, f)

print(
    "ESN prediction results saved to "
    "'esn_prediction_results_GS.pkl'"
)