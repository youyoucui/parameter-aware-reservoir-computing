import numpy as np
import pandas as pd
import pickle
import time
import warnings
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from itertools import product

warnings.filterwarnings("ignore")

start = time.time()

# ===============================
# Data loading
# ===============================
train_df = pd.read_excel(
    "chay_neuron_data_standardized.xlsx",
    sheet_name="Training Set (Standardized)"
)

test_df = pd.read_excel(
    "chay_neuron_data_standardized.xlsx",
    sheet_name="Test Set (Standardized)"
)

X_train = train_df[
    ["v_current", "n_current", "c_current", "vc"]
].values.T

Yt_train = train_df[
    ["v_next", "n_next", "c_next"]
].values.T

X_test = test_df[
    ["v_current", "n_current", "c_current", "vc"]
].values.T

Yt_test = test_df[
    ["v_next", "n_next", "c_next"]
].values.T

print(
    f"Training set shapes: "
    f"X_train {X_train.shape}, "
    f"Yt_train {Yt_train.shape}"
)
print(
    f"Test set shapes: "
    f"X_test {X_test.shape}, "
    f"Yt_test {Yt_test.shape}"
)



def multivariate_rmse(y_pred, y_true):
    if np.any(np.isnan(y_pred)) or np.any(np.isinf(y_pred)):
        return float("inf")

    rmse_each = [
        np.sqrt(
            mean_squared_error(
                y_true[i, :],
                y_pred[i, :]
            )
        )
        for i in range(y_true.shape[0])
    ]

    return np.mean(rmse_each)


def target_rc(
    density,
    eig_rho,
    leak,
    reg,
    W_in_a,
    iter_time=10,
    proportion=0.8
):
    # Parameter settings
    drive_num = 200
    initLen = 1000
    nonliner_num = 2

    rmse_all = []
    resSize = 1000
    inSize, outSize = 4, 3
    num_segments = 6

    trainLen = X_train.shape[1]
    segment_length = trainLen // num_segments

    reg = 10 ** reg

    for seed in range(iter_time):
        np.random.seed(seed)
        Win = (
            2 * np.random.rand(resSize, inSize) - 1
        ) * W_in_a

        WW = np.zeros((resSize, resSize))
        for i in range(resSize):
            for j in range(i, resSize):
                if np.random.rand() < density:
                    val = 2.0 * np.random.rand() - 1.0
                    WW[i, j] = val
                    WW[j, i] = val
        rhoW = max(abs(np.linalg.eigvals(WW)))
        W = (
            WW * (eig_rho / rhoW)
            if rhoW > 0
            else WW
        )

        all_X_parts = []
        all_Yt_parts = []

        for seg in range(num_segments):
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

            if segment_length > initLen:
                X_seg_sliced = X_seg[:, initLen:]
            else:
                X_seg_sliced = X_seg

            if segment_length > initLen:
                Yt_seg_sliced = Yt_train[
                    0:outSize,
                    seg * segment_length + initLen:
                    (seg + 1) * segment_length
                ]
            else:
                Yt_seg_sliced = Yt_train[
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
        X_T = X.T

        covariance = (
            X @ X_T
            + reg * np.eye(nonliner_num * resSize + 1)
        )
        Wout = Yt @ X_T @ np.linalg.pinv(covariance)


        testLen = X_test.shape[1]
        segment_test_length = testLen // num_segments
        segment_rmse_all = []

        for i in range(num_segments):
            preds = []
            u_current = X_test[
                :, i * segment_test_length
            ].reshape(-1, 1)

            x = 2 * np.random.rand(resSize, 1) - 1

            for t in range(segment_test_length):
                x = (
                    (1 - leak) * x
                    + leak
                    * np.tanh(
                        Win @ u_current + W @ x
                    )
                )

                y_pred = Wout @ np.vstack(
                    ([1], x, x ** 2)
                )

                if t < drive_num:
                    u_current[0, 0] = Yt_test[
                        0,
                        i * segment_test_length + t
                    ]
                    u_current[1, 0] = Yt_test[
                        1,
                        i * segment_test_length + t
                    ]
                    u_current[2, 0] = Yt_test[
                        2,
                        i * segment_test_length + t
                    ]

                else:
                    u_current[0, 0] = y_pred[0, 0]
                    u_current[1, 0] = y_pred[1, 0]
                    u_current[2, 0] = y_pred[2, 0]

                if t + 1 < segment_test_length:
                    u_current[3, 0] = X_test[
                        3,
                        i * segment_test_length + t + 1
                    ]

                preds.append(y_pred.flatten())

            preds = np.array(preds).T

            if segment_test_length > drive_num:
                y_pred_eval = preds[:, drive_num:]
                y_true_eval = Yt_test[
                    :,
                    i * segment_test_length + drive_num:
                    (i + 1) * segment_test_length
                ]
            else:
                y_pred_eval = preds
                y_true_eval = Yt_test[
                    :,
                    i * segment_test_length:
                    (i + 1) * segment_test_length
                ]

            seg_rmse = multivariate_rmse(
                y_pred_eval,
                y_true_eval
            )
            segment_rmse_all.append(seg_rmse)

        rmse = np.mean(segment_rmse_all)
        rmse_all.append(rmse)

    rmse_mean = np.average(
        sorted(rmse_all)[
            :int(proportion * iter_time)
        ]
    )

    print(
        f"  density={density:.4f} | "
        f"rho={eig_rho:.3f} | "
        f"leak={leak:.3f} | "
        f"reg={reg:.2e} | "
        f"Win_a={W_in_a:.2f} "
        f"→ RMSE={rmse_mean:.6f}"
    )

    return (
        1 / rmse_mean
        if rmse_mean < 1e8
        else -1e6
    )


# ===============================
# Grid-search parameter ranges
# ===============================
param_grid = {
    "density": [0.01, 0.05, 0.1, 0.15, 0.2],
    "eig_rho": [0.1, 0.3, 0.5, 0.7, 0.9, 1.1],
    "leak": [0.1, 0.3, 0.5, 0.7, 0.9, 1],
    "reg": [-8, -6, -4, -2],
    "W_in_a": [0.1, 0.5, 1, 1.5, 2],
}

keys = list(param_grid.keys())
combinations = list(
    product(
        *(param_grid[k] for k in keys)
    )
)

print(
    f"\nStarting grid search... "
    f"{len(combinations)} parameter combinations "
    f"in total"
)
print(
    "Each combination is evaluated with 10 random "
    "seeds; the worst 20% are discarded before averaging.\n"
)

best_score = -np.inf
best_params = None
results = []

for idx, values in enumerate(combinations, 1):
    params = dict(zip(keys, values))

    print(
        f"[{idx}/{len(combinations)}] ",
        end=""
    )

    score = target_rc(
        **params,
        iter_time=10,
        proportion=0.8
    )

    results.append({
        "params": params,
        "score": score,
        "rmse": 1 / score if score > 0 else np.inf,
    })

    if score > best_score:
        best_score = score
        best_params = params
        print(
            f"  <- new best! "
            f"RMSE = {1 / score:.6f}"
        )
    else:
        print("")

# ===============================
# Save the results
# ===============================
save_dict = {
    "best_params": best_params,
    "best_score": best_score,
    "best_rmse": 1 / best_score,
    "all_results": results,
}

with open(
        "chay_rc_grid_search_results.pkl",
    "wb"
) as f:
    pickle.dump(save_dict, f)

print("\n=== Best grid-search parameters ===")
print(f"Params: {best_params}")
print(
    f"Best RMSE (mean after discarding the worst 20%): "
    f"{1 / best_score:.6f}"
)

# ===============================
# Final validation using all 10 runs without discarding any
# ===============================
print(
    "\n=== Final validation with the best parameters "
    "(iter_time=10, proportion=1.0) ==="
)

final_score = target_rc(
    **best_params,
    iter_time=10,
    proportion=1.0
)

final_rmse = 1 / final_score
print(f"Final validation RMSE: {final_rmse:.6f}")


# Plot the RMSE curves for all parameter combinations
plt.figure(figsize=(12, 6))

rmse_list = [r["rmse"] for r in results]

plt.plot(
    range(1, len(rmse_list) + 1),
    rmse_list,
    "o-",
    linewidth=1.5,
    markersize=3,
    alpha=0.7
)

plt.xlabel(
    "Parameter combination index",
    fontsize=12
)
plt.ylabel(
    "RMSE (mean after discarding the worst 20%)",
    fontsize=12
)
plt.title(
    "Grid search - HR neuron reservoir performance",
    fontsize=14
)
plt.grid(True, alpha=0.3)

# Mark the best result
best_idx = np.argmin(rmse_list)

plt.plot(
    best_idx + 1,
    rmse_list[best_idx],
    "r*",
    markersize=12,
    label=f"Best RMSE={rmse_list[best_idx]:.6f}"
)

plt.legend()
plt.tight_layout()


end = time.time()
print(
    f"\nTotal runtime: "
    f"{end - start:.2f} seconds"
)

plt.show()