import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# =================== HR neuron model definition ===================
def fun_hr(n_points, npd, dt, a, b, c, d, s, x_r, r, I_ext):
    np.random.seed(1)

    x = np.zeros(n_points)
    y = np.zeros(n_points)
    z = np.zeros(n_points)

    # Initial conditions
    x[0] = np.random.rand() * 0.1
    y[0] = np.random.rand() * 0.1
    z[0] = np.random.rand() * 0.1

    # Euler integration
    for t in range(n_points - 1):
        dx = (
            y[t]
            - a * x[t] ** 3
            + b * x[t] ** 2
            - z[t]
            + I_ext
        )
        dy = c - d * x[t] ** 2 - y[t]
        dz = r * (s * (x[t] - x_r) - z[t])

        x[t + 1] = x[t] + dx * dt
        y[t + 1] = y[t] + dy * dt
        z[t + 1] = z[t] + dz * dt

    return x[npd:], y[npd:], z[npd:]


# =================== Parameter settings ===================
train_size = 500000       # Number of training samples per group
test_size = 100000        # Number of test samples per group
npd = 2000000             # Number of transient steps
n_points = npd + train_size + test_size
dt = 0.001
downsample_step = 100     # Downsampling step

# Four parameter sets corresponding to different firing modes
params_list = [
    (1.0, 3.0, 1.0, 5.0, 4.0, -1.6, 0.006, 3.6),
    (1.0, 3.0, 1.0, 5.0, 4.0, -1.6, 0.006, 3.1),
    (1.0, 3.0, 1.0, 5.0, 4.0, -1.6, 0.006, 2.5),
    (1.0, 3.0, 1.0, 5.0, 4.0, -1.6, 0.006, 2.0),
]

# =================== Generate and split data for each parameter set ===================
train_dfs = []
test_dfs = []

print("Generating and splitting HR neuron data...")

for i, params in enumerate(params_list, start=1):
    print(
        f"  -> Generating data group {i}, "
        f"I_ext = {params[7]}"
    )

    # Generate the complete sequence
    x, y, z = fun_hr(
        n_points + 1,
        npd,
        dt,
        *params
    )

    # Downsampling
    x = x[::downsample_step]
    y = y[::downsample_step]
    z = z[::downsample_step]
    I_ext = np.full_like(x, params[7])

    # Target values at the next time step
    x_next = x[1:]
    y_next = y[1:]
    z_next = z[1:]

    # Input values at the current time step
    x_current = x[:-1]
    y_current = y[:-1]
    z_current = z[:-1]
    I_current = I_ext[:-1]

    # Create the DataFrame
    df = pd.DataFrame({
        "x_current": x_current,
        "y_current": y_current,
        "z_current": z_current,
        "I_ext": I_current,
        "x_next": x_next,
        "y_next": y_next,
        "z_next": z_next,
    })

    # Split into training and test sets
    df_train = df.iloc[
        :train_size // downsample_step
    ]
    df_test = df.iloc[
        train_size // downsample_step:
        (train_size + test_size) // downsample_step
    ]

    train_dfs.append(df_train)
    test_dfs.append(df_test)


# =================== Merge data from all groups ===================
train_df = pd.concat(train_dfs, ignore_index=True)
test_df = pd.concat(test_dfs, ignore_index=True)

print(
    f"\nNumber of samples in the merged training set: "
    f"{len(train_df)}"
)
print(
    f"Number of samples in the merged test set: "
    f"{len(test_df)}"
)

scaler_x = StandardScaler()
scaler_y = StandardScaler()
scaler_z = StandardScaler()

# Fit the scalers using the training set
scaler_x.fit(train_df[["x_current"]].values)
scaler_y.fit(train_df[["y_current"]].values)
scaler_z.fit(train_df[["z_current"]].values)

norm_params_df = pd.DataFrame([{
    "x.mean": scaler_x.mean_[0],
    "x.scale": scaler_x.scale_[0],
    "y.mean": scaler_y.mean_[0],
    "y.scale": scaler_y.scale_[0],
    "z.mean": scaler_z.mean_[0],
    "z.scale": scaler_z.scale_[0],
}])

norm_params_df.to_excel(
    "normalization_params.xlsx",
    index=False
)

# Standardize the training set
train_df["x_current"] = scaler_x.transform(
    train_df[["x_current"]].values
)
train_df["y_current"] = scaler_y.transform(
    train_df[["y_current"]].values
)
train_df["z_current"] = scaler_z.transform(
    train_df[["z_current"]].values
)

train_df["x_next"] = scaler_x.transform(
    train_df[["x_next"]].values
)
train_df["y_next"] = scaler_y.transform(
    train_df[["y_next"]].values
)
train_df["z_next"] = scaler_z.transform(
    train_df[["z_next"]].values
)

# Standardize the test set using training-set statistics
test_df["x_current"] = scaler_x.transform(
    test_df[["x_current"]].values
)
test_df["y_current"] = scaler_y.transform(
    test_df[["y_current"]].values
)
test_df["z_current"] = scaler_z.transform(
    test_df[["z_current"]].values
)

test_df["x_next"] = scaler_x.transform(
    test_df[["x_next"]].values
)
test_df["y_next"] = scaler_y.transform(
    test_df[["y_next"]].values
)
test_df["z_next"] = scaler_z.transform(
    test_df[["z_next"]].values
)


# =================== Merge the complete dataset ===================
full_df = pd.concat([train_df, test_df], ignore_index=True)

# =================== Save to Excel ===================
output_file = "hr_neuron_data_standardized.xlsx"

with pd.ExcelWriter(output_file) as writer:
    train_df.to_excel(
        writer,
        sheet_name="Training Set (Standardized)",
        index=False
    )
    test_df.to_excel(
        writer,
        sheet_name="Test Set (Standardized)",
        index=False
    )
    full_df.to_excel(
        writer,
        sheet_name="Full Data (Standardized)",
        index=False
    )

print(f"\nData saved to {output_file}")

# =================== Output standardization parameters ===================
print("\nStandardization parameters:")
print(
    f"x_current -> mean: {scaler_x.mean_[0]:.6f}, "
    f"standard deviation: {scaler_x.scale_[0]:.6f}"
)
print(
    f"y_current -> mean: {scaler_y.mean_[0]:.6f}, "
    f"standard deviation: {scaler_y.scale_[0]:.6f}"
)
print(
    f"z_current -> mean: {scaler_z.mean_[0]:.6f}, "
    f"standard deviation: {scaler_z.scale_[0]:.6f}"
)