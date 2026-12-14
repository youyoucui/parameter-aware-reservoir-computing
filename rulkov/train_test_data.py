import numpy as np
import pandas as pd

# =================== Rulkov neuron model definition ===================
def fun_Rulkov(n_points, npd, alpha, gamma):
    np.random.seed(1)
    x = np.zeros(n_points)
    x[0] = np.random.rand() * 0.1

    for t in range(n_points - 1):
        x[t + 1] = alpha / (1 + x[t] ** 2) + gamma

    return x[npd:]


# =================== Parameter settings ===================
train_size = 2000  # Number of training samples per group
test_size = 500    # Number of test samples per group
npd = 1000         # Number of transient steps
n_points = npd + train_size + test_size


# Five parameter sets corresponding to different firing modes
params_list = [
    (4.1, -2.3),
    (4.1, -1.6),
    (4.1, -0.7),
    (4.1, 0.1),
    (4.1, 0.95),
]

# =================== Generate and split data for each parameter set ===================
train_dfs = []
test_dfs = []

print("Generating and splitting Rulkov neuron data...")

for i, params in enumerate(params_list, start=1):
    print(f"  -> Generating data group {i}, gamma_ext = {params[1]}")

    x = fun_Rulkov(n_points + 1, npd, *params)
    gamma_ext = np.full_like(x, params[1])

    # Target: the next time step
    x_next = x[1:]

    # Inputs: the current time step
    x_current = x[:-1]
    gamma_current = gamma_ext[:-1]

    df = pd.DataFrame({
        "x_current": x_current,
        "gamma_ext": gamma_current,
        "x_next": x_next,
    })

    # Split into training and test sets
    df_train = df.iloc[:train_size]
    df_test = df.iloc[train_size:train_size + test_size]

    train_dfs.append(df_train)
    test_dfs.append(df_test)

# =================== Merge data from all groups ===================
train_df = pd.concat(train_dfs, ignore_index=True)
test_df = pd.concat(test_dfs, ignore_index=True)

print(f"\nNumber of samples in the merged training set: {len(train_df)}")
print(f"Number of samples in the merged test set: {len(test_df)}")


# =================== Merge the complete dataset ===================
full_df = pd.concat([train_df, test_df], ignore_index=True)

# =================== Save to Excel ===================
output_file = "Rulkov_neuron_data_standardized.xlsx"

with pd.ExcelWriter(output_file) as writer:
    train_df.to_excel(writer, sheet_name="Training Set", index=False)
    test_df.to_excel(writer, sheet_name="Test Set", index=False)
    full_df.to_excel(writer, sheet_name="Full Data", index=False)

print(f"\nData saved to {output_file}")

