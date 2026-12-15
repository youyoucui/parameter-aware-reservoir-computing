import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


def chay_rhs(v, n, c, Vc,
             gi=1800, gkv=1700, gkc=17, gl=7,
             Vi=100, Vk=-75, Vl=-40,
             lambda_n=221, tao_c=0.27, kc=33 / 180):

    an = (0.01 * (20 + v)) / (1 - np.exp(-0.1 * v - 2))
    am = (0.1 * (25 + v)) / (1 - np.exp(-0.1 * v - 2.5))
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
        m_inf ** 3 * h_inf * (Vc - v) - kc * c
    )

    return dv, dn, dc


def fun_chay(n_points, npd, dt, Vc,
             gi=1800, gkv=1700, gkc=17, gl=7,
             Vi=100, Vk=-75, Vl=-40,
             lambda_n=221, tao_c=0.27, kc=33 / 180):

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
            vi, ni, ci, Vc,
            gi, gkv, gkc, gl,
            Vi, Vk, Vl,
            lambda_n, tao_c, kc
        )

        k2v, k2n, k2c = chay_rhs(
            vi + 0.5 * dt * k1v,
            ni + 0.5 * dt * k1n,
            ci + 0.5 * dt * k1c,
            Vc,
            gi, gkv, gkc, gl,
            Vi, Vk, Vl,
            lambda_n, tao_c, kc
        )

        k3v, k3n, k3c = chay_rhs(
            vi + 0.5 * dt * k2v,
            ni + 0.5 * dt * k2n,
            ci + 0.5 * dt * k2c,
            Vc,
            gi, gkv, gkc, gl,
            Vi, Vk, Vl,
            lambda_n, tao_c, kc
        )

        k4v, k4n, k4c = chay_rhs(
            vi + dt * k3v,
            ni + dt * k3n,
            ci + dt * k3c,
            Vc,
            gi, gkv, gkc, gl,
            Vi, Vk, Vl,
            lambda_n, tao_c, kc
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


npd = 50000
train_size = 40000
test_size = 10000
n_points = npd + train_size + test_size
dt = 0.001
downsample_step = 10

Vc_list = [120, 105, 90, 75, 58, 40]


train_dfs = []
test_dfs = []

print("Generating and splitting Chay neuron data...")

for i, Vc in enumerate(Vc_list, start=1):
    print(f"  -> Generating data group {i}, Vc = {Vc}")

    v, n, c = fun_chay(n_points + 1, npd, dt, Vc)

    v = v[::downsample_step]
    n = n[::downsample_step]
    c = c[::downsample_step]
    Vc_arr = np.full_like(v, Vc)

    # Target: values at the next time step
    v_next = v[1:]
    n_next = n[1:]
    c_next = c[1:]

    # Inputs: values at the current time step
    v_current = v[:-1]
    n_current = n[:-1]
    c_current = c[:-1]
    Vc_current = Vc_arr[:-1]

    df = pd.DataFrame({
        "v_current": v_current,
        "n_current": n_current,
        "c_current": c_current,
        "vc": 0.01 * Vc_current,
        "v_next": v_next,
        "n_next": n_next,
        "c_next": c_next
    })

    # Split into training and test sets
    df_train = df.iloc[:train_size // downsample_step]
    df_test = df.iloc[
        train_size // downsample_step:
        (train_size + test_size) // downsample_step
    ]

    train_dfs.append(df_train)
    test_dfs.append(df_test)



train_df = pd.concat(train_dfs, ignore_index=True)
test_df = pd.concat(test_dfs, ignore_index=True)

# =================== Standardization ===================
scaler_v = StandardScaler()
scaler_n = StandardScaler()
scaler_c = StandardScaler()

scaler_v.fit(train_df[["v_current"]].values)
scaler_n.fit(train_df[["n_current"]].values)
scaler_c.fit(train_df[["c_current"]].values)

norm_params_df = pd.DataFrame([{
    "v.mean": scaler_v.mean_[0],
    "v.scale": scaler_v.scale_[0],
    "n.mean": scaler_n.mean_[0],
    "n.scale": scaler_n.scale_[0],
    "c.mean": scaler_c.mean_[0],
    "c.scale": scaler_c.scale_[0],
}])

norm_params_df.to_excel(
    "normalization_params.xlsx",
    index=False
)

# Standardize the training set
train_df["v_current"] = scaler_v.transform(
    train_df[["v_current"]].values
)
train_df["n_current"] = scaler_n.transform(
    train_df[["n_current"]].values
)
train_df["c_current"] = scaler_c.transform(
    train_df[["c_current"]].values
)

train_df["v_next"] = scaler_v.transform(
    train_df[["v_next"]].values
)
train_df["n_next"] = scaler_n.transform(
    train_df[["n_next"]].values
)
train_df["c_next"] = scaler_c.transform(
    train_df[["c_next"]].values
)

# Standardize the test set
test_df["v_current"] = scaler_v.transform(
    test_df[["v_current"]].values
)
test_df["n_current"] = scaler_n.transform(
    test_df[["n_current"]].values
)
test_df["c_current"] = scaler_c.transform(
    test_df[["c_current"]].values
)

test_df["v_next"] = scaler_v.transform(
    test_df[["v_next"]].values
)
test_df["n_next"] = scaler_n.transform(
    test_df[["n_next"]].values
)
test_df["c_next"] = scaler_c.transform(
    test_df[["c_next"]].values
)


full_df = pd.concat([train_df, test_df], ignore_index=True)

# =================== Save to Excel ===================
output_file = "chay_neuron_data_standardized.xlsx"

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
