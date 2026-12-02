import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# =================== HR 神经元模型定义 ===================
def fun_Rulkov(n_points, npd, alpha, gamma):
    np.random.seed(1)
    x = np.zeros(n_points)
    # 初始条件
    x[0] = np.random.rand() * 0.1

    for t in range(n_points - 1):
        x[t + 1] = alpha / (1 + x[t] ** 2) + gamma

    return x[npd:]


# =================== 参数设置 ===================
train_size = 2000  # 每组训练集样本数
test_size = 500   # 每组测试集样本数
npd = 1000          # 暂态步数
n_points = npd + train_size + test_size



# 四组参数（不同放电模式）
params_list = [
    (4.1, -2.3),
    (4.1, -1.6),
    (4.1, -0.7),
    (4.1, 0.1),
    (4.1, 0.95),
]

# =================== 生成并划分每个参数组的数据 ===================
train_dfs = []
test_dfs = []

print("开始生成并划分 HR 神经元数据...")

for i, params in enumerate(params_list, start=1):
    print(f"  -> 生成第 {i} 组数据, gamma_ext = {params[1]}")

    # 生成完整序列
    x = fun_Rulkov(n_points + 1, npd, *params)
    gamma_ext = np.full_like(x, params[1])

    # 目标（下一时刻）
    x_next = x[1:]

    # 输入（当前时刻）
    x_current = x[:-1]
    gamma_current = gamma_ext[:-1]

    # 组合 DataFrame
    df = pd.DataFrame({
        'x_current': x_current,
        'gamma_ext': gamma_current,
        'x_next': x_next,
    })

    # 划分训练/测试集
    df_train = df.iloc[:train_size]
    df_test = df.iloc[train_size:
                      (train_size + test_size)]

    train_dfs.append(df_train)
    test_dfs.append(df_test)

# =================== 合并所有组的数据 ===================
train_df = pd.concat(train_dfs, ignore_index=True)
test_df = pd.concat(test_dfs, ignore_index=True)

print(f"\n合并后训练集样本数: {len(train_df)}")
print(f"合并后测试集样本数: {len(test_df)}")



# =================== 合并完整数据 ===================
full_df = pd.concat([train_df, test_df], ignore_index=True)

# =================== 保存到 Excel ===================
output_file = 'Rulkov_neuron_data_standardized.xlsx'
with pd.ExcelWriter(output_file) as writer:
    train_df.to_excel(writer, sheet_name='训练集', index=False)
    test_df.to_excel(writer, sheet_name='测试集', index=False)
    full_df.to_excel(writer, sheet_name='完整数据', index=False)

print(f"\n数据已保存到 {output_file}")






