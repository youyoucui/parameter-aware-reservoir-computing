import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from sklearn.preprocessing import StandardScaler

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False

# 加载训练数据
train_df = pd.read_excel('Rulkov_neuron_data_standardized.xlsx', sheet_name='训练集')

traindata = train_df[['x_current', 'gamma_ext']].values.T




# ===================== 参数设置 =====================
# # #optnew2
eig_rho = 0.9  # 谱半径
W_in_a = 1.5  # 输入层权重范围
leak = 0.3  # 漏泄率
reg = 1e-04  # 正则化系数
density = 0.1  # 隐藏层稀疏度

#opt_BO2
# eig_rho = 0.787 # 谱半径
# W_in_a = 1.3  # 输入层权重范围
# leak = 0.277  # 漏泄率
# reg = 9.8e-05  # 正则化系数
# density = 0.179  # 隐藏层稀疏度


resSize = 500  # 储备池规模
initLen = 1000          # 初始跳过长度
trainLen = traindata.shape[1] - 1
inSize = 2
outSize = 1
nonliner_num = 2  # 非线性项 x^2

# 新增：驱动步数参数
drive_num = 100  # 前200步使用真实值驱动

np.random.seed(1)

# 初始化权重矩阵
Win = (2.0 * np.random.rand(resSize, inSize) - 1.0) * W_in_a

# 随机稀疏连接矩阵
WW = np.zeros((resSize, resSize))
for i in range(resSize):
    for j in range(i, resSize):
        if np.random.rand() < density:
            val = 2.0 * np.random.rand() - 1.0
            WW[i, j] = val
            WW[j, i] = val

# 调整谱半径
rhoW = max(abs(np.linalg.eigvals(WW)))
W = WW * (eig_rho / rhoW)

# 构造训练数据
indata = traindata
all_X_parts = []  # 存储每个j的X部分
all_Yt_parts = []  # 存储每个j的Yt部分

for j in range(5):
    u_r = np.zeros((inSize, 1))
    x_r = 2 * np.random.rand(resSize, 1) - 1
    for _ in range(initLen):
        x_r = (1 - leak) * x_r + leak * np.tanh(np.dot(Win, u_r) + np.dot(W, x_r))

    x = x_r
    # 创建当前j的X数组
    X_j = np.zeros((nonliner_num * resSize + 1, trainLen // 5))

    for t in range(trainLen // 5):
        u = indata[:, j * (trainLen // 5) + t].reshape(-1, 1)
        x = (1 - leak) * x + leak * np.tanh(np.dot(Win, u) + np.dot(W, x))
        X_j[:, t] = np.vstack(([1], x, x ** 2)).flatten()

    # 切片后保存
    X_j_sliced = X_j[:, initLen:-1]
    Yt_j_sliced = indata[0:outSize, j * (trainLen // 5) + initLen + 1:(j + 1) * (trainLen // 5)]

    all_X_parts.append(X_j_sliced)
    all_Yt_parts.append(Yt_j_sliced)

# 拼接所有部分
X = np.hstack(all_X_parts)  # 水平拼接（按列拼接）
Yt = np.hstack(all_Yt_parts)

# 打乱顺序增强泛化
idx = np.random.permutation(X.shape[1])
X = X[:, idx]
Yt = Yt[:, idx]

# 训练输出权重 Wout
X_T = X.T

Wout = Yt @ X_T @ np.linalg.inv(X @ X_T + reg * np.eye(nonliner_num * resSize + 1))


def fun_Rulkov(n_points, npd, gamma, alpha=4.1):
    np.random.seed(1)
    x = np.zeros(n_points)


    # 初始条件
    x[0] = np.random.rand() * 0.1


    for t in range(n_points - 1):
        x[t + 1] = alpha / (1 + x[t] ** 2) + gamma


    return x[npd:]

# 预测长度设置
testLen = (500)  # 预测20000个点
# 生成HR模型测试数据
print("生成测试数据...")
total_time = 500
de_time = 1000
n_points = total_time + de_time


x = fun_Rulkov(n_points, de_time, gamma=0.12)

# 真实轨迹（标准化后）
data_hr_x_normalized = x[:testLen]

print(f"测试数据标准化后统计量:")
print(f"x: mean={np.mean(data_hr_x_normalized):.4f}, std={np.std(data_hr_x_normalized):.4f}")

# 预测
Y_pre_normalized = []

# 使用与训练数据相同的外部电流值
gamma_values = [0.12]

for k in range(len(gamma_values)):
    # 重新初始化储备池状态用于测试
    x_reservoir_test = 2 * np.random.rand(resSize, 1) - 1

    # 预测阶段
    predictions_x_normalized = []

    # 初始输入：测试集第一个点
    u = np.zeros((2, 1))
    u[0, 0] = data_hr_x_normalized[0]
    u[1, 0] = gamma_values[k]

    # 主预测循环
    for t in range(testLen):
        # 更新储备池状态
        x_reservoir_test = (1 - leak) * x_reservoir_test + leak * np.tanh(
            np.dot(Win, u) + np.dot(W, x_reservoir_test))

        # 预测输出
        y_pred = (Wout @ np.vstack(([1], x_reservoir_test, x_reservoir_test ** 2))).flatten()

        # 驱动阶段和自回归阶段切换
        if t < drive_num and t + 1 < len(data_hr_x_normalized):
            # 驱动阶段：使用真实值作为下一时刻输入
            u[0, 0] = data_hr_x_normalized[t + 1]  # 真实x值

        else:
            # 自回归阶段：使用预测值作为下一时刻输入
            u[0, 0] = y_pred[0]  # 预测x值

        # 外部电流始终使用真实值
        if t + 1 < len(data_hr_x_normalized):
            u[1, 0] = gamma_values[k]  # 使用固定的外部电流值

        predictions_x_normalized.append(y_pred[0])

    Y_pre_normalized.append(np.array(predictions_x_normalized))

X_true_normalized = data_hr_x_normalized[0:testLen]

# 在标准化空间内进行评估
X_pred_normalized = Y_pre_normalized[0]

# 计算RMSE（只计算自回归阶段的误差）
rmse_dynamic = np.sqrt(np.mean((X_pred_normalized[drive_num-1:-1] - X_true_normalized[drive_num:])**2))

print(f"动态预测RMSE (自回归阶段): {rmse_dynamic:.6f}")

# ===================== 绘制结果对比（在标准化空间）=====================
fig_width = 2
fig_height = 1.5

label_font = 13  # 坐标轴标签字体
tick_font = 11    # 坐标轴刻度字体
text_font = 11    # 图内文本/图例字体
line_w = 0.7     # 辅助线宽度

fig, ax = plt.subplots(1, 1, figsize=(fig_width, fig_height), dpi=600)

ax.plot(X_true_normalized[drive_num:], '-', color='#0B3B5A', lw=line_w, alpha=1)
ax.plot(X_true_normalized[drive_num:], 'o', color='#0B3B5A', label="true", lw=line_w, markersize=0.8, alpha=1)
ax.plot(X_pred_normalized[drive_num-1:-1], '-', color='#CE181E',lw=line_w, alpha=1)
ax.plot(X_pred_normalized[drive_num-1:-1], 'o', color='#CE181E', label="predicted", lw=line_w, markersize=0.8, alpha=1)

# ax.axvline(x=drive_num, color='black', linestyle=':', linewidth=line_w)
ax.spines['right'].set_visible(False)
ax.spines['top'].set_visible(False)
ax.set_xlabel(r'$k$', fontsize=label_font)
ax.set_ylabel(r'$x$', fontsize=label_font)

# ax.legend(fontsize=8, loc='upper right',
#             bbox_to_anchor=(1.0, 1.05),
#           handletextpad=0.05, labelspacing=0.1,
#          borderpad=0.05,frameon=False)
ax.legend(fontsize=8, loc='lower right',
           bbox_to_anchor=(1.0, -0.05),
          handletextpad=0.05, labelspacing=0.1,
         borderpad=0.05,
          frameon=False)

# ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax.set_xlim(-1, 50)
ax.set_ylim(-2.1, 4)
ax.set_yticks([-2, 1, 4])
ax.set_xticks([0, 25, 50])
ax.xaxis.set_minor_locator(AutoMinorLocator(2))  # 每个主刻度间隔一分为二
ax.yaxis.set_minor_locator(AutoMinorLocator(2))
ax.tick_params(axis='both', which='both',
               labelsize=tick_font,
               direction='out',  # 刻度线朝内
               length=3,  # 主刻度线长度
               )
plt.tight_layout()
# plt.savefig('prediction.pdf', bbox_inches='tight', dpi=300)
plt.savefig('E:/pythonProject1/Rulkov1D/Rulkov1D39/结果/39/time_pre/GS_no_open_loop/β=0.12.pdf', bbox_inches='tight', dpi=600)
plt.show()
fig, ax1 = plt.subplots(1, 1, figsize=(fig_width, fig_height), dpi=600)

ax1.plot(X_true_normalized[drive_num-1:-1],
        X_true_normalized[drive_num :], 'o', color='#0B3B5A', label="true", markersize=0.8, alpha=1)

ax1.plot(X_pred_normalized[drive_num-2:-2],
        X_pred_normalized[drive_num-1:-1], 'o', color='#CE181E', label="predicted", markersize=0.8, alpha=1)


ax1.set_xlabel(r'$x\,(\mathrm{k})$', fontsize=label_font)
ax1.set_ylabel(r'$x\,(\mathrm{k+1})$', fontsize=label_font)
ax1.spines['right'].set_visible(False)
ax1.spines['top'].set_visible(False)

ax1.legend(fontsize=8, loc='lower left', handletextpad=0.05, labelspacing=0.1,
    borderpad=0.05,frameon=False)

# ax1.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax1.set_xlim(-2, 4)
ax1.set_ylim(-2, 4)
ax1.set_yticks([-2, 1, 4])
ax1.set_xticks([-2, 1, 4])
ax1.xaxis.set_minor_locator(AutoMinorLocator(2))  # 每个主刻度间隔一分为二
ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
ax1.tick_params(axis='both', which='both',
               labelsize=tick_font,
               direction='out',  # 刻度线朝内
               length=3,  # 主刻度线长度
               )
plt.tight_layout()
# plt.savefig('prediction.pdf', bbox_inches='tight', dpi=300)
plt.savefig('E:/pythonProject1/Rulkov1D/Rulkov1D39/结果/39/time_pre/GS_no_open_loop/β2D=0.12.pdf', bbox_inches='tight', dpi=600)
plt.show()

# 打印阶段统计信息
print(f"\n预测阶段统计:")
print(f"驱动阶段: 前 {drive_num} 步 (使用真实值校正)")
print(f"自回归阶段: 第 {drive_num + 1} 到 {testLen} 步 (使用预测值反馈)")
print(f"总预测步数: {testLen}")
print(f"评估RMSE的步数: {testLen - drive_num} (自回归阶段)")