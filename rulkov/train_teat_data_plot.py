import pandas as pd
import matplotlib.pyplot as plt

train_df = pd.read_excel('Rulkov_neuron_data_standardized.xlsx', sheet_name='训练集')

plt.figure(figsize=(5, 4))

plt.subplot(2,1,1)
plt.plot(train_df['x_current'])
plt.ylabel('x', fontsize=14)
plt.tick_params(axis='both', labelsize=16)

plt.subplot(2,1,2)
plt.plot(train_df['gamma_ext'])
plt.ylabel('β', fontsize=14)
plt.xlabel('Time steps', fontsize=14)
plt.xlabel('Time steps', fontsize=14)
plt.tick_params(axis='both', labelsize=16)
plt.tight_layout()
plt.show()