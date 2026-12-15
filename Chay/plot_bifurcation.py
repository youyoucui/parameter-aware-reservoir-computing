import numpy as np
import matplotlib.pyplot as plt
import pickle
from matplotlib.ticker import AutoMinorLocator
# ===================== 图形设置 =====================
plt.rcParams['font.sans-serif'] = ['Arial']
plt.rcParams['axes.unicode_minus'] = False


with open('esn_prediction_results_GS.pkl', 'rb') as f:
    esn_results = pickle.load(f)



I_scatter_esn = np.asarray(esn_results['I_scatter_esn']) / 0.01
ISI_scatter_esn = esn_results['ISI_scatter_esn']


fig_width = 3
fig_height = 2


label_font = 13
tick_font = 11
text_font = 11
line_w = 0.7

a_values = [120,105, 90, 75, 58, 40]
posi = [-0.2, 0.2, -0.2, 0.2, -0.2,0.2]


fig1, ax1 = plt.subplots(figsize=(fig_width, fig_height), dpi=600)
ax1.scatter(I_scatter_esn, ISI_scatter_esn,
            s=0.5, c='#CE181E', alpha=1, rasterized=True, edgecolors='none', linewidths=0)
ax1.set_xlabel(r'$\beta$', fontsize=label_font)
ax1.set_ylabel(r'$\mathrm{ISI}\,(\mathrm{s})$', fontsize=label_font)
ax1.set_xlim(130, 30)
ax1.set_ylim(-0.2, 4.5)
ax1.set_yticks([0,1,2,3,4])
ax1.set_xticks([120,100,80,60,40])
ax1.xaxis.set_minor_locator(AutoMinorLocator(2))
ax1.yaxis.set_minor_locator(AutoMinorLocator(2))
ax1.tick_params(axis='both', which='both',
               labelsize=tick_font,
               direction='out',
               length=3,
               )
ax1.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)


for i, a_val in enumerate(a_values):
    ax1.axvline(a_val, color='black', linestyle='--', linewidth=line_w)
    ax1.text(a_val, posi[i], f'β={a_val}', fontsize=9,
             color='black', ha='left', va='bottom')

fig1.tight_layout()
plt.show()
