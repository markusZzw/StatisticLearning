import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

import dataselecting

df = dataselecting.data_process()

# 计算相关系数矩阵
corr_matrix = df.corr()

# 设置绘图风格
sns.set(style='white')

# 绘制相关系数矩阵
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap='coolwarm', vmin=-1, vmax=1, center=0, square=True, linewidths=.5)
plt.title('Correlation Matrix')
plt.show()