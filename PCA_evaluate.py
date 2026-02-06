import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import numpy as np
import dataselecting
# # 读取CSV文件
# df = pd.read_csv('HNP_StatsData.csv')
# # 要提取的指标列表
# indicators = [
#     "Current health expenditure per capita, PPP (current international $)",
#     "People using at least basic drinking water services (% of population)",
#     "Domestic private health expenditure per capita, PPP  (current international $)",
#     "Life expectancy at birth, total (years)",
#     "Out-of-pocket expenditure per capita, PPP (current international $)",
#     "Primary completion rate, total (% of relevant age group)",
#     "Unemployment, total (% of total labor force)",
#     "Urban population (% of total population)",
#     "Net migration"
# ]
#
# indicators_results = {
#     "Current health expenditure per capita, PPP (current international $)": [],
#     "People using at least basic drinking water services (% of population)": [],
#     "Domestic private health expenditure per capita, PPP  (current international $)": [],
#     "Life expectancy at birth, total (years)": [],
#     "Out-of-pocket expenditure per capita, PPP (current international $)": [],
#     "Primary completion rate, total (% of relevant age group)": [],
#     "Unemployment, total (% of total labor force)": [],
#     "Urban population (% of total population)": [],
#     "Net migration": []
# }
#
# # 筛选出年份列
# years = [col for col in df.columns if col.isdigit()]
#
# # 将年份列重塑为单独的列
# df_melted = df.melt(id_vars=['Country Name', 'Indicator Name'], value_vars=years, var_name='Year', value_name='Value')
# df_melted['Year'] = df_melted['Year'].astype(int)
# country_codes = df['Country Code'].unique().tolist()
#
# countries = df_melted['Country Name'].unique()
# for country in countries:
#     country_data = df_melted[df_melted['Country Name'] == country]
#     for indicator in indicators:
#         indicate_data = country_data[country_data['Indicator Name'] == indicator]
#         if not indicate_data.empty:
#             indicators_results[indicator].extend(indicate_data['Value'].tolist())
# df = pd.DataFrame(indicators_results)
# # 删除包含空值的行
# df_cleaned = df.dropna()


df = dataselecting.data_process()

x = df[["Current health expenditure per capita, PPP (current international $)",
        "People using at least basic drinking water services (% of population)",
        "Domestic private health expenditure per capita, PPP  (current international $)",
        "Life expectancy at birth, total (years)",
        "Out-of-pocket expenditure per capita, PPP (current international $)",
        "Primary completion rate, total (% of relevant age group)",
        "Unemployment, total (% of total labor force)",
        "Urban population (% of total population)",
        "Net migration"]]
short_feature_names = {
    'Current health expenditure per capita, PPP (current international $)': 'Health Expenditure',
    'People using at least basic drinking water services (% of population)': 'Drinking Water Condition',
    'Domestic private health expenditure per capita, PPP  (current international $)': 'Domestic Health Expenditure',
    'Life expectancy at birth, total (years)': 'Life expectancy',
    'Out-of-pocket expenditure per capita, PPP (current international $)': 'Out-of-pocket Expenditure',
    'Primary completion rate, total (% of relevant age group)': 'Primary Completion Rate',
    'Unemployment, total (% of total labor force)': 'Unemployment',
    'Urban population (% of total population)': 'Urban Population',
    'Net migration': 'Net Migration'
}
x.rename(columns=short_feature_names, inplace=True)

# 标准化数据
scaler = StandardScaler()
data_scaled = scaler.fit_transform(x)

# PCA 超参选择-------------------------------------------------------------------------------------
pca = PCA()  # 选择两个主成分进行分析
principal_components = pca.fit_transform(data_scaled)

# 获取解释方差比率
explained_variance_ratio = pca.explained_variance_ratio_

# 计算累计解释方差贡献率
cumulative_explained_variance = np.cumsum(explained_variance_ratio)

# 可视化累计解释方差贡献率
plt.figure(figsize=(8, 5))
plt.plot(range(1, len(cumulative_explained_variance) + 1), cumulative_explained_variance, marker='o', linestyle='--')
plt.title('Cumulative Explained Variance Ratio')
plt.xlabel('Number of Principal Components')
plt.ylabel('Cumulative Explained Variance')
plt.grid()
plt.xticks(range(1, len(cumulative_explained_variance) + 1))
plt.show()

# 打印累计解释方差贡献率
for i, cumulative_variance in enumerate(cumulative_explained_variance, 1):
    print(f"Principal Component {i}: Cumulative Explained Variance = {cumulative_variance:.4f}")

# 选择最优的n_components
# 这里选择累计解释方差贡献率达到90%的最小主成分数目
optimal_n_components = np.argmax(cumulative_explained_variance >= 0.90) + 1
print(f"Optimal number of components: {optimal_n_components}")

# 使用最优的n_components进行PCA
pca_optimal = PCA(n_components=optimal_n_components)
X_reduced = pca_optimal.fit_transform(data_scaled)

# 返回降维后的数据
print("Shape of reduced data:", X_reduced.shape)
print("Reduced data:\n", X_reduced)
#
# # 创建一个包含主成分的数据框
# pca_df = pd.DataFrame(data=principal_components, columns=['Principal Component 1', 'Principal Component 2'])
#
# # 打印主成分的载荷（即各个原始特征在主成分上的投影）
# loadings = pd.DataFrame(pca.components_.T, columns=['PC1', 'PC2'], index=df.columns)
#
# # 计算各主成分的解释方差
# explained_variance = pca.explained_variance_ratio_
# cumulative_variance = np.cumsum(explained_variance)
#
# # 绘制碎石图
# plt.figure(figsize=(8, 5))
# plt.plot(range(1, len(explained_variance) + 1), explained_variance, marker='o', linestyle='--')
# plt.title('Scree Plot')
# plt.xlabel('Principal Component')
# plt.ylabel('Explained Variance')
# plt.show()
#
# # 绘制累计解释方差图
# plt.figure(figsize=(8, 5))
# plt.plot(range(1, len(cumulative_variance) + 1), cumulative_variance, marker='o', linestyle='--')
# plt.axhline(y=0.90, color='r', linestyle='-')  # 90%解释方差的阈值线
# plt.title('Cumulative Explained Variance')
# plt.xlabel('Number of Principal Components')
# plt.ylabel('Cumulative Explained Variance')
# plt.show()
# print("主成分的载荷：")
# print(loadings)
#
# # 打印解释方差
# print("各主成分的解释方差比例：")
# print(pca.explained_variance_ratio_)
