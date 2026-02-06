import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error, r2_score
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
# 假设df已经通过dataselecting.data_process()处理
import dataselecting

df = dataselecting.data_process()

# 特征和目标变量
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
y = df["Death rate, crude (per 1,000 people)"]

# 将数据拆分为训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# 如果想使用带正则化的线性回归模型，可以使用Ridge（岭回归）或Lasso（Lasso回归）
# 岭回归------------------------------------------------------------------------------------------------
# param_grid = {
#     'alpha': [0.1, 1, 10, 100, 1000],  # 岭回归的正则化强度
#     'solver': ['auto', 'svd', 'cholesky', 'lsqr', 'sparse_cg', 'sag', 'saga']
# }

# 寻找最优参数----------------------------------------------------------------------------------------
# ridge_reg = Ridge(random_state=42)
# grid_search = GridSearchCV(ridge_reg, param_grid, cv=5, scoring='neg_mean_squared_error')
# grid_search.fit(x_train, y_train)
# results = pd.DataFrame(grid_search.cv_results_)
#
# # 可视化不同参数组合下的得分
# plt.figure(figsize=(14, 8))
#
# # 分析 alpha 参数
# alphas = param_grid['alpha']
# mean_test_scores = results.pivot_table(values='mean_test_score', index='param_alpha', columns='param_solver')
# sns.heatmap(mean_test_scores, annot=True, cmap='viridis', fmt='.4g')
#
# plt.title('Grid Search Mean Test Scores for ridge')
# plt.xlabel('solver')
# plt.ylabel('alpha')
# plt.show()
#
# # 分析 solver 参数
# solvers = param_grid['solver']
# mean_test_scores_solver = results.pivot_table(values='mean_test_score', index='param_solver', columns='param_alpha')
# sns.heatmap(mean_test_scores_solver, annot=True, cmap='viridis', fmt='.4g')
#
# plt.title('Grid Search Mean Test Scores')
# plt.xlabel('alpha')
# plt.ylabel('solver')
# plt.show()
#
# # 打印最佳参数 Best parameters found:  {'alpha': 100, 'solver': 'auto'}
# print("Best parameters found: ", grid_search.best_params_)
# print("Best cross-validation score: ", grid_search.best_score_)

# 绘制不同参数误差---------------------------------------------------------------------------
# alpha = [0.1, 1, 5, 10, 20, 30, 50, 80, 100, 200, 300, 500, 800, 1000]
# train_mse = []
# test_mse = []
# train_r2 = []
# test_r2 = []
#
# # 循环不同的max_depth，训练模型并计算MSE和R²
# for a in alpha:
#     dt = Ridge(alpha = a, random_state=42)
#     dt.fit(x_train, y_train)
#
#     # 预测训练集和测试集
#     y_train_pred = dt.predict(x_train)
#     y_test_pred = dt.predict(x_test)
#
#     # 计算训练集和测试集的MSE
#     train_mse.append(mean_squared_error(y_train, y_train_pred))
#     test_mse.append(mean_squared_error(y_test, y_test_pred))
#
#     # 计算训练集和测试集的R²
#     train_r2.append(r2_score(y_train, y_train_pred))
#     test_r2.append(r2_score(y_test, y_test_pred))
#
# # 绘制MSE和R²变化图
# plt.figure(figsize=(14, 6))
#
# # 绘制MSE变化
# plt.subplot(1, 2, 1)
# plt.plot(alpha, train_mse, label='Train MSE', marker='o')
# plt.plot(alpha, test_mse, label='Test MSE', marker='o')
# plt.xlabel('Max Depth')
# plt.ylabel('Mean Squared Error')
# plt.title('MSE vs. alpha')
# plt.legend()
#
# # 绘制R²变化
# plt.subplot(1, 2, 2)
# plt.plot(alpha, train_r2, label='Train R²', marker='o')
# plt.plot(alpha, test_r2, label='Test R²', marker='o')
# plt.xlabel('Max Depth')
# plt.ylabel('R² Score')
# plt.title('R² vs. alpha')
# plt.legend()
#
# plt.tight_layout()
# plt.show()
# 测试模型误差---------------------------------------------------------------------------------------------
# 打印最佳参数 Best parameters found:  {'max_depth': 25, 'min_samples_leaf': 2, 'min_samples_split': 2}
# best_pram = {'alpha': 100, 'solver': 'auto'}
#
# # 使用最优参数训练模型
# best_tree_model = Ridge(**best_pram, random_state=42)
# best_tree_model.fit(x_train, y_train)
#
# # 进行预测和评估
# y_pred = best_tree_model.predict(x_test)
# print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
# print("R^2 Score:", r2_score(y_test, y_pred))
#
# # Lasso回归-------------------------------------------------------------------------------------------
param_grid = {
    'alpha': [0.001, 0.01, 0.1, 1, 10, 100],
    'max_iter': [100, 500, 1000, 5000]
}

# 寻找最优参数----------------------------------------------------------------------------------------
# # 使用 GridSearchCV 搜索最佳参数 Best parameters found:  {'alpha': 0.01, 'max_iter': 100}
# lasso = Lasso()
# grid_search = GridSearchCV(estimator=lasso, param_grid=param_grid, cv=10, scoring='neg_mean_squared_error', return_train_score=True)
# grid_search.fit(x_train, y_train)
#
# # 提取搜索结果
# results = pd.DataFrame(grid_search.cv_results_)
#
# # 可视化不同参数组合下的得分
# plt.figure(figsize=(14, 8))
#
# # 分析 alpha 参数
# alphas = param_grid['alpha']
# mean_test_scores = results.pivot_table(values='mean_test_score', index='param_alpha', columns='param_max_iter')
# sns.heatmap(mean_test_scores, annot=True, cmap='viridis', fmt='.4g')
#
# plt.title('Grid Search Mean Test Scores')
# plt.xlabel('max_iter')
# plt.ylabel('alpha')
# plt.show()
#
# # 分析 max_iter 参数
# max_iters = param_grid['max_iter']
# mean_test_scores_iter = results.pivot_table(values='mean_test_score', index='param_max_iter', columns='param_alpha')
# sns.heatmap(mean_test_scores_iter, annot=True, cmap='viridis', fmt='.4g')
#
# plt.title('Grid Search Mean Test Scores')
# plt.xlabel('alpha')
# plt.ylabel('max_iter')
# plt.show()
#
# # 打印最佳参数 Best parameters found:  {'alpha': 0.01, 'max_iter': 100}
# print("Best parameters found: ", grid_search.best_params_)
# print("Best cross-validation score: ", grid_search.best_score_)


# 绘制不同参数误差---------------------------------------------------------------------------
alpha = [0.001, 0.005, 0.01, 0.05, 0.08, 0.1, 0.5, 1, 5, 10, 50,100]
train_mse = []
test_mse = []
train_r2 = []
test_r2 = []

# 循环不同的max_depth，训练模型并计算MSE和R²
for a in alpha:
    dt = Lasso(alpha = a, random_state=42)
    dt.fit(x_train, y_train)

    # 预测训练集和测试集
    y_train_pred = dt.predict(x_train)
    y_test_pred = dt.predict(x_test)

    # 计算训练集和测试集的MSE
    train_mse.append(mean_squared_error(y_train, y_train_pred))
    test_mse.append(mean_squared_error(y_test, y_test_pred))

    # 计算训练集和测试集的R²
    train_r2.append(r2_score(y_train, y_train_pred))
    test_r2.append(r2_score(y_test, y_test_pred))

# 绘制MSE和R²变化图
plt.figure(figsize=(14, 6))

# 绘制MSE变化
plt.subplot(1, 2, 1)
plt.plot(alpha, train_mse, label='Train MSE', marker='o')
plt.plot(alpha, test_mse, label='Test MSE', marker='o')
plt.xlabel('Max Depth')
plt.xticks(np.arange(len(param_grid['alpha'])) + 0.5, param_grid['alpha'])
plt.xscale('log')  # 将 x 轴设置为对数刻度
plt.ylabel('Mean Squared Error')
plt.title('MSE vs. alpha')
plt.legend()

# 绘制R²变化
plt.subplot(1, 2, 2)
plt.plot(alpha, train_r2, label='Train R²', marker='o')
plt.plot(alpha, test_r2, label='Test R²', marker='o')
plt.xlabel('Max Depth')
plt.xticks(np.arange(len(param_grid['alpha'])) + 0.5, param_grid['alpha'])
plt.xscale('log')  # 将 x 轴设置为对数刻度
plt.ylabel('R² Score')
plt.title('R² vs. alpha')
plt.legend()

plt.tight_layout()
plt.show()
# 测试模型误差---------------------------------------------------------------------------------------------
best_pram = {'alpha': 0.01, 'max_iter': 100}

# 使用最优参数训练模型
best_tree_model = Lasso(**best_pram, random_state=42)
best_tree_model.fit(x_train, y_train)

# 进行预测和评估
y_pred = best_tree_model.predict(x_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))