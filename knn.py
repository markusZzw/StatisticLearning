from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import confusion_matrix
from sklearn.metrics import accuracy_score
import dataselecting
import seaborn as sns
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import mean_squared_error, r2_score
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
y = df["Death rate, crude (per 1,000 people)"]
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, random_state=42)

# # 新建一个KNN模型，设置个数为3
# knnModel = KNeighborsRegressor(n_neighbors=3)
# # 使用训练集训练KNN模型
# knnModel.fit(x_train, y_train)
# # 使用测试集测试KNN模型
# knnModel.score(x_test, y_test)
# # 预测测试数据集的目标变量
# y_test_predict = knnModel.predict(x_test)
# print("Mean Squared Error:", mean_squared_error(y_test, y_test_predict))
# print("R^2 Score:", r2_score(y_test, y_test_predict))

param_grid = {
                'n_neighbors': [i for i in range(1, 13)],
                'p': [i for i in range(1, 6)]
}

# 寻找最优参数----------------------------------------------------------------------------------------
# # 创建回归决策树模型
# knn_model = KNeighborsRegressor()
#
# # 使用GridSearchCV来搜索最优参数
# grid_search = GridSearchCV(estimator=knn_model, param_grid=param_grid, cv=10, scoring='neg_mean_squared_error',
#                            return_train_score=True)
# grid_search.fit(x_train, y_train)
#
# results = pd.DataFrame(grid_search.cv_results_)
# # 可视化不同参数组合下的得分
# plt.figure(figsize=(14, 8))
#
# # 分析 n_neighbors 参数
# n_neighbors = param_grid['n_neighbors']
# mean_test_scores = results.pivot_table(values='mean_test_score', index='param_n_neighbors', columns='param_p')
# sns.heatmap(mean_test_scores, annot=True, cmap='viridis', fmt='.4g')
#
# plt.title('Grid Search Mean Test Scores')
# plt.xlabel('p')
# plt.ylabel('n_neighbors')
# plt.show()
#
# # 分析 p 参数
# p_values = param_grid['p']
# mean_test_scores_p = results.pivot_table(values='mean_test_score', index='param_p', columns='param_n_neighbors')
# sns.heatmap(mean_test_scores_p, annot=True, cmap='viridis', fmt='.4g')
#
# plt.title('Grid Search Mean Test Scores')
# plt.xlabel('n_neighbors')
# plt.ylabel('p')
# plt.show()
#
# # 打印最佳参数 Best parameters found:  {'n_neighbors': 9, 'p': 1}
# print("Best parameters found: ", grid_search.best_params_)
# print("Best cross-validation score: ", grid_search.best_score_)

# 绘制不同参数误差---------------------------------------------------------------------------
n_neighbours = [i for i in range(1, 13)]
train_mse = []
test_mse = []
train_r2 = []
test_r2 = []

# 循环不同的max_depth，训练模型并计算MSE和R²
for n in n_neighbours:
    dt = KNeighborsRegressor(n_neighbors=n)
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
plt.plot(n_neighbours, train_mse, label='Train MSE', marker='o')
plt.plot(n_neighbours, test_mse, label='Test MSE', marker='o')
plt.xlabel('Max Depth')
plt.ylabel('Mean Squared Error')
plt.title('MSE vs. n_neighbours')
plt.legend()

# 绘制R²变化
plt.subplot(1, 2, 2)
plt.plot(n_neighbours, train_r2, label='Train R²', marker='o')
plt.plot(n_neighbours, test_r2, label='Test R²', marker='o')
plt.xlabel('Max Depth')
plt.ylabel('R² Score')
plt.title('R² vs. n_neighbours')
plt.legend()

plt.tight_layout()
plt.show()


# 测试模型误差---------------------------------------------------------------------------------------------
# 打印最佳参数 Best parameters found:  {'max_depth': 25, 'min_samples_leaf': 2, 'min_samples_split': 2}
best_pram = {'n_neighbors': 9, 'p': 1}

# 使用最优参数训练模型
best_tree_model = KNeighborsRegressor(**best_pram)
best_tree_model.fit(x_train, y_train)

# 进行预测和评估
y_pred = best_tree_model.predict(x_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))

