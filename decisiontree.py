from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.metrics import confusion_matrix, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeRegressor
import pandas as pd
import matplotlib.pyplot as plt
import dataselecting
import seaborn as sns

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

# 寻找最优参数----------------------------------------------------------------------------------------
# param_grid = {
#     'max_depth': [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, None],
#     'min_samples_split': [2, 5, 10, 15],
# }
#
# # 创建回归决策树模型
# tree_model = DecisionTreeRegressor(random_state=42)
#
# # 使用GridSearchCV来搜索最优参数
# grid_search = GridSearchCV(estimator=tree_model, param_grid=param_grid, cv=10, scoring='neg_mean_squared_error',
#                            return_train_score=True)
# grid_search.fit(x_train, y_train)
#
# results = pd.DataFrame(grid_search.cv_results_)
#
# # 可视化不同参数组合下的得分
# plt.figure(figsize=(14, 8))
#
# # 选择一个超参数进行分析，例如max_depth
# max_depths = param_grid['max_depth']
# mean_test_scores = results.pivot_table(values='mean_test_score', index='param_max_depth',
#                                        columns='param_min_samples_split')
# sns.heatmap(mean_test_scores, annot=True, cmap='viridis', fmt='.4g')
#
# plt.title('Grid Search Mean Test Scores')
# plt.xlabel('min_samples_split')
# plt.ylabel('max_depth')
# plt.show()
#
# # 选择另一个超参数进行分析，例如min_samples_leaf
# min_samples_leafs = param_grid['min_samples_leaf']
# mean_test_scores_leaf = results.pivot_table(values='mean_test_score', index='param_min_samples_leaf',
#                                             columns='param_min_samples_split')
# sns.heatmap(mean_test_scores_leaf, annot=True, cmap='viridis', fmt='.4g')
#
# plt.title('Grid Search Mean Test Scores')
# plt.xlabel('min_samples_split')
# plt.ylabel('min_samples_leaf')
# plt.show()
# print("Best parameters found: ", grid_search.best_params_)
# print("Best cross-validation score: ", grid_search.best_score_)

# 绘制不同参数误差---------------------------------------------------------------------------
max_depths = range(1, 50, 5)
train_mse = []
test_mse = []
train_r2 = []
test_r2 = []

# 循环不同的max_depth，训练模型并计算MSE和R²
for depth in max_depths:
    dt = DecisionTreeRegressor(max_depth=depth, random_state=42)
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
plt.plot(max_depths, train_mse, label='Train MSE', marker='o')
plt.plot(max_depths, test_mse, label='Test MSE', marker='o')
plt.xlabel('Max Depth')
plt.ylabel('Mean Squared Error')
plt.title('MSE vs. Max Depth')
plt.legend()

# 绘制R²变化
plt.subplot(1, 2, 2)
plt.plot(max_depths, train_r2, label='Train R²', marker='o')
plt.plot(max_depths, test_r2, label='Test R²', marker='o')
plt.xlabel('Max Depth')
plt.ylabel('R² Score')
plt.title('R² vs. Max Depth')
plt.legend()

plt.tight_layout()
plt.show()

# 测试模型误差---------------------------------------------------------------------------------------------
# 打印最佳参数 Best parameters found:  {'max_depth': 25, 'min_samples_leaf': 2, 'min_samples_split': 2}
best_pram = {'max_depth': 25, 'min_samples_leaf': 2, 'min_samples_split': 2}

# 使用最优参数训练模型
best_tree_model = DecisionTreeRegressor(**best_pram, random_state=42)
best_tree_model.fit(x_train, y_train)

# 进行预测和评估
y_pred = best_tree_model.predict(x_test)
print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
print("R^2 Score:", r2_score(y_test, y_pred))

importances = best_tree_model.feature_importances_
features = x.columns
feature_importance = pd.DataFrame({'Feature': features, 'Importance': importances})
feature_importance = feature_importance.sort_values(by='Importance', ascending=False)

print(feature_importance)

# 可视化特征重要性
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance)
plt.title('Feature Importance based on Decision Tree')
plt.show()
