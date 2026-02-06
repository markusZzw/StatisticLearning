import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
import seaborn as sns
import dataselecting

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
y = df["Death rate, crude (per 1,000 people)"]

# 将数据拆分为训练集和测试集
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.3, random_state=42)

# 创建参数网格
param_grid = {
    'n_estimators': [50, 100, 120, 300, 500, 800, 1200],
    'max_depth':  [3, 5, 8, 15, 25, 30, None]
}

# 最优参数选择------------------------------------------------------------------------------------------
rf_model = RandomForestRegressor(random_state=42)

# 使用GridSearchCV来搜索最优参数
grid_search = GridSearchCV(rf_model, param_grid, cv=10, scoring='neg_mean_squared_error')
grid_search.fit(x_train, y_train)

# 提取搜索结果
results = pd.DataFrame(grid_search.cv_results_)

# 可视化不同参数组合下的得分
plt.figure(figsize=(14, 8))

# 分析 alpha 参数
alphas = param_grid['n_estimators']
mean_test_scores = results.pivot_table(values='mean_test_score', index='param_alpha', columns='param_max_iter')
sns.heatmap(mean_test_scores, annot=True, cmap='viridis', fmt='.4g')

plt.title('Grid Search Mean Test Scores')
plt.xlabel('max_depth')
plt.ylabel('n_estimators')
plt.show()

# 分析 max_iter 参数
max_iters = param_grid['max_depth']
mean_test_scores_iter = results.pivot_table(values='mean_test_score', index='param_max_iter', columns='param_alpha')
sns.heatmap(mean_test_scores_iter, annot=True, cmap='viridis', fmt='.4g')

plt.title('Grid Search Mean Test Scores')
plt.xlabel('n_estimators')
plt.ylabel('max_depth')
plt.show()

# 打印最佳参数 Best parameters found:  {'alpha': 0.01, 'max_iter': 100}
print("Best parameters found: ", grid_search.best_params_)
print("Best cross-validation score: ", grid_search.best_score_)

# 进行预测和评估
# y_pred = best_rf_model.predict(x_test)
# print("Mean Squared Error:", mean_squared_error(y_test, y_pred))
# print("R^2 Score:", r2_score(y_test, y_pred))

# 训练随机森林回归模型
# rf = RandomForestRegressor(random_state=42)
# rf.fit(x_train, y_train)

# 输出特征重要性
# importances = best_rf_model.feature_importances_
# features = x.columns
# feature_importance = pd.DataFrame({'Feature': features, 'Importance': importances})
# feature_importance = feature_importance.sort_values(by='Importance', ascending=False)
#
# print(feature_importance)
#
# # 可视化特征重要性
# plt.figure(figsize=(10, 6))
# sns.barplot(x='Importance', y='Feature', data=feature_importance)
# plt.title('Feature Importance based on Random Forest')
# plt.show()