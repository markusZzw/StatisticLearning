import pandas as pd
from scipy.stats import pearsonr, spearmanr, kendalltau
import matplotlib.pyplot as plt
import numpy as np
from dcor import distance_correlation

# 定义经济指标
economic_indicators = [
    "Current health expenditure per capita, PPP (current international $)",
    "Current health expenditure (% of GDP)",
    "Current health expenditure per capita (current US$)",
    "Domestic general government health expenditure (% of GDP)",
    "Domestic general government health expenditure per capita (current US$)",
    "Out-of-pocket expenditure (% of current health expenditure)",
    "Out-of-pocket expenditure per capita (current US$)",
    "Urban population (% of total population)",
    "Net migration"
]

# 读取CSV文件
df = pd.read_csv('HNP_StatsData.csv')

# 筛选出年份列
years = [col for col in df.columns if col.isdigit()]

# 将年份列重塑为单独的列
df_melted = df.melt(id_vars=['Country Name', 'Indicator Name'], value_vars=years, var_name='Year', value_name='Value')
df_melted['Year'] = df_melted['Year'].astype(int)
country_codes = df['Country Code'].unique().tolist()
method = 'dist'  # 'Spearman''Kendall'
# 初始化结果字典
correlation_results = []
# {
#     'Pearson': [],
#     'Spearman': [],
#     'Kendall': []
# }

indicators_results = {
    "Current health expenditure per capita, PPP (current international $)": [],
    "Current health expenditure (% of GDP)": [],
    "Current health expenditure per capita (current US$)": [],
    "Domestic general government health expenditure (% of GDP)": [],
    "Domestic general government health expenditure per capita (current US$)": [],
    "Out-of-pocket expenditure (% of current health expenditure)": [],
    "Out-of-pocket expenditure per capita (current US$)": [],
    "Urban population (% of total population)": [],
    "Net migration": []
}

# 获取所有国家
countries = df_melted['Country Name'].unique()

for country in countries:
    country_data = df_melted[df_melted['Country Name'] == country]
    death_rate_data = country_data[country_data['Indicator Name'] == 'Death rate, crude (per 1,000 people)']

    for indicator in economic_indicators:
        economic_data = country_data[country_data['Indicator Name'] == indicator]

        if not death_rate_data.empty and not economic_data.empty:
            merged_data = pd.merge(death_rate_data, economic_data, on=['Country Name', 'Year'],
                                   suffixes=('_death_rate', '_economic'))

            # 丢弃含有空值的行
            merged_data = merged_data.dropna()

            if len(merged_data) > 0:
                death_rate_values = merged_data['Value_death_rate']
                economic_values = merged_data['Value_economic']

                # 计算皮尔逊相关系数
                if method == 'Pearson':
                    pearson_corr, _ = pearsonr(death_rate_values, economic_values)
                    correlation_results.append((country, indicator, abs(pearson_corr)))

                # 计算斯皮尔曼秩相关系数
                if method == 'Spearman':
                    spearman_corr, _ = spearmanr(death_rate_values, economic_values)
                    correlation_results.append((country, indicator, abs(spearman_corr)))

                # 计算肯德尔秩相关系数
                if method == 'Kendall':
                    kendall_corr, _ = kendalltau(death_rate_values, economic_values)
                    correlation_results.append((country, indicator, abs(kendall_corr)))

                if method == 'dist':
                    dist_corr = distance_correlation(death_rate_values, economic_values)
                    correlation_results.append((country, indicator, abs(dist_corr)))

# 打印结果
with open('correlation_data.txt', 'w', encoding='utf-8') as f:
        print(f"\n{method} correlation results:")
        for result in correlation_results:
            country, indicator, corr_value = result
            indicators_results[indicator].append(corr_value)
            # print(f"Country: {country}, Indicator: {indicator}, Correlation: {corr_value}")
            line = f"Country: {country}, Indicator: {indicator}, Correlation: {corr_value}\n"
            f.write(line)

for data in indicators_results:
    num = len(indicators_results[data])
    avg = round(np.nanmean(indicators_results[data]),3)
    plt.plot(country_codes[:num], indicators_results[data])
    plt.xlabel('Country Codes')
    plt.ylabel('Value')
    plt.title(f'{method} distance correlation results, avg = {avg}')
    # plt.legend()
    # plt.ylim(0.2, 1.1)
    # plt.grid(True)
    plt.xticks([])
    plt.savefig(f'img/{method}_{data}.png')
    plt.show()
