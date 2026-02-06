import pandas as pd

def data_process():
    # 读取CSV文件
    df = pd.read_csv('HNP_StatsData.csv')
    # 要提取的指标列表
    indicators = [
        "Death rate, crude (per 1,000 people)",
        "Current health expenditure per capita, PPP (current international $)",
        "People using at least basic drinking water services (% of population)",
        "Domestic private health expenditure per capita, PPP  (current international $)",
        "Life expectancy at birth, total (years)",
        "Out-of-pocket expenditure per capita, PPP (current international $)",
        "Primary completion rate, total (% of relevant age group)",
        "Unemployment, total (% of total labor force)",
        "Urban population (% of total population)",
        "Net migration"
    ]

    indicators_results = {
        "Death rate, crude (per 1,000 people)": [],
        "Current health expenditure per capita, PPP (current international $)": [],
        "People using at least basic drinking water services (% of population)": [],
        "Domestic private health expenditure per capita, PPP  (current international $)": [],
        "Life expectancy at birth, total (years)": [],
        "Out-of-pocket expenditure per capita, PPP (current international $)": [],
        "Primary completion rate, total (% of relevant age group)": [],
        "Unemployment, total (% of total labor force)": [],
        "Urban population (% of total population)": [],
        "Net migration": []
    }

    # 筛选出年份列
    years = [col for col in df.columns if col.isdigit()]

    # 将年份列重塑为单独的列
    df_melted = df.melt(id_vars=['Country Name', 'Indicator Name'], value_vars=years, var_name='Year',
                        value_name='Value')
    df_melted['Year'] = df_melted['Year'].astype(int)
    country_codes = df['Country Code'].unique().tolist()

    countries = df_melted['Country Name'].unique()
    for country in countries:
        country_data = df_melted[df_melted['Country Name'] == country]
        for indicator in indicators:
            indicate_data = country_data[country_data['Indicator Name'] == indicator]
            if not indicate_data.empty:
                indicators_results[indicator].extend(indicate_data['Value'].tolist())
    df = pd.DataFrame(indicators_results)
    # 删除包含空值的行
    df_cleaned = df.dropna()
    return df_cleaned