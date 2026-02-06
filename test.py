import pandas as pd
import numpy as np

# 示例数据
data = {
    'Mortality Rate': [1.2, 2.5, np.nan, 4.1, 5.5],
    'Indicator 1': [10, 20, 30, 40, 50],
    'Indicator 2': [5, 4, 3, 2, np.nan],
    'Indicator 3': [100, 200, 300, np.nan, 500]
}

# 将字典转换为DataFrame
df = pd.DataFrame(data)

# 删除包含空值的行
df_cleaned = df.dropna()

# 将处理后的DataFrame转换回字典格式
cleaned_data = df_cleaned.to_dict(orient='list')

# 打印结果
print(cleaned_data)