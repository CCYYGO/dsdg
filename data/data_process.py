#%%
import pandas as pd
import numpy as np

#%%
data = pd.read_csv("/Users/zhangjunlong/TryProjects/yd_paper/data/experimental_data.csv")
# %%
value_cols = [f'ext_{i}' for i in range(24)]
# %%
other_cols = [
    'user_code', 'biz_date','行业一级标签'
]
# %%
data = data[other_cols + value_cols]
# %%
data_long = pd.melt(
    data,
    id_vars=other_cols,
    value_vars=value_cols,
    var_name='ext_hour',
    value_name='load'
)
# %%
data_long['hour'] = data_long['ext_hour'].apply(
    lambda x:x.split("_")[1]
)
# %%
data_long['date_time'] = pd.to_datetime(data_long['biz_date'] + "T" + data_long['hour'] + ":00:00")
# %%
# data_long[[
#     'user_code', 'date_time', 'biz_date', '行业一级标签', 'load', 'hour'
# ]].to_feather()
#%%
data_his_load = data_long[[
    'user_code', 'date_time', 'biz_date', 'hour', 'load'
]]

#%%
# 将 2023-07-01 00:00:00 时刻的 load 值置为 null，然后前向填充
mask = data_his_load['date_time'] == pd.Timestamp('2023-07-01 00:00:00')
data_his_load.loc[mask, 'load'] = np.nan
data_his_load = data_his_load.sort_values(['user_code', 'date_time']).reset_index(drop=True)
data_his_load['load'] = data_his_load['load'].ffill()


#%%
data_his_load.to_feather("/Users/zhangjunlong/TryProjects/yd_paper/data/data_his_load.feather")

# %%
user_industry = data_long[['user_code', '行业一级标签']].drop_duplicates(ignore_index=True)
# %%
user_industry.to_feather("/Users/zhangjunlong/TryProjects/yd_paper/data/user_industry.feather")
# %%
# 画个图看看
import matplotlib.pyplot as plt

#%%
# 画一个行业分布情况
import matplotlib.font_manager as fm

# macOS 常见的中文字体列表
mac_fonts = ['Arial Unicode MS', 'PingFang SC', 'Heiti TC', 'Songti SC', 'STHeiti', 'SimHei']
for font in mac_fonts:
    if font in [f.name for f in fm.fontManager.ttflist]:
        plt.rcParams['font.sans-serif'] = [font]
        break

plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

industry_counts = user_industry['行业一级标签'].value_counts()
plt.figure(figsize=(12, 6))
industry_counts.plot(kind='bar', color='skyblue')
plt.title('用户所属行业分布情况')
plt.xlabel('行业')
plt.ylabel('用户数量')
plt.xticks(rotation=80)
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.show()
# %%
