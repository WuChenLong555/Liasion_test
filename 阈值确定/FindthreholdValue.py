import pandas as pd
import json
from pathlib import Path

# 1. 数据读取
data = []
# 确保遍历的是当前脚本所在目录下的所有json文件
json_dir = Path(__file__).parent  # 当前脚本所在目录
for file in json_dir.glob('*.json'):
    with open(file, 'r', encoding='utf-8') as f:
        labels = json.load(f)
        for k, v in labels.items():
            row = {'is_liaison': v['is_liaison']}
            row.update(v.get('features', {}))
            data.append(row)
df = pd.DataFrame(data)

# 确保列名正确且无多余空格或大小写问题
df.columns = [col.strip() for col in df.columns]
print("列名:", df.columns.tolist())
print(df.head())

# 2. 数据清洗
df = df.dropna()  # 或用其他方式处理缺失值

# 3. PyCaret建模
from pycaret.classification import setup, compare_models, interpret_model

clf1 = setup(df, target='is_liaison', session_id=123, verbose=False)
best_model = compare_models()

# 如何用 PyCaret 得到特征阈值

# 1. 使用 `setup` 和 `compare_models` 训练最佳模型。
# 2. 使用 `interpret_model` 可视化特征重要性。
# 3. 若需获得最佳分类阈值，可用 `predict_model` 并分析概率分布，或用 `get_config('threshold')` 查看当前阈值。
# 4. 若需自定义阈值，可用 `predict_model(model, data, probability_threshold=自定义值)`。

# 更多细节可参考 PyCaret 官方文档。


