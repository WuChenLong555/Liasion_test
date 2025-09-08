# DTW音素序列对齐分析器

基于DTW（Dynamic Time Warping）算法的音素序列对齐分析工具，用于比较标准音素序列和解码音素序列之间的差异。

## 🎯 主要功能

### 1. 详细对齐分析
- **✅ 匹配** - 识别两个序列中完全相同的音素
- **🔄 替换** - 识别相同位置但不同的音素
- **❌ 删除** - 识别标准序列中有但解码序列中没有的音素
- **➕ 插入** - 识别解码序列中有但标准序列中没有的音素

### 2. 可视化支持
- **热力图** - 显示音素对齐矩阵
- **统计图表** - 显示各种对齐类型的数量统计
- **准确率显示** - 实时显示对齐准确率

### 3. 错误处理
- **优雅降级** - 自动选择可用的DTW算法
- **包缺失处理** - 智能处理依赖包缺失情况
- **详细错误信息** - 提供清晰的错误提示和解决建议

## 📦 安装依赖

### 方法1：使用requirements.txt（推荐）
```bash
pip install -r requirements.txt
```

### 方法2：手动安装
```bash
# 核心依赖
pip install numpy scipy

# DTW算法包（推荐）
pip install fastdtw

# 可视化包（可选）
pip install matplotlib seaborn
```

## 🚀 使用方法

### 基本用法
```python
from phone_alignment_dtw_packages import analyze_phone_sequences_dtw

# 标准音素序列（带连字符分隔）
standard_phones = "ð-ɪ-s ɡ-ɜː-l s-uː-n d-ɹ-ɑː-p-s ð-ə b-ʊɹ-ʒ-w-ɑː-z-iː"

# 解码音素序列（空格分隔）
decoded_phones = "ð ɪ s ɡ ɜː l s uː n d ɹ ɑː p s ə b ɜː ʒ w ʌ z ɐ"

# 运行分析
analyzer = analyze_phone_sequences_dtw(standard_phones, decoded_phones)

# 保存结果
analyzer.save_results_to_json("alignment_results.json")
```

### 高级用法
```python
# 指定对齐方法
analyzer = analyze_phone_sequences_dtw(
    standard_phones, 
    decoded_phones,
    method='fastdtw',  # 或 'scipy'
    visualize=True      # 是否显示可视化
)

# 自定义可视化
analyzer.visualize_alignment(
    save_path="alignment_heatmap.png",
    show_plot=True
)

# 打印详细分析
analyzer.print_detailed_analysis()
```

## 🔧 算法说明

### DTW算法
- **fastdtw**: 快速DTW实现，性能更好，推荐使用
- **scipy**: 使用匈牙利算法的替代实现，作为备选方案

### 音素相似度计算
- **完全匹配**: 相似度 = 1.0
- **同类音素**: 元音vs元音 = 0.4，辅音vs辅音 = 0.3
- **不同类音素**: 元音vs辅音 = 0.0
- **其他情况**: 相似度 = 0.1

## 📊 输出格式

### 控制台输出
```
🎯 DTW音素序列对齐分析详细报告
========================================
📊 序列信息:
   标准音素序列长度: 45
   解码音素序列长度: 44
   长度差异: 1

📈 对齐统计:
   总对齐成本: 12.000
   平均每音素成本: 0.267
   对齐准确率: 73.3%

🔍 详细分类:
   ✅ 匹配的音素: 33 个
   🔄 替换的音素: 8 个
   ❌ 删除的音素: 2 个
   ➕ 插入的音素: 1 个
```

### JSON输出
```json
{
  "total_cost": 12.0,
  "alignment_path": [[0,0], [1,1], ...],
  "alignments": [...],
  "matches": [...],
  "substitutions": [...],
  "deletions": [...],
  "insertions": [...],
  "statistics": {
    "total_phones1": 45,
    "total_phones2": 44,
    "matched_count": 33,
    "substitution_count": 8,
    "deletion_count": 2,
    "insertion_count": 1,
    "alignment_accuracy": 0.733,
    "cost_per_phone": 0.267
  }
}
```

## 🎨 可视化示例

### 热力图
- 显示音素对齐矩阵
- 黄色到红色表示对齐强度
- X轴：解码音素序列
- Y轴：标准音素序列

### 统计图表
- 柱状图显示各种对齐类型的数量
- 颜色编码：绿色(匹配)、橙色(替换)、红色(删除)、蓝色(插入)
- 显示对齐准确率

## ⚠️ 注意事项

1. **包依赖**: 确保安装了必要的Python包
2. **音素格式**: 标准序列使用连字符分隔，解码序列使用空格分隔
3. **内存使用**: 长序列可能需要较多内存
4. **可视化**: 需要图形界面或配置matplotlib后端

## 🔍 故障排除

### 常见问题
1. **ImportError**: 安装缺失的依赖包
2. **可视化失败**: 检查matplotlib配置
3. **内存不足**: 考虑分批处理长序列

### 性能优化
- 使用fastdtw包获得最佳性能
- 对于超长序列，考虑分段处理
- 调整音素相似度计算函数

## 📝 许可证

本项目采用MIT许可证，详见LICENSE文件。

## 🤝 贡献

欢迎提交Issue和Pull Request来改进这个工具！
