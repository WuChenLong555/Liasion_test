# Wav2Vec音素分析工具

这个工具集提供了基于wav2vec模型的音素分析功能，可以检测音素的删除、替换和增加错误。

## 功能特性

- 🎯 **音素对齐**: 使用wav2vec模型进行强制对齐
- 🔍 **错误检测**: 自动检测音素的删除、替换、插入错误
- 📊 **统计分析**: 提供详细的准确率和错误统计
- 📈 **可视化**: 生成音素对齐的可视化图表
- 📁 **批量处理**: 支持批量分析多个音频文件

## 文件说明

### 核心文件

1. **`phoneme_analysis_with_wav2vec.py`** - 主要的音素分析类
   - `Wav2VecPhonemeAnalyzer`: 核心分析器类
   - 支持音频加载、解码、强制对齐、错误分析

2. **`test_phoneme_analysis.py`** - 测试脚本
   - 验证分析器功能是否正常
   - 检查依赖库和基本功能

3. **`example_phoneme_analysis.py`** - 使用示例
   - 展示如何使用分析器
   - 包含单个和批量分析示例

## 安装依赖

```bash
pip install torch torchaudio transformers phonemizer matplotlib numpy
```

## 快速开始

### 1. 基本使用

```python
from phoneme_analysis_with_wav2vec import Wav2VecPhonemeAnalyzer

# 初始化分析器
analyzer = Wav2VecPhonemeAnalyzer()

# 分析音频文件
result = analyzer.analyze_audio("audio.wav", "HELLO WORLD")

# 查看结果
print(f"准确率: {result.statistics['accuracy']:.2%}")
print(f"错误数量: {len(result.errors)}")
```

### 2. 运行测试

```bash
python test_phoneme_analysis.py
```

### 3. 运行示例

```bash
python example_phoneme_analysis.py
```

## 详细使用说明

### Wav2VecPhonemeAnalyzer类

#### 初始化
```python
analyzer = Wav2VecPhonemeAnalyzer(model_name="facebook/wav2vec2-lv-60-espeak-cv-ft")
```

#### 主要方法

1. **`analyze_audio(audio_path, target_text)`**
   - 分析单个音频文件
   - 返回`AlignmentResult`对象

2. **`text_to_phonemes(text)`**
   - 将文本转换为音素序列
   - 使用espeak后端

3. **`visualize_alignment(waveform, sample_rate, result, output_path)`**
   - 生成音素对齐的可视化图表

4. **`save_results(result, output_path)`**
   - 保存分析结果到JSON文件

### AlignmentResult对象

包含以下属性：
- `target_phonemes`: 目标音素序列
- `predicted_phonemes`: 预测音素序列
- `errors`: 错误列表（PhonemeError对象）
- `statistics`: 统计信息字典

### PhonemeError对象

包含以下属性：
- `type`: 错误类型（'deletion', 'substitution', 'insertion'）
- `position`: 位置索引
- `expected_phoneme`: 期望的音素
- `actual_phoneme`: 实际的音素
- `confidence`: 置信度
- `time_start`, `time_end`: 时间范围

## 输出格式

### JSON结果文件

```json
{
  "target_phonemes": ["h", "ɛ", "l", "oʊ"],
  "predicted_phonemes": ["h", "ɛ", "l", "oʊ"],
  "errors": [
    {
      "type": "substitution",
      "position": 2,
      "expected_phoneme": "l",
      "actual_phoneme": "r",
      "confidence": 0.85,
      "time_start": 0.5,
      "time_end": 0.7
    }
  ],
  "statistics": {
    "total_target_phonemes": 4,
    "total_predicted_phonemes": 4,
    "matches": 3,
    "deletions": 0,
    "substitutions": 1,
    "insertions": 0,
    "accuracy": 0.75,
    "error_rate": 0.25
  }
}
```

### 可视化图表

生成包含以下内容的图表：
- 频谱图和音素对齐标注
- 音频波形和错误区域标注
- 不同颜色表示不同类型的错误

## 错误类型说明

1. **删除 (Deletion)**: 目标音素在预测中缺失
2. **替换 (Substitution)**: 目标音素被其他音素替换
3. **插入 (Insertion)**: 预测中出现额外的音素

## 注意事项

1. **音频格式**: 支持wav格式，会自动重采样到16kHz
2. **模型选择**: 默认使用facebook/wav2vec2-lv-60-espeak-cv-ft模型
3. **内存使用**: 大音频文件可能需要较多内存
4. **GPU支持**: 自动检测并使用可用的GPU

## 故障排除

### 常见问题

1. **模型下载失败**
   - 检查网络连接
   - 尝试使用代理或镜像源

2. **音频文件无法加载**
   - 检查文件路径是否正确
   - 确认音频格式支持

3. **可视化生成失败**
   - 检查matplotlib是否正确安装
   - 确认字体文件可用

4. **内存不足**
   - 尝试使用较小的音频文件
   - 考虑使用CPU而不是GPU

### 调试模式

在代码中添加调试信息：

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 扩展功能

### 自定义模型

```python
analyzer = Wav2VecPhonemeAnalyzer(model_name="your-custom-model")
```

### 批量处理

```python
audio_files = [
    {"path": "audio1.wav", "text": "HELLO"},
    {"path": "audio2.wav", "text": "WORLD"}
]

for audio_info in audio_files:
    result = analyzer.analyze_audio(audio_info["path"], audio_info["text"])
    # 处理结果
```

## 许可证

本项目基于MIT许可证开源。

## 贡献

欢迎提交Issue和Pull Request来改进这个工具。
