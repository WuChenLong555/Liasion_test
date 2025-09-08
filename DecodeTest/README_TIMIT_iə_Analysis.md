# TIMIT数据集音素'iə'分析

## 概述

本项目包含两个主要脚本，用于分析TIMIT数据集中包含音素'iə'的句子，并使用Wav2Vec2模型进行解码分析。

## 文件说明

### 1. `TIMIT_iə_phoneme_analysis.py`
完整的数据集分析脚本，处理整个TIMIT数据集并查找包含音素'iə'的句子。

### 2. `test_timit_iə_analysis.py`
测试脚本，用于快速验证功能和测试少量文件。

## 功能特性

- **音素检测**: 自动检测文本中是否包含音素'iə'
- **模型解码**: 使用facebook/wav2vec2-lv-60-espeak-cv-ft模型进行音频解码
- **强制对齐**: 执行CTC强制对齐，获取音素级别的时间信息
- **准确率评估**: 计算解码文本与原始文本的相似度
- **置信度分析**: 分析模型解码的置信度
- **结果保存**: 将所有分析结果保存为JSON格式

## 使用方法

### 1. 运行完整分析

```bash
python TIMIT_iə_phoneme_analysis.py
```

这将：
- 遍历TIMIT数据集中的所有说话人文件夹
- 查找包含音素'iə'的句子
- 对每个找到的句子进行解码分析
- 保存结果到`timit_iə_analysis_results.json`

### 2. 运行测试脚本

```bash
python test_timit_iə_analysis.py
```

这将：
- 测试单个文件的处理
- 测试多个文件的批量处理
- 保存测试结果到`test_timit_result.json`和`test_multiple_files_result.json`

## 输出文件

### 主要输出文件

1. **timit_iə_analysis_results.json**: 完整的分析结果
2. **test_timit_result.json**: 单文件测试结果
3. **test_multiple_files_result.json**: 多文件测试结果
4. **timit_iə_analysis.log**: 详细的处理日志

### JSON文件格式

```json
{
  "speaker_file": {
    "speaker": "说话人ID",
    "wav_path": "音频文件路径",
    "txt_path": "文本文件路径",
    "original_text": "原始文本",
    "original_phones": "原始音素序列",
    "decoded_text": "解码文本",
    "accuracy": 0.85,
    "avg_confidence": 0.78,
    "iə_positions": [5, 12],
    "iə_alignment_info": [
      {
        "token": "iə",
        "start": 0.5,
        "end": 0.7,
        "score": 0.85
      }
    ],
    "alignment_data": [...],
    "audio_duration": 3.2,
    "timestamp": "2024-01-01 12:00:00"
  }
}
```

## 数据集路径配置

脚本中配置的TIMIT数据集路径：
```
D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\TIMIT\TRAIN\DR3
```

如果您的数据集路径不同，请修改脚本中的`timit_base_path`变量。

## 依赖要求

- Python 3.7+
- PyTorch
- torchaudio
- transformers
- phonemizer
- numpy
- pathlib

## 安装依赖

```bash
pip install torch torchaudio transformers phonemizer numpy
```

## 处理流程

1. **数据读取**: 读取TIMIT数据集中的WAV和TXT文件
2. **文本转音素**: 使用phonemizer将文本转换为音素序列
3. **音素检测**: 检查音素序列是否包含'iə'
4. **模型推理**: 使用Wav2Vec2模型进行音频解码
5. **强制对齐**: 执行CTC强制对齐获取时间信息
6. **结果分析**: 计算准确率、置信度等指标
7. **结果保存**: 将所有结果保存为JSON格式

## 统计信息

脚本会输出以下统计信息：
- 总处理文件数
- 包含'iə'音素的文件数
- 平均准确率
- 平均置信度
- 按说话人统计的'iə'音素出现次数

## 示例输出

```
============================================================
音频解码内容分析
============================================================
找到包含'iə'音素的文件: FALK0_SA1.WAV
原始文本: SHE HAD YOUR DARK SUIT IN GREASY WASH WATER ALL YEAR
音素序列: ʃ iə h æ d j ɔə d ɑə k s uə t ɪ n ɡ ɹ iə s i w ɑə ʃ w ɔə t ə ɔə l j iə
解码文本: SHE HAD YOUR DARK SUIT IN GREASY WASH WATER ALL YEAR
准确率: 1.0000
平均置信度: 0.8234
============================================================
```

## 注意事项

1. **内存使用**: 处理大量音频文件时可能需要较多内存
2. **GPU加速**: 建议使用GPU进行模型推理以提高速度
3. **文件格式**: 确保WAV文件格式正确，TXT文件编码为UTF-8
4. **模型下载**: 首次运行时会自动下载Wav2Vec2模型

## 故障排除

### 常见问题

1. **路径错误**: 检查TIMIT数据集路径是否正确
2. **模型下载失败**: 检查网络连接，或手动下载模型
3. **内存不足**: 减少同时处理的文件数量
4. **编码错误**: 确保TXT文件使用UTF-8编码

### 日志文件

查看`timit_iə_analysis.log`文件获取详细的错误信息和处理进度。

## 扩展功能

可以根据需要扩展以下功能：
- 支持其他音素的检测
- 添加更多评估指标
- 生成可视化图表
- 支持批量处理其他数据集
