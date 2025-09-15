# 音素替换功能说明

## 🎯 功能概述

在文本转音素的过程中，系统会自动将复合音素拆分为单个音素，以便更准确地进行音素错误分析。

## 🔧 替换规则

当前支持的音素替换规则：

| 复合音素 | 拆分结果 | 说明 |
|----------|----------|------|
| `aɪə` | `["aɪ", "ə"]` | 双元音+中央元音 |
| `aɪɚ` | `["aɪ", "ɚ"]` | 双元音+卷舌元音 |
| `iə` | `["i", "ə"]` | 高前元音+中央元音 |

## 📝 实现逻辑

```python
def text_to_phonemes(self, text: str) -> List[str]:
    # 1. 使用espeak进行音素化
    phones_str = phonemize(text, ...)
    
    # 2. 转换为音素列表
    phonemes = [p for w in phones_str.split() for p in w.split('-')]
    
    # 3. 应用替换规则
    split_mapping = {
        "aɪə": ["aɪ", "ə"],
        "aɪɚ": ["aɪ", "ɚ"],
        "iə": ["i", "ə"],
    }
    
    # 4. 展开复合音素
    expanded_phonemes = []
    for phoneme in phonemes:
        if phoneme in split_mapping:
            expanded_phonemes.extend(split_mapping[phoneme])
        else:
            expanded_phonemes.append(phoneme)
    
    return expanded_phonemes
```

## 🧪 测试示例

### 输入文本
```
"FIRE" → 音素化 → ["f", "aɪə", "r"]
```

### 替换过程
```
["f", "aɪə", "r"] → 替换aɪə → ["f", "aɪ", "ə", "r"]
```

### 最终结果
```
["f", "aɪ", "ə", "r"]
```

## ⚙️ 自定义替换规则

如果需要添加更多替换规则，可以修改 `split_mapping` 字典：

```python
split_mapping = {
    "aɪə": ["aɪ", "ə"],
    "aɪɚ": ["aɪ", "ɚ"],
    "iə": ["i", "ə"],
    # 添加新的替换规则
    "ɔɪə": ["ɔɪ", "ə"],
    "eɪə": ["eɪ", "ə"],
}
```

## 🎯 应用场景

1. **音素错误分析**：将复合音素拆分为单个音素，便于进行删除、替换、插入错误检测
2. **强制对齐**：提高对齐精度，因为模型更容易识别单个音素
3. **语音识别**：改善识别准确性，特别是对于复合音素的识别

## 📊 优势

- **提高精度**：单个音素比复合音素更容易对齐和识别
- **简化分析**：减少音素错误分析的复杂度
- **灵活配置**：可以轻松添加或修改替换规则
- **向后兼容**：不影响现有的音素化流程

## 🚀 使用方法

音素替换功能已集成到 `Wav2VecPhonemeAnalyzer` 类中，无需额外配置：

```python
analyzer = Wav2VecPhonemeAnalyzer()
phonemes = analyzer.text_to_phonemes("FIRE")
# 输出: ["f", "aɪ", "ə", "r"]
```

## 🔍 验证方法

运行测试脚本验证功能：

```bash
python test_phoneme_replacement.py
```

这将测试各种文本的音素替换效果。


