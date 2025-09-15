# C++友好的连读检测与音素评分系统

## 概述

本系统已经过优化，减少了对PyTorch框架的依赖，使用硬编码字典进行音素和ID的转换，便于后续转换为C++代码。

## 主要修改

### 1. 音素映射器 (PhonemeMapper)

**文件**: `phoneme_mapper.py`

- **功能**: 替代PyTorch的tokenizer，使用硬编码字典进行ID和音素转换
- **特点**: 
  - 纯Python实现，无PyTorch依赖
  - 支持双向转换（ID↔音素）
  - 包含有效性检查
  - 无需外部文件，完全自包含
  - 易于转换为C++

**主要方法**:
```python
mapper = PhonemeMapper()  # 无需文件路径
phoneme = mapper.id_to_phoneme_text(token_id)  # ID -> 音素
token_id = mapper.phoneme_to_id(phoneme)       # 音素 -> ID
```

### 2. 修改后的Aligner.py

**主要变化**:
- 添加了 `PhonemeMapper` 实例
- 在 `align_with_emission()` 中使用音素映射器替代processor
- 在 `process_alignments()` 中使用音素映射器获取音素文本
- 移除了对processor的依赖

**关键修改**:
```python
# 旧代码
target_phonemes = [self.processor.tokenizer.convert_tokens_to_ids(p) for p in target_phones]
last_phoneme = self.processor.tokenizer.convert_ids_to_tokens(last_phone_span.token)

# 新代码
target_phonemes = [self.phoneme_mapper.phoneme_to_id(p) for p in target_phones]
last_phoneme = self.phoneme_mapper.id_to_phoneme_text(last_phone_span.token)
```

### 3. 修改后的PhonemeScorer

**主要变化**:
- 添加了 `PhonemeMapper` 实例
- 移除了 `processor` 参数
- 在评分修正中使用音素映射器

**关键修改**:
```python
# 旧代码
def score_phonemes(self, emission, word_spans, text, liaison_results, processor):
    phoneme_text = self._get_phoneme_text(phoneme_token, processor)

# 新代码
def score_phonemes(self, emission, word_spans, text, liaison_results):
    phoneme_text = self.phoneme_mapper.id_to_phoneme_text(phoneme_token)
```

## 文件结构

```
unified_liaison_detector/
├── phoneme_mapper.py          # 音素映射器（新增）
├── Aligner.py                 # 修改后的对齐器
├── phoneme_scorer.py          # 修改后的音素评分器
├── liaison_detector.py        # 连读检测器
├── liaison_rules.py           # 连读规则
├── model_tokens.txt           # 音素映射文件（已废弃，仅作参考）
├── cpp_data_structures.h      # C++数据结构定义（新增）
├── test_phoneme_mapper.py     # 测试脚本（新增）
└── README_CppFriendly.md      # 本文档
```

## 依赖关系

### Python依赖
- `torch` - 仅用于模型推理和CTC对齐
- `torchaudio` - 仅用于音频加载和重采样
- `transformers` - 仅用于模型加载
- `numpy` - 数值计算
- `phonemizer` - 文本到音素转换

### 移除的依赖
- 不再直接使用 `processor.tokenizer` 进行音素转换
- 不再需要外部文件 `model_tokens.txt`
- 减少了PyTorch相关操作

## C++转换指南

### 1. 数据结构
参考 `cpp_data_structures.h` 文件，定义了所有必要的数据结构：
- `PhonemeScoreResult` - 音素评分结果
- `TokenSpan` - 音素对齐信息
- `LiaisonResult` - 连读判断结果
- `AlignmentData` - 对齐数据

### 2. 核心类
- `PhonemeMapper` - 音素映射器
- `LiaisonRules` - 连读规则
- `PhonemeScorer` - 音素评分器

### 3. 转换步骤
1. **音素映射器**: 使用 `std::unordered_map` 实现ID和音素的双向映射
2. **连读规则**: 将Python的字符串匹配转换为C++的条件判断
3. **音素评分**: 将评分修正算法转换为C++实现
4. **数值计算**: 使用C++标准库的数学函数

## 使用方法

### 基本使用
```python
from Aligner import BatchAligner
from phoneme_scorer import PhonemeScorer

# 初始化
aligner = BatchAligner()
phoneme_scorer = PhonemeScorer()

# 处理音频
emission, frame_duration = aligner.compute_emission(waveform)
token_spans = aligner.align_with_emission(emission, frame_duration, text, waveform)
word_spans = aligner.token_spans_to_word_spans(token_spans, text, aligner.text_to_phones_wav2vec2(text))

# 连读判断
alignment_data = aligner.process_alignments(word_spans, frame_duration, text, waveform)

# 音素评分
score_results = phoneme_scorer.score_phonemes(
    emission=emission,
    word_spans=word_spans,
    text=text,
    liaison_results=alignment_data["gaps"]
)
```

### 测试
```bash
cd unified_liaison_detector
python test_hardcoded_mapper.py  # 测试硬编码映射器
python test_phoneme_mapper.py    # 测试完整功能
```

## 性能优化

### 1. 减少PyTorch依赖
- 音素转换不再依赖PyTorch tokenizer
- 减少了GPU/CPU之间的数据传输

### 2. 内存优化
- 使用简单的字典映射替代复杂的tokenizer
- 减少了内存占用

### 3. 计算优化
- 音素转换操作更加轻量
- 便于后续C++优化

## 注意事项

1. **硬编码映射**: 音素映射直接硬编码在代码中，无需外部文件
2. **错误处理**: 音素映射器包含完善的错误处理机制
3. **兼容性**: 保持与原有API的兼容性
4. **扩展性**: 易于添加新的连读类型和评分规则
5. **C++友好**: 硬编码映射便于C++移植

## 后续开发

1. **C++实现**: 基于提供的数据结构进行C++移植
2. **性能优化**: 在C++中进一步优化计算性能
3. **跨平台**: 确保C++代码的跨平台兼容性
4. **测试**: 完善单元测试和集成测试

## 总结

通过引入 `PhonemeMapper` 类，我们成功地：
- 减少了对PyTorch框架的依赖
- 提高了代码的可移植性
- 为C++转换做好了准备
- 保持了原有功能的完整性

这个修改使得系统更加模块化，便于后续的C++移植和性能优化。
