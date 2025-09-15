# 音素评分模块 (PhonemeScorer)

## 概述

`PhonemeScorer` 是一个专门用于考虑连读对发音评分影响的模块。它基于连读判断结果，对涉及连读的音素进行评分修正，以提高发音质量评估的准确性。

## 主要功能

1. **连读感知的音素评分**：根据连读类型对音素评分进行智能修正
2. **多种连读类型支持**：支持SH_LINKING、PLOSIVE_ELISION、R_LINKING等10+种连读类型
3. **模块化设计**：独立于连读判断模块，可灵活调用
4. **详细的结果记录**：提供每个音素的修正详情和原因

## 支持的连读类型及修正策略

| 连读类型 | 修正策略 | 描述 |
|---------|---------|------|
| SH_LINKING | max_score | s/z与ʃ的评分取最大值 |
| PLOSIVE_ELISION | silence_penalty | 爆破音脱落时的评分修正 |
| H_DROPPING | context_dependent | H音脱落的评分修正 |
| R_LINKING | linking_boost | R连音的评分提升(1.1x) |
| J_LINKING | linking_boost | J连音的评分提升(1.1x) |
| W_LINKING | linking_boost | W连音的评分提升(1.1x) |
| PLOSIVE_VOWEL | linking_boost | 爆破音与元音连读的评分提升 |
| FRICATIVE_VOWEL | linking_boost | 摩擦音与元音连读的评分提升 |
| LIQUID_VOWEL | linking_boost | 流音与元音连读的评分提升 |
| SAME_CONSONANT | same_consonant_boost | 相同辅音连读的评分提升(1.15x) |
| Y_LINKING | linking_boost | Y连音的评分提升 |

## 使用方法

### 基本用法

```python
from phoneme_scorer import PhonemeScorer
from Aligner import BatchAligner

# 1. 初始化
aligner = BatchAligner()
phoneme_scorer = PhonemeScorer()

# 2. 进行对齐和连读判断
emission, frame_duration = aligner.compute_emission(waveform)
token_spans = aligner.align_with_emission(emission, frame_duration, text, waveform)
word_spans = aligner.token_spans_to_word_spans(token_spans, text, aligner.text_to_phones_wav2vec2(text))
alignment_data = aligner.process_alignments(word_spans, frame_duration, text, waveform)

# 3. 进行音素评分
score_results = phoneme_scorer.score_phonemes(
    emission=emission,
    word_spans=word_spans,
    text=text,
    liaison_results=alignment_data["gaps"],
    processor=aligner.processor
)

# 4. 获取评分摘要
score_summary = phoneme_scorer.get_score_summary(score_results)

# 5. 更新word_spans中的评分
updated_word_spans = phoneme_scorer.update_word_spans_scores(word_spans, score_results)
```

### 运行测试

```bash
cd unified_liaison_detector
python test_phoneme_scorer.py
```

## 核心类和方法

### PhonemeScoreResult

音素评分结果的数据类：

```python
@dataclass
class PhonemeScoreResult:
    word_idx: int              # 单词索引
    phone_idx: int             # 音素索引
    original_score: float      # 原始评分
    corrected_score: float     # 修正后评分
    liaison_type: Optional[str] # 连读类型
    correction_reason: str     # 修正原因
```

### PhonemeScorer

主要的音素评分类：

#### 主要方法

- `score_phonemes()`: 对音素进行评分，考虑连读影响
- `get_score_summary()`: 获取评分摘要统计
- `update_word_spans_scores()`: 更新word_spans中的评分

#### 私有方法

- `_check_phoneme_liaison()`: 检查特定音素是否涉及连读
- `_apply_liaison_correction()`: 应用连读相关的评分修正
- `_max_score_correction()`: 最大评分修正
- `_silence_penalty_correction()`: 静音惩罚修正
- `_linking_boost_correction()`: 连音提升修正
- `_same_consonant_boost_correction()`: 相同辅音连读修正

## 评分修正算法

### 1. 最大评分修正 (max_score)

用于SH_LINKING等类型，取相关音素的最大评分：

```python
# 对于s→ʃ的连读，取s和ʃ的最大评分
corrected_score = max(original_score, s_score, sh_score)
```

### 2. 静音惩罚修正 (silence_penalty)

用于PLOSIVE_ELISION等类型，当检测到音素脱落时适度提升评分：

```python
# 如果pad得分明显高于原音素得分，说明发生了脱落
if avg_pad_score > original_score * 1.5:
    corrected_score = min(original_score * 1.2, 0.8)
```

### 3. 连音提升修正 (linking_boost)

用于R_LINKING、J_LINKING等类型，适度提升评分：

```python
# 连音通常会导致评分提升
boost_factor = 1.1  # 10%的提升
corrected_score = min(original_score * boost_factor, 1.0)
```

### 4. 相同辅音连读修正 (same_consonant_boost)

用于SAME_CONSONANT类型，更大的评分提升：

```python
# 相同辅音连读时，评分提升更多
boost_factor = 1.15  # 15%的提升
corrected_score = min(original_score * boost_factor, 1.0)
```

## 输出示例

```
=== 音素评分结果 ===
评分摘要: {
    'total_phonemes': 15,
    'liaison_affected': 3,
    'original_avg_score': 0.756,
    'corrected_avg_score': 0.812,
    'score_improvement': 0.056,
    'liaison_types': ['SH_LINKING', 'R_LINKING']
}

详细评分修正:
单词0 音素2: 0.623 -> 0.685 (SH_LINKING: max(s=0.685, ʃ=0.623))
单词1 音素0: 0.712 -> 0.783 (R_LINKING: 连音提升 1.1x)
单词2 音素1: 0.589 -> 0.677 (SAME_CONSONANT: 相同辅音连读提升 1.15x)
```

## 扩展性

### 添加新的连读类型

在 `_init_scoring_rules()` 方法中添加新的规则：

```python
'NEW_LIAISON_TYPE': {
    'affected_phonemes': ['phoneme1', 'phoneme2'],
    'correction_method': 'custom_method',
    'description': '新连读类型的描述'
}
```

### 添加新的修正方法

实现新的修正方法：

```python
def _custom_correction(self, original_score, phoneme_text, liaison_type, 
                      emission, word_idx, phone_idx, word_spans, processor):
    # 自定义修正逻辑
    corrected_score = your_custom_logic(original_score, ...)
    return corrected_score, "自定义修正原因"
```

## 注意事项

1. **emission复用**：该模块设计为复用已有的emission，避免重复计算
2. **模块独立性**：不依赖连读判断的具体实现，只使用连读结果
3. **评分范围**：所有修正后的评分都会被限制在[0, 1]范围内
4. **错误处理**：包含完善的异常处理，确保程序稳定性

## 依赖

- torch
- numpy
- liaison_rules (内部模块)
- Wav2Vec2Processor (通过参数传入)
