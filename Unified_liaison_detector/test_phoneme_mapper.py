#!/usr/bin/env python3
"""
测试音素映射器
"""

import torch
import torchaudio
from pathlib import Path
import logging
from Aligner import BatchAligner
from phoneme_scorer import PhonemeScorer
from phoneme_mapper import PhonemeMapper

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def test_phoneme_mapper():
    """测试音素映射器"""
    print("=== 测试音素映射器 ===")
    
    # 测试音素映射器
    mapper = PhonemeMapper()
    
    # 测试ID到音素转换
    test_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    print("ID到音素转换测试:")
    for token_id in test_ids:
        phoneme = mapper.id_to_phoneme_text(token_id)
        print(f"  ID {token_id:2d} -> '{phoneme}'")
    
    # 测试音素到ID转换
    test_phonemes = ["<pad>", "<s>", "</s>", "<unk>", "n", "s", "t", "ə", "l", "a", "i"]
    print("\n音素到ID转换测试:")
    for phoneme in test_phonemes:
        token_id = mapper.phoneme_to_id(phoneme)
        print(f"  '{phoneme}' -> ID {token_id:2d}")
    
    # 测试词汇表大小
    print(f"\n词汇表大小: {mapper.get_vocab_size()}")
    
    # 测试有效性检查
    print(f"\n有效性检查:")
    print(f"  's' 是否有效: {mapper.is_valid_phoneme('s')}")
    print(f"  'x' 是否有效: {mapper.is_valid_phoneme('x')}")
    print(f"  ID 5 是否有效: {mapper.is_valid_id(5)}")
    print(f"  ID 999 是否有效: {mapper.is_valid_id(999)}")

def test_integration():
    """测试集成功能"""
    print("\n=== 测试集成功能 ===")
    
    # 示例文件路径（请根据实际情况修改）
    example_wav = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL\000010069.wav"
    example_lab = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL\000010069.lab"
    
    if not (Path(example_wav).exists() and Path(example_lab).exists()):
        print("❌ 示例文件不存在，跳过集成测试")
        return
    
    try:
        # 初始化对齐器
        aligner = BatchAligner()
        
        # 加载音频和文本
        waveform, sample_rate = torchaudio.load(str(example_wav))
        if sample_rate != 16000:
            waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
        
        with open(example_lab, "r", encoding="utf-8") as f:
            text = f.read().strip()
        
        print(f"测试文本: {text}")
        
        # 1) 提取 emission
        emission, frame_duration = aligner.compute_emission(waveform)
        print("✅ 成功提取emission")
        
        # 2) 进行对齐
        token_spans = aligner.align_with_emission(emission, frame_duration, text, waveform)
        word_spans = aligner.token_spans_to_word_spans(token_spans, text, aligner.text_to_phones_wav2vec2(text))
        print("✅ 成功完成对齐")
        
        # 3) 进行连读判断
        alignment_data = aligner.process_alignments(word_spans, frame_duration, text, waveform)
        print("✅ 成功完成连读判断")
        
        # # 4) 进行音素评分
        # phoneme_scorer = PhonemeScorer()
        # score_results = phoneme_scorer.score_phonemes(
        #     emission=emission,
        #     word_spans=word_spans,
        #     text=text,
        #     liaison_results=alignment_data["gaps"]
        # )
        # print("✅ 成功完成音素评分")
        
        # # 显示结果摘要
        # score_summary = phoneme_scorer.get_score_summary(score_results)
        # print(f"\n评分摘要: {score_summary}")
        
        print("\n✅ 集成测试完成！")
        
    except Exception as e:
        print(f"❌ 集成测试失败: {str(e)}")
        logging.error(f"Integration test failed: {str(e)}")

def main():
    """主函数"""
    try:
        # 测试音素映射器
        test_phoneme_mapper()
        
        # 测试集成功能
        # test_integration()
        
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        logging.error(f"Test failed: {str(e)}")

if __name__ == "__main__":
    main()
