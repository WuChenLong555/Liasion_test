#!/usr/bin/env python3
"""
测试硬编码的音素映射器
"""

import logging
from phoneme_mapper import PhonemeMapper

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def test_hardcoded_mapper():
    """测试硬编码的音素映射器"""
    print("=== 测试硬编码音素映射器 ===")
    
    # 创建映射器实例
    mapper = PhonemeMapper()
    
    # 测试一些常见的音素
    test_cases = [
        ("s", 5),
        ("ʃ", 38),
        ("t", 6),
        ("ə", 7),
        ("n", 4),
        ("l", 8),
        ("k", 11),
        ("d", 12),
        ("m", 13),
        ("p", 18),
        ("b", 26),
        ("f", 23),
        ("v", 25),
        ("z", 21),
        ("ð", 22),
        ("θ", 52),
        ("r", 27),  # 注意：这里应该是 "ɹ"
        ("w", 32),
        ("j", 24),
        ("h", 39),
        ("pad", 0),
        ("unk", 3)  # 不存在的音素应该返回3
    ]
    
    print("音素到ID转换测试:")
    for phoneme, expected_id in test_cases:
        actual_id = mapper.phoneme_to_id(phoneme)
        status = "✅" if actual_id == expected_id else "❌"
        print(f"  {status} '{phoneme}' -> ID {actual_id:2d} (期望: {expected_id:2d})")
    
    print("\nID到音素转换测试:")
    for phoneme, token_id in test_cases:
        actual_phoneme = mapper.id_to_phoneme_text(token_id)
        status = "✅" if actual_phoneme == phoneme else "❌"
        print(f"  {status} ID {token_id:2d} -> '{actual_phoneme}' (期望: '{phoneme}')")
    
    # 测试有效性检查
    print(f"\n有效性检查:")
    print(f"  's' 是否有效: {mapper.is_valid_phoneme('s')}")
    print(f"  'x' 是否有效: {mapper.is_valid_phoneme('x')}")
    print(f"  ID 5 是否有效: {mapper.is_valid_id(5)}")
    print(f"  ID 999 是否有效: {mapper.is_valid_id(999)}")
    
    # 测试词汇表大小
    print(f"\n词汇表大小: {mapper.get_vocab_size()}")
    
    # 显示所有音素
    all_phonemes = mapper.get_all_phonemes()
    print(f"\n所有音素 ({len(all_phonemes)}个):")
    for i, phoneme in enumerate(sorted(all_phonemes)):
        if i % 10 == 0:
            print()
        print(f"  {phoneme:8s}", end="")
    print()

def test_specific_phonemes():
    """测试特定的音素映射"""
    print("\n=== 测试特定音素映射 ===")
    
    mapper = PhonemeMapper()
    
    # 测试一些特殊的音素
    special_phonemes = [
        "ɑː", "ŋ", "æ", "iː", "ʊɹ", "ʌ", "tʃ", "aʊ", "n̩", "ʒ",
        "ɪɹ", "aɪ", "iə", "ɔɪ", "ᵻ", "ɐ", "ɡ", "ɚ", "ɛɹ", "dʒ",
        "əl", "ɑːɹ", "aɪə", "ɔː", "ɔːɹ", "aɪɚ", "oʊ", "ʔ", "ɜː"
    ]
    
    print("特殊音素映射测试:")
    for phoneme in special_phonemes:
        token_id = mapper.phoneme_to_id(phoneme)
        back_to_phoneme = mapper.id_to_phoneme_text(token_id)
        status = "✅" if back_to_phoneme == phoneme else "❌"
        print(f"  {status} '{phoneme}' <-> ID {token_id:3d} <-> '{back_to_phoneme}'")

def main():
    """主函数"""
    try:
        # 测试基本功能
        test_hardcoded_mapper()
        
        # 测试特殊音素
        test_specific_phonemes()
        
        print("\n✅ 所有测试完成！")
        
    except Exception as e:
        print(f"❌ 测试失败: {str(e)}")
        logging.error(f"Test failed: {str(e)}")

if __name__ == "__main__":
    main()
