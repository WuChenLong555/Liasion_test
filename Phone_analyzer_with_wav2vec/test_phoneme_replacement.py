#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试音素替换功能
"""

import os
import sys

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from phoneme_analysis_final import Wav2VecPhonemeAnalyzer

def test_phoneme_replacement():
    """测试音素替换功能"""
    print("🧪 开始测试音素替换功能...")
    
    try:
        # 初始化分析器
        analyzer = Wav2VecPhonemeAnalyzer()
        print("✅ 分析器初始化成功")
        
        # 测试包含复合音素的文本
        test_cases = [
            "HELLO",  # 普通文本
            "FIRE",   # 可能包含aɪə
            "HIRE",   # 可能包含aɪɚ
            "DEER",   # 可能包含iə
        ]
        
        for text in test_cases:
            print(f"\n📝 测试文本: {text}")
            phonemes = analyzer.text_to_phonemes(text)
            print(f"   音素序列: {phonemes}")
            
            # 检查是否包含复合音素
            compound_phonemes = ["aɪə", "aɪɚ", "iə"]
            found_compounds = [p for p in compound_phonemes if p in phonemes]
            if found_compounds:
                print(f"   ⚠️  发现复合音素: {found_compounds}")
            else:
                print(f"   ✅ 无复合音素")
        
        print("\n🎉 音素替换功能测试完成！")
        print("📊 替换规则:")
        print("   - aɪə → [aɪ, ə]")
        print("   - aɪɚ → [aɪ, ɚ]")
        print("   - iə → [i, ə]")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_phoneme_replacement()


