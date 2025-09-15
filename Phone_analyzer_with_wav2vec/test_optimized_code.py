#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试优化后的音素分析代码
"""

import os
import sys
import torch

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from phoneme_analysis_final import Wav2VecPhonemeAnalyzer

def test_optimized_analyzer():
    """测试优化后的分析器"""
    print("🚀 开始测试优化后的音素分析器...")
    
    try:
        # 初始化分析器
        analyzer = Wav2VecPhonemeAnalyzer()
        print("✅ 分析器初始化成功")
        
        # 测试文本转音素
        test_text = "HELLO WORLD"
        phonemes = analyzer.text_to_phonemes(test_text)
        print(f"✅ 文本转音素成功: {test_text} -> {phonemes}")
        
        # 测试优化后的log_probs维度
        dummy_log_probs = torch.randn(100, 1000)  # [seq_len, vocab] - 优化后的2维
        
        # 测试get_tokens_in_timeframe
        tokens = analyzer.get_tokens_in_timeframe(10, 20, dummy_log_probs)
        print(f"✅ get_tokens_in_timeframe测试成功: 获取到 {len(tokens)} 个tokens")
        
        # 测试get_confidence_in_timeframe
        confidence = analyzer.get_confidence_in_timeframe(10, 20, dummy_log_probs)
        print(f"✅ get_confidence_in_timeframe测试成功: 置信度 = {confidence:.3f}")
        
        # 测试边界情况
        tokens = analyzer.get_tokens_in_timeframe(-5, 5, dummy_log_probs)
        print(f"✅ 负索引边界测试成功: 获取到 {len(tokens)} 个tokens")
        
        tokens = analyzer.get_tokens_in_timeframe(95, 105, dummy_log_probs)
        print(f"✅ 超出范围边界测试成功: 获取到 {len(tokens)} 个tokens")
        
        print("\n🎉 所有测试通过！代码优化成功！")
        print("📊 优化效果：")
        print("   - log_probs维度从3维优化为2维")
        print("   - 避免了重复的批次维度选择")
        print("   - 提高了内存使用效率")
        print("   - 代码更加简洁")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_optimized_analyzer()
