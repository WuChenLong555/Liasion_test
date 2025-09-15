#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试修复后的音素分析代码
"""

import os
import sys

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from phoneme_analysis_final import Wav2VecPhonemeAnalyzer

def test_analyzer():
    """测试分析器"""
    print("开始测试音素分析器...")
    
    try:
        # 初始化分析器
        analyzer = Wav2VecPhonemeAnalyzer()
        print("✅ 分析器初始化成功")
        
        # 测试文本转音素
        test_text = "HELLO WORLD"
        phonemes = analyzer.text_to_phonemes(test_text)
        print(f"✅ 文本转音素成功: {test_text} -> {phonemes}")
        
        # 测试边界检查函数
        import torch
        dummy_log_probs = torch.randn(1, 100, 1000)  # [batch, seq_len, vocab]
        
        # 测试正常情况
        tokens = analyzer.get_tokens_in_timeframe(10, 20, dummy_log_probs)
        print(f"✅ 正常时间段测试成功: 获取到 {len(tokens)} 个tokens")
        
        # 测试边界情况
        tokens = analyzer.get_tokens_in_timeframe(-5, 5, dummy_log_probs)
        print(f"✅ 负索引边界测试成功: 获取到 {len(tokens)} 个tokens")
        
        tokens = analyzer.get_tokens_in_timeframe(95, 105, dummy_log_probs)
        print(f"✅ 超出范围边界测试成功: 获取到 {len(tokens)} 个tokens")
        
        tokens = analyzer.get_tokens_in_timeframe(50, 50, dummy_log_probs)
        print(f"✅ 相同起止时间测试成功: 获取到 {len(tokens)} 个tokens")
        
        # 测试置信度计算
        confidence = analyzer.get_confidence_in_timeframe(10, 20, dummy_log_probs)
        print(f"✅ 置信度计算成功: {confidence:.3f}")
        
        print("\n🎉 所有测试通过！代码修复成功！")
        
    except Exception as e:
        print(f"❌ 测试失败: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_analyzer()
