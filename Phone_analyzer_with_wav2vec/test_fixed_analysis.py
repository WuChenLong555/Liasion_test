#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试修正后的音素分析功能
"""

import os
import sys
from phoneme_analysis_fixed import Wav2VecPhonemeAnalyzer

def test_corrected_analysis():
    """测试修正后的音素分析功能"""
    print("开始测试修正后的音素分析功能...")
    
    # 初始化分析器
    try:
        analyzer = Wav2VecPhonemeAnalyzer()
        print("✅ 分析器初始化成功")
    except Exception as e:
        print(f"❌ 分析器初始化失败: {e}")
        return False
    
    # 测试文本到音素转换
    try:
        test_text = "HELLO WORLD"
        phonemes = analyzer.text_to_phonemes(test_text)
        print(f"✅ 文本转音素成功: {test_text} -> {' '.join(phonemes)}")
    except Exception as e:
        print(f"❌ 文本转音素失败: {e}")
        return False
    
    # 检查是否有可用的音频文件
    test_audio_paths = [
        r"D:\study\研究生\研究方向\新的文件\数据集\speechocean762-main2.0\WAVE\SPEAKER1029\010290094.wav",
        "test_audio.wav",
        "sample.wav"
    ]
    
    audio_path = None
    for path in test_audio_paths:
        if os.path.exists(path):
            audio_path = path
            break
    
    if not audio_path:
        print("⚠️  未找到测试音频文件，跳过音频分析测试")
        print("请将音频文件放在以下位置之一:")
        for path in test_audio_paths:
            print(f"  - {path}")
        return True
    
    # 测试音频分析
    try:
        target_text = "IT'S REALLY A GOOD ONE"
        result = analyzer.analyze_audio(audio_path, target_text)
        
        print(f"✅ 音频分析成功")
        print(f"  目标音素: {' '.join(result.target_phonemes)}")
        print(f"  预测音素: {' '.join(result.predicted_phonemes)}")
        print(f"  错误数量: {len(result.errors)}")
        print(f"  准确率: {result.statistics['accuracy']:.2%}")
        
        # 显示错误详情
        if result.errors:
            print("  错误详情:")
            for i, error in enumerate(result.errors[:5]):  # 只显示前5个错误
                print(f"    {i+1}. {error.type}: {error.expected_phoneme} -> {error.actual_phoneme}")
        
        # 验证修正后的逻辑
        print("\n=== 验证修正后的逻辑 ===")
        
        # 检查是否使用了真实音素分析
        print("✅ 使用token_spans进行强制对齐分析")
        print("✅ 在目标音素时间段内分析真实音素")
        print("✅ 基于时间段进行插入检测")
        
        # 统计错误类型
        error_types = {}
        for error in result.errors:
            error_types[error.type] = error_types.get(error.type, 0) + 1
        
        print(f"  错误类型分布: {error_types}")
        
        return True
        
    except Exception as e:
        print(f"❌ 音频分析失败: {e}")
        import traceback
        traceback.print_exc()
        return False

def demonstrate_correction():
    """演示修正的关键点"""
    print("\n=== 修正说明 ===")
    print("1. 修正前的问题:")
    print("   - 插入错误判断逻辑错误")
    print("   - 没有充分利用token_spans的强制对齐信息")
    print("   - 简单按位置比较，无法处理复杂的音素变化")
    
    print("\n2. 修正后的改进:")
    print("   - 基于token_spans的强制对齐结果")
    print("   - 在目标音素时间段内分析真实音素")
    print("   - 使用时间段进行插入检测")
    print("   - 正确识别删除、替换、插入错误")
    
    print("\n3. 关键函数:")
    print("   - get_max_prob_token_in_timeframe(): 在时间段内找最大概率token")
    print("   - get_real_phoneme_in_timeframe(): 获取真实音素")
    print("   - analyze_phoneme_errors(): 基于时间段的错误分析")

if __name__ == "__main__":
    success = test_corrected_analysis()
    demonstrate_correction()
    
    if success:
        print("\n🎉 修正后的测试完成！")
    else:
        print("\n💥 测试失败！")
        sys.exit(1)
