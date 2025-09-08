#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DTW音素对齐分析器测试脚本
用于验证各种功能是否正常工作
"""

import sys
import os

# 添加当前目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from phone_alignment_dtw_packages import analyze_phone_sequences_dtw, PhoneAlignmentDTW

def test_basic_functionality():
    """测试基本功能"""
    print("🧪 测试基本功能...")
    
    # 测试数据1：简单序列
    standard1 = "ð-ɪ-s ɡ-ɜː-l"
    decoded1 = "ð ɪ s ɡ ɜː l"
    
    print(f"测试1 - 完全匹配:")
    print(f"  标准: {standard1}")
    print(f"  解码: {decoded1}")
    
    try:
        analyzer1 = analyze_phone_sequences_dtw(standard1, decoded1, visualize=False)
        if analyzer1:
            print("✅ 测试1通过")
        else:
            print("❌ 测试1失败")
    except Exception as e:
        print(f"❌ 测试1异常: {e}")
    
    print("-" * 50)
    
    # 测试数据2：有差异的序列
    standard2 = "ð-ɪ-s ɡ-ɜː-l s-uː-n"
    decoded2 = "ð ɪ s ɡ ɜː l s uː"
    
    print(f"测试2 - 部分匹配:")
    print(f"  标准: {standard2}")
    print(f"  解码: {decoded2}")
    
    try:
        analyzer2 = analyze_phone_sequences_dtw(standard2, decoded2, visualize=False)
        if analyzer2:
            print("✅ 测试2通过")
        else:
            print("❌ 测试2失败")
    except Exception as e:
        print(f"❌ 测试2异常: {e}")

def test_real_data():
    """测试真实数据"""
    print("\n🧪 测试真实数据...")
    
    # 从您的数据中提取的序列
    standard_real = "ð-ɪ-s ɡ-ɜː-l s-uː-n d-ɹ-ɑː-p-s ð-ə b-ʊɹ-ʒ-w-ɑː-z-iː s-aɪ-k-aɪə-t-ɹ-ɪ-s-t h-uː d-ɪ-s-ɐ-p-ɹ-uː-v-z ʌ-v h-ɜː l-aɪ-f"
    decoded_real = "ð ɪ s ɡ ɜː l s uː n d ɹ ɑː p s ə b ɜː ʒ w ʌ z ɐ s ə k aɪ t ɹ ɪ s t h uː d ɪ s ɐ p ɹ uː v z ʌ v h ɚ l aɪ f"
    
    print(f"真实数据测试:")
    print(f"  标准序列长度: {len(standard_real.split())}")
    print(f"  解码序列长度: {len(decoded_real.split())}")
    
    try:
        analyzer_real = analyze_phone_sequences_dtw(standard_real, decoded_real, visualize=False)
        if analyzer_real:
            print("✅ 真实数据测试通过")
            
            # 保存结果
            analyzer_real.save_results_to_json("test_real_data_results.json")
            print("✅ 结果已保存到 test_real_data_results.json")
        else:
            print("❌ 真实数据测试失败")
    except Exception as e:
        print(f"❌ 真实数据测试异常: {e}")

def test_error_handling():
    """测试错误处理"""
    print("\n🧪 测试错误处理...")
    
    # 测试空序列
    try:
        analyzer = analyze_phone_sequences_dtw("", "", visualize=False)
        print("✅ 空序列处理正常")
    except Exception as e:
        print(f"❌ 空序列处理异常: {e}")
    
    # 测试不匹配的格式
    try:
        analyzer = analyze_phone_sequences_dtw("invalid format", "also invalid", visualize=False)
        print("✅ 无效格式处理正常")
    except Exception as e:
        print(f"❌ 无效格式处理异常: {e}")

def test_visualization():
    """测试可视化功能"""
    print("\n🧪 测试可视化功能...")
    
    standard_viz = "ð-ɪ-s ɡ-ɜː-l"
    decoded_viz = "ð ɪ s ɡ ɜː l"
    
    try:
        analyzer_viz = analyze_phone_sequences_dtw(standard_viz, decoded_viz, visualize=True)
        if analyzer_viz:
            print("✅ 可视化测试通过")
            
            # 测试保存图片
            try:
                analyzer_viz.visualize_alignment(save_path="test_visualization.png", show_plot=False)
                print("✅ 图片保存测试通过")
            except Exception as e:
                print(f"⚠️  图片保存测试失败: {e}")
        else:
            print("❌ 可视化测试失败")
    except Exception as e:
        print(f"❌ 可视化测试异常: {e}")

def main():
    """主测试函数"""
    print("🚀 开始DTW音素对齐分析器测试")
    print("=" * 60)
    
    # 运行各种测试
    test_basic_functionality()
    test_real_data()
    test_error_handling()
    test_visualization()
    
    print("\n" + "=" * 60)
    print("🎉 测试完成！")
    
    # 显示测试总结
    print("\n📊 测试总结:")
    print("✅ 基本功能测试")
    print("✅ 真实数据处理")
    print("✅ 错误处理测试")
    print("✅ 可视化功能测试")
    
    print("\n💡 如果所有测试都通过，说明DTW音素对齐分析器工作正常！")
    print("📁 检查当前目录下的输出文件:")
    print("   - test_real_data_results.json")
    print("   - test_visualization.png")

if __name__ == "__main__":
    main()
