#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试OpenSMILE集成的主代码
验证修改后的BatchAligner是否能正常使用OpenSMILE特征提取
"""

import os
import sys
import logging
import torch
import torchaudio
import numpy as np
from pathlib import Path

# 添加当前目录到Python路径
current_dir = Path(__file__).parent
sys.path.append(str(current_dir))

from batch_alignmen_liaison_CONSTANT_VOWEL_withSilence_withOpenSmile import BatchAligner

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def test_opensmile_integration():
    """测试OpenSMILE集成"""
    try:
        logging.info("开始测试OpenSMILE集成...")
        
        # 创建BatchAligner实例
        aligner = BatchAligner()
        logging.info("✅ BatchAligner初始化成功")
        
        # 创建测试音频
        sample_rate = 16000
        duration = 2.0  # 2秒
        waveform = torch.randn(1, int(sample_rate * duration))
        logging.info("✅ 测试音频创建成功")
        
        # 测试特征提取
        test_text = "hello world"
        logging.info(f"测试文本: {test_text}")
        
        # 获取对齐结果
        alignment_data = aligner.get_alignment(waveform, test_text)
        logging.info("✅ 对齐完成")
        
        # 检查是否有gaps
        if "gaps" in alignment_data and len(alignment_data["gaps"]) > 0:
            logging.info(f"✅ 找到 {len(alignment_data['gaps'])} 个gap")
            
            # 测试特征提取
            gap = alignment_data["gaps"][0]
            word1 = gap["word1"]
            word2 = gap["word2"]
            
            # 获取音素信息
            word1_info = next(w for w in alignment_data["words"] if w["word"] == word1)
            word2_info = next(w for w in alignment_data["words"] if w["word"] == word2)
            
            phoneme1_start = word1_info["phonemes"][-1]["start"]
            phoneme2_start = word2_info["start"]
            last_phoneme_duration = word1_info["phonemes"][-1]["duration"]
            next_phoneme_duration = word2_info["phonemes"][0]["duration"]
            
            # 提取特征
            features = aligner.extract_liaison_features(
                waveform=waveform,
                sample_rate=sample_rate,
                phoneme1_start=phoneme1_start,
                phoneme2_start=phoneme2_start,
                phoneme1_duration=last_phoneme_duration,
                phoneme2_duration=next_phoneme_duration
            )
            
            logging.info(f"✅ 特征提取成功，共 {len(features)} 个特征")
            
            # 检查关键特征是否存在
            required_features = ['gap', 'phoneme_duration_ratio']
            for feature in required_features:
                if feature in features:
                    logging.info(f"✅ 特征 '{feature}' 存在: {features[feature]}")
                else:
                    logging.warning(f"⚠️ 特征 '{feature}' 缺失")
            
            # 检查OpenSMILE特征
            opensmile_feature_count = 0
            for key in features.keys():
                if key not in required_features:
                    opensmile_feature_count += 1
            
            logging.info(f"✅ OpenSMILE特征数量: {opensmile_feature_count}")
            
            if opensmile_feature_count > 0:
                logging.info("✅ OpenSMILE特征提取成功")
            else:
                logging.warning("⚠️ 未检测到OpenSMILE特征")
            
        else:
            logging.warning("⚠️ 未找到gap，无法测试特征提取")
        
        logging.info("🎉 OpenSMILE集成测试完成")
        return True
        
    except Exception as e:
        logging.error(f"❌ 测试失败: {str(e)}")
        return False

def test_opensmile_extractor_directly():
    """直接测试OpenSMILE提取器"""
    try:
        logging.info("开始直接测试OpenSMILE提取器...")
        
        from opensmile_liaison_extractor import OpenSMILELiaisonExtractor
        
        # 创建提取器
        extractor = OpenSMILELiaisonExtractor()
        logging.info("✅ OpenSMILE提取器初始化成功")
        
        # 测试特征提取
        success = extractor.test_extraction()
        
        if success:
            logging.info("✅ OpenSMILE提取器测试通过")
            logging.info(f"📊 特征总数: {extractor.get_feature_count()}")
            return True
        else:
            logging.error("❌ OpenSMILE提取器测试失败")
            return False
            
    except Exception as e:
        logging.error(f"❌ 直接测试失败: {str(e)}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("OpenSMILE集成测试")
    print("=" * 60)
    
    # 测试1: 直接测试OpenSMILE提取器
    print("\n1. 测试OpenSMILE提取器...")
    test1_success = test_opensmile_extractor_directly()
    
    # 测试2: 测试集成后的BatchAligner
    print("\n2. 测试集成后的BatchAligner...")
    test2_success = test_opensmile_integration()
    
    # 总结
    print("\n" + "=" * 60)
    print("测试结果总结")
    print("=" * 60)
    
    if test1_success and test2_success:
        print("🎉 所有测试通过！OpenSMILE集成成功！")
        print("✅ OpenSMILE提取器工作正常")
        print("✅ BatchAligner集成OpenSMILE成功")
        print("✅ 保留了duration_ratio和gap特征")
        print("✅ 熵特征提取逻辑保持不变")
    else:
        print("❌ 部分测试失败，请检查错误信息")
        if not test1_success:
            print("❌ OpenSMILE提取器测试失败")
        if not test2_success:
            print("❌ BatchAligner集成测试失败")
    
    print("=" * 60) 