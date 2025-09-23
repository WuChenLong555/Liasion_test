#!/usr/bin/env python3
"""
统一连读检测器 - 连读判断模块

这个模块负责：
1. 根据单词间的音素对判断可能的连读类型
2. 针对每种连读类型设置不同的gap阈值和相关特征阈值
3. 判断是否实际发生了连读
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torchaudio
import numpy as np
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass

# 导入现有组件
from 阈值确定.CONSTANT_VOWEL.batch_alignmen_liaison_CONSTANT_VOWEL_withSilence_withOpenSmile import BatchAligner
from 阈值确定.CONSTANT_VOWEL.opensmile_liaison_extractor import OpenSMILELiaisonExtractor
from 阈值确定.CONSTANT_VOWEL.liaison_rules import LiaisonRules, LiaisonType

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

@dataclass
class LiaisonJudgmentResult:
    """连读判断结果"""
    gap_idx: int
    word1: str
    word2: str
    phoneme1: str
    phoneme2: str
    possible_liaison_type: str  # 可能的连读类型
    is_liaison: bool           # 是否实际发生连读
    gap_duration: float        # gap持续时间
    features: Dict[str, Any]   # 相关特征
    judgment_reason: str       # 判断原因

class LiaisonThresholds:
    """连读判断阈值配置"""
    
    def __init__(self):
        # 定义不同连读类型的判断阈值
        self.thresholds = {
            'PLOSIVE_VOWEL': {# "gap < 0.05 一定是连读；0.05 < gap < 0.07 时，rythem_gap < 0.5 才是连读"
                'gap_threshold': 0.05,     
                'rythem_gap_threshold': 0.5, 
            },
            'FRICATIVE_VOWEL':{#"gap < 0.05 一定是连读；0.05 < gap < 0.09 时，rythem_gap < 0.8 才是连读
                'gap_threshold': 0.05,     
                'rythem_gap_threshold': 0.8,
            },
            'LIQUID_VOWEL':{
                'gap_to_nonliaison_mean_threshold':0.2,
            },
            'H_DROPPING': {#h_dropping_probability = 0.8,gap_CV = 3
                'h_dropping_probability_threshold': 0.8,      # H音脱落通常h音的置信度较低,小于0.8
                'gap_CV_threshold': 0.3,  # 音素置信度阈值
            },
            'R_LINKING': {
                'gap_threshold': 0.05,      # R连音gap阈值 recall 1 precision 0.90 cor :-0.6023
            },
            'J_LINKING': {#gap_th=0.20, audspecRasta_lengthL1norm_sma_percentile1 =0.91
                'gap_threshold': 0.20,      # 小于
                'audspecRasta_lengthL1norm_sma_percentile1_threshold': 0.91,#大于0.91
            },
            'W_LINKING': {
                'gap_threshold': 0.16,      # J连音gap较小
                'audspecRasta_lengthL1norm_sma_percentile1_threshold': 0.8, #大于0.8
            },
            'PLOSIVE_ELISION': {#audspecRasta_lengthL1norm_sma_peakMeanMeanDist=0 小于0
                'audspecRasta_lengthL1norm_sma_peakMeanMeanDist_threshold': 0,      
            },
            'SAME_CONSONANT': {
                'gap_threshold': 0.121,      # 相同辅音连读gap很小
            },
            'SH_LINKING': {
                'gap_threshold': 0.08,      # SH连读gap阈值
                'audspec_lengthL1norm_sma_peakMeanRel_threshold': 0.5,#小于0.5
            },
            'Y_LINKING': {    # Y连读gap阈值
                'rule_liaison_assimilation_probability_threshold':0.1 #大于0.1 #rule_liaison_assimilation_probability(row, max_prob = 0.1,
            }
        }
    
    def get_thresholds(self, liaison_type: str) -> Dict[str, float]:
        """获取指定连读类型的阈值"""
        return self.thresholds.get(liaison_type, {})

class PhonemeAnalyzer:
    """音素分析器"""
    
    def __init__(self):
        self.liaison_rules = LiaisonRules()
    
    def analyze_phoneme_pair(self, phoneme1: str, phoneme2: str, word2: str = None) -> Optional[str]:
        """
        分析音素对，判断可能的连读类型
        
        Args:
            phoneme1: 前一个音素
            phoneme2: 后一个音素
            word2: 后一个单词（用于H音脱落判断）
            
        Returns:
            可能的连读类型，如果没有则返回None
        """
        return self.liaison_rules.check_liaison(phoneme1, phoneme2, word2)
    

    
    def extract_frame_probability_features(self, logits: torch.Tensor, 
                                         frame_idx: int, prefix: str) -> Dict[str, float]:
        """提取单帧的概率特征"""
        if frame_idx < 0 or frame_idx >= logits.shape[0]:
            return {}
        
        frame_logits = logits[frame_idx]
        probabilities = torch.softmax(frame_logits, dim=-1)
        
        features = {
            f'{prefix}_max_prob': float(torch.max(probabilities)),
            f'{prefix}_entropy': float(-torch.sum(probabilities * torch.log(probabilities + 1e-8))),
        }
        
        return features
    


class LiaisonJudgmentEngine:
    """连读判断引擎"""
    def __init__(self):
        self.thresholds = LiaisonThresholds()
       
    
    # def __init__(self):
        
    #     self.phoneme_analyzer = PhonemeAnalyzer()
    #     self.opensmile_feature_extractor = OpenSMILEFeatureExtractor()
    
    
    def judge_by_type(self, liaison_type: str, features: Dict[str, Any]) -> Tuple[bool, str]:
        """
        根据连读类型进行具体判断
        
        Args:
            liaison_type: 连读类型
            features: 特征字典
            gap_info: gap信息
            
        Returns:
            (是否连读, 判断原因)
        """
        thresholds = self.thresholds.get_thresholds(liaison_type)
        if not thresholds:
            return False, f"No thresholds defined for {liaison_type}"
        
        
        # 根据连读类型进行具体判断，只使用阈值配置中明确定义的字段
        if liaison_type == 'PLOSIVE_VOWEL':
            return self.judge_plosive_vowel(features, thresholds)
        elif liaison_type == 'FRICATIVE_VOWEL':
            return self.judge_fracative_vowel(features, thresholds, )
        elif liaison_type == 'LIQUID_VOWEL':
            return self.judge_liquid_vowel(features, thresholds)
        elif liaison_type == 'H_DROPPING':
            return self.judge_h_dropping(features, thresholds)
        elif liaison_type == 'R_LINKING':
            return self.judge_r_linking(features, thresholds)
        elif liaison_type == 'J_LINKING':
            return self.judge_j_linking(features, thresholds)
        elif liaison_type == 'W_LINKING':
            return self.judge_w_linking(features, thresholds)
        elif liaison_type == 'PLOSIVE_ELISION':
            return self.judge_plosive_elision(features, thresholds)
        elif liaison_type == 'SAME_CONSONANT':
            return self.judge_same_consonant(features, thresholds)
        elif liaison_type == 'SH_LINKING':
            return self.judge_sh_linking(features, thresholds)
        elif liaison_type == 'Y_LINKING':
            return self.judge_y_linking(features, thresholds)
        else:
            # 对于未明确定义的类型，不进行处理
            return False, f"未定义的连读类型：{liaison_type}，不进行处理"
    
    
    
    def judge_plosive_vowel(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断爆破音+元音连读"""
        # 只使用阈值配置中明确定义的字段
        gap_threshold = thresholds.get('gap_threshold', 0.05)
        rythem_gap = thresholds.get('rythem_gap_threshold', 0.5)
        
        # 优先使用gap判断
        if features.get('gap', 0) < gap_threshold:
            return True, f"Gap < {gap_threshold}s (strong evidence)"
        
        # 如果提供了rythem_gap特征，结合判断
        rythem_gap_value = features.get('rythem_gap', 1.0)
        if 0.05 <= features.get('gap', 0) < 0.07 and rythem_gap_value < rythem_gap:
            return True, f"Gap between 0.05-0.07s and rythem_gap < {rythem_gap}"
        
        return False, f"Insufficient evidence (gap={features.get('gap', 0):.3f}s)"
    
    def judge_fracative_vowel(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断摩擦音+元音连读"""
        # 只使用阈值配置中明确定义的字段
        gap_threshold = thresholds.get('gap_threshold', 0.05)
        rythem_gap_threshold = thresholds.get('rythem_gap_threshold', 0.8)
        
        # 优先使用gap判断
        if features.get('gap', 0) < gap_threshold:
            return True, f"Gap < {gap_threshold}s (strong evidence)"
        
        # 如果提供了rythem_gap特征，结合判断
        rythem_gap_value = features.get('rythem_gap', 1.0)
        if 0.05 <= features.get('gap', 0) < 0.09 and rythem_gap_value < rythem_gap_threshold:
            return True, f"Gap between 0.05-0.09s and rythem_gap < {rythem_gap_threshold}"
        
        return False, f"Insufficient evidence (gap={gap_threshold:.3f}s)"
    
    def judge_liquid_vowel(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断流音+元音连读"""
        # 只使用阈值配置中明确定义的字段
        gap_to_nonliaison_mean = thresholds.get('gap_to_nonliaison_mean_threshold', 0.2)
        
        # 使用gap_to_nonliaison_mean特征判断
        gap_to_nonliaison_mean_value = features.get('gap_to_nonliaison_mean', 1.0)
        if gap_to_nonliaison_mean_value < gap_to_nonliaison_mean:
            return True, f"Gap to nonliaison mean < {gap_to_nonliaison_mean}"
        
        return False, f"Insufficient evidence (gap ratio={gap_to_nonliaison_mean_value:.3f})"
    
    def judge_h_dropping(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断H音脱落"""
        # 只使用阈值配置中明确定义的字段
        h_dropping_probability_threshold = thresholds.get('h_dropping_probability_threshold', 0.8)
        gap_CV_threshold = thresholds.get('gap_CV_threshold', 0.3)
        
        # 检查H音脱落概率
        h_dropping_prob = features.get('h_dropping_prob', 0.0)
        if h_dropping_prob <= h_dropping_probability_threshold:
            return True, f"H-dropping probability >= {h_dropping_probability_threshold:.2f} ({h_dropping_prob:.2f})"
        
        # 检查gap_CV特征
        gap_cv_value = features.get('gap_CV', 1.0)
        if gap_cv_value >= gap_CV_threshold:
            return True, f"Gap CV >= {gap_CV_threshold:.2f} ({gap_cv_value:.2f})"
        
        return False, "Insufficient evidence for H-dropping"
    
    def judge_r_linking(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断R连音"""
        # 只使用阈值配置中明确定义的字段
        gap_threshold = thresholds.get('gap_threshold', 0.05)
        
        if features.get('gap', 0) <= gap_threshold:
            return True, f"Gap <= {gap_threshold:.3f}s ({features.get('gap', 0):.3f}s)"
        
        return False, f"Gap too large for R-linking ({features.get('gap', 0):.3f}s > {gap_threshold:.3f}s)"
    
    def judge_j_linking(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断J连音"""
        # 只使用阈值配置中明确定义的字段
        gap_threshold = thresholds.get('gap_threshold', 0.20)
        audspecRasta_lengthL1norm_sma_percentile1_threshold = thresholds.get('audspecRasta_lengthL1norm_sma_percentile1_threshold', 0.91)
        
        # 检查gap
        if features.get('gap', 0) < gap_threshold and features.get('audspecRasta_lengthL1norm_sma_percentile1', 0) >= audspecRasta_lengthL1norm_sma_percentile1_threshold:
            return True, f"Gap too large for J-linking ({features.get('gap', 0):.3f}s > {gap_threshold:.3f}s)"
        else:
            return False, "Insufficient evidence for J-linking"

        
    
    def judge_w_linking(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断W连音"""
        # 只使用阈值配置中明确定义的字段
        gap_threshold = thresholds.get('gap_threshold', 0.16)
        audspec_threshold = thresholds.get('audspecRasta_lengthL1norm_sma_percentile1_threshold', 0.8)
        
        # 检查gap
        if features.get('gap', 0) < gap_threshold:
            return True, f"Gap too large for W-linking ({features.get('gap', 0):.3f}s > {gap_threshold:.3f}s)"
        
        # # 检查OpenSMILE特征
        # audspec_value = features.get('audspecRasta_lengthL1norm_sma_percentile1', 0.0)
        # if audspec_value >= audspec_threshold:
        #     return True, f"Audspec feature >= {audspec_threshold:.2f} ({audspec_value:.2f})"
        
        return False, "Insufficient evidence for W-linking"
    
    def judge_plosive_elision(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断爆破音省略"""
        # 只使用阈值配置中明确定义的字段
        audspec_threshold = thresholds.get('audspecRasta_lengthL1norm_sma_peakMeanMeanDist_threshold', 0)
        
        # 检查OpenSMILE特征
        audspec_value = features.get('audspecRasta_lengthL1norm_sma_peakMeanMeanDist', 0)
        if audspec_value < audspec_threshold:
            return True, f"Audspec feature < {audspec_threshold} ({audspec_value})"
        
        return False, "Insufficient evidence for plosive elision"
    
    def judge_same_consonant(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断相同辅音连读"""
        # 只使用阈值配置中明确定义的字段
        gap_threshold = thresholds.get('gap_threshold', 0.121)
        
        if features.get('gap', 0) <= gap_threshold:
            return True, f"Gap <= {gap_threshold:.3f}s ({features.get('gap', 0):.3f}s)"
        
        return False, f"Gap too large for same consonant ({features.get('gap', 0):.3f}s > {gap_threshold:.3f}s)"
    
    def judge_sh_linking(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断SH连读"""
        # 只使用阈值配置中明确定义的字段
        gap_threshold = thresholds.get('gap_threshold', 0.08)
        audspec_threshold = thresholds.get('audspec_lengthL1norm_sma_peakMeanRel_threshold', 0.5)
        
        # 检查gap
        if features.get('gap', 0) > gap_threshold:
            return False, f"Gap too large for SH-linking ({features.get('gaps',0):.3f}s > {gap_threshold:.3f}s)"
        
        # 检查OpenSMILE特征
        audspec_value = features.get('audspec_lengthL1norm_sma_peakMeanRel_threshold', 1.0)
        if audspec_value < audspec_threshold:
            return True, f"Audspec feature < {audspec_threshold:.2f} ({audspec_value:.2f})"
        
        return False, "Insufficient evidence for SH-linking"
    
    def judge_y_linking(self, features: Dict[str, Any], thresholds: Dict[str, float]) -> Tuple[bool, str]:
        """判断Y连读"""
        # 只使用阈值配置中明确定义的字段
        probability_threshold = thresholds.get('rule_liaison_assimilation_probability_threshold', 0.1)
        
        # 检查规则连读同化概率
        probability_value = features.get('rule_liaison_assimilation_probability_threshold', 0.0)
        if probability_value > probability_threshold:
            return True, f"Rule liaison assimilation probability > {probability_threshold:.2f} ({probability_value:.2f})"
        
        return False, "Insufficient evidence for Y-linking"
    
    

class UnifiedLiaisonDetector:
    """统一连读检测器 - 连读判断模块主类"""
    
    def __init__(self):
        self.aligner = BatchAligner()
        self.judgment_engine = LiaisonJudgmentEngine()
        logging.info("UnifiedLiaisonDetector initialized successfully")
    
    def process_sentence(self, waveform: torch.Tensor, text: str) -> Dict[str, Any]:
        """
        处理句子，判断所有可能的连读
        
        Args:
            waveform: 音频波形
            text: 文本内容
            
        Returns:
            连读判断结果
        """
        try:
            # 1. 基础对齐
            alignment_data = self.aligner.get_alignment(waveform, text)
            
            # 2. 处理每个gap
            judgment_results = []
            
            for gap_idx, gap_info in enumerate(alignment_data.get("gaps", [])):
                gap_info['gap_idx'] = gap_idx
                
                # 3. 判断连读
                judgment_result = self.judgment_engine.judge_liaison(
                    waveform, alignment_data, gap_info
                )
                
                judgment_results.append(judgment_result)
            
            # 4. 生成汇总
            summary = self.generate_summary(judgment_results)
            
            return {
                'alignment': alignment_data,
                'judgment_results': judgment_results,
                'summary': summary
            }
            
        except Exception as e:
            logging.error(f"Error processing sentence: {str(e)}")
            return {
                'alignment': {},
                'judgment_results': [],
                'summary': {},
                'error': str(e)
            }
    
    def generate_summary(self, judgment_results: List[LiaisonJudgmentResult]) -> Dict[str, Any]:
        """生成连读判断结果汇总"""
        summary = {
            'total_gaps': len(judgment_results),
            'possible_liaisons': len([r for r in judgment_results if r.possible_liaison_type != 'NONE']),
            'actual_liaisons': len([r for r in judgment_results if r.is_liaison]),
            'liaison_types': {},
            # 已移除置信度相关统计
        }
        
        if judgment_results:
            for result in judgment_results:
                if result.possible_liaison_type != 'NONE':
                    # 统计连读类型
                    liaison_type = result.possible_liaison_type
                    if liaison_type not in summary['liaison_types']:
                        summary['liaison_types'][liaison_type] = {'possible': 0, 'actual': 0}
                    summary['liaison_types'][liaison_type]['possible'] += 1
                    
                    if result.is_liaison:
                        summary['liaison_types'][liaison_type]['actual'] += 1
        
        return summary
    
    def print_results(self, results: Dict[str, Any]):
        """打印连读判断结果"""
        print("=" * 80)
        print("连读判断结果")
        print("=" * 80)
        
        # 打印汇总信息
        summary = results.get('summary', {})
        print(f"总gap数量: {summary.get('total_gaps', 0)}")
        print(f"可能连读: {summary.get('possible_liaisons', 0)}")
        print(f"实际连读: {summary.get('actual_liaisons', 0)}")
        
        print("\n连读类型分布:")
        for liaison_type, counts in summary.get('liaison_types', {}).items():
            possible = counts.get('possible', 0)
            actual = counts.get('actual', 0)
            print(f"  {liaison_type}: {actual}/{possible} (实际/可能)")
        
        
        # 打印详细结果
        judgment_results = results.get('judgment_results', [])
        if judgment_results:
            print("\n详细连读判断结果:")
            print("-" * 100)
            print(f"{'Gap':<4} {'单词对':<20} {'音素对':<10} {'可能类型':<15} {'实际连读':<8} {'判断原因'}")
            print("-" * 100)
            
            for result in judgment_results:
                word_pair = f"{result.word1}-{result.word2}"
                phoneme_pair = f"{result.phoneme1}-{result.phoneme2}"
                is_liaison_str = "是" if result.is_liaison else "否"
                
                print(f"{result.gap_idx:<4} {word_pair:<20} {phoneme_pair:<10} "
                      f"{result.possible_liaison_type:<15} {is_liaison_str:<8} "
                      f"{result.judgment_reason}")

def main():
    """主函数 - 测试连读判断模块"""
    try:
        # 初始化模块
        detector = UnifiedLiaisonDetector()
        
        # 测试用例
        test_cases = [
            {
                'text': 'I am a student',
                'description': '基础连读测试'
            }
        ]
        
        for test_case in test_cases:
            print(f"\n处理句子: '{test_case['text']}'")
            
            # 创建测试音频
            duration = 2.0
            sample_rate = 16000
            t = torch.linspace(0, duration, int(sample_rate * duration))
            waveform = torch.sin(2 * np.pi * 440 * t).unsqueeze(0)
            
            # 处理句子
            results = detector.process_sentence(waveform, test_case['text'])
            
            # 打印结果
            detector.print_results(results)
        
    except Exception as e:
        logging.error(f"Error in main: {str(e)}")

if __name__ == "__main__":
    main()