import imp
from itertools import count
import json
import torch
import logging
from typing import List, Dict
from dataclasses import dataclass
from pathlib import Path
import logging
import os
import sys
from pathlib import Path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# 新增：导入liaison_rules
from liaison_rules import LiaisonRules, LiaisonType, IPAPhoneSets
@dataclass
class TokenSpan:
    token: int
    start: int
    end: int
    score: float

class AssimilationAnalyzer:
    def __init__(self, processor):
        """
        初始化分析器，只判断相同辅音连读
        """
        self.processor = processor
        # 获取所有辅音音素id
        from liaison_rules import IPAPhoneSets
        self.consonant_phones = list(IPAPhoneSets.CONSONANTS)
        self.phoneme_ids = {
            phone: processor.tokenizer.convert_tokens_to_ids(phone)
            for phone in self.consonant_phones
        }

    def find_assimilation_positions(self, word_spans: List[List[TokenSpan]]) -> List[Dict]:
        """
        查找相同辅音连读位置
        """
        linking_positions = []
        for i in range(len(word_spans) - 1):
            current_word_spans = word_spans[i]
            next_word_spans = word_spans[i + 1]
            if not (current_word_spans and next_word_spans):
                continue
            last_span = current_word_spans[-1]
            first_span = next_word_spans[0]

            # 获取音素
            last_phoneme = self.processor.tokenizer.convert_ids_to_tokens(last_span.token)
            first_phoneme = self.processor.tokenizer.convert_ids_to_tokens(first_span.token)

            # 判断是否为相同辅音连读
            from liaison_rules import LiaisonRules, LiaisonType
            liaison_type = LiaisonRules.check_liaison(last_phoneme, first_phoneme)
            if liaison_type != LiaisonType.SAME_CONSONANT:
                continue  # 跳过非相同辅音连读

            # 计算概率的获取区间
            start = current_word_spans[-2].end + 1 if len(current_word_spans) > 1 else last_span.start
            end = next_word_spans[1].start - 1  if len(next_word_spans) > 1 else first_span.end

            gap = first_span.start - last_span.end
            last_phoneme_score = last_span.score

            linking_positions.append({
                'word_index': i,
                'phoneme_pair': (last_phoneme, first_phoneme),
                'last_phone': last_phoneme,
                'type': f'{last_phoneme}_SAME_CONSONANT_LINKING',
                'span': {'start': int(start), 'end': int(end)},
                'gap': gap,
                'last_phoneme_score': last_phoneme_score,
            })
        return linking_positions

    def analyze_probabilities(self, emission: torch.Tensor, assimilation_positions: List[Dict]) -> List[Dict]:
        """
        分析同化位置的音素概率
        Args:
            emission: 模型输出的logits
            assimilation_positions: 同化位置信息列表
        Returns:
            包含同化概率分析的结果列表
        """
        results = []
        
        for pos in assimilation_positions:
            start_idx = pos['span']['start']
            end_idx = pos['span']['end']
            # 确保使用浮点数类型的gap
            gap = pos['gap']
            
            assimilated_phoneme = pos['last_phone']
            assimilated_id = self.phoneme_ids[assimilated_phoneme]
            
            # 计算同化音素的最大概率
            max_prob = 0.0
            max_prob_frame = start_idx
            frame_probs = []
            max_entropy = 0.0  # 记录最大熵
            
            # 新增：统计last_phone出现的帧索引
            last_phone_frames = []
            for i in range(start_idx, end_idx):
                if i < len(emission):
                    probs = torch.softmax(emission[i], dim=-1)
                    prob = probs[assimilated_id].item()
                    if prob > max_prob:
                        max_prob = prob
                        max_prob_frame = i
                    # 判断当前帧解码为last_phone
                    pred_token_id = int(torch.argmax(probs).item())
                    if pred_token_id == assimilated_id:
                        last_phone_frames.append(i)
                    # 计算当前帧的熵
                    log_probs = torch.log(probs + 1e-10)  # 添加小值防止log(0)
                    entropy = -torch.sum(probs * log_probs).item()
                    max_entropy = max(max_entropy, entropy)  # 更新最大熵
                    # 记录所有相关音素的概率
                    frame_probs.append({
                        'frame_idx': i,
                        'probabilities': {
                            phone: probs[self.phoneme_ids[phone]].item()
                            for phone in self.phoneme_ids.keys()
                        },
                        'entropy': entropy  # 记录每一帧的熵
                    })
            # 新增：计算出现次数和间隔
            last_phone_count = len(last_phone_frames)
            last_phone_intervals = []
            if last_phone_count <= 1:
                last_phone_intervals = [0]
            else:
                for idx in range(1, last_phone_count):
                    last_phone_intervals.append(last_phone_frames[idx] - last_phone_frames[idx-1])
            # 如果多次出现，间隔为所有间隔之和
            last_phone_interval_sum = sum(last_phone_intervals) if last_phone_count > 1 else 0
            # 计算count_sum，是出现次数*间隔的和
            count_sum = sum(last_phone_intervals) if last_phone_count > 1 else 0
           
            # 计算熵除以gap的特征，如果gap=0，则entropy_div_gap应该是一个比较大的值
            if gap == 0:
                entropy_div_gap = entropy / 0.01
                max_prob_div_gap = max_prob / 0.01
            else:
                entropy_div_gap = entropy / gap
                max_prob_div_gap = max_prob / gap
            results.append({
                'position': pos,
                'max_assimilated_prob': max_prob,
                'max_prob_frame': max_prob_frame,
                'frame_probabilities': frame_probs,
                'max_entropy': max_entropy,  # 添加最大熵特征
                'entropy_div_gap': entropy_div_gap,  # 添加熵除以gap的特征
                'max_prob_div_gap': max_prob_div_gap,
                'last_phoneme_score': pos['last_phoneme_score'],
                'last_phone_count': last_phone_count,
                'last_phone_intervals': last_phone_intervals,
                'last_phone_interval_sum': last_phone_interval_sum,
                'count_sum': count_sum,
            })
        return results

    def get_assimilation_features(self, alignment_data: Dict, emission: torch.Tensor,token_spans: List[TokenSpan],text: str,phones_str: str) -> Dict:
        """
        获取同化特征
        Args:
            alignment_data: 对齐结果数据
            emission: 模型输出的logits
            token_spans: token的跨度信息
            text: 原始文本
            phones_str: 音素字符串
        Returns:
            添加了同化特征的对齐数据
        """
        try:
            # 从alignment_data中获取word_spans
            word_spans = token_spans_to_word_spans(token_spans,text,phones_str)
            
            # 查找同化位置
            assimilation_positions = self.find_assimilation_positions(word_spans)
            
            # 分析同化概率
            if assimilation_positions:
                assimilation_probs = self.analyze_probabilities(emission, assimilation_positions)
                
                # 检查 gaps 的完整性
                if len(alignment_data["gaps"]) != len(word_spans) - 1:
                    logging.warning(f"Gaps数量 ({len(alignment_data['gaps'])}) 与单词间隔数量 ({len(word_spans) - 1}) 不匹配")
                
                # 将同化特征添加到gaps中
                for gap_idx, gap in enumerate(alignment_data["gaps"]):
                    assimilation_info = next(
                        (a for a in assimilation_probs 
                         if a['position']['word_index'] == gap_idx),
                        None
                    )
                    
                    if assimilation_info:
                        if 'features' not in gap:
                            gap['features'] = {}
                            
                        # 确保所有数值都是浮点数类型
                        max_prob = float(assimilation_info['max_assimilated_prob'])
                        max_entropy = float(assimilation_info.get('max_entropy', 0.0))
                        entropy_div_gap = float(assimilation_info.get('entropy_div_gap', 0.0))
                        max_prob_div_gap = float(assimilation_info.get('max_prob_div_gap', 0.0))
                        
                        
                        gap['features'].update({
                            'assimilation_probability': max_prob,
                            'max_entropy': max_entropy,
                            'entropy_div_gap': entropy_div_gap,
                            'max_prob_div_gap': max_prob_div_gap,
                            # 'sh_div_gap': float(assimilation_info.get('sh_div_gap', 0.0)),
                            # 'sh_during': float(assimilation_info.get('sh_during', 0.0)),
                            'last_phoneme_score': float(assimilation_info.get('last_phoneme_score', 0.0)),
                            'last_phone_count': assimilation_info.get('last_phone_count', 0),
                            'last_phone_interval_sum': assimilation_info.get('last_phone_interval_sum', 0.0),
                            'count_sum': assimilation_info.get('count_sum', 0),
                            # 'rythem_gap': float(assimilation_info.get('rythem_gap', 0.0))
                        })
                        
                        # 增加日志，说明处理的同化音素是哪一个
                        logging.info(
                            f"gap单词: {gap.get('word1', '未知')} - {gap.get('word2', '未知')}，"
                            f"同化音素: {assimilation_info['position'].get('assimilated', '未知')}，"
                            f"最大概率: {max_prob:.4f}，"
                            f"最大熵: {max_entropy:.4f}，"
                            f"熵/gap比: {entropy_div_gap:.4f}"
                        )
                    else:
                        if 'features' not in gap:
                            gap['features'] = {}
                        gap['features'].update({
                            'assimilation_probability': 0.0,
                            'max_entropy': 0.0,
                            'entropy_div_gap': 0.0,
                            'max_prob_div_gap': 0.0,
                            'sh_div_gap': 0.0,
                            'sh_during': 0.0,
                            'last_phoneme_score':0.0,
                            # 'rythem_gap': 0.0
                        })
                
                # 添加完整的同化分析结果
                alignment_data['assimilation_analysis'] = assimilation_probs
            
            return alignment_data
            
        except Exception as e:
            logging.error(f"Error in get_assimilation_features: {str(e)}")
            raise

def unflatten(spans, lengths):
        assert len(spans) == sum(lengths)
        i = 0
        result = []
        for l in lengths:
            result.append(spans[i : i + l])
            i += l
        return result

def token_spans_to_word_spans(token_spans, text ,phones_str):
    """将token_spans转换为word_spans"""
    words = text.split()
    word_spans = []
    word_phones = []
    word_phone_lengths = []
    word_phones_split = [w.split('-') for w in phones_str.split()]
    if len(words) != len(word_phones_split):
        # 用merge_dict拆分连起来的音素
        merge_dict_path = Path("连读数据集筛选").joinpath("global_merge_dict.json")
        if not merge_dict_path.exists():
            raise ValueError(f"Mismatch between number of words and phoneme groups, and no merge dict found. {merge_dict_path} 不存在")
        with open(merge_dict_path, "r", encoding="utf-8") as f:
            merge_dict = json.load(f)
        upper_words = [w.upper() for w in words]
        i = 0
        j = 0
        new_word_phones_split = []
        while i < len(upper_words):
            if i < len(upper_words) - 1:
                pair = f"{upper_words[i]} {upper_words[i+1]}"
                if pair in merge_dict:
                    seg = merge_dict[pair].get("phoneme_seg")
                    if seg:
                        seg_list = seg.split()
                        if len(seg_list) == 2:
                            if seg_list[0].split('-') != word_phones_split[j]:
                                new_word_phones_split.append(seg_list[0].split('-'))
                                new_word_phones_split.append(seg_list[1].split('-'))
                                j += 1
                                i += 2
                                continue
            new_word_phones_split.append(word_phones_split[j])
            i += 1
            j += 1
        word_phones_split = new_word_phones_split
        if len(words) != len(word_phones_split):
            raise ValueError(f"Mismatch between number of words and phoneme groups after merge_dict fix. words={len(words)}, phones={len(word_phones_split)}, text: '{text}'")
    for w_phs in word_phones_split:
        word_phones.append(w_phs)
        word_phone_lengths.append(len(w_phs))
    word_spans = unflatten(token_spans, word_phone_lengths)
   
    return word_spans