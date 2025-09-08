import imp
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
        初始化R-LINKING分析器，只判断 r+元音 连读
        """
        self.processor = processor
        # 获取所有R音和元音的token id
        self.r_phones = {'r', 'ɹ', 'ɚ', 'ɜ', 'ɜː', 'ɪɹ'}
        self.vowels = IPAPhoneSets.ALL_VOWELS
        self.phoneme_ids = {}
        for p in self.r_phones | self.vowels:
            try:
                self.phoneme_ids[p] = processor.tokenizer.convert_tokens_to_ids(p)
            except Exception:
                pass  # 某些音素可能不存在于tokenizer

    def find_R_LINKING_positions(self, word_spans: List[List[TokenSpan]]) -> List[Dict]:
        """
        查找R连读位置
        """
        linking_positions = []
        for i in range(len(word_spans) - 1):
            current_word_spans = word_spans[i]
            next_word_spans = word_spans[i + 1]
            if not (current_word_spans and next_word_spans):
                continue
            last_span = current_word_spans[-1]
            first_span = next_word_spans[0]

            last_phoneme = self.processor.tokenizer.convert_ids_to_tokens(last_span.token)
            first_phoneme = self.processor.tokenizer.convert_ids_to_tokens(first_span.token)

            liaison_type = LiaisonRules.check_liaison(last_phoneme, first_phoneme)
            if liaison_type != LiaisonType.R_LINKING:
                continue  # 不是R-LINKING

            #计算概率的获取区间
            start = current_word_spans[-2].end + 1
            end = first_span.start+1

            # first_next_span = next_word_spans[1]
            # 计算韵律的特征，间隔小，而前一个单词的重读的时长比较大
            # last_phoneme_during = current_word_spans[-1].start - current_word_spans[-2].start
            # rythem_gap = gap / last_phoneme_during
            # 计算单词之间两个音素的gap
            gap = first_span.start - last_span.end
            # 计算可能连读处前一个音素的得分
            last_phoneme_score = last_span.score
            # # 计算可能连读处sh的时长
            # sh_during = first_next_span.start - first_span.end
            # # 计算sh的持续时长和gap的比值。
            # if gap == 0:
            #     sh_div_gap = sh_during / 1
            # else:
            #     sh_div_gap = sh_during / gap
            
            # 获取音素
            last_phoneme = self.processor.tokenizer.convert_ids_to_tokens(last_span.token)
            first_phoneme = self.processor.tokenizer.convert_ids_to_tokens(first_span.token)
            if last_phoneme in self.r_phones and first_phoneme in self.vowels:
                linking_positions.append({
                    'word_index': i,
                    'phoneme_pair': (last_phoneme, first_phoneme),
                    'last_phone': last_phoneme,
                    'type': f'{last_phoneme}_R_LINKING',
                    'span': {'start': int(start), 'end': int(end)},
                    'gap': gap,
                    # 'sh_div_gap': sh_div_gap,
                    # 'sh_during': sh_during,
                    'last_phoneme_score': last_phoneme_score,
                    # 'rythem_gap' : rythem_gap
                })
        return linking_positions

    def analyze_probabilities(self, emission: torch.Tensor, assimilation_positions: List[Dict]) -> List[Dict]:
        """
        分析R连读位置的音素概率
        Args:
            emission: 模型输出的logits
            assimilation_positions: R连读位置信息列表
        Returns:
            包含R连读概率分析的结果列表
        """
        results = []
        
        for pos in assimilation_positions:
            start_idx = pos['span']['start']
            end_idx = pos['span']['end']
            # 确保使用浮点数类型的gap
            gap = pos['gap']
            
            assimilated_phoneme = pos['last_phone']
            assimilated_id = self.phoneme_ids[assimilated_phoneme]
            
            # 计算R连读音素的最大概率
            max_prob = 0.0
            max_prob_frame = start_idx
            frame_probs = []
            max_entropy = 0.0  # 记录最大熵
            
            for i in range(start_idx, end_idx):
                if i < len(emission):
                    probs = torch.softmax(emission[i], dim=-1)
                    prob = probs[assimilated_id].item()
                    if prob > max_prob:
                        max_prob = prob
                        max_prob_frame = i
                    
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
            
            # 计算熵除以gap的特征，如果gap=0，则entropy_div_gap应该是一个比较大的值（R连读时用于衡量概率分布的分散程度）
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
                # 'sh_div_gap': pos['sh_div_gap'],
                # 'sh_during': pos['sh_during'],
                'last_phoneme_score': pos['last_phoneme_score'],
                # 'rythem_gap' : pos['rythem_gap']
              
            })
            
        return results

    def get_assimilation_features(self, alignment_data: Dict, emission: torch.Tensor,token_spans: List[TokenSpan],text: str,phones_str: str) -> Dict:
        """
        获取R连读特征
        Args:
            alignment_data: 对齐结果数据
            emission: 模型输出的logits
            token_spans: token的跨度信息
            text: 原始文本
            phones_str: 音素字符串
        Returns:
            添加了R连读特征的对齐数据
        """
        try:
            # 从alignment_data中获取word_spans
            word_spans = token_spans_to_word_spans(token_spans,text,phones_str)
            
            # 查找R连读位置
            assimilation_positions = self.find_R_LINKING_positions(word_spans)
            
            # 分析R连读概率
            if assimilation_positions:
                assimilation_probs = self.analyze_probabilities(emission, assimilation_positions)
                
                # 检查 gaps 的完整性
                if len(alignment_data["gaps"]) != len(word_spans) - 1:
                    logging.warning(f"Gaps数量 ({len(alignment_data['gaps'])}) 与单词间隔数量 ({len(word_spans) - 1}) 不匹配")
                
                # 将R连读特征添加到gaps中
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
                            # 'rythem_gap': float(assimilation_info.get('rythem_gap', 0.0))
                        })
                        
                        # 增加日志，说明处理的R连读音素是哪一个
                        logging.info(
                            f"gap单词: {gap.get('word1', '未知')} - {gap.get('word2', '未知')}，"
                            f"R连读音素: {assimilation_info['position'].get('assimilated', '未知')}，"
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
                            # 'sh_div_gap': 0.0,
                            # 'sh_during': 0.0,
                            'last_phoneme_score':0.0,
                            # 'rythem_gap': 0.0
                        })
                
                # 添加完整的R连读分析结果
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