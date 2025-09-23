#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
最终修正版：通过wav2vec模型进行解码和强制对齐，然后检查音素的删除、替换和增加
按照用户要求修正了音素错误分析逻辑
"""

import torch
from torch._prims_common import set_correction
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import torchaudio.functional as F
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import json
import os
from phonemizer import phonemize
from phonemizer.separator import Separator
import matplotlib

matplotlib.use('Agg')
from collections import Counter
from liaison_rules import LiaisonRules,IPAPhoneSets
from pathlib import Path

@dataclass
class PhonemeError:
    """音素错误信息"""
    type: str  # 'deletion_match','deletion', 'substitution_match','substitution', 'insertion'
    position: int
    expected_phoneme: Optional[str]
    actual_phoneme: Optional[str]
    confidence: float
    time_start: float
    time_end: float

@dataclass
class AlignmentResult:
    """对齐结果"""
    target_phonemes: List[str]
    predicted_phonemes: List[str]
    aligned_tokens: torch.Tensor
    token_spans: List
    errors: List[PhonemeError]
    statistics: Dict

class Wav2VecPhonemeAnalyzer:
    """基于wav2vec的音素分析器"""
    
    def __init__(self, model_name: str = "facebook/wav2vec2-lv-60-espeak-cv-ft"):
        """初始化分析器"""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Wav2Vec2Processor.from_pretrained(model_name)
        self.model = Wav2Vec2ForCTC.from_pretrained(model_name).to(self.device)
        self.model.eval()
        self.liaison_rules = LiaisonRules()
        self.ipa_phone_sets = IPAPhoneSets()
        self.functions_word = self.ipa_phone_sets.FUNCTION_WORDS
        print(f"模型加载完成，使用设备: {self.device}")
    
    def token_spans_to_word_spans(self,token_spans, text, phones_str):
        """
        将token_spans转换为word_spans
        """
        words = text.split()
        word_spans = []
        word_phones = []
        word_phone_lengths = []
        word_phones_split = [w.split('-') for w in phones_str.split()]
            # 定义复合音素拆分映射（与text_to_phonemes保持一致）
        split_mapping = {
            "aɪə": ["aɪ", "ə"],
            "aɪɚ": ["aɪ", "ɚ"],
            "iə": ["i", "ə"],
        }
         # 对每个单词的音素进行复合音素拆分
        expanded_word_phones_split = []
        for word_phones in word_phones_split:
            expanded_word_phones = []
            for phoneme in word_phones:
                if phoneme in split_mapping:
                    expanded_word_phones.extend(split_mapping[phoneme])
                else:
                    expanded_word_phones.append(phoneme)
            expanded_word_phones_split.append(expanded_word_phones)
    
        word_phones_split = expanded_word_phones_split
        if len(words) != len(word_phones_split):
            # 用merge_dict拆分连起来的音素
            merge_dict_path = Path("连读数据集筛选").joinpath("global_merge_dict.json")
            if not merge_dict_path.exists():
                raise ValueError(
                    f"Mismatch between number of words and phoneme groups, and no merge dict found. {merge_dict_path} 不存在"
                )
            with open(merge_dict_path, "r", encoding="utf-8") as f:
                merge_dict = json.load(f)
            upper_words = [w.upper() for w in words]
            i = 0
            j = 0
            new_word_phones_split = []
            while i < len(upper_words):
                if i < len(upper_words) - 1:
                    pair = f"{upper_words[i]} {upper_words[i + 1]}"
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
                raise ValueError(
                    f"Mismatch between number of words and phoneme groups after merge_dict fix. words={len(words)}, phones={len(word_phones_split)}, text: '{text}'"
                )

        for w_phs in word_phones_split:
            word_phones.append(w_phs)
            word_phone_lengths.append(len(w_phs))
        word_spans = self._unflatten(token_spans, word_phone_lengths)
        return word_spans

    def _unflatten(self,spans, lengths):
        """将扁平的音素序列按照单词长度重新分组"""
        assert len(spans) == sum(lengths)
        i = 0
        result = []
        for l in lengths:
            result.append(spans[i : i + l])
            i += l
        return result

    
    def text_to_phonemes(self, text: str) -> List[str]:
        """将文本转换为音素序列"""
        phones_str = phonemize(
            text,
            language='en-us',
            backend='espeak',
            separator=Separator(phone='-', word=' '),
            strip=True
        )
        # 将音素字符串转换为列表
        phonemes = [p for w in phones_str.split() for p in w.split('-')]
        
        # 进行音素替换：将复合音素拆分为单个音素
        split_mapping = {
            "aɪə": ["aɪ", "ə"],
            "aɪɚ": ["aɪ", "ɚ"],
            "iə": ["i", "ə"],
        }
        
        # 替换复合音素
        expanded_phonemes = []
        for phoneme in phonemes:
            if phoneme in split_mapping:
                # 如果找到复合音素，则拆分为多个音素
                expanded_phonemes.extend(split_mapping[phoneme])
            else:
                # 否则保持原音素
                expanded_phonemes.append(phoneme)
        
        return expanded_phonemes,phones_str
    
    def load_audio(self, audio_path: str) -> Tuple[torch.Tensor, int]:
        """加载音频文件"""
        waveform, sample_rate = torchaudio.load(audio_path)
        
        # 重采样到16kHz
        if sample_rate != 16000:
            waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
            sample_rate = 16000
        
        return waveform, sample_rate
    
    def decode_audio(self, waveform: torch.Tensor, sample_rate: int) -> Tuple[List[str], torch.Tensor, torch.Tensor]:
        """使用wav2vec模型解码音频"""
        # 预处理音频
        inputs = self.processor(waveform.squeeze().numpy(), sampling_rate=sample_rate, 
                              return_tensors="pt", padding=True)
        
        # 模型推理
        with torch.inference_mode():
            logits = self.model(inputs.input_values.to(self.device)).logits
        
        # 计算log概率并直接选择第0批次
        log_probs = torch.nn.functional.log_softmax(logits, dim=-1)[0]  # 直接选择第0批次
        
        # 解码
        predicted_ids = torch.argmax(logits, dim=-1)
        decoded_text = self.processor.batch_decode(predicted_ids)[0]
        
        # 获取预测的音素序列
        predicted_phonemes = [self.processor.tokenizer.convert_ids_to_tokens(i.item()) 
                            for i in predicted_ids[0] if i.item() != 0]
        
        return predicted_phonemes, log_probs, predicted_ids,decoded_text
    
    def forced_alignment(self, log_probs: torch.Tensor, target_phonemes: List[str]) -> Tuple[torch.Tensor, List]:
        """执行强制对齐"""
        # 将目标音素转换为token ids
        target_token_ids = [self.processor.tokenizer.convert_tokens_to_ids(p) for p in target_phonemes]
        targets = torch.tensor(target_token_ids, dtype=torch.int32)
        
        # 执行CTC强制对齐
        # log_probs现在已经是2维的[sequence_length, vocab_size]，需要添加batch维度
        emission = log_probs.cpu().detach()
        aligned_tokens, scores = F.forced_align(emission.unsqueeze(0), targets.unsqueeze(0), blank=0)
        aligned_tokens = aligned_tokens[0]
        scores = scores[0].exp()
        
        # 获取音素级别对齐
        token_spans = F.merge_tokens(aligned_tokens, scores)
        
        return aligned_tokens, token_spans
    
    def get_tokens_in_timeframe(self, start_frame: int, end_frame: int, log_probs: torch.Tensor) -> List[int]:
        """在指定时间段内获取所有token序列"""
        # log_probs现在是2维的[sequence_length, vocab_size]
        
        # 只需要对最后末尾的end添加边界检查
        # start_frame = max(0, start_frame)
        end_frame = min(log_probs.shape[0], end_frame)  # 修改为shape[0]
        if start_frame >= end_frame:
            return []
        
        timeframe_log_probs = log_probs[start_frame:end_frame]  # 直接选择时间维度
        # 对每一帧找最大概率的token
        tokens = []
        probs = []
        for frame_log_probs in timeframe_log_probs:
            max_token = torch.argmax(frame_log_probs).item()
            tokens.append(max_token)
            # 使用exp将log概率转换为实际概率
            probs.append(float(torch.exp(torch.max(frame_log_probs))))
        return tokens,probs
    
    def analyze_phoneme_in_timeframe(self, start_frame: int, end_frame: int, target_token: int, log_probs: torch.Tensor) -> Tuple[str, str, float]:
        """分析指定时间段内的音素错误
        
        Returns:
            error_type: 'match', 'deletion', 'substitution'
            actual_phoneme: 实际音素
            confidence: 置信度
        """
        tokens,probs = self.get_tokens_in_timeframe(start_frame, end_frame, log_probs)
        
        # 过滤掉pad token (token_id = 0)
        non_pad_tokens = [token for token in tokens if token != 0]
        non_pad_probs = [prob for token,prob in zip(tokens,probs) if token != 0]
        
        if not non_pad_tokens:
            # 如果都是pad，说明是删除
            return 'deletion', None, 0.0
        
        # 检查是否有和目标音素不同的token
        different_tokens = [token for token in non_pad_tokens if token != target_token]
        
        if different_tokens:
            # 有不同token，说明是替换
            # 选择出现频率最高的不同token作为实际音素
            token_counts = Counter(different_tokens)
            most_common_token = token_counts.most_common(1)[0][0]
            actual_phoneme = self.processor.tokenizer.convert_ids_to_tokens(most_common_token)

            most_common_token_probs = [prob for token, prob in zip(non_pad_tokens, non_pad_probs) if token == most_common_token]
            
            if most_common_token_probs:
                # 使用频率最高的音素对应的平均概率作为置信度
                confidence = float(sum(most_common_token_probs) / len(most_common_token_probs))
            else:
                confidence = 0.0
            return 'substitution', actual_phoneme, confidence
        else:
            # 没有不同token，说明匹配
            return 'match', self.processor.tokenizer.convert_ids_to_tokens(target_token), 1.0
    
    def analyze_phoneme_errors(self, target_phonemes: List[str], token_spans: List, 
                             log_probs: torch.Tensor, frame_duration: float) -> List[PhonemeError]:
        """分析音素错误（删除、替换、插入）
        
        基于强制对齐的结果分析音素错误：
        - token_spans中每个span对应一个目标音素的时间段
        - 在目标音素的时间段内分析真实音素来判断错误类型
        """
        errors = []
        
        # 1. 替换和删除检测：检查每个目标音素的时间段
        for i, span in enumerate(token_spans):
            if span.token == 0:  # 跳过blank token
                continue
            #如果token得分大于0,6,不需要进行判断
            if span.score > 0.6:
                continue
            
            # 计算时间信息
            time_start = span.start * frame_duration
            time_end = span.end * frame_duration
            
            # 获取目标音素
            target_phoneme = self.processor.tokenizer.convert_ids_to_tokens(span.token)
            # 目标音素的下一个音素
            target_phoneme_next = self.processor.tokenizer.convert_ids_to_tokens(token_spans[i+1].token)
            # 分析该时间段内的音素错误
            # 修复索引越界问题：使用当前span的时间段
            error_type, actual_phoneme, confidence = self.analyze_phoneme_in_timeframe(
                span.start, span.end, span.token, log_probs
            )
            
            if error_type == 'deletion':
     
                # 删除错误
                error = PhonemeError(
                    type='deletion',
                    position=i,
                    expected_phoneme=target_phoneme,
                    actual_phoneme=None,
                    confidence=0.0,
                    time_start=time_start,
                    time_end=time_end
                )
                errors.append(error)
            elif error_type == 'substitution':
                # 替换错误
                error = PhonemeError(
                    type='substitution',
                    position=i,
                    expected_phoneme=target_phoneme,
                    actual_phoneme=actual_phoneme,
                    confidence=confidence,
                    time_start=time_start,
                    time_end=time_end
                )
                errors.append(error)
        #暂时不需要进行插入检测
        # # 2. 插入检测：检查目标音素之间的间隙
        # for i in range(len(token_spans) - 1):
        #     current_span = token_spans[i]
        #     next_span = token_spans[i + 1]
            
        #     # 检查两个目标音素之间的时间段
        #     gap_start = current_span.end
        #     gap_end = next_span.start
            
        #     if gap_end > gap_start:  # 存在间隙
        #         # 在间隙中查找非pad token
        #         gap_tokens = self.get_tokens_in_timeframe(gap_start, gap_end, log_probs)
        #         non_pad_tokens = [token for token in gap_tokens if token != 0]
                
        #         if non_pad_tokens:
        #             # 有非pad token，说明是插入
        #             token_counts = Counter(non_pad_tokens)
        #             most_common_token = token_counts.most_common(1)[0][0]
        #             gap_real_phoneme = self.processor.tokenizer.convert_ids_to_tokens(most_common_token)
        #             gap_confidence = token_counts[most_common_token] / len(non_pad_tokens)
                    
        #             # 插入错误
        #             error = PhonemeError(
        #                 type='insertion',
        #                 position=i,  # 插入位置在current_span之后
        #                 expected_phoneme=None,
        #                 actual_phoneme=gap_real_phoneme,
        #                 confidence=gap_confidence,
        #                 time_start=gap_start * frame_duration,
        #                 time_end=gap_end * frame_duration
        #             )
        #             errors.append(error)
        
        return errors
    def analyze_phoneme_errors_withword_spans(self, word_spans: List, 
                      text: str, log_probs: torch.Tensor, frame_duration: float) -> List[PhonemeError]:
        """
        分析音素错误（删除、替换、插入），基于word_spans的嵌套循环结构
        """
        words = text.split()
        errors = []
        for word_idx, word_span in enumerate(word_spans):
            
            for phone_idx, phone_span in enumerate(word_span):
                if phone_span.token == 0:  # 跳过blank token
                    continue
                # 如果token得分大于0.6，不需要进行判断
                if phone_span.score > 0.6:
                    continue
                

                # 计算时间信息
                time_start = phone_span.start 
                time_end = phone_span.end

                # 获取目标音素
                target_phoneme = self.processor.tokenizer.convert_ids_to_tokens(phone_span.token)
                # 获取下一个音素（如有）
                if phone_idx + 1 < len(word_span):
                    target_phoneme_next_span =  word_span[phone_idx + 1]
                    target_phoneme_next = self.processor.tokenizer.convert_ids_to_tokens(target_phoneme_next_span.token)
                elif word_idx + 1 < len(word_spans):
                    target_phoneme_next_span =  word_spans[word_idx][0]
                    target_phoneme_next = self.processor.tokenizer.convert_ids_to_tokens(target_phoneme_next_span.token)

                # 分析该时间段内的音素错误
                error_type, actual_phoneme, confidence = self.analyze_phoneme_in_timeframe(
                    phone_span.start, phone_span.end, phone_span.token, log_probs
                )

                liaison_type = self.liaison_rules.check_liaison(
                    target_phoneme,
                    target_phoneme_next,
                    word2=words[word_idx])
                
                if error_type == 'deletion':  
                    if liaison_type in {"SH_LINKING","SAME_CONSONANT"}:
                        if target_phoneme_next_span.score > 0.6:
                            phone_span.score = target_phoneme_next_span.score
                            error = PhonemeError(
                                type='deletion_assimilation',
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=None,
                                confidence=0.9,
                                time_start=time_start,
                                time_end=time_end
                            )
                            errors.append(error)
                        continue

                    if liaison_type in {"PLOSIVE_ELISIONy","H_DROPPING",}:
                        phone_span.score = 0.9
                        error = PhonemeError(
                                type='deletion_elision',
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=None,
                                confidence=0.9,
                                time_start=time_start,
                                time_end=time_end
                        )
                        errors.append(error)
                        continue
                    # 处理"to"的删除错误,to包括删除和替换,可以解决wanna.弱读的删除
                    # 合理的删除
                    if words[word_idx] =="to" and target_phoneme =='t':
                        phone_span.score = 0.9
                        error = PhonemeError(
                                type='deletion_elision',
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=None,
                                confidence=0.9,
                                time_start=time_start,
                                time_end=time_end
                        )
                        errors.append(error)
                        continue
                    #介词of省略最后一个音素v
                    if target_phoneme == 'v' and words[word_idx] == "of":
                        phone_span.score = 0.9
                        error = PhonemeError(
                                type='deletion_elision',
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=None,
                                confidence=0.9,
                                time_start=time_start,
                                time_end=time_end
                        )
                        errors.append(error)
                        continue
                    if target_phoneme == 'ð' and words[word_idx] == "them":
                        phone_span.score = 0.9
                        error = PhonemeError(
                                type='deletion_elision',
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=None,
                                confidence=0.9,
                                time_start=time_start,
                                time_end=time_end
                        )
                        errors.append(error)
                        continue
       
                    error = PhonemeError(
                        type='deletion',
                        position=phone_idx,
                        expected_phoneme=target_phoneme,
                        actual_phoneme=None,
                        confidence=0.0,
                        time_start=time_start,
                        time_end=time_end
                    )
                    errors.append(error)
                elif error_type == 'substitution':
                    if liaison_type == "SH_LINKING" and actual_phoneme =='ʃ':
                        phone_span.score = confidence + phone_span.score
                        error = PhonemeError(
                        type='substitution_assimilation',
                        position=phone_idx,
                        expected_phoneme=target_phoneme,
                        actual_phoneme=actual_phoneme,
                        confidence=confidence + phone_span.score,
                        time_start=time_start,
                        time_end=time_end
                        )
                        errors.append(error)
                        continue
                    if liaison_type == "NASALIZATION" and target_phoneme_next in{'p','b'} and actual_phoneme =='m':
                        phone_span.score = confidence + phone_span.score
                        error = PhonemeError(
                        type='substitution_assimilation',
                        position=phone_idx,
                        expected_phoneme=target_phoneme,
                        actual_phoneme=actual_phoneme,
                        confidence=confidence + phone_span.score,
                        time_start=time_start,
                        time_end=time_end
                        )
                        errors.append(error)

                    if liaison_type == "NASALIZATION" and target_phoneme_next in{'k','g'} and actual_phoneme =='ŋ':
                        phone_span.score = confidence + phone_span.score
                        error = PhonemeError(
                        type='substitution_assimilation',
                        position=phone_idx,
                        expected_phoneme=target_phoneme,
                        actual_phoneme=actual_phoneme,
                        confidence=confidence + phone_span.score,
                        time_start=time_start,
                        time_end=time_end
                        )
                        errors.append(error)
                        continue
                    # Y_LINKING 评分优化：
                    # 1) 对于首音素 t/d/s/z，将其分数加上对应同化后音素(ʃ/ʒ/tʃ/dʒ)在该时间段内的最大概率
                    # 2) 若下一个音素为 j 且其分数低于 0.6，则将 j 的分数设为前一个同化音素的分数
                    if liaison_type == "Y_LINKING":
                        assimilation_map = {
                        's': 'ʃ',
                        'z': 'ʒ',
                        't': 'tʃ',
                        'd': 'dʒ',
                        }
                        # 情况1：首音素加上同化后音素的概率（使用最大帧概率）
                        if target_phoneme in assimilation_map:
                            mapped_phoneme = assimilation_map[target_phoneme]
                            try:
                                mapped_token = self.processor.tokenizer.convert_tokens_to_ids(mapped_phoneme)
                                timeframe_log_probs = log_probs[phone_span.start:phone_span.end]
                                if timeframe_log_probs.shape[0] > 0:
                                    mapped_confidence = float(torch.max(torch.exp(timeframe_log_probs[:, mapped_token])))
                                else:
                                    mapped_confidence = 0.0
                                phone_span.score = phone_span.score + mapped_confidence
                                if phone_span.score > 0.5:
                                    type = 'substitution_assimilation'
                                else:
                                    type = 'substitution'
                                error = PhonemeError(
                                type=type,
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=actual_phoneme,
                                confidence=phone_span.score + mapped_confidence,
                                time_start=time_start,
                                time_end=time_end
                                )
                                errors.append(error)
                            except Exception:
                            # 若映射音素不存在于词表或转换失败，则跳过加分
                                pass
                        
                        # 情况2：j 低分时，用前一个同化音素的分数替代
                        if target_phoneme_next == 'j' and target_phoneme_next_span.score <= 0.6:
                            # 限制 j 音素的分数不低于前一个音素的分数,方便后续直接跳过j的处理,因为如果发音问题不大的话,一定会跳过j的处理.否则就是有问题的发音.
                            target_phoneme_next_span.score = min(phone_span.score + 0.2, 1.0)
                            error = PhonemeError(
                                type='substitution_assimilation',
                                position=phone_idx + 1,
                                expected_phoneme=target_phoneme_next,
                                actual_phoneme='j',
                                confidence=target_phoneme_next_span.score,
                                time_start=time_start,
                                time_end=time_end
                            )
                            errors.append(error)
                            continue
                        #关于your 和you're的弱读的处理,读ɔːɹ也对.
                        if target_phoneme_next == 'ʊɹ' and words[word_idx] in {"your","you're"} and actual_phoneme in {'ɚ','ɔːɹ'}:
                            phone_span.score = phone_span.score + confidence
                            error = PhonemeError(
                                type='substitution_weak',
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=actual_phoneme,
                                confidence=confidence,
                                time_start=time_start,
                                time_end=time_end
                                )
                            errors.append(error)
                            continue
                        #对for弱读的处理
                        if target_phoneme == 'ɔːɹ' and words[word_idx]  == "for" and actual_phoneme in {'ɚ','ɜː'}:
                            phone_span.score = phone_span.score + confidence
                            error = PhonemeError(
                                type='substitution_weak',
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=actual_phoneme,
                                confidence=phone_span.score + confidence,
                                time_start=time_start,
                                time_end=time_end
                                )
                            errors.append(error)
                            continue

                        #如果当前音素是元音,且是功能词,且真实的发音是的schew,则是发生了弱读;弱读的替换
                        if actual_phoneme == 'ə' and text[word_idx] in self.functions_word and target_phoneme in self.ipa_phone_sets.ALL_VOWELS: 
                            phone_span.score = phone_span.score + confidence
                            error = PhonemeError(
                                type='substitution_weak',
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=actual_phoneme,
                                confidence=confidence,
                                time_start=time_start,
                                time_end=time_end
                                )
                            errors.append(error)
                            continue
                        #对flap T的处理
                        if actual_phoneme in {'ɾ','d'} and target_phoneme == 't' and target_phoneme_next in self.ipa_phone_sets.ALL_VOWELS:
                            phone_span.score = phone_span.score + confidence
                            error = PhonemeError(
                                type='substitution_flapT',
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=actual_phoneme,
                                confidence=confidence,
                                time_start=time_start,
                                time_end=time_end
                                )
                            errors.append(error)
                            continue
                        #重读的卷舌音ɜː弱读为轻的卷舌音ɚ
                        if actual_phoneme == 'ɚ' and target_phoneme == 'ɜː':
                            phone_span.score = phone_span.score + confidence
                            error = PhonemeError(
                                type='substitution_weak',
                                position=phone_idx,
                                expected_phoneme=target_phoneme,
                                actual_phoneme=actual_phoneme,
                                confidence=confidence,
                                time_start=time_start,
                                time_end=time_end
                                )
                            errors.append(error)
                            continue

                    error = PhonemeError(
                        type='substitution',
                        position=phone_idx,
                        expected_phoneme=target_phoneme,
                        actual_phoneme=actual_phoneme,
                        confidence=confidence,
                        time_start=time_start,
                        time_end=time_end
                    )
                    errors.append(error)
        # 暂时不需要进行插入检测
        return errors

    def calculate_statistics(self, target_phonemes: List[str], predicted_phonemes: List[str], 
                           errors: List[PhonemeError]) -> Dict:
        """计算统计信息"""
        total_target = len(target_phonemes)
        total_predicted = len(predicted_phonemes)
        
        deletions = [e for e in errors if e.type == 'deletion']
        substitutions = [e for e in errors if e.type == 'substitution']
        insertions = [e for e in errors if e.type == 'insertion']
        
        matches = total_target - len(deletions) - len(substitutions)
        
        return {
            'total_target_phonemes': total_target,
            'total_predicted_phonemes': total_predicted,
            'matches': matches,
            'deletions': len(deletions),
            'substitutions': len(substitutions),
            'insertions': len(insertions),
            'accuracy': matches / total_target if total_target > 0 else 0.0,
            'error_rate': (len(deletions) + len(substitutions) + len(insertions)) / total_target if total_target > 0 else 0.0
        }
    
    def analyze_audio(self, audio_path: str, target_text: str) -> AlignmentResult:
        """分析音频文件"""
        print(f"分析音频文件: {audio_path}")
        print(f"目标文本: {target_text}")
        
        # 加载音频
        waveform, sample_rate = self.load_audio(audio_path)
        
        # 解码音频
        predicted_phonemes, log_probs, predicted_ids,decoded_text = self.decode_audio(waveform, sample_rate)
        
        # 获取目标音素
        target_phonemes,phone_str = self.text_to_phonemes(target_text)
        
        # 强制对齐
        aligned_tokens, token_spans = self.forced_alignment(log_probs, target_phonemes)
        
        # 计算帧持续时间
        duration = waveform.shape[1] / sample_rate
        frame_duration = duration / log_probs.shape[0]  # 修改为shape[0]，因为log_probs现在是2维的

        word_spans = self.token_spans_to_word_spans(token_spans,target_text,phone_str )
        
        # 分析音素错误（修正版）
        # errors = self.analyze_phoneme_errors(target_phonemes, token_spans, log_probs, frame_duration)
        errors = self.analyze_phoneme_errors_withword_spans(word_spans,target_text,log_probs,frame_duration)
        
        # 计算统计信息
        statistics = self.calculate_statistics(target_phonemes, predicted_phonemes, errors)
        
        return AlignmentResult(
            target_phonemes=target_phonemes,
            predicted_phonemes=predicted_phonemes,
            aligned_tokens=aligned_tokens,
            token_spans=token_spans,
            errors=errors,
            statistics=statistics
        )
    
    def visualize_alignment(self, waveform: torch.Tensor, sample_rate: int, 
                          result: AlignmentResult, output_path: Optional[str] = None):
        """可视化对齐结果"""
        # 设置中文字体
        plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False
        
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 10))
        
        # 绘制频谱图
        Pxx, freqs, bins, im = ax1.specgram(
            waveform[0].numpy(), 
            Fs=sample_rate,
            NFFT=2048,
            noverlap=1024,
            cmap='viridis'
        )
        ax1.set_title("音素对齐结果", fontsize=14)
        ax1.set_xlabel("时间 (秒)")
        ax1.set_ylabel("频率 (Hz)")
        
        # 添加音素标注
        max_freq = freqs[-1]
        duration = waveform.shape[1] / sample_rate
        frame_duration = duration / len(result.token_spans)
        
        for i, span in enumerate(result.token_spans):
            if span.token == 0:
                continue
            
            time_start = span.start * frame_duration
            time_end = span.end * frame_duration
            
            phoneme = self.processor.tokenizer.convert_ids_to_tokens(span.token)
            
            # 根据错误类型设置颜色
            color = 'green'  # 默认匹配
            for error in result.errors:
                if abs(error.time_start - time_start) < 0.01:  # 时间匹配
                    if error.type == 'substitution':
                        color = 'red'
                    elif error.type == 'insertion':
                        color = 'orange'
                    break
            
            ax1.axvline(time_start, color=color, alpha=0.7)
            ax1.text(
                (time_start + time_end) / 2, 
                max_freq * 0.8,
                phoneme,
                horizontalalignment='center',
                verticalalignment='top',
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.7)
            )
        
        # 绘制波形图
        times = np.linspace(0, duration, len(waveform[0]))
        ax2.plot(times, waveform[0].numpy(), color='b', alpha=0.7)
        ax2.set_title("音频波形", fontsize=14)
        ax2.set_xlabel("时间 (秒)")
        ax2.set_ylabel("振幅")
        
        # 添加错误标注
        for error in result.errors:
            if error.type == 'deletion':
                ax2.axvspan(error.time_start, error.time_end, color='red', alpha=0.3, 
                           label='删除' if error == result.errors[0] or not any(e.type == 'deletion' for e in result.errors[:result.errors.index(error)]) else "")
            elif error.type == 'substitution':
                ax2.axvspan(error.time_start, error.time_end, color='orange', alpha=0.3,
                           label='替换' if error == result.errors[0] or not any(e.type == 'substitution' for e in result.errors[:result.errors.index(error)]) else "")
            elif error.type == 'insertion':
                ax2.axvspan(error.time_start, error.time_end, color='yellow', alpha=0.3,
                           label='插入' if error == result.errors[0] or not any(e.type == 'insertion' for e in result.errors[:result.errors.index(error)]) else "")
        
        # 添加图例
        ax2.legend()
        
        plt.tight_layout()
        
        if output_path:
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"可视化结果已保存到: {output_path}")
        else:
            plt.show()
    
    def save_results(self, result: AlignmentResult, output_path: str):
        """保存分析结果到JSON文件"""
        # 转换结果为可序列化的格式
        serializable_result = {
            'target_phonemes': result.target_phonemes,
            'predicted_phonemes': result.predicted_phonemes,
            'errors': [
                {
                    'type': error.type,
                    'position': error.position,
                    'expected_phoneme': error.expected_phoneme,
                    'actual_phoneme': error.actual_phoneme,
                    'confidence': error.confidence,
                    'time_start': error.time_start,
                    'time_end': error.time_end
                }
                for error in result.errors
            ],
            'statistics': result.statistics
        }
        
        # 修复：只有当output_path包含目录时才创建目录
        dir_path = os.path.dirname(output_path)
        if dir_path:  # 如果目录路径不为空
            os.makedirs(dir_path, exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(serializable_result, f, ensure_ascii=False, indent=2)
        
        print(f"分析结果已保存到: {output_path}")

def main():
    """主函数"""
    # 初始化分析器
    analyzer = Wav2VecPhonemeAnalyzer()
    
    # 示例音频和文本
    audio_path = r"D:\study\研究生\研究方向\新的文件\数据集\speechocean762-main2.0\WAVE\SPEAKER1029\010290094.wav"
    target_text = "IT'S REALLY A GOOD ONE"
    
    # 检查音频文件是否存在
    if not os.path.exists(audio_path):
        print(f"音频文件不存在: {audio_path}")
        print("请修改audio_path变量为有效的音频文件路径")
        return
    
    try:
        # 分析音频
        result = analyzer.analyze_audio(audio_path, target_text)
        
        # 打印结果
        print("\n=== 分析结果 ===")
        print(f"目标音素: {' '.join(result.target_phonemes)}")
        print(f"预测音素: {' '.join(result.predicted_phonemes)}")
        
        print(f"\n=== 统计信息 ===")
        stats = result.statistics
        print(f"目标音素数量: {stats['total_target_phonemes']}")
        print(f"预测音素数量: {stats['total_predicted_phonemes']}")
        print(f"匹配数量: {stats['matches']}")
        print(f"删除数量: {stats['deletions']}")
        print(f"替换数量: {stats['substitutions']}")
        print(f"插入数量: {stats['insertions']}")
        print(f"准确率: {stats['accuracy']:.2%}")
        print(f"错误率: {stats['error_rate']:.2%}")
        
        print(f"\n=== 错误详情 ===")
        for i, error in enumerate(result.errors):
            print(f"错误 {i+1}: {error.type}")
            print(f"  位置: {error.position}")
            print(f"  期望音素: {error.expected_phoneme}")
            print(f"  实际音素: {error.actual_phoneme}")
            print(f"  置信度: {error.confidence:.3f}")
            print(f"  时间: {error.time_start:.3f}s - {error.time_end:.3f}s")
            print()
        
        # 保存结果
        output_path = "phoneme_analysis_final_results.json"
        analyzer.save_results(result, output_path)
        
        # 生成可视化（可选）
        try:
            waveform, sample_rate = analyzer.load_audio(audio_path)
            analyzer.visualize_alignment(
                waveform, sample_rate, result, 
                "phoneme_alignment_final_visualization.png"
            )
        except Exception as e:
            print(f"可视化生成失败: {e}")
    
    except Exception as e:
        print(f"分析过程中出现错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
