import torch
import numpy as np
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass
import logging
from liaison_rules import LiaisonRules, IPAPhoneSets
from phoneme_mapper import PhonemeMapper

@dataclass
class PhonemeScoreResult:
    """音素评分结果"""
    word_idx: int
    phone_idx: int
    original_score: float
    corrected_score: float
    liaison_type: Optional[str]
    correction_reason: str

class PhonemeScorer:
    """音素评分模块 - 考虑连读对发音评分的影响"""
    
    def __init__(self):
        self.liaison_rules = LiaisonRules()
        self.phoneme_mapper = PhonemeMapper()
        self.IPAPhoneSets = IPAPhoneSets()
        # 不使用通用 correction_method，改为按连读类型分别优化
        logging.info("PhonemeScorer initialized (per-type optimization)")

    def score_phonemes(self, emission: torch.Tensor, word_spans: List, 
                      text: str) -> List[PhonemeScoreResult]:
        """
        对音素进行评分，考虑连读影响
        Args:
            emission: CTC emission [num_frames, vocab]
            word_spans: 单词级别的音素对齐结果
            text: 原始文本
            liaison_results: 连读判断结果
            
        Returns:
            修正后的音素评分结果列表
        """
        results = []
        words = text.split()
        
        # 创建连读映射表，便于快速查找
        
        for word_idx, word_span in enumerate(word_spans):
            for phone_idx, phone_span in enumerate(word_span):
                # 获取原始评分
                original_score = phone_span.score
                if original_score > 0.6:
                    continue
                
                # 获取音素token
                phoneme_token = phone_span.token
                phoneme_text = self.phoneme_mapper.id_to_phoneme_text(phoneme_token)
                if phone_idx + 1 < len(word_span):
                    next_phoneme_token = word_span[phone_idx + 1].token
                    next_phoneme_text = self.phoneme_mapper.id_to_phoneme_text(next_phoneme_token)
                
                else:
                    next_phoneme_token = word_spans[word_idx + 1][0].token
                    next_phoneme_text = self.phoneme_mapper.id_to_phoneme_text(next_phoneme_token)



                # 如果这个音素是t
                if phoneme_text == 't' and phone_idx > 0:
                    pre_phone_token = word_span[phone_idx - 1].token
                    pre_phoneme_text = self.phoneme_mapper.id_to_phoneme_text(pre_phone_token)
                    #如果在词内,前后都得是元音,如果在词尾,只需要后一个是元音
                    if pre_phoneme_text in self.IPAPhoneSets.VOWELS and next_phoneme_text in self.IPAPhoneSets.VOWELS and phone_idx + 1 < len(word_span) or next_phoneme_text in self.IPAPhoneSets.VOWELS and phone_idx + 1 == len(word_span): 
                        phoneme_token_start = phone_span.start
                        frame = phoneme_token_start
                        frame_emission = emission[frame]
                        probabilities = torch.softmax(frame_emission, dim=-1)
                    
                        # 获取当前frame中最大概率的音素
                        max_prob_idx = torch.argmax(probabilities)
                        max_phoneme = self.phoneme_mapper.id_to_phoneme_text(max_prob_idx)
                    
                        # 如果最大解码的音素是ɾ，说明发生了flap t现象
                        if max_phoneme == 'ɾ':
                            flap_t_score = float(probabilities[self.phoneme_mapper.phoneme_to_id('ɾ')])
                            # 对于flap t，t的概率加上ɾ的概率
                            original_score = flap_t_score + original_score
                            # 更新phone_span的评分
                            result = PhonemeScoreResult(
                            word_idx=word_idx,
                            phone_idx=phone_idx,
                            original_score=original_score,
                            corrected_score=corrected_score,
                            liaison_type=liaison_type,
                            correction_reason="flap_t"
                            )
                            results.append(result)   
                        continue
               
                # 检查是否涉及连读
                liaison_type = self.liaison_rules.check_liaison(
                    phoneme_text,
                    next_phoneme_text,
                    word2=words[word_idx + 1] if (word_idx + 1) == len(words) else None
                )

                # 应用评分修正
                if liaison_type:
                    corrected_score, reason = self._apply_liaison_correction(
                        original_score, phoneme_text, liaison_type, 
                        emission, word_idx, phone_idx, word_spans
                    )
                else:
                    corrected_score = original_score
                    reason = "无连读影响"
                
                # 创建结果
                result = PhonemeScoreResult(
                    word_idx=word_idx,
                    phone_idx=phone_idx,
                    original_score=original_score,
                    corrected_score=corrected_score,
                    liaison_type=liaison_type,
                    correction_reason=reason
                )
                results.append(result)
        
        return results
    

    
    def _apply_liaison_correction(self, original_score: float, phoneme_text: str,next_phoneme_text:str,
                                liaison_type: str, emission: torch.Tensor,
                                word_idx: int, phone_idx: int,
                                word_spans: List) -> Tuple[float, str]:
        """按连读类型分别进行评分优化；对辅音+元音类连读不做优化"""
        # 跳过辅音+元音类的连读类型
        skip_cv_types = {
            'PLOSIVE_VOWEL', 'FRICATIVE_VOWEL', 'LIQUID_VOWEL', 'R_LINKING','NASAL_VOWEL','J_LINKING','W_LINKING'
        }
        if liaison_type in skip_cv_types:
            return original_score, f"{liaison_type}: 跳过没有发生音变的连读优化"

        # 分类型优化
        if liaison_type == 'SH_LINKING':
            target_phoneme_text = 'ʃ'
            return self._sh_boost_correction(
                original_score, phoneme_text, liaison_type,
                emission, word_idx, phone_idx, word_spans
            )
        if liaison_type == 'PLOSIVE_ELISION':
            return self._silence_penalty_correction(
                original_score, phoneme_text, liaison_type,
                emission, word_idx, phone_idx, word_spans
            )
        if liaison_type == 'SAME_CONSONANT':
            target_phoneme_text = next_phoneme_text;
            return self._same_consonant_boost_correction(
                original_score, phoneme_text, liaison_type,
                emission, word_idx, phone_idx, word_spans
            )
        if liaison_type == 'H_DROPPING':
            return self._h_dropping_correction(
                original_score, phoneme_text, liaison_type,
                emission, word_idx, phone_idx, word_spans
            )
        if liaison_type == 'NASALIZATION':
            if next_phoneme_text in self.IPAPhoneSets.LABIODENTAL:
                target_phoneme_text = 'm'
            elif next_phoneme_text in self.IPAPhoneSets.VELAR:
                target_phoneme_text = 'ŋ'
            return self._nasalization_correction(
                original_score, phoneme_text, liaison_type,
                emission, word_idx, phone_idx, word_spans
            )
        if liaison_type == "Y_LINKING":
            if phoneme_text == 's':
                target_phoneme_text = 'ʃ'
            elif phoneme_text == 'z':
                target_phoneme_text = 'ʒ'
          
            elif phoneme_text == 't':
                target_phoneme_text = 'tʃ'
            elif phoneme_text == 'd':
                target_phoneme_text = 'dʒ'
            return self._y_Linking_correction(
                original_score, phoneme_text, liaison_type,
                emission, word_idx, phone_idx, word_spans
            )

        return original_score, "无优化规则"
    
    def _sh_boost_correction(self, original_score: float, phoneme_text: str,
                             liaison_type: str, emission: torch.Tensor,
                             word_idx: int, phone_idx: int, 
                             word_spans: List) -> Tuple[float, str]:
        """最大评分修正（如SH_LINKING）"""
        if liaison_type == 'SH_LINKING':
            phone_span = word_spans[word_idx][phone_idx]
            frame_start = phone_span.start
            frame_end = phone_span.end
            
            # 检查区间内每一帧的最大概率token
            sh_max_count = 0  # 最大概率是ʃ的帧数
            pad_max_count = 0  # 最大概率是pad的帧数
            total_frames = 0
            
            for frame in range(frame_start, frame_end):
                if frame < emission.shape[0]:
                    frame_emission = emission[frame]
                    probabilities = torch.softmax(frame_emission, dim=-1)
                    max_token_id = int(torch.argmax(probabilities))
                    
                    total_frames += 1
                    
                    # 检查最大概率token
                    try:
                        sh_token_id = self.phoneme_mapper.phoneme_to_id('ʃ')
                        pad_token_id = 0
                        
                        if max_token_id == sh_token_id:
                            sh_max_count += 1
                        elif max_token_id == pad_token_id:
                            pad_max_count += 1
                    except:
                        # 如果无法获取token id，跳过
                        pass
    
            # 判断情况
            if total_frames == 0:
                return original_score, "SH_LINKING: 无有效帧"
            
            if sh_max_count > 0:
                # 存在某一帧最大概率是ʃ，说明发生了替换
                corrected_score = 0.9
                return corrected_score, f"SH_LINKING: 发生替换 (ʃ为最大概率的帧数: {sh_max_count}/{total_frames})"
            elif pad_max_count == total_frames:
                # 所有帧的最大概率都是pad，说明发生了删除
                corrected_score = 0.9
                return corrected_score, f"SH_LINKING: 发生删除 (所有帧pad为最大概率: {pad_max_count}/{total_frames})"
            else:
                # 其他情况不纠正评分
                return original_score, f"SH_LINKING: 无音变 (s或者z保持原评分: {original_score:.3f})"
        
        return original_score, "无SH_LINKING修正"
    
    def _silence_penalty_correction(self, original_score: float, phoneme_text: str,
                                  liaison_type: str, emission: torch.Tensor,
                                  word_idx: int, phone_idx: int, 
                                  word_spans: List) -> Tuple[float, str]:
        """静音惩罚修正（如PLOSIVE_ELISION）"""
        if liaison_type == 'PLOSIVE_ELISION':
            phone_span = word_spans[word_idx][phone_idx]
            frame_start = phone_span.start
            frame_end = phone_span.end

            pad_top_count = 0
            pad_scores = []
            total_frames = max(1, frame_end - frame_start)

            for frame in range(frame_start, frame_end):
                if frame < emission.shape[0]:
                    frame_emission = emission[frame]
                    probabilities = torch.softmax(frame_emission, dim=-1)
                    pad_score = float(probabilities[0])  # 假设pad token的id是0
                    pad_scores.append(pad_score)
                    if int(torch.argmax(probabilities)) == 0:
                        pad_top_count += 1

            # 强判据：所有帧pad为top-1
            if pad_top_count == total_frames:
                corrected_score = 0.9
                return corrected_score, f"PLOSIVE_ELISION: pad为所有帧top-1，判定删除 ({pad_top_count}/{total_frames})"
      
        return original_score, "无PLOSIVE_ELISION修正"

    def _h_dropping_correction(self, original_score: float, target_phoneme_text: str,
                               liaison_type: str, emission: torch.Tensor,
                               word_idx: int, phone_idx: int, 
                               word_spans: List) -> Tuple[float, str]:
        """H脱落修正：若pad在该音素跨度的所有帧均为top-1，则认为H被脱落，提升评分。"""
        phone_span = word_spans[word_idx][phone_idx]
        frame_start = phone_span.start
        frame_end = phone_span.end

        # 检查区间内每一帧的最大概率token
        target_max_count = 0  # 最大概率是h的帧数
        pad_max_count = 0  # 最大概率是pad的帧数
        total_frames = 0
            
        for frame in range(frame_start, frame_end):
            if frame < emission.shape[0]:
                frame_emission = emission[frame]
                probabilities = torch.softmax(frame_emission, dim=-1)
                max_token_id = int(torch.argmax(probabilities))
                    
                total_frames += 1
                    
                # 检查最大概率token
                try:
                    target_token_id = self.phoneme_mapper.phoneme_to_id(target_phoneme_text)
                    pad_token_id = 0
                        
                    if max_token_id == target_token_id:
                        target_max_count += 1
                    elif max_token_id == pad_token_id:
                        pad_max_count += 1
                    else:
                        return f"H_LINKING: 发音错误 (h保持原评分: {original_score:.3f})"
                except:
                        # 如果无法获取token id，跳过
                    pass
    
            # 判断情况
        if total_frames == 0:
            return original_score, "SH_LINKING: 无有效帧"
            
        if target_max_count > 0:
                # 存在某一帧最大概率是h，说明发生了h可以被发现,但是概率太低
            corrected_score = 0.9
            return corrected_score, f"SH_LINKING: 发生替换 (ʃ为最大概率的帧数: {target_max_count}/{total_frames})"
        elif pad_max_count == total_frames:
            # 所有帧的最大概率都是pad，说明发生了删除
            corrected_score = 0.9
            return corrected_score, f"SH_LINKING: 发生删除 (所有帧pad为最大概率: {pad_max_count}/{total_frames})"
        else:
            # 其他情况不纠正评分
            return original_score, f"H_LINKING: 无音变 (h保持原评分: {original_score:.3f})"

    def _same_consonant_boost_correction(self, original_score: float, phoneme_text: str,
                                       liaison_type: str, emission: torch.Tensor,
                                       word_idx: int, phone_idx: int, 
                                       word_spans: List) -> Tuple[float, str]:
        """相同辅音脱落修正：若pad在该音素跨度的所有帧均为top-1，则相同辅音被认为是脱落，提升评分。"""
        phone_span = word_spans[word_idx][phone_idx]
        frame_start = phone_span.start
        frame_end = phone_span.end

        # 检查区间内每一帧的最大概率token
        constant_max_count = 0  # 最大概率是目标辅音的帧数
        pad_max_count = 0  # 最大概率是pad的帧数
        total_frames = 0
            
        for frame in range(frame_start, frame_end):
            if frame < emission.shape[0]:
                frame_emission = emission[frame]
                probabilities = torch.softmax(frame_emission, dim=-1)
                max_token_id = int(torch.argmax(probabilities))
                    
                total_frames += 1
                    
                # 检查最大概率token
                try:
                    constant_phoneme_id = self.phoneme_mapper.phoneme_to_id(phoneme_text)
                    pad_token_id = 0

                    if max_token_id == constant_phoneme_id:
                        constant_max_count += 1
                    elif max_token_id == pad_token_id:
                        pad_max_count += 1
                    else:
                        real_phoneme_text = self.phoneme_mapper.id_to_phoneme(max_token_id)
                        # 如果最大概率既不是pad也不是目标音素，直接返回
                        return original_score, f"SAME_CONSONANT: 发音错误(frame={frame}, 实际发音为={real_phoneme_text})"
                except:
                        # 如果无法获取token id，跳过
                    pass
    
            # 判断情况
        if total_frames == 0:
            return original_score, "SH_LINKING: 无有效帧"
            
        if constant_max_count > 0:
                # 确实有相同辅音的发音,但是发音的概率较低.
            corrected_score = 0.9
            return corrected_score, f"SAME_C_LINKING: 发生删除 (ʃ为最大概率的帧数: {constant_max_count}/{total_frames})"
        elif pad_max_count == total_frames:
            # 所有帧的最大概率都是pad，说明发生了删除
            corrected_score = 0.9
            return corrected_score, f"SAME_C_LINKING: 发生删除 (所有帧pad为最大概率: {pad_max_count}/{total_frames})"
        else:
            # 其他情况不纠正评分
            return original_score, f"SAME_C_LINKING: 无音变 (相同辅音保持原评分: {original_score:.3f})"

   
    def _nasalization_correction(self, original_score: float, target_phoneme_text: str,
                                liaison_type: str, emission: torch.Tensor,
                                word_idx: int, phone_idx: int, 
                                word_spans: List) -> Tuple[float, str]:
        """需要传入后一个音素,来判断发生音变的目标音素是什么"""
        """n+双唇音(b,p)->m,n+硬腭音(k,g)->ŋ"""

       
        phone_span = word_spans[word_idx][phone_idx]
        frame_start = phone_span.start
        frame_end = phone_span.end

        # 检查区间内每一帧的最大概率token
        targert_max_count = 0  # 最大概率是目标辅音的帧数
        pad_max_count = 0  # 最大概率是pad的帧数
        total_frames = 0
            
        for frame in range(frame_start, frame_end):
            if frame < emission.shape[0]:
                frame_emission = emission[frame]
                probabilities = frame_emission
                max_token_id = int(torch.argmax(probabilities))
                    
                total_frames += 1
                    
                # 检查最大概率token
                try:
                    target_phoneme_id = self.phoneme_mapper.phoneme_to_id(target_phoneme_text)
                    pad_token_id = 0

                    if max_token_id == target_phoneme_id:
                        targert_max_count += 1
                    elif max_token_id == pad_token_id:
                        pad_max_count += 1
                    else:
                        real_phoneme_text = self.phoneme_mapper.id_to_phoneme(max_token_id)
                        # 如果最大概率既不是pad也不是目标音素，直接返回
                        return original_score, f"nasalization: 发音错误(frame={frame}, 实际发音为={real_phoneme_text})"
                except:
                        # 如果无法获取token id，跳过
                    pass
    
            # 判断情况
        if total_frames == 0:
            return original_score, "NASAL: 无有效帧"
            
        if targert_max_count > 0:
                # 确实有相同辅音的发音,但是发音的概率较低.
            corrected_score = 0.9
            return corrected_score, f"NASAL: 发生删除 (ʃ为最大概率的帧数: {targert_max_count}/{total_frames})"
        elif pad_max_count == total_frames:
            # 所有帧的最大概率都是pad，说明发生了删除
            
            return corrected_score, f"NASAL: 发生删除 (相同辅音保持原评分: {original_score:.3f})"
        else:
            # 其他情况不纠正评分
            return original_score, f"NASAL: 无音变 (相同辅音保持原评分: {original_score:.3f})"
      
    def _y_Linking_correction(self, original_score: float, phoneme_text: str,target_phoneme_text,
                                liaison_type: str, emission: torch.Tensor,
                                word_idx: int, phone_idx: int, 
                                word_spans: List) -> Tuple[float, str]:
        """需要传入后一个音素,来判断发生音变的目标音素是什么"""
        """n+双唇音(b,p)->m,n+硬腭音(k,g)->ŋ"""
        """连音提升修正（如R_LINKING, J_LINKING, W_LINKING等）"""
       
        phone_span = word_spans[word_idx][phone_idx]
        frame_start = phone_span.start
        frame_end = phone_span.end

        # 检查区间内每一帧的最大概率token
        targert_max_count = 0  # 最大概率是目标辅音的帧数
        pad_max_count = 0  # 最大概率是pad的帧数
        total_frames = 0
            
        for frame in range(frame_start, frame_end):
            if frame < emission.shape[0]:
                frame_emission = emission[frame]
                probabilities = frame_emission
                max_token_id = int(torch.argmax(probabilities))
                    
                total_frames += 1
                    
                # 检查最大概率token
                try:
                    target_phoneme_id = self.phoneme_mapper.phoneme_to_id(target_phoneme_text)
                    pad_token_id = 0

                    if max_token_id == target_phoneme_id:
                        targert_max_count += 1
                    elif max_token_id == pad_token_id:
                        pad_max_count += 1
                    else:
                        real_phoneme_text = self.phoneme_mapper.id_to_phoneme(max_token_id)
                        # 如果最大概率既不是pad也不是目标音素，直接返回
                        return original_score, f"nasalization: 发音错误(frame={frame}, 实际发音为={real_phoneme_text})"
                except:
                        # 如果无法获取token id，跳过
                    pass
    
            # 判断情况
        if total_frames == 0:
            return original_score, "NASAL: 无有效帧"
            
        if targert_max_count > 0:
                # 确实有相同辅音的发音,但是发音的概率较低.
            corrected_score = 0.9
            return corrected_score, f"NASAL: 发生删除 (ʃ为最大概率的帧数: {targert_max_count}/{total_frames})"
        elif pad_max_count == total_frames:
            # 所有帧的最大概率都是pad，说明发生了删除
            
            return corrected_score, f"NASAL: 发生删除 (相同辅音保持原评分: {original_score:.3f})"
        else:
            # 其他情况不纠正评分
            return original_score, f"NASAL: 无音变 (相同辅音保持原评分: {original_score:.3f})"
    def get_score_summary(self, results: List[PhonemeScoreResult]) -> Dict:
        """获取评分摘要统计"""
        if not results:
            return {}
        
        original_scores = [r.original_score for r in results]
        corrected_scores = [r.corrected_score for r in results]
        
        liaison_affected = [r for r in results if r.liaison_type is not None]
        
        return {
            "total_phonemes": len(results),
            "liaison_affected": len(liaison_affected),
            "original_avg_score": np.mean(original_scores),
            "corrected_avg_score": np.mean(corrected_scores),
            "score_improvement": np.mean(corrected_scores) - np.mean(original_scores),
            "liaison_types": list(set(r.liaison_type for r in liaison_affected if r.liaison_type))
        }
    
    def update_word_spans_scores(self, word_spans: List, score_results: List[PhonemeScoreResult]) -> List:
        """更新word_spans中的评分"""
        for result in score_results:
            if (result.word_idx < len(word_spans) and 
                result.phone_idx < len(word_spans[result.word_idx])):
                # 更新对应音素的评分
                word_spans[result.word_idx][result.phone_idx].score = result.corrected_score
        
        return word_spans
