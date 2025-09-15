#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
更新phoneme_analysis_with_wav2vec.py文件，修正音素错误分析逻辑
"""

import re

def update_phoneme_analysis_file():
    """更新音素分析文件"""
    
    # 读取原文件
    with open('phoneme_analysis_with_wav2vec.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 1. 在forced_alignment函数后添加辅助函数
    helper_functions = '''
    def get_max_prob_token_in_timeframe(self, start_frame: int, end_frame: int, log_probs: torch.Tensor) -> int:
        """在指定时间段内找到最大概率的token"""
        timeframe_log_probs = log_probs[start_frame:end_frame]
        # 对时间段内的所有帧求平均，然后找最大概率的token
        avg_log_probs = torch.mean(timeframe_log_probs, dim=0)
        return torch.argmax(avg_log_probs).item()
    
    def get_real_phoneme_in_timeframe(self, start_frame: int, end_frame: int, log_probs: torch.Tensor) -> str:
        """在指定时间段内获取真实音素"""
        max_token = self.get_max_prob_token_in_timeframe(start_frame, end_frame, log_probs)
        return self.processor.tokenizer.convert_ids_to_tokens(max_token)
    
    def get_confidence_in_timeframe(self, start_frame: int, end_frame: int, log_probs: torch.Tensor) -> float:
        """在指定时间段内获取置信度"""
        timeframe_log_probs = log_probs[start_frame:end_frame]
        avg_log_probs = torch.mean(timeframe_log_probs, dim=0)
        max_prob = torch.max(torch.softmax(avg_log_probs, dim=-1))
        return float(max_prob)
    
    '''
    
    # 2. 替换analyze_phoneme_errors函数
    new_analyze_function = '''    def analyze_phoneme_errors(self, target_phonemes: List[str], token_spans: List, 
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
            
            # 计算时间信息
            time_start = span.start * frame_duration
            time_end = span.end * frame_duration
            
            # 获取目标音素
            target_phoneme = self.processor.tokenizer.convert_ids_to_tokens(span.token)
            
            # 在目标音素的时间段内，找到最大概率的真实音素
            real_phoneme = self.get_real_phoneme_in_timeframe(span.start, span.end, log_probs)
            
            # 检查是否是删除（真实音素是blank）
            if real_phoneme == '<pad>' or real_phoneme == '<blank>':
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
            elif target_phoneme != real_phoneme:
                # 替换错误
                error = PhonemeError(
                    type='substitution',
                    position=i,
                    expected_phoneme=target_phoneme,
                    actual_phoneme=real_phoneme,
                    confidence=span.score,
                    time_start=time_start,
                    time_end=time_end
                )
                errors.append(error)
        
        # 2. 插入检测：检查目标音素之间的间隙
        for i in range(len(token_spans) - 1):
            current_span = token_spans[i]
            next_span = token_spans[i + 1]
            
            # 检查两个目标音素之间的时间段
            gap_start = current_span.end
            gap_end = next_span.start
            
            if gap_end > gap_start:  # 存在间隙
                # 在间隙中查找最大概率的音素
                gap_max_token = self.get_max_prob_token_in_timeframe(gap_start, gap_end, log_probs)
                
                if gap_max_token != 0:  # 不是blank
                    gap_real_phoneme = self.processor.tokenizer.convert_ids_to_tokens(gap_max_token)
                    gap_confidence = self.get_confidence_in_timeframe(gap_start, gap_end, log_probs)
                    
                    # 插入错误
                    error = PhonemeError(
                        type='insertion',
                        position=i,  # 插入位置在current_span之后
                        expected_phoneme=None,
                        actual_phoneme=gap_real_phoneme,
                        confidence=gap_confidence,
                        time_start=gap_start * frame_duration,
                        time_end=gap_end * frame_duration
                    )
                    errors.append(error)
        
        return errors'''
    
    # 3. 替换analyze_audio函数中的analyze_phoneme_errors调用
    new_analyze_audio_call = '''        # 分析音素错误（修正版）
        errors = self.analyze_phoneme_errors(target_phonemes, token_spans, log_probs, frame_duration)'''
    
    # 执行替换
    # 1. 添加辅助函数
    content = content.replace(
        '        return aligned_tokens, token_spans\n    \n    def analyze_phoneme_errors',
        '        return aligned_tokens, token_spans\n    ' + helper_functions + '\n    def analyze_phoneme_errors'
    )
    
    # 2. 替换analyze_phoneme_errors函数
    pattern = r'    def analyze_phoneme_errors\(self, target_phonemes: List\[str\], predicted_phonemes: List\[str\], \s*token_spans: List, frame_duration: float\) -> List\[PhonemeError\]:.*?        return errors'
    content = re.sub(pattern, new_analyze_function, content, flags=re.DOTALL)
    
    # 3. 替换analyze_audio中的调用
    content = content.replace(
        '        # 分析音素错误\n        errors = self.analyze_phoneme_errors(target_phonemes, predicted_phonemes, token_spans, frame_duration)',
        new_analyze_audio_call
    )
    
    # 保存修改后的文件
    with open('phoneme_analysis_with_wav2vec.py', 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ 文件更新完成！")

if __name__ == "__main__":
    update_phoneme_analysis_file()
