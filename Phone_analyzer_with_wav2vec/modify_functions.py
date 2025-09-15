#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修改phoneme_analysis_fixed.py中的函数
"""

def modify_phoneme_analysis_functions():
    """修改音素分析函数"""
    
    # 读取原文件
    with open('phoneme_analysis_fixed.py', 'r', encoding='utf-8') as f:
        content = f.read()
    
    # 新的函数实现
    new_functions = '''    def get_tokens_in_timeframe(self, start_frame: int, end_frame: int, log_probs: torch.Tensor) -> List[int]:
        """在指定时间段内获取所有token序列"""
        timeframe_log_probs = log_probs[start_frame:end_frame]
        # 对每一帧找最大概率的token
        tokens = []
        for frame_log_probs in timeframe_log_probs:
            max_token = torch.argmax(frame_log_probs).item()
            tokens.append(max_token)
        return tokens
    
    def analyze_phoneme_in_timeframe(self, start_frame: int, end_frame: int, target_token: int, log_probs: torch.Tensor) -> Tuple[str, str, float]:
        """分析指定时间段内的音素错误
        
        Returns:
            error_type: 'match', 'deletion', 'substitution'
            actual_phoneme: 实际音素
            confidence: 置信度
        """
        tokens = self.get_tokens_in_timeframe(start_frame, end_frame, log_probs)
        
        # 过滤掉pad token (token_id = 0)
        non_pad_tokens = [token for token in tokens if token != 0]
        
        if not non_pad_tokens:
            # 如果都是pad，说明是删除
            return 'deletion', None, 0.0
        
        # 检查是否有和目标音素不同的token
        different_tokens = [token for token in non_pad_tokens if token != target_token]
        
        if different_tokens:
            # 有不同token，说明是替换
            # 选择出现频率最高的不同token作为实际音素
            from collections import Counter
            token_counts = Counter(different_tokens)
            most_common_token = token_counts.most_common(1)[0][0]
            actual_phoneme = self.processor.tokenizer.convert_ids_to_tokens(most_common_token)
            
            # 计算置信度（该token的出现频率）
            confidence = token_counts[most_common_token] / len(non_pad_tokens)
            return 'substitution', actual_phoneme, confidence
        else:
            # 没有不同token，说明匹配
            return 'match', self.processor.tokenizer.convert_ids_to_tokens(target_token), 1.0
    
    def get_confidence_in_timeframe(self, start_frame: int, end_frame: int, log_probs: torch.Tensor) -> float:
        """在指定时间段内获取置信度"""
        timeframe_log_probs = log_probs[start_frame:end_frame]
        avg_log_probs = torch.mean(timeframe_log_probs, dim=0)
        probs = torch.exp(avg_log_probs)
        max_prob = torch.max(probs)
        return float(max_prob)
    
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
            
            # 计算时间信息
            time_start = span.start * frame_duration
            time_end = span.end * frame_duration
            
            # 获取目标音素
            target_phoneme = self.processor.tokenizer.convert_ids_to_tokens(span.token)
            
            # 分析该时间段内的音素错误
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
        
        # 2. 插入检测：检查目标音素之间的间隙
        for i in range(len(token_spans) - 1):
            current_span = token_spans[i]
            next_span = token_spans[i + 1]
            
            # 检查两个目标音素之间的时间段
            gap_start = current_span.end
            gap_end = next_span.start
            
            if gap_end > gap_start:  # 存在间隙
                # 在间隙中查找非pad token
                gap_tokens = self.get_tokens_in_timeframe(gap_start, gap_end, log_probs)
                non_pad_tokens = [token for token in gap_tokens if token != 0]
                
                if non_pad_tokens:
                    # 有非pad token，说明是插入
                    from collections import Counter
                    token_counts = Counter(non_pad_tokens)
                    most_common_token = token_counts.most_common(1)[0][0]
                    gap_real_phoneme = self.processor.tokenizer.convert_ids_to_tokens(most_common_token)
                    gap_confidence = token_counts[most_common_token] / len(non_pad_tokens)
                    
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
    
    # 替换旧的函数
    # 1. 删除旧的函数
    old_functions_pattern = r'    def get_max_prob_token_in_timeframe.*?return torch\.argmax\(avg_log_probs\)\.item\(\)\n    \n    def get_real_phoneme_in_timeframe.*?return self\.processor\.tokenizer\.convert_ids_to_tokens\(max_token\)\n    \n    def get_confidence_in_timeframe.*?return float\(max_prob\)\n    \n    def analyze_phoneme_errors.*?return errors'
    
    # 使用正则表达式替换
    import re
    content = re.sub(old_functions_pattern, new_functions, content, flags=re.DOTALL)
    
    # 保存修改后的文件
    with open('phoneme_analysis_fixed.py', 'w', encoding='utf-8') as f:
        f.write(content)
    
    print("✅ 函数修改完成！")

if __name__ == "__main__":
    modify_phoneme_analysis_functions()
