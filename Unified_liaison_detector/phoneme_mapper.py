"""
音素映射工具类 - 用于ID和音素之间的转换
减少对PyTorch框架的依赖，便于后续转换为C++
"""

import os
from typing import Dict, Optional

class PhonemeMapper:
    """音素映射器 - 使用硬编码字典进行ID和音素转换"""
    
    def __init__(self, tokens_file_path: str = None):
        """
        初始化音素映射器
        
        Args:
            tokens_file_path: 已废弃，保留参数以保持兼容性
        """
        # 直接使用硬编码的音素映射
        self.phoneme2id = {
            "pad": 0,
            "ɑː": 41,
            "ŋ": 42,
            "æ": 36,
            "iː": 30,
            "j": 24,
            "ʊɹ": 104,
            "ʌ": 33,
            "d": 12,
            "tʃ": 66,
            "k": 11,
            "aʊ": 53,
            "n̩": 169,
            "ʒ": 65,
            "m": 13,
            "w": 32,
            "ɪɹ": 97,
            "t": 6,
            "aɪ": 37,
            "s": 5,
            "ɛ": 14,
            "iə": 81,
            "ɔɪ": 100,
            "ᵻ": 50,
            "n": 4,
            "ɐ": 20,
            "h": 39,
            "ɡ": 35,
            "ɚ": 43,
            "f": 23,
            "ʊ": 29,
            "ɛɹ": 94,
            "dʒ": 60,
            "əl": 61,
            "i": 10,
            "ɪ": 17,
            "ɑːɹ": 68,
            "aɪə": 139,
            "ə": 7,
            "ɔː": 67,
            "ɔːɹ": 71,
            "aɪɚ": 131,
            "ɹ": 27,
            "oʊ": 49,
            "ð": 22,
            "p": 18,
            "ɔ": 40,
            "θ": 52,
            "eɪ": 44,
            "b": 26,
            "ɾ": 15,
            "z": 21,
            "l": 8,
            "uː": 46,
            "ʔ": 80,
            "ɜː": 63,
            "ʃ": 38,
            "v": 25
        }
        
        # 创建反向映射
        self.id_to_phoneme = {v: k for k, v in self.phoneme2id.items()}
        
        print(f"Loaded {len(self.phoneme2id)} phoneme mappings from hardcoded dictionary")
    
    
    def id_to_phoneme_text(self, token_id: int) -> str:
        """
        将token ID转换为音素文本
        
        Args:
            token_id: token ID
            
        Returns:
            音素文本，如果未找到则返回"<unk>"
        """
        return self.id_to_phoneme.get(token_id, "<unk>")
    
    def phoneme_to_id(self, phoneme: str) -> int:
        """
        将音素文本转换为token ID
        
        Args:
            phoneme: 音素文本
            
        Returns:
            token ID，如果未找到则返回3（<unk>）
        """
        return self.phoneme2id.get(phoneme, 3)
    
    def get_vocab_size(self) -> int:
        """获取词汇表大小"""
        return len(self.id_to_phoneme)
    
    def get_all_phonemes(self) -> list:
        """获取所有音素列表"""
        return list(self.phoneme2id.keys())
    
    def is_valid_phoneme(self, phoneme: str) -> bool:
        """检查音素是否有效"""
        return phoneme in self.phoneme2id
    
    def is_valid_id(self, token_id: int) -> bool:
        """检查ID是否有效"""
        return token_id in self.id_to_phoneme

# 全局实例
phoneme_mapper = PhonemeMapper()
