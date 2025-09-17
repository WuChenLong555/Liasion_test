from typing import Set, Optional

class IPAPhoneSets:
    """IPA音素集合"""
    # 元音'ɐ'，弱读的e  补充on的元音‘ɔ’,添加美式音标
    # ɛ said /ˈsɛd/ 
    # i we  /ˈwiː/

    # 单元音
    VOWELS = {'iː','i' ,'ɪ', 'e', 'æ', 'ʌ', 'ɜː', 'ɜ','ə', 'uː','u', 'ʊ', 'ɔː', 'ɔ','ɒ', 'ɑː','ɑ','ɐ','ɛ'}
    
    # 双元音 添加双元音'oʊ'
    DIPHTHONGS = {'eɪ', 'oʊ','aɪ', 'ɔɪ', 'əʊ', 'aʊ', 'ɪə', 'eə', 'ʊə','ɪɹ'}
    # 美式英语中的儿化元音ɔ
    RHOTIC_VOWELS = {'ɪɹ', 'ɛɹ', 'ʊɹ', 'ɔːɹ', 'ɑːɹ','ɚ','ɜ','ɜː'}
    # 辅音
    PLOSIVES = {'p', 'b', 't', 'd', 'k', 'ɡ','ɾ'}  # 爆破音
    FRICATIVES = {'f', 'v', 'θ', 'ð', 's', 'z', 'ʃ', 'ʒ', 'h'}  # 摩擦音
    AFFRICATES = {'tʃ', 'dʒ'}  # 破擦音
    NASALS = {'m', 'n', 'ŋ'}  # 鼻音
    LIQUIDS = {'l', 'r', 'ɹ'}  # 流音
    GLIDES = {'j', 'w'}  # 滑音
    
    # 所有辅音
    CONSONANTS = PLOSIVES | FRICATIVES | AFFRICATES | NASALS | LIQUIDS | GLIDES
    
    # 所有元音（包括单元音和双元音）
    ALL_VOWELS = VOWELS | DIPHTHONGS | RHOTIC_VOWELS

    

class LiaisonType:
    """连读类型"""
    VOWEL_VOWEL = "VOWEL_VOWEL"      # 元音+元音连读
    CONSONANT_VOWEL = "CONSONANT_VOWEL"  # 辅音+元音连读
    PLOSIVE_ELISION = "PLOSIVE_ELISION"  # 爆破音省略
    H_DROPPING = "H_DROPPING"         # h音脱落
    R_LINKING = "R_LINKING"          # r连音
    J_LINKING = "J_LINKING"          # j连音（在高前元音后）
    W_LINKING = "W_LINKING"          # w连音（在圆唇元音后）
    SAME_CONSONANT = "SAME_CONSONANT"  # 相同辅音连读
    SH_LINKING = "SH_LINKING"      # SH连读
    Y_LINKING = "Y_LINKING"        # Y连读
     

class LiaisonRules:
    """连读规则处理类"""
    
    @staticmethod
    def is_consonant(phoneme: str) -> bool:
        """判断是否为辅音"""
        return phoneme in IPAPhoneSets.CONSONANTS

    @staticmethod
    def check_h_dropping(word: str, prev_phoneme: str = None) -> bool:
        """检查h音是否应该脱落
        
        Args:
            word: 包含h的单词
            position: 'initial'(句首), 'middle'(句中), 'final'(句尾)
            prev_phoneme: 前一个单词的最后一个音素
            is_pronoun: 是否是代词
            
        Returns:
            bool: 是否应该脱落h音
        """
        # h音脱落的条件：
        # 1. 是特定的代词(his, him, her, he)
        # 2. 前一个单词的结尾是辅音
        # 3. 不在句首位置

        h_pronouns = {'his', 'him', 'her', 'he', 'here','him,', 'her,', 'he,', 'here,','house'}

        if word.lower() not in h_pronouns:
            return False
        
            
        # 检查前一个音素是否是辅音
        if prev_phoneme and LiaisonRules.is_consonant(prev_phoneme):
            return True
            
        return False

    @staticmethod
    def check_liaison(phoneme1: str, phoneme2: str, word2: str = None, 
                     position: str = 'middle', is_pronoun: bool = False) -> Optional[str]:
        """检查两个音素之间的连读类型"""
        # # 元音 + 元音连读
        # if phoneme1 in IPAPhoneSets.ALL_VOWELS and phoneme2 in IPAPhoneSets.ALL_VOWELS:
        #     return LiaisonType.VOWEL_VOWEL
        
        # j连音（在高前元音后）
        if phoneme1 in {'i:','eɪ','aɪ', 'ɔɪ','ɪ'} and phoneme2 in IPAPhoneSets.ALL_VOWELS:
            return LiaisonType.J_LINKING
        
        # w连音（在圆唇元音后）
        if phoneme1 in {'u:','oʊ','aʊ'} and phoneme2 in IPAPhoneSets.ALL_VOWELS:
            return LiaisonType.W_LINKING
        
             
        # r连音
        if phoneme1 in {'r', 'ɹ', 'ɪɹ','ɚ','ɜ','ɜː'} and phoneme2 in IPAPhoneSets.ALL_VOWELS:
            return LiaisonType.R_LINKING
        
        # 辅音 + 元音连读
        if LiaisonRules.is_consonant(phoneme1) and phoneme2 in IPAPhoneSets.ALL_VOWELS:
            return LiaisonType.CONSONANT_VOWEL
        
        # SH连读
        if phoneme1 in {'s', 'z', 'ʃ'} and phoneme2 == 'ʃ':
            return LiaisonType.SH_LINKING
        
        # Y连读（半元音连读）
        if phoneme1 in {'s', 'z', 't', 'd', 'k'} and phoneme2 == 'j':
            return LiaisonType.Y_LINKING
        
        # h音脱落
        if phoneme2 == 'h':
            if word2 and LiaisonRules.check_h_dropping(word2, phoneme1):
                return LiaisonType.H_DROPPING
            return None

        
        # 相同辅音连读（排除爆破音，只检查非爆破音的辅音且相同）
        if LiaisonRules.is_consonant(phoneme1) and phoneme1 == phoneme2 and phoneme1 not in IPAPhoneSets.PLOSIVES:
            return LiaisonType.SAME_CONSONANT
        
        # 爆破音省略（当后面跟辅音时）
        if phoneme1 in IPAPhoneSets.PLOSIVES and LiaisonRules.is_consonant(phoneme2):
            return LiaisonType.PLOSIVE_ELISION
        
        return None

# 测试代码
if __name__ == "__main__":
    test_pairs = [
        # 基本连读规则
        ('i:', 'ə'),    # 元音+元音连读
        ('t', 'æ'),     # 辅音+元音连读
        ('t', 'k'),     # 爆破音省略
        ('t', 'h'),     # h音脱落
        ('r', 'eɪ'),    # r连音
        ('ɪɹ', 'eɪ'),   # r连音（美音）
        ('i:', 'eɪ'),   # j连音
        ('u:', 'eɪ'),   # w连音
        ('t', 't'),     # 相同辅音连读
        
        # 新增的连读规则测试
        ('s', 'ʃ'),     # SH连读
        ('z', 'ʃ'),     # SH连读
        ('s', 'j'),     # Y连读
        ('z', 'j'),     # Y连读
        ('t', 'j'),     # Y连读
        ('d', 'j'),     # Y连读
        
        # 复杂情况测试
        ('ɪ', 'aɪ'),    # 元音+双元音
        ('d', 'əʊ'),    # 辅音+双元音
        ('p', 't'),     # 爆破音+辅音
        ('k', 's'),     # 爆破音+辅音
    ]
    
    print("Testing liaison rules:")
    print("音素对\t\t连读类型")
    print("-" * 40)
    for p1, p2 in test_pairs:
        liaison = LiaisonRules.check_liaison(p1, p2)
        print(f"{p1} + {p2:<8} {liaison if liaison else '无连读'}")
    
    # 添加h音脱落的测试用例
    print("\nTesting h-dropping rules:")
    test_cases = [
        # (前音素, h音素, 单词, 位置, 是否代词)
        ('t', 'h', 'him', 'initial', True),   # 句首代词，不脱落
        ('t', 'h', 'him', 'middle', True),    # 句中代词，脱落
        ('t', 'h', 'him', 'final', True),     # 句尾代词，脱落
        ('t', 'h', 'house', 'middle', False), # 非代词，不脱落
    ]
    
    for prev_phone, h_phone, word, pos, is_pron in test_cases:
        liaison = LiaisonRules.check_liaison(prev_phone, h_phone, word, pos, is_pron)
        print(f"Word: {word}, Position: {pos}, Is pronoun: {is_pron}")
        print(f"Result: {liaison if liaison else 'h保留'}\n") 