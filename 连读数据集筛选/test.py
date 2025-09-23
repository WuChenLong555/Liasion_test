# from os import PRIO_DARWIN_THREAD
from ast import If
import sys
from Cython import warn
from phonemizer import phonemize
from pyparsing import Word
from regex import P
import test
sys.path.append('..')  # 确保可以导入datasets_liaison
from liaison_rules import LiaisonRules, LiaisonType
from phonemizer.separator import Separator
def get_word_phonemes(text):
    # 整句转音素，按单词分组
    # 这行代码的作用是：先用 strip() 去除文本开头和结尾的空白字符，然后用 split() 按照空白（如空格）将文本分割成单词列表。
    # 例如，"  hello world  " 会被处理成 ["hello", "world"]。
    words = text.strip().split()
    # 用占位符分隔单词，保证音素分组准确
    sep = "|||"
    text_with_sep = sep.join(words)
    phoneme_str = phonemize(
        [text_with_sep],
        language='en-us',
        backend='espeak',
        strip=True,
        preserve_punctuation=False,
        njobs=1
    )[0]
    # 按占位符切分，得到每个单词的音素列表
    word_phonemes = [w.strip().split() for w in phoneme_str.split()]
    print(f"word: {words}")
    print(f"Phoneme string: {word_phonemes}")
    return words, word_phonemes

def classify_liaison_types_by_word(text):
    words, word_phonemes = get_word_phonemes(text)
    print(f"Words: {words}")
    print(f"Phonemes: {word_phonemes}") 
    types = set()
    for i in range(len(words) - 1):
        phones1 = word_phonemes[i]
        phones2 = word_phonemes[i+1]
        if not phones1 or not phones2:
            continue
        # 处理音素时，直接取最后一个和第一个元素即可，不要再 split，冒号属于音素本身
        last_phoneme1 = phones1[0][-1]
        if last_phoneme1 == ':':
            last_phoneme1 = phones1[0][-2:]
        first_phoneme2 = phones2[0][0]
        if len(phones2[0]) > 1:
            second_phoneme2 = phones2[0][1]
            if second_phoneme2 == ':':
               first_phoneme2 = phones2[0][0:2]
        t = LiaisonRules.check_liaison(last_phoneme1, first_phoneme2, words[i+1])
        if t:
            types.add(t)
    return types


# 分类测试函数
def test_by_category():
    """按照注释分类进行测试"""

    # 按照注释分类测试文本
    categories = {
        "弱读测试": [
            "Linguistics experts consider them crucial in early language acquisition stages."
        ],
        "缩写测试": [
            "what's the time",
            "he hasn't left", 
            "He isn't leaving.",
            "He doesn't like it.",
            "The boss is mad.",
            "he'll be back"
        ],
        "英语功能词弱读测试": [
            "than",#本身就是弱读,ɐ等同于ə
            "I am bigger than you",
            "I will go to the store",
            "I can help you with that"
        ],
        "H音素测试": [
            "Where did he go?",
            "Have you seen him today",
            "I saw them at the park", 
            "I watched her do it",
            "I watched them last night"
        ],
        "R连读测试": [
            "were",
            "were under advisement",
            "I'm going to the store",
            "for the record",
            "for it",
            "for him",
            "for her",
            "for us", 
            "for a",
            "her",
            "her",
            "here",
            "here is",
            "for",
            "for instance",
            "for example",
            "pair",
            "a pair of shoes",
            "your",
            "your eyes",
            "player",
            "That player_always gives his best effort.",
            "answer",
            "Her answer_about the missing keys was vague",
            "her",
            "her eyes",
            "mother",
            "mother-in-law",
            "are",
            "are a bird",
            "better",
            "ACTUALLY IS GOING TO BE BETTER OFF"
        ],
        "重读轻读对比测试": [
            "bird,her,worry",
            "after,mother,mother-in-law,temper",
            "a lot of"
        ],
        "过去式ed发音测试": [
            "wanted deleted handed surrounded",  # t/d后+ed
            "roped liked missed wished",         # 清音后+ed  
            "lagged lived judged"                # 浊音后+ed
        ],
        "复数形式测试": [
            "ropes cats docks reefs",             # 清音后+s
            "robs dogs",                         # 浊音后+z
            "horses churches judges"             # es发音
        ],
        "重音位置测试": [
            "airplane armchair bedtime birthplace",  # 重音在第一个音节
            "commercial"                             # 重音在第二个音节
        ],
        "Y连读测试": [
            "don't you child",
            "Don't you see I hate you",
            "I like you",
            "would you challenge"
        ],
        "the连读测试": [
            "the apple",
            "the eternal"
        ],
        "缩读测试": [
            "gonna",
            "going to",
            "wanna", 
            "want to",
            "dunno",
            "don't know"
        ]
    }
    
    print("=" * 60)
    print("按注释分类进行音素转换测试")
    print("=" * 60)
    
    for category_name, texts in categories.items():
        print(f"\n{category_name}:")
        print("-" * 40)
        
        # 对每个类别中的文本进行音素转换
        phones_batch = phonemize(
            texts,
            language='en-us',
            backend='espeak',
            separator=Separator(phone='-', word=' '),
            strip=True,
            words_mismatch="warn",
            with_stress="true"
        )
        
        for i, (text, phonemes) in enumerate(zip(texts, phones_batch)):
            print(f"{i+1}. 文本: {text}")
            print(f"   音素: {phonemes}")
            print()

# 在文件末尾添加调用
if __name__ == "__main__":
    # 原有的测试
    # types = test_long_vowel_phoneme()
    # print(types)
    
    # 新增的分类测试
    test_by_category()
    
    # 示例输入，包含长元音音素（如/i:/, /a:/等）
    # input_phonemes = "THE NEED FOR A FIX.FEAR MUST HAVE TURNED MY HEAD.VERY IMPORTANT VICTORY WE ARE ON THE RIGHT WAY. AND THE ANSWER IS YES,answer,we are family,ONLY THE BOATS ARE ARMED LIGHTLY，could you do me a favor"
    
    # types = classify_liaison_types_by_word(input_phonemes)
    # return types

# 说明：
# phonemizer 的 phonemize 函数默认会输出单个音素序列（以空格分隔），
# 例如 phonemize("armed", language="en-us", backend="espeak", strip=True, preserve_punctuation=False)
# 会直接返回 'ɑː ɹ m d'，即每个音素用空格分隔。
# 你可以直接这样用：
phonemes = phonemize(
    "armed",
    language='en-us',
    backend='espeak',
    strip=True,
    preserve_punctuation=False
)
print("Phonemes for 'armed':", phonemes)

from phonemizer import phonemize
from phonemizer.separator import Separator

text = "ONLY THE BOATS ARE ARMED LIGHTLY"
phones = phonemize(
    text,
    language='en-us',
    backend='espeak',
    separator=Separator(phone='-', word=' '),  # 自定义分隔符
    strip=True
)
print(phones)

# 批处理文本集合
texts = [
    "ONLY THE BOATS ARE ARMED LIGHTLY",
    "IF IT BE ON THE FINGER TAKE THE FINGER OFF",
    "answer",
    "FINGER",
    "we are family",
    "could you do me a favor",
    "Tom gives a big smile to his friend",
    "you shoud get up early in the morning",
    "put it on the table",
    "of the",
    "no one",
    "of them",
    "a",
    "the",
    "for",
    "it is",
    "this one is for the army",
    "Here are the records your friend wants.",
    "middle of the road",
    "this is probably going to be the best movie ever",
    #弱读的测试
    "Linguistics experts consider them crucial in early language acquisition stages.",
     #缩写的测试，可以直接转成对应的音素,已经通过
    "what's the time",
    "he hasn't left",
    "He isn’t leaving.",
    "He doesn't like it.",
    "The boss is mad.",
    "he'll be back",
    # 英语功能词弱读的测试，
    # will, would, should, could, must, may, might, can, shall, is, are, was, were, have, has, had
    "than",
    "I am bigger than you",
    "I will go to the store",
    "I can help you with that",
    # 测试he，him，them,her的h音素,发现这个工具不会省略h音素，需要认为添加
    "Where did he go?",
    "Have you seen him today",
    "I saw them at the park",
    "I watched her do it",
    "I watched them last night" ,
    # R_linking的测试
    "were",
    "were under advisement",
    "I'm going to the store",
    "for the record",
    "for it",
    "for him",
    "for her",
    "for us",
    "for a",
    "her",
    "her",#h-ɜː
    #h-ɜː-ɹ aɪ-z
    "here",#h-ɪɹ
    "here is",#h-ɪ-ɹ ɪ-z
    "for",
    "for instance",#f-ɔː-ɹ ɪ-n-s-t-ə-n-s
    "for example",
    "pair",
    "a pair of shoes",
    "your",
    "your eyes",
    "player",
    "That player_always gives his best effort.",
    "answer",
    "Her answer_about the missing keys was vague",
    "her",
    "her eyes",
    "mother",
    "mother-in-law",
    "are",
    "are a bird",
    "better",
    "ACTUALLY IS GOING TO BE BETTER OFF",
    # 重读 ɜː 和轻读的ɚ
    "bird,her,worry",
    "after,mother,mother-in-law,temper",
    "a lot of",

    #过去式ed的发音-t和d后+ed  w-ɔ-n-t-ᵻ-d d-ᵻ-l-iː-ɾ-ᵻ-d h-æ-n-d-ᵻ-d s-ɚ-ɹ-aʊ-n-d-ᵻ-d
    "wanted deleted handed surrounded",
    #过去式ed的发音-清音后+ed  ɹ-oʊ-p-t l-aɪ-k-t m-ɪ-s-t w-ɪ-ʃ-t
    "roped liked missed wished",
    #过去式ed的发音-浊音后+ed l-æ-ɡ-d l-ɪ-v-d dʒ-ʌ-dʒ-d
    "lagged lived judged",
    #复数形式s和z的发音
    #清音后发 s ɹ-oʊ-p-s k-æ-t-s d-ɑː-k-s ɹ-iː-f-s
    "ropes cats docks reefs", 
    #浊音后发 z ɹ-ɑː-b-z d-ɑː-ɡ-z
    "robs dogs",
    #s,z,tʃ,dʒ，ʃ，ʒ复数形式es的发音 h-ɔːɹ-s-ᵻ-z tʃ-ɜː-tʃ-ᵻ-z dʒ-ʌ-dʒ-ᵻ-z
    "horses churches judges", 
    #第三人称单数和所有格后面s的发音和复数的发音一致。
    #重音位置的测试-重音在第一个音节
    "airplane armchair bedtime birthplace",
    #重音位置的测试-重音在第二个音节
    "commercial",
    #Y_LINKING的测试
    "don't you child",
    "Don't you see I hate you",
    "I like you",
    "would you challenge" ,
    # the + 元音的连读
    "the apple",
    "the eternal",
    # 测试缩读
    "gonna",
    "going to",
    "wanna",
    "want to",
    "dunno",
    "don't know",

    
    "Iris thinks the zoo has eleven Spanish zebras.",
    "eat it heat hit eleven",
    "Nothing has been done yet to take advantage of the enabling legislation.",
    "Withdraw all phony accusations at once.",
    "She is thinner than I am.",
    " Flies swarmed around the bowl of lentils in which he mopped thick black bread.",
    "He further proposed grants of an unspecified sum for experimental hospitals.",
    " It was there that she would have to enact her renunciation, beg forgiveness.",
    "late latter",
    "spit out",
    "I SHALL YET PUT MY FINGER ON THIS MAN",
    "AND NOW I GO DOWN TO LOOK AT IT",
    "THE DEFENDANTS ALSO WOULD HAVE TO SIGN THE STATEMENT",
    "house",
    "experiment",
    "playing",
    "aristocratic",
    "didn't",
    
    



]
phones_batch = phonemize(
    texts,
    language='en-us',
    backend='espeak',
    separator=Separator(phone='-', word=' '),  # 自定义分隔符
    # tie=True,
    strip=True,
    words_mismatch="warn",  # 如果单词不匹配，发出警告
    with_stress="true"##输出stress
)
for t, p in zip(texts, phones_batch):
    print(f"Text: {t}")
    print(f"Phonemes: {p}")

# w1 = "in"
# w2 = "the"
# test_pair = phonemize(
#     w1 + ' ' + w2,
#     language='en-us',
#     backend='espeak',
#     separator=Separator(phone='-', word=' '),  # 自定义分隔符
#     strip=True
# )
# print(f"Phonemes for '{w1} {w2}':", test_pair)
# if ' ' not in test_pair:
#     print(f"liaisonTrue between '{w1}' and '{w2}'")
# else:
#     print(f"liaisonFalse between '{w1}' and '{w2}'")
# # 用空格拆分字符串，判断是否合并
# # word_phonemes = [w.split('-') for w in test_pair.split()]
# # if len(word_phonemes) == 1:
# #     print(f"liaisonTrue between '{w1}' and '{w2}'")
# # else:
# #     print(f"liaisonFalse between '{w1}' and '{w2}'")
