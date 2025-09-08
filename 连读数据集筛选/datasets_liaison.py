import os
import shutil
from phonemizer import phonemize
from liaison_rules import LiaisonRules, LiaisonType,IPAPhoneSets

TRANSCRIPT_DIR = r"D:\study\研究生\研究方向\新的文件\数据集\l2arctic_release_v5.0\NCC\transcript"
WAV_DIR = r"D:\study\研究生\研究方向\新的文件\数据集\l2arctic_release_v5.0\NCC\wav"
OUTPUT_BASE = r"D:\study\研究生\研究方向\新的文件\数据集\l2arctic_release_v5.0\NCC\liaison_types"

os.makedirs(OUTPUT_BASE, exist_ok=True)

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
        preserve_punctuation=True,
        njobs=1
    )[0]
    # 按占位符切分，得到每个单词的音素列表
    word_phonemes = [w.strip().split() for w in phoneme_str.split()]
    return words, word_phonemes

def classify_liaison_types_by_word(text):
    words, word_phonemes = get_word_phonemes(text)
    types = set()
    for i in range(len(words) - 1):
        phones1 = word_phonemes[i]
        phones2 = word_phonemes[i+1]
        if not phones1 or not phones2:
            continue
        # 处理音素时，直接取最后一个和第一个元素即可，不要再 split，冒号属于音素本身
        last_phoneme1 = phones1[0][-1]
        if last_phoneme1 == 'ː':
            last_phoneme1 = phones1[0][-2:]
        first_phoneme2 = phones2[0][0]
        if len(phones2[0]) > 1:
            second_phoneme2 = phones2[0][1]
            if second_phoneme2 == 'ː':
               first_phoneme2 = phones2[0][0:2]
            elif phones2[0][0:2] in IPAPhoneSets.ALL_VOWELS:
                first_phoneme2 = phones2[0][0:2]
        t = LiaisonRules.check_liaison(last_phoneme1, first_phoneme2, words[i+1])
        if t:
            types.add(t)
    return types

for fname in os.listdir(TRANSCRIPT_DIR):
    if not fname.endswith('.txt'):
        continue
    transcript_path = os.path.join(TRANSCRIPT_DIR, fname)
    wav_name = fname.replace('.txt', '.wav')
    wav_path = os.path.join(WAV_DIR, wav_name)
    if not os.path.exists(wav_path):
        continue

    with open(transcript_path, 'r', encoding='utf-8') as f:
        text = f.read().strip()
    liaison_types = classify_liaison_types_by_word(text)
    if not liaison_types:
        liaison_types = {'NO_LIAISON'}

    for ltype in liaison_types:
        out_dir = os.path.join(OUTPUT_BASE, ltype)
        os.makedirs(out_dir, exist_ok=True)
        shutil.copy(transcript_path, os.path.join(out_dir, fname))
        shutil.copy(wav_path, os.path.join(out_dir, wav_name))