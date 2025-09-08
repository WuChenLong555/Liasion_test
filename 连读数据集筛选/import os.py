import os
import shutil
from phonemizer import phonemize
from phonemizer.separator import Separator
from liaison_rules import LiaisonRules, LiaisonType, IPAPhoneSets

# 新的输入路径
SPEAKERS_DIR = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus _MisMatch"
OUTPUT_BASE = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus _MisMatch"
MISMATCH_DIR = os.path.join(OUTPUT_BASE, "mismatch_lab_files")
os.makedirs(MISMATCH_DIR, exist_ok=True)

# 全局统计变量
global_merge_counter = Counter()
global_merge_detail = defaultdict(list)

# 定义一个函数来处理文本并分类连读类型
def classify_liaison_types_by_word(text):
    phones_str = phonemize(
        text,
        language='en-us',
        backend='espeak',
        separator=Separator(phone='-', word=' '),
        strip=True
    )
    words = text.strip().split()
    word_phonemes = [w.split('-') for w in phones_str.split()]
    # 修正：以实际音素单词数为准，避免越界
    min_len = min(len(words), len(word_phonemes))
    types = set()
    for i in range(min_len - 1):
        phones1 = word_phonemes[i]
        phones2 = word_phonemes[i+1]
        if not phones1 or not phones2:
            continue
        last_phoneme1 = phones1[-1]
        if last_phoneme1 == 'ː':
            last_phoneme1 = phones1[-2] + last_phoneme1
        first_phoneme2 = phones2[0]
        if len(phones2) > 1:
            second_phoneme2 = phones2[1]
            if second_phoneme2 == 'ː':
                first_phoneme2 = phones2[0] + second_phoneme2
            elif phones2[0] + phones2[1] in IPAPhoneSets.ALL_VOWELS:
                first_phoneme2 = phones2[0] + phones2[1]
        # 用原始文本的单词做参数，防止越界
        word2 = words[i+1] if i+1 < len(words) else ""
        t = LiaisonRules.check_liaison(last_phoneme1, first_phoneme2, word2)
        if t:
            types.add(t)
    return types

# 遍历所有说话人文件夹及其下的 .lab 文件
for speaker in os.listdir(SPEAKERS_DIR):
    speaker_dir = os.path.join(SPEAKERS_DIR, speaker)
    if not os.path.isdir(speaker_dir):
        continue
    for fname in os.listdir(speaker_dir):
        if not fname.endswith('.lab'):
            continue
        lab_path = os.path.join(speaker_dir, fname)
        wav_name = fname.replace('.lab', '.wav')
        wav_path = os.path.join(speaker_dir, wav_name)
        if not os.path.exists(wav_path):
            continue

        with open(lab_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        phones_str = phonemize(
            text,
            language='en-us',
            backend='espeak',
            separator=Separator(phone='-', word=' '),
            strip=True
        )
        words = text.strip().split()
        word_phonemes = [w.split('-') for w in phones_str.split()]
        # 检查单词数和音素分组数是否一致
        if len(words) != len(word_phonemes):
            # 保存到 mismatch_lab_files 文件夹
            mismatch_lab_path = os.path.join(MISMATCH_DIR, fname)
            shutil.copy(lab_path, mismatch_lab_path)
            # 可选：也保存对应的 wav 文件
            if os.path.exists(wav_path):
                shutil.copy(wav_path, os.path.join(MISMATCH_DIR, wav_name))
            # 新增：将音素追加到 mismatch_lab_files 文件夹下的 lab 文件末尾
            with open(mismatch_lab_path, 'a', encoding='utf-8') as f:
                f.write('\n--- PHONEMES ---\n')
                f.write(phones_str.strip())
            
            # 统计两两单词合并音素的情况
            from collections import Counter, defaultdict
            merge_counter = Counter()
            merge_detail = defaultdict(list)
            for i in range(len(words) - 1):
                w1, w2 = words[i], words[i+1]
                ph1 = phonemize(w1, language='en-us', backend='espeak', separator=Separator(phone='-', word=' '), strip=True)[0]
                ph2 = phonemize(w2, language='en-us', backend='espeak', separator=Separator(phone='-', word=' '), strip=True)[0]
                ph_pair = phonemize(w1 + ' ' + w2, language='en-us', backend='espeak', separator=Separator(phone='-', word=' '), strip=True)[0]
                if ' ' not in ph_pair:
                    merge_counter[(w1, w2, ph_pair)] += 1
                    merge_detail[(w1, w2, ph_pair)].append(' '.join(words))
                    # 全局统计
                    global_merge_counter[(w1, w2, ph_pair)] += 1
                    global_merge_detail[(w1, w2, ph_pair)].append(fname)
            # 写分析结果到文件
            analysis_file = os.path.join(MISMATCH_DIR, "mismatch_analysis.txt")
            with open(analysis_file, 'a', encoding='utf-8') as af:
                af.write(f"[Mismatch] 文件: {fname}\n")
                af.write("原始单词序列: " + str(words) + "\n")
                af.write("音素分组:\n")
                for idx, phs in enumerate(word_phonemes):
                    af.write(f"  {idx+1}: {phs}\n")
                af.write("\n两两单词音素合并统计（无空格，疑似合并）：\n")
                for (w1, w2, ph), count in merge_counter.items():
                    af.write(f"{w1} {w2} -> {ph} : {count} 次，例句：{merge_detail[(w1, w2, ph)]}\n")
                af.write("\n" + "="*40 + "\n\n")
            continue  # 跳过后续处理

        
        # ...原有分类逻辑...
        # min_len = min(len(words), len(word_phonemes))
        # types = set()
        # for i in range(min_len - 1):
        #     phones1 = word_phonemes[i]
        #     phones2 = word_phonemes[i+1]
        #     if not phones1 or not phones2:
        #         continue
        #     last_phoneme1 = phones1[-1]
        #     if last_phoneme1 == 'ː':
        #         last_phoneme1 = phones1[-2] + last_phoneme1
        #     first_phoneme2 = phones2[0]
        #     if len(phones2) > 1:
        #         second_phoneme2 = phones2[1]
        #         if second_phoneme2 == 'ː':
        #             first_phoneme2 = phones2[0] + second_phoneme2
        #         elif phones2[0] + phones2[1] in IPAPhoneSets.ALL_VOWELS:
        #             first_phoneme2 = phones2[0] + phones2[1]
        #     word2 = words[i+1] if i+1 < len(words) else ""
        #     t = LiaisonRules.check_liaison(last_phoneme1, first_phoneme2, word2)
        #     if t:
        #         types.add(t)
        # if not types:
        #     types = {'NO_LIAISON'}

        # for ltype in types:
        #     out_dir = os.path.join(OUTPUT_BASE, ltype)
        #     os.makedirs(out_dir, exist_ok=True)
        #     shutil.copy(lab_path, os.path.join(out_dir, fname))
        #     shutil.copy(wav_path, os.path.join(out_dir, wav_name))

# 文件全部处理完后，输出全局统计结果
analysis_file = os.path.join(MISMATCH_DIR, "global_merge_stat.txt")
with open(analysis_file, 'w', encoding='utf-8') as af:
    af.write("全局两两单词音素合并统计（无空格，疑似合并）：\n")
    for (w1, w2, ph), count in global_merge_counter.items():
        af.write(f"{w1} {w2} -> {ph} : {count} 次，文件: {global_merge_detail[(w1, w2, ph)]}\n")
    af.write("\n" + "="*40 + "\n\n")