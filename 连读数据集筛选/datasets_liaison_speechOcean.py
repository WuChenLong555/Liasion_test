import os
import json
import shutil
import logging
from typing import Dict, List
from pathlib import Path
from phonemizer import phonemize
from phonemizer.separator import Separator
from liaison_rules import LiaisonRules

SPEAKERS_DIR = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\speakers"
OUTPUT_BASE = os.path.join(SPEAKERS_DIR, "liaison_types_full")
os.makedirs(OUTPUT_BASE, exist_ok=True)
MERGE_DICT_PATH = Path(__file__).parent / "global_merge_dict.json"

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('speechOcean_liaison_processing.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)

def process_lab_file(file_path: str, merge_dict: dict) -> Dict[str, List[Dict]]:
    liaisons = {}
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        phones_str = phonemize(
            text,
            language='en-us',
            backend='espeak',
            separator=Separator(phone='-', word=' '),
            strip=True
        )
        words = text.strip().split()
        word_phones_split = [w.split('-') for w in phones_str.split()]
        # global_merge_dict修正
        if len(words) != len(word_phones_split):
            if not merge_dict:
                logging.warning(f"Word/phone mismatch and no merge_dict: {file_path}")
                return liaisons
            upper_words = [w.upper() for w in words]
            i = 0
            j = 0
            new_word_phones_split = []
            while i < len(upper_words) and j < len(word_phones_split):
                if i < len(upper_words) - 1:
                    pair = f"{upper_words[i]} {upper_words[i+1]}"
                    if pair == "WOULD HAVE" and upper_words[i+2] == "TO":
                        pair = "WOULD HAVE TO"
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
                            elif len(seg_list) == 3:
                                if seg_list[0].split('-') != word_phones_split[j]:
                                    new_word_phones_split.append(seg_list[0].split('-'))
                                    new_word_phones_split.append(seg_list[1].split('-'))
                                    new_word_phones_split.append(seg_list[2].split('-'))
                                    j += 1
                                    i += 3
                                    continue
                new_word_phones_split.append(word_phones_split[j])
                i += 1
                j += 1
            word_phones_split = new_word_phones_split
            if len(words) != len(word_phones_split):
                logging.warning(f"音素匹配失败: {file_path}, 单词数: {len(words)}, 音素组数: {len(word_phones_split)}")
                return liaisons
        for i in range(len(word_phones_split) - 1):
            try:
                phones1 = word_phones_split[i][-1]
                phones2 = word_phones_split[i+1][0]
                if not phones1 or not phones2:
                    continue
                word2 = words[i+1] if i+1 < len(words) else ""
                liaison_type = LiaisonRules.check_liaison(phones1, phones2, word2)
                if liaison_type:
                    if liaison_type not in liaisons:
                        liaisons[liaison_type] = []
                    liaisons[liaison_type].append({
                        'file': os.path.basename(file_path),
                        'word1': words[i],
                        'word2': word2,
                        'phone1': phones1,
                        'phone2': phones2,
                        'context': f"{words[i]} {word2}"
                    })
            except Exception as e:
                logging.error(f"Error at {file_path}, pos {i}: {e}")
                continue
    except Exception as e:
        logging.error(f"Failed to process {file_path}: {e}")
    return liaisons

def main():
    # 读取merge_dict
    if MERGE_DICT_PATH.exists():
        with open(MERGE_DICT_PATH, "r", encoding="utf-8") as f:
            merge_dict = json.load(f)
    else:
        merge_dict = {}
    results = {
        'liaison_types': {},
        'file_count': 0,
        'liaison_count': 0,
        'failed_files': []
    }
    failed_files_dir = os.path.join(OUTPUT_BASE, "failed_files")
    no_linking_dir = os.path.join(OUTPUT_BASE, "NO_LINKING")
    os.makedirs(failed_files_dir, exist_ok=True)
    os.makedirs(no_linking_dir, exist_ok=True)

    for speaker in os.listdir(SPEAKERS_DIR):
        speaker_dir = os.path.join(SPEAKERS_DIR, speaker)
        if not os.path.isdir(speaker_dir):
            continue
        for fname in os.listdir(speaker_dir):
            if not fname.endswith('.lab'):
                continue
            file_path = os.path.join(speaker_dir, fname)
            wav_name = fname.replace('.lab', '.wav')
            wav_path = os.path.join(speaker_dir, wav_name)
            results['file_count'] += 1
            try:
                liaisons = process_lab_file(file_path, merge_dict)
                if not liaisons:
                    shutil.copy(file_path, os.path.join(no_linking_dir, fname))
                    if os.path.exists(wav_path):
                        shutil.copy(wav_path, os.path.join(no_linking_dir, wav_name))
                    continue
                for liaison_type, instances in liaisons.items():
                    if liaison_type not in results['liaison_types']:
                        results['liaison_types'][liaison_type] = []
                    results['liaison_types'][liaison_type].extend(instances)
                    results['liaison_count'] += len(instances)
                    out_dir = os.path.join(OUTPUT_BASE, liaison_type)
                    os.makedirs(out_dir, exist_ok=True)
                    shutil.copy(file_path, os.path.join(out_dir, fname))
                    if os.path.exists(wav_path):
                        shutil.copy(wav_path, os.path.join(out_dir, wav_name))
            except Exception as e:
                results['failed_files'].append(file_path)
                shutil.copy(file_path, os.path.join(failed_files_dir, fname))
                if os.path.exists(wav_path):
                    shutil.copy(wav_path, os.path.join(failed_files_dir, wav_name))
                logging.error(f"Failed to process {file_path}: {e}")
                continue
    output_json = os.path.join(OUTPUT_BASE, "speechOcean_liaison_results.json")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    logging.info(f"处理完成！总文件数: {results['file_count']}，总连读数: {results['liaison_count']}，失败文件数: {len(results['failed_files'])}")
    logging.info(f"结果已保存到: {output_json}")

if __name__ == "__main__":
    main()