"""按辅音+元音(CV)对数据集进行分类整理的脚本。

功能：
- 从 .lab 文本中先转音素，再在相邻词边界处抽取「辅音 + 元音」(CV) 组合；
- 按辅音类型（爆破音/摩擦音/破擦音/鼻音/流音/滑音）对样本进行分类；
- 将对应的 .wav、.lab、同名图像文件(.png/.jpg 等)以及对齐 alignment 文件移动/复制到对应子目录中；

使用示例：
python classify_cv_dataset.py

说明：
- 语音转音素使用 phonemizer（espeak 后端，en-us）；按 `datasets_liaison_speechOcean.py` 的方式对词边界进行判断；
- CV 判定依赖 `liaison_rules.py` 的 `IPAPhoneSets`；
- 当存在多个类别：若 --action=copy 则复制到所有匹配类别；若 --action=move 则移动到第一个匹配类别；
- 若未发现任何 CV 组合，将归档到 `NO_CV` 子目录。
"""

from __future__ import annotations

import json
import logging
import os
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

# 直接指定文件目录路径
DATA_DIR = Path(r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL")

# 引入当前目录下的音素集合定义
try:
    from liaison_rules import IPAPhoneSets  # type: ignore
except Exception as exc:  # 容错：给出明确提示
    raise RuntimeError("无法从本目录导入 liaison_rules.IPAPhoneSets，请确认文件存在且可导入。") from exc


SILENCE_LIKE_PHONES = {"sil", "sp", "spn", "silence", "pau"}
MERGE_DICT_PATH = Path(__file__).parent / "global_merge_dict.json"
# 文本转音素
try:
    from phonemizer import phonemize
    from phonemizer.separator import Separator
except Exception as exc:  # 给出依赖提示
    raise RuntimeError(
        "需要安装 phonemizer。请先安装: pip install phonemizer && 确保 espeak 可用。"
    ) from exc


@dataclass(frozen=True)
class FileTriplet:
    """同一基名下的 wav/lab/对齐 及相关图像文件集合。"""

    stem: str
    wav_path: Path | None
    lab_path: Path | None
    align_path: Path | None
    image_paths: Tuple[Path, ...]


def read_lab_text(lab_path: Path) -> str:
    """读取 .lab 文件文本，文件内容为英语句子字符串。"""
    return lab_path.read_text(encoding="utf-8", errors="ignore").strip()


def text_to_word_phones(text: str) -> List[List[str]]:
    """将文本转为按词切分的音素列表（每个词内用 '-' 连接）。"""
    if not text:
        return []
    phones_str = phonemize(
        text,
        language='en-us',
        backend='espeak',
        separator=Separator(phone='-', word=' '),
        strip=True
    )
    # 读取merge_dict
    if MERGE_DICT_PATH.exists():
        with open(MERGE_DICT_PATH, "r", encoding="utf-8") as f:
            merge_dict = json.load(f)
    else:
        merge_dict = {}
    words = text.strip().split()
    word_phones_split = [w.split('-') for w in phones_str.split()]
     # global_merge_dict修正
    if len(words) != len(word_phones_split):
            if not merge_dict:
                logging.warning(f"Word/phone mismatch and no merge_dict: {text}")
                return word_phones_split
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
    return word_phones_split


def normalize_phone_set() -> Tuple[set, set]:
    """返回(辅音集合, 元音集合)。兼容 ALL_VOWELS 存在与否。"""

    consonants = set(getattr(IPAPhoneSets, "CONSONANTS"))

    vowels = set(getattr(IPAPhoneSets, "ALL_VOWELS"))
   
    return consonants, vowels


def filter_valid_phone(token: str) -> str | None:
    """过滤单个音素中的空白/静音，返回合法 token 或 None。"""
    t = token.strip()
    if not t:
        return None
    if t.lower() in SILENCE_LIKE_PHONES:
        return None
    return t


def extract_boundary_cv_pairs(word_phones: Sequence[Sequence[str]], consonants: set, vowels: set) -> List[Tuple[str, str]]:
    """在相邻词边界处抽取 CV 组合（取前词最后一个音素与后词第一个音素）。"""
    cv_pairs: List[Tuple[str, str]] = []
    for i in range(len(word_phones) - 1):
        left = word_phones[i]
        right = word_phones[i + 1]
        if not left or not right:
            continue
        p_left = filter_valid_phone(left[-1])
        p_right = filter_valid_phone(right[0])
        if not p_left or not p_right:
            continue
        if p_left in consonants and p_right in vowels:
            cv_pairs.append((p_left, p_right))
    return cv_pairs


def choose_category(cv_pairs: Sequence[Tuple[str, str]], strategy: str) -> List[Tuple[str, str]]:
    """根据策略选择分类用的 CV 组合。

    - first: 返回首个组合(若存在)；
    - majority: 返回出现次数最多的 1 个组合；
    - all: 返回全部组合（去重且按首次出现顺序）。
    """

    if not cv_pairs:
        return []

    if strategy == "first":
        return [cv_pairs[0]]

    if strategy == "majority":
        counter = Counter(cv_pairs)
        most_common_pair, _ = counter.most_common(1)[0]
        return [most_common_pair]

    if strategy == "all":
        seen = set()
        ordered_unique: List[Tuple[str, str]] = []
        for pair in cv_pairs:
            if pair in seen:
                continue
            seen.add(pair)
            ordered_unique.append(pair)
        return ordered_unique

    raise ValueError(f"未知的 selection 策略: {strategy}")


def find_triplets() -> List[FileTriplet]:
    """在指定目录中查找所有文件组合。"""
    
    triplets: List[FileTriplet] = []
    
    # 检查目录是否存在
    if not DATA_DIR.exists():
        print(f"错误：指定的数据目录不存在: {DATA_DIR}")
        return []
    
    # 查找所有 .lab 文件
    lab_files = list(DATA_DIR.glob("*.lab"))
    
    if not lab_files:
        print(f"在目录 {DATA_DIR} 中未找到任何 .lab 文件")
        return []
    
    print(f"找到 {len(lab_files)} 个 .lab 文件")
    
    for lab_file in lab_files:
        stem = lab_file.stem  # 例如 "000010069"
        
        # 查找对应的文件
        wav_file = DATA_DIR / f"{stem}.wav"
        align_file = DATA_DIR / f"{stem}_alignment.txt"
        image_file = DATA_DIR / f"{stem}_alignment.png"
        
        # 检查文件是否存在
        wav_path = wav_file if wav_file.exists() else None
        align_path = align_file if align_file.exists() else None
        image_paths = (image_file,) if image_file.exists() else ()
        
        if not wav_path:
            print(f"警告：未找到对应的 wav 文件: {stem}.wav")
        
        if not align_path:
            print(f"警告：未找到对应的对齐文件: {stem}_alignment.txt")
            
        if not image_paths:
            print(f"警告：未找到对应的图像文件: {stem}_alignment.png")
        
        triplets.append(FileTriplet(
            stem=stem, 
            wav_path=wav_path, 
            lab_path=lab_file, 
            align_path=align_path, 
            image_paths=image_paths
        ))
    
    return triplets


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def materialize_files(
    dst_dir: Path,
    files: Iterable[Path],
    action: str,
) -> None:
    """根据 action 将文件复制/移动到目标目录。"""

    ensure_dir(dst_dir)
    for src in files:
        if not src or not src.exists():
            continue
        dst = dst_dir / src.name
        if action == "copy":
            shutil.copy2(src, dst)
        elif action == "move":
            shutil.move(str(src), str(dst))
        else:
            raise ValueError(f"未知的 action: {action}")


def sanitize_folder_name(name: str) -> str:
    """生成用于目录名的安全字符串。保留 IPA 字符，替换路径敏感符号。"""
    unsafe = {"/": "／", "\\": "＼", ":": "：", "*": "＊", "?": "？", "\"": "＂", "<": "＜", ">": "＞", "|": "｜"}
    safe = name
    for k, repl in unsafe.items():
        safe = safe.replace(k, repl)
    return safe


def consonant_category(c: str) -> str | None:
    """返回辅音类别名称：PLOSIVES/FRICATIVES/AFFRICATES/NASALS/LIQUIDS/GLIDES。"""
    if c in getattr(IPAPhoneSets, "PLOSIVES"):
        return "PLOSIVES_VOWEL"
    if c in getattr(IPAPhoneSets, "FRICATIVES"):
        return "FRICATIVES_VOWEL"
    if c in getattr(IPAPhoneSets, "AFFRICATES"):
        return "AFFRICATES_VOWEL"
    if c in getattr(IPAPhoneSets, "NASALS"):
        return "NASALS_VOWEL"
    if c in getattr(IPAPhoneSets, "LIQUIDS"):
        return "LIQUIDS_VOWEL"
    if c in getattr(IPAPhoneSets, "GLIDES"):
        return "GLIDES_VOWEL"
    return None


def run() -> None:
    """主运行函数。"""
    
    print(f"开始处理数据目录: {DATA_DIR}")
    
    consonants, vowels = normalize_phone_set()
    print(f"辅音数量: {len(consonants)}")
    print(f"元音数量: {len(vowels)}")

    triplets = find_triplets()

    if not triplets:
        print("未找到任何文件组合。")
        return

    # 设置输出目录为当前脚本所在目录
    out_dir = Path(__file__).parent
    print(f"输出目录: {out_dir}")
    
    # 设置处理参数
    selection = "all"  # 处理所有CV组合
    action = "copy"     # 复制文件而不是移动

    total = 0
    no_cv = 0
    processed = 0
    
    for t in triplets:
        total += 1
        if t.lab_path is None or not t.lab_path.exists():
            print(f"[跳过] 未找到 lab: {t.stem}")
            continue

        try:
            text = read_lab_text(t.lab_path)
            word_phones = text_to_word_phones(text)
            cv_pairs = extract_boundary_cv_pairs(word_phones, consonants, vowels)
            chosen = choose_category(cv_pairs, selection)

            if not chosen:
                no_cv += 1
                dst = out_dir / "NO_CV"
                materialize_files(dst, [p for p in (t.wav_path, t.lab_path, t.align_path) if p], action)
                if t.image_paths:
                    materialize_files(dst, t.image_paths, action)
                print(f"[无CV] {t.stem} -> NO_CV")
                continue

            # 处理所有CV组合
            realized = False
            for c, v in chosen:
                cat = consonant_category(c)
                if not cat:
                    print(f"[跳过] 未知辅音类别: {c} in {t.stem}")
                    continue
                    
                folder = sanitize_folder_name(cat)
                dst = out_dir / folder
                
                # 若为 move，只在第一个匹配类别下落地
                if action == "move" and realized:
                    break
                    
                materialize_files(dst, [p for p in (t.wav_path, t.lab_path, t.align_path) if p], action)
                if t.image_paths:
                    materialize_files(dst, t.image_paths, action)
                    
                print(f"[分类] {t.stem} ({c}+{v}) -> {folder}")
                realized = True
                
            if realized:
                processed += 1
                
        except Exception as e:
            print(f"[错误] 处理 {t.stem} 时出错: {e}")
            continue

    print(f"\n处理完成：")
    print(f"总样本数: {total}")
    print(f"成功处理: {processed}")
    print(f"无CV样本: {no_cv}")
    print(f"输出目录: {out_dir}")


if __name__ == "__main__":
    run()


