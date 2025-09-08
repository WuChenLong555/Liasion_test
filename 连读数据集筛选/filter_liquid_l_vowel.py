"""在 LIQUID_VOWEL 目录中筛选包含 'l' + 元音 的连读样本，并复制相关文件。

步骤：
1. 读取 .lab 文件的英文文本并转换为音素（phonemizer, en-us, espeak 后端）；
2. 在相邻词边界处抽取 CV 组合（前词末音素 + 后词首音素），筛选出 C='l' 且 V 为元音；
3. 将该样本的 .wav、.lab、_alignment.txt、_alignment.png 复制到输出目录。

文件对应关系示例：
001570072.lab → 001570072.wav, 001570072_alignment.txt, 001570072_alignment.png
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

# 指定数据目录与输出目录
DATA_DIR = Path(r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\LIQUID_VOWEL")
OUT_DIR = Path(__file__).parent / "LIQUID_VOWEL_L_SELECTED"


# 引入音素集合定义（用于获取元音集合）
try:
    from liaison_rules import IPAPhoneSets  # 位于当前文件夹
except Exception as exc:
    raise RuntimeError("无法导入 liaison_rules.IPAPhoneSets，请确认 `连读数据集筛选/liaison_rules.py` 存在且可导入。") from exc


SILENCE_LIKE_PHONES = {"sil", "sp", "spn", "silence", "pau"}
MERGE_DICT_PATH = Path(__file__).parent / "global_merge_dict.json"

# 文本转音素
try:
    from phonemizer import phonemize
    from phonemizer.separator import Separator
except Exception as exc:
    raise RuntimeError("需要安装 phonemizer。请先安装：pip install phonemizer，并确保系统已安装 espeak。") from exc


def read_lab_text(lab_path: Path) -> str:
    return lab_path.read_text(encoding="utf-8", errors="ignore").strip()


def text_to_word_phones(text: str) -> List[List[str]]:
    """将英文文本转换为按词切分的音素序列（每词内用 '-' 连接）。"""
    if not text:
        return []
    phones_str = phonemize(
        text,
        language="en-us",
        backend="espeak",
        separator=Separator(phone='-', word=' '),
        strip=True,
    )

    # 可选：根据 global_merge_dict 在少数合并/拆分词场景下进行修正
    if MERGE_DICT_PATH.exists():
        try:
            merge_dict = json.loads(MERGE_DICT_PATH.read_text(encoding="utf-8"))
        except Exception:
            merge_dict = {}
    else:
        merge_dict = {}

    words = text.strip().split()
    word_phones_split = [w.split('-') for w in phones_str.split()]

    if len(words) != len(word_phones_split):
        # 若无合并表，直接返回原始拆分，避免中断
        if not merge_dict:
            return word_phones_split
        upper_words = [w.upper() for w in words]
        i = 0
        j = 0
        new_word_phones_split: List[List[str]] = []
        while i < len(upper_words) and j < len(word_phones_split):
            if i < len(upper_words) - 1:
                pair = f"{upper_words[i]} {upper_words[i+1]}"
                if i < len(upper_words) - 2 and pair == "WOULD HAVE" and upper_words[i+2] == "TO":
                    pair = "WOULD HAVE TO"
                if pair in merge_dict:
                    seg = merge_dict[pair].get("phoneme_seg")
                    if seg:
                        seg_list = seg.split()
                        # 2 段
                        if len(seg_list) == 2:
                            if seg_list[0].split('-') != word_phones_split[j]:
                                new_word_phones_split.append(seg_list[0].split('-'))
                                new_word_phones_split.append(seg_list[1].split('-'))
                                j += 1
                                i += 2
                                continue
                        # 3 段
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


def filter_valid_phone(token: str) -> str | None:
    t = token.strip()
    if not t:
        return None
    if t.lower() in SILENCE_LIKE_PHONES:
        return None
    return t


def extract_boundary_cv_pairs(word_phones: Sequence[Sequence[str]], vowels: set[str]) -> List[Tuple[str, str]]:
    """在相邻词边界处抽取 CV 组合，仅返回 C in any, V in vowels。"""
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
        if p_right in vowels:
            cv_pairs.append((p_left, p_right))
    return cv_pairs


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def materialize_files(dst_dir: Path, files: Iterable[Path]) -> None:
    ensure_dir(dst_dir)
    for src in files:
        if not src or not src.exists():
            continue
        shutil.copy2(src, dst_dir / src.name)


def run() -> None:
    if not DATA_DIR.exists():
        print(f"错误：数据目录不存在：{DATA_DIR}")
        return

    vowels: set[str] = set(getattr(IPAPhoneSets, "ALL_VOWELS"))
    target_consonant = "l"  # 只筛选 C='l' 的 CV

    lab_files = sorted(DATA_DIR.glob("*.lab"))
    if not lab_files:
        print(f"目录中未找到 .lab 文件：{DATA_DIR}")
        return

    print(f"开始筛选，目录：{DATA_DIR}")
    print(f"候选 .lab 文件数：{len(lab_files)}")

    selected = 0
    total = 0

    for lab_path in lab_files:
        total += 1
        stem = lab_path.stem
        try:
            text = read_lab_text(lab_path)
            word_phones = text_to_word_phones(text)
            cv_pairs = extract_boundary_cv_pairs(word_phones, vowels)

            # 是否存在 C='l' 且 V 是元音的组合
            has_l_vowel = any(c == target_consonant and v in vowels for c, v in cv_pairs)
            if not has_l_vowel:
                continue

            # 复制相关文件
            dst = OUT_DIR
            wav_path = DATA_DIR / f"{stem}.wav"
            align_txt = DATA_DIR / f"{stem}_alignment.txt"
            image_png = DATA_DIR / f"{stem}_alignment.png"

            copy_list = [p for p in (lab_path, wav_path, align_txt, image_png) if p.exists()]
            materialize_files(dst, copy_list)
            selected += 1
            print(f"[命中] {stem} -> 复制 {len(copy_list)} 个文件")
        except Exception as exc:
            print(f"[跳过] {stem} 处理出错：{exc}")
            continue

    print(f"\n完成。总数：{total}，命中并复制：{selected}。输出目录：{OUT_DIR}")


if __name__ == "__main__":
    run()


