import os
import shutil
from pathlib import Path

def copy_wav_lab_to_alignment_folder(speakers_base, alignments_base):
    """
    speakers_base: 原始音频和文本的根目录（liaison_types文件夹）
    alignments_base: 对齐结果根目录（如PLOSIVE_ELISION_with_FormerPhonefeatures文件夹，直接存放_alignment.txt）
    """
    speakers_base = Path(speakers_base)
    alignments_base = Path(alignments_base)
    # 只遍历alignments_base下的_alignment.txt文件
    for align_file in alignments_base.glob("*_alignment.txt"):
        stem = align_file.stem.replace("_alignment", "")
        wav_src = speakers_base / f"{stem}.wav"
        lab_src = speakers_base / f"{stem}.lab"
        wav_dst = alignments_base / f"{stem}.wav"
        lab_dst = alignments_base / f"{stem}.lab"
        # 复制wav
        if wav_src.exists():
            shutil.copy2(wav_src, wav_dst)
            print(f"Copied {wav_src} -> {wav_dst}")
        else:
            print(f"Missing {wav_src}")
        # 复制lab
        if lab_src.exists():
            shutil.copy2(lab_src, lab_dst)
            print(f"Copied {lab_src} -> {lab_dst}")
        else:
            print(f"Missing {lab_src}")

if __name__ == "__main__":
    speakers_base = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\speakers\liaison_types\PLOSIVE_ELISION"
    alignments_base = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\PLOSIVE_ELISION_with_FormerPhonefeatures"
    copy_wav_lab_to_alignment_folder(speakers_base, alignments_base)
