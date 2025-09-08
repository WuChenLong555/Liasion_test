import os
import shutil
from pathlib import Path

def copy_wav_lab_to_alignment_folder(speakers_base, alignments_base):
    """
    speakers_base: 原始音频和文本的根目录（liaison_types文件夹）
    alignments_base: 对齐结果根目录（alignments_liaison_types文件夹）
    """
    speakers_base = Path(speakers_base)
    alignments_base = Path(alignments_base)
    for type_folder in alignments_base.iterdir():
        if not type_folder.is_dir():
            continue
        # 遍历每个对齐文件
        for align_file in type_folder.glob("*_alignment.txt"):
            stem = align_file.stem.replace("_alignment", "")
            wav_src = speakers_base / type_folder.name / f"{stem}.wav"
            lab_src = speakers_base / type_folder.name / f"{stem}.lab"
            wav_dst = type_folder / f"{stem}.wav"
            lab_dst = type_folder / f"{stem}.lab"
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
    speakers_base = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\speakers\liaison_types"
    alignments_base = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types"
    copy_wav_lab_to_alignment_folder(speakers_base, alignments_base)
