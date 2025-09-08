import os
import json
from pathlib import Path

# 配置目录
alignment_dir = Path(r"D:/study/研究生/研究方向/新的文件/数据集/filtered_prosodylab_corpus 2.0/alignments_liaison_types/CONSONANT_VOWEL_withSilence_withMisMatch_withFixedWindows")
md_path = alignment_dir / "liaison_entropy_index.md"

lines = ["# 连读判断与熵可视化索引\n"]

for txt_file in sorted(alignment_dir.glob("*_alignment.txt")):
    json_name = txt_file.name
    entropy_png = txt_file.with_name(txt_file.stem.replace("_alignment", "_entropy") + ".png")
    # 判断内容（可自定义，这里简单读取gaps数量和gap特征）
    try:
        with open(txt_file, "r", encoding="utf-8") as f:
            alignment_data = json.load(f)
        gap_count = len(alignment_data.get("gaps", []))
        liaison_count = sum(1 for g in alignment_data.get("gaps", []) if g.get("features", {{}}).get("gap_to_nonliaison_mean", 0) < 0.5)
        judge_str = f"gaps: {gap_count}, liaison-like: {liaison_count}"
    except Exception as e:
        judge_str = f"读取失败: {e}"
    # 生成markdown
    lines.append(f"## {json_name}")
    lines.append(f"- 判断: {judge_str}")
    if entropy_png.exists():
        rel_png = entropy_png.name
        lines.append(f"![]({rel_png})\n")
    else:
        lines.append(f"（无对应熵图）\n")

with open(md_path, "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

print(f"已生成markdown索引: {md_path}") 