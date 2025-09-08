import json
from pathlib import Path

# 文件夹路径
base_dir = Path(r'D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\PLOSIVE_ELISION_withOpenSmile_noFixedWindow')
labels_dir = base_dir / 'labels'

def update_label_features(alignment_file: Path, label_file: Path):
    # 读取alignment特征
    with open(alignment_file, 'r', encoding='utf-8') as f:
        alignment_data = json.load(f)
    gap_features = {}
    for gap in alignment_data.get('gaps', []):
        key = f"{gap['word1']}-{gap['word2']}"
        gap_features[key] = gap.get('features', {})

    # 读取label文件
    with open(label_file, 'r', encoding='utf-8') as f:
        label_data = json.load(f)

    # 更新特征
    updated = False
    for k, v in label_data.items():
        if 'features' in v and k in gap_features:
            if v['features'] != gap_features[k]:
                v['features'] = gap_features[k]
                updated = True

    # 保存
    if updated:
        with open(label_file, 'w', encoding='utf-8') as f:
            json.dump(label_data, f, ensure_ascii=False, indent=2)
        print(f"Updated: {label_file.name}")
    else:
        print(f"No update needed: {label_file.name}")

if __name__ == "__main__":
    # 遍历labels文件夹下所有json，找到对应的alignment.txt并更新
    for label_file in labels_dir.glob("*.json"):
        stem = label_file.stem.replace("_labels", "")
        alignment_file = base_dir / f"{stem}_alignment.txt"
        if alignment_file.exists():
            update_label_features(alignment_file, label_file)
        else:
            print(f"Alignment file not found for {label_file.name}")
