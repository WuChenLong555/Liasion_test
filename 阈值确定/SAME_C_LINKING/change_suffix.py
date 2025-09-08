import os

# 需要修改的根目录列表
ROOT_DIRS = [
    r"D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\liaison_results\train",
    r"D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\liaison_results\test"
]

def rename_files(root_dir):
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for fname in filenames:
            old_path = os.path.join(dirpath, fname)
            # 1. TXT -> lab
            if fname.lower().endswith('.txt'):
                new_name = fname[:-4] + '.lab'
                new_path = os.path.join(dirpath, new_name)
                os.rename(old_path, new_path)
                print(f"Renamed: {old_path} -> {new_path}")
            # 2. _ .WAV -> .wav（去下划线）
            elif fname.endswith('_.WAV'):
                new_name = fname[:-5] + '.wav'
                new_path = os.path.join(dirpath, new_name)
                os.rename(old_path, new_path)
                print(f"Renamed: {old_path} -> {new_path}")

if __name__ == "__main__":
    for root in ROOT_DIRS:
        rename_files(root)
