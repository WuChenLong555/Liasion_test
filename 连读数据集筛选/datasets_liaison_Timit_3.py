import os
import json
import logging
from typing import Dict, List, Tuple
from pathlib import Path
import shutil
from phonemizer import phonemize
from phonemizer.separator import Separator
from liaison_rules import LiaisonRules, LiaisonType, IPAPhoneSets

def process_lab_file(file_path: str) -> Dict[str, List[Dict]]:
    """处理单个.lab文件中的连读现象
    
    Args:
        file_path: .lab文件路径
        
    Returns:
        Dict[str, List[Dict]]: 按连读类型分类的连读实例列表
    """
    liaisons = {}
    
    try:
        logging.info(f"正在处理文件: {file_path}")
        
        # 读取文本内容
        with open(file_path, 'r', encoding='utf-8') as f:
            line = f.read().strip()
            # 将行按空格分割
            parts = line.split()
            # 跳过前两个数字，只保留文本部分
            text = ' '.join(parts[2:])
        
        logging.debug(f"处理的文本内容: {text}")
        
        # 音素化处理
        try:
            phones_str = phonemize(
                text,
                language='en-us',
                backend='espeak',
                separator=Separator(phone='-', word=' '),
                strip=True
            )
        except Exception as e:
            logging.error(f"音素化处理失败: {file_path}, 错误: {str(e)}")
            return liaisons
            
        words = text.strip().split()
        word_phones_split = [w.split('-') for w in phones_str.split()]
        
        # 处理音素数量不匹配的情况
        if len(words) != len(word_phones_split):
            # 使用全局合并字典
            merge_dict_path = Path(__file__).parent / "global_merge_dict.json"
            if not merge_dict_path.exists():
                logging.warning(f"global_merge_dict.json not found at {merge_dict_path}")
                return liaisons
                
            try:
                with open(merge_dict_path, "r", encoding="utf-8") as f:
                    merge_dict = json.load(f)
            except Exception as e:
                logging.error(f"读取merge_dict失败: {str(e)}")
                return liaisons
                
            # 处理合并的单词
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
                                 if seg_list[0].split('-') != word_phones_split[j] and seg_list[1].split('-') != word_phones_split[j+1]:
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
        
        # 检测连读现象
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
                        
                    liaison_info = {
                        'file': os.path.basename(file_path),
                        'word1': words[i],
                        'word2': word2,
                        'phone1': phones1,
                        'phone2': phones2,
                        'context': f"{words[i]} {word2}"
                    }
                    liaisons[liaison_type].append(liaison_info)
                    logging.debug(f"发现连读: {liaison_type}, 单词对: {words[i]} - {word2}")
            except IndexError as e:
                logging.error(f"处理音素对时出错: {file_path}, 位置: {i}, 错误: {str(e)}")
                continue
                
    except Exception as e:
        logging.error(f"处理文件失败: {file_path}, 错误: {str(e)}")
        
    return liaisons

def process_timit_folder(folder_path: str, dataset_type: str) -> Dict:
    """处理TIMIT数据集文件夹中的.lab文件并进行连读分类
    
    Args:
        folder_path: TIMIT数据集文件夹路径
        dataset_type: 数据集类型 ('train' 或 'test')
        
    Returns:
        Dict: 包含连读分类结果的字典
    """
    liaison_results = {
        'source': dataset_type,
        'liaison_types': {},
        'file_count': 0,
        'liaison_count': 0,
        'failed_files': []  # 记录处理失败的文件
    }
    
    # 获取输出基础目录
    output_base_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(folder_path))),
        "liaison_results"
    )
    
    # 创建failed_files目录和NO_LINKING目录
    failed_files_dir = os.path.join(output_base_dir, dataset_type, "failed_files")
    no_linking_dir = os.path.join(output_base_dir, dataset_type, "NO_LINKING")
    os.makedirs(failed_files_dir, exist_ok=True)
    os.makedirs(no_linking_dir, exist_ok=True)
    
    # 遍历说话人文件夹
    for speaker_dir in os.listdir(folder_path):
        speaker_path = os.path.join(folder_path, speaker_dir)
        if not os.path.isdir(speaker_path):
            continue
            
        logging.info(f"处理说话人目录: {speaker_dir}")
        
        # 遍历.lab文件
        for file_name in os.listdir(speaker_path):
            if not file_name.endswith('.TXT'):
                continue
                
            file_path = os.path.join(speaker_path, file_name)
            liaison_results['file_count'] += 1
            
            try:
                # 处理单个文件中的连读现象
                file_liaisons = process_lab_file(file_path)
                
                if not file_liaisons:
                    # 文件处理成功但没有连读现象，放入NO_LINKING目录
                    logging.info(f"文件无连读现象: {file_path}")
                    
                    # 复制文件到NO_LINKING目录
                    base_name = os.path.splitext(file_name)[0]
                    wav_name = f"{base_name}_.WAV"
                    wav_path = os.path.join(speaker_path, wav_name)
                    
                    # 为避免文件名冲突，在文件名前加上说话人ID
                    new_txt_name = f"{speaker_dir}_{file_name}"
                    new_wav_name = f"{speaker_dir}_{wav_name}"
                    
                    # 复制文件
                    shutil.copy(file_path, os.path.join(no_linking_dir, new_txt_name))
                    if os.path.exists(wav_path):
                        shutil.copy(wav_path, os.path.join(no_linking_dir, new_wav_name))
                    
                    continue
                
                # 更新连读统计
                for liaison_type, instances in file_liaisons.items():
                    if liaison_type not in liaison_results['liaison_types']:
                        liaison_results['liaison_types'][liaison_type] = []
                    liaison_results['liaison_types'][liaison_type].extend(instances)
                    liaison_results['liaison_count'] += len(instances)
                    
                    # 复制相关文件到对应的连读类型目录
                    output_base = os.path.join(output_base_dir, dataset_type, liaison_type)
                    os.makedirs(output_base, exist_ok=True)
                    
                    # 复制TXT文件和对应的WAV文件
                    base_name = os.path.splitext(file_name)[0]
                    wav_name = f"{base_name}_.WAV"
                    wav_path = os.path.join(speaker_path, wav_name)
                    
                    if os.path.exists(wav_path):
                        shutil.copy(file_path, os.path.join(output_base, file_name))
                        shutil.copy(wav_path, os.path.join(output_base, wav_name))
                        logging.debug(f"已复制文件到: {output_base}")
                    else:
                        logging.warning(f"找不到对应的WAV文件: {wav_path}")
                        
            except Exception as e:
                # 只有处理出错的文件才放入failed_files目录
                liaison_results['failed_files'].append(file_path)
                logging.error(f"处理文件时出错: {file_path}, 错误: {str(e)}")
                
                # 复制出错的文件到failed_files目录
                base_name = os.path.splitext(file_name)[0]
                wav_name = f"{base_name}_.WAV"
                wav_path = os.path.join(speaker_path, wav_name)
                
                # 为避免文件名冲突，在文件名前加上说话人ID
                new_txt_name = f"{speaker_dir}_{file_name}"
                new_wav_name = f"{speaker_dir}_{wav_name}"
                
                # 复制文件
                shutil.copy(file_path, os.path.join(failed_files_dir, new_txt_name))
                if os.path.exists(wav_path):
                    shutil.copy(wav_path, os.path.join(failed_files_dir, new_wav_name))
                
                continue
    
    return liaison_results

def main():
    # 设置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('timit_liaison_processing.log', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    try:
        # 定义基础路径和数据集路径
        base_path = r"D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\TIMIT"
        train_path = os.path.join(base_path, "TRAIN", "DR3")
        test_path = os.path.join(base_path, "TEST", "DR3")
        
        # 设置输出目录为基础路径下的liaison_results
        output_dir = os.path.join(os.path.dirname(base_path), "liaison_results")
        os.makedirs(output_dir, exist_ok=True)
        
        logging.info(f"输出目录: {output_dir}")
        
        logging.info("开始处理训练集...")
        train_results = process_timit_folder(train_path, 'train')
        
        logging.info("开始处理测试集...")
        test_results = process_timit_folder(test_path, 'test')
        
        # 保存结果
        results = {
            'train': train_results,
            'test': test_results,
            'total_files': train_results['file_count'] + test_results['file_count'],
            'total_liaisons': train_results['liaison_count'] + test_results['liaison_count'],
            'failed_files': {
                'train': train_results['failed_files'],
                'test': test_results['failed_files']
            }
        }
        
        # 保存结果到JSON文件
        output_path = os.path.join(output_dir, "timit_liaison_results.json")
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        logging.info(f"处理完成！")
        logging.info(f"总文件数: {results['total_files']}")
        logging.info(f"总连读数: {results['total_liaisons']}")
        logging.info(f"处理失败文件数: {len(results['failed_files']['train']) + len(results['failed_files']['test'])}")
        logging.info(f"结果已保存到: {output_path}")
        
    except Exception as e:
        logging.error(f"程序执行出错: {str(e)}")
        raise

if __name__ == "__main__":
    main()