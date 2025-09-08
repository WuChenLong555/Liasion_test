import torch
import torchaudio
import numpy as np
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
from pathlib import Path
import json
from phonemizer import phonemize
from phonemizer.separator import Separator
import logging
import sys
from pathlib import Path
import logging

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

# 导入连读规则
from 连读数据集筛选.liaison_rules import LiaisonRules

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    filename='decode_test.log'
)

def text_to_phones_wav2vec2(text: str) -> str:
    """使用 phonemizer 将文本转换为音素序列"""
    text = text.lower()  # 转小写
    phones_str = phonemize(
        text,
        language='en-us',
        backend='espeak',
        separator=Separator(phone='-', word=' '),  # 单词间空格，音素间-分隔
        strip=True
    )
    return phones_str

def find_possible_liaisons(text: str, phones_str: str) -> list:
    """查找可能的连读音素对"""
    possible_liaisons = []

    # 获取单词和音素
    words = text.split()
    word_phones = [w.split('-') for w in phones_str.split()]

    # 修复：原代码变量名错误，未定义word_phones_split，应该用word_phones
    if len(words) != len(word_phones):
        # 使用全局合并字典
        merge_dict_path = Path(__file__).parent.parent / "连读数据集筛选" / "global_merge_dict.json"
        if not merge_dict_path.exists():
            logging.warning(f"global_merge_dict.json not found at {merge_dict_path}")
            return possible_liaisons

        try:
            with open(merge_dict_path, "r", encoding="utf-8") as f:
                merge_dict = json.load(f)
        except Exception as e:
            logging.error(f"读取merge_dict失败: {str(e)}")
            return possible_liaisons

        # 处理合并的单词
        upper_words = [w.upper() for w in words]
        i = 0
        j = 0
        new_word_phones = []

        while i < len(upper_words) and j < len(word_phones):
            if i < len(upper_words) - 1:
                pair = f"{upper_words[i]} {upper_words[i+1]}"
                if pair in merge_dict:
                    seg = merge_dict[pair].get("phoneme_seg")
                    if seg:
                        seg_list = seg.split()
                        if len(seg_list) == 2:
                            # 修复：原代码判断条件有误，应该判断seg_list和word_phones的内容是否一致
                            if seg_list[0].split('-') != word_phones[j] or seg_list[1].split('-') != word_phones[j+1]:
                                new_word_phones.append(seg_list[0].split('-'))
                                new_word_phones.append(seg_list[1].split('-'))
                                j += 1
                                i += 2
                                continue
            new_word_phones.append(word_phones[j])
            i += 1
            j += 1

        word_phones = new_word_phones

        if len(words) != len(word_phones):
            logging.warning(f"音素匹配失败: 单词数: {len(words)}, 音素组数: {len(word_phones)}")
            return possible_liaisons

    # 遍历相邻单词对
    for i in range(len(words) - 1):
        word1, word2 = words[i], words[i + 1]
        phones1, phones2 = word_phones[i], word_phones[i + 1]

        if not phones1 or not phones2:
            continue

        # 获取第一个单词的最后一个音素和第二个单词的第一个音素
        last_phoneme = phones1[-1]
        first_phoneme = phones2[0]

        # 使用LiaisonRules检查是否可能连读
        liaison_type = LiaisonRules.check_liaison(
            last_phoneme,
            first_phoneme,
            word2=word2,
            position='middle'
        )

        if liaison_type == 'Y_LINKING':
            possible_liaisons.append({
                "word1": word1,
                "word2": word2,
                "phoneme1": last_phoneme,
                "phoneme2": first_phoneme,
                "liaison_type": liaison_type
            })

    return possible_liaisons

def process_audio_files():
    try:
        # 设置设备
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logging.info(f"Using device: {device}")
        
        # 加载模型和处理器
        model_name = "facebook/wav2vec2-lv-60-espeak-cv-ft"
        processor = Wav2Vec2Processor.from_pretrained(model_name)
        model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
        model.eval()
        logging.info("Model loaded successfully")
        
        # 设置音频文件夹路径
        audio_dir = Path(r"D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\liaison_results\train\Y_LIAISON")
        
        # 存储结果的字典
        results = {}
        
        # 遍历所有WAV文件
        wav_files = list(audio_dir.glob("*.WAV"))
        logging.info(f"Found {len(wav_files)} WAV files")
        
        for wav_file in wav_files:
            try:
                # 构建对应的文本文件路径
                txt_file = wav_file.parent / f"{wav_file.stem.replace('_', '')}.TXT"
                
                # 读取音频
                waveform, sample_rate = torchaudio.load(str(wav_file))
                if sample_rate != 16000:
                    waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                
                # 准备输入
                inputs = processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
                input_values = inputs.input_values.to(device)
                
                # 获取模型输出
                with torch.no_grad():
                    logits = model(input_values).logits
                
                # 解码
                predicted_ids = torch.argmax(logits, dim=-1)
                decoded_text = processor.batch_decode(predicted_ids)[0]
                
                # 读取原始文本（如果存在）
                original_text = ""
                original_phones = ""
                if txt_file.exists():
                    with open(txt_file, 'r', encoding='utf-8') as f:
                        line = f.read().strip()
                        # 将行按空格分割
                        parts = line.split()
                        # 跳过前两个数字，只保留文本部分
                        if len(parts) > 2:
                            original_text = ' '.join(parts[2:])
                        else:
                            original_text = ''
                        # 转换原始文本为音素
                        if original_text:
                            original_phones = text_to_phones_wav2vec2(original_text)
                
                # 转换解码文本为音素
                # decoded_phones = text_to_phones_wav2vec2(decoded_text)
                
                # 存储结果
                results[wav_file.name] = {
                    "wav_path": str(wav_file),
                    "original_text": original_text,
                    "original_phones": original_phones,
                    "decoded_text": decoded_text,
                    # "decoded_phones": decoded_phones,
                    "possible_liaisons": find_possible_liaisons(original_text, original_phones) if original_text and original_phones else [],
                    "IS_LINKING": None  # 添加连读标注字段，初始值为None
                }
                # 插入日志，验证此代码块被正确执行
                logging.info(f"插入点代码已被执行，文件: {wav_file.name}")
                logging.info(f"Processed {wav_file.name} successfully")
                
            except Exception as e:
                logging.error(f"Error processing {wav_file.name}: {str(e)}")
                results[wav_file.name] = {
                    "wav_path": str(wav_file),
                    "error": str(e)
                }
        
        # 保存结果到JSON文件
        output_file = audio_dir / "decode_results.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        logging.info(f"Results saved to {output_file}")
        print(f"Results saved to {output_file}")
        
        # 打印一些统计信息
        total_files = len(results)
        error_files = sum(1 for v in results.values() if "error" in v)
        success_files = total_files - error_files
        print(f"\nProcessing Summary:")
        print(f"Total files processed: {total_files}")
        print(f"Successfully processed: {success_files}")
        print(f"Failed to process: {error_files}")
        
    except Exception as e:
        logging.error(f"Fatal error: {str(e)}")
        print(f"Fatal error: {str(e)}")

if __name__ == "__main__":
    process_audio_files()
