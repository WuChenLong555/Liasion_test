from Cython import nonecheck
from sympy import false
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
import torchaudio.functional as F
from typing import List
import time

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

def unflatten(spans, lengths):
        assert len(spans) == sum(lengths)
        i = 0
        result = []
        for l in lengths:
            result.append(spans[i : i + l])
            i += l
        return result
def token_spans_to_word_spans(token_spans, text ,phones_str):
    """将token_spans转换为word_spans"""
    words = text.split()
    word_spans = []
    word_phones = []
    word_phone_lengths = []
    word_phones_split = [w.split('-') for w in phones_str.split()]
    if len(words) != len(word_phones_split):
        # 用merge_dict拆分连起来的音素
        merge_dict_path = Path("连读数据集筛选").joinpath("global_merge_dict.json")
        if not merge_dict_path.exists():
            raise ValueError(f"Mismatch between number of words and phoneme groups, and no merge dict found. {merge_dict_path} 不存在")
        with open(merge_dict_path, "r", encoding="utf-8") as f:
            merge_dict = json.load(f)
        upper_words = [w.upper() for w in words]
        i = 0
        j = 0
        new_word_phones_split = []
        while i < len(upper_words):
            if i < len(upper_words) - 1:
                pair = f"{upper_words[i]} {upper_words[i+1]}"
                if pair in merge_dict:
                    seg = merge_dict[pair].get("phoneme_seg")
                    if pair == "WOULD HAVE" and upper_words[i+2] == "TO":
                        pair = "WOULD HAVE TO"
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
            raise ValueError(f"Mismatch between number of words and phoneme groups after merge_dict fix. words={len(words)}, phones={len(word_phones_split)}, text: '{text}'")
    for w_phs in word_phones_split:
        word_phones.append(w_phs)
        word_phone_lengths.append(len(w_phs))
    word_spans = unflatten(token_spans, word_phone_lengths)
    return word_spans 

def find_possible_liaisons(word_spans: list,text: str) -> list:
    """查找可能的连读音素对"""
    words = text.split()
    possible_liaisons = []
    # 遍历相邻单词对
    for i in range(len(word_spans) - 1):
        word1, word2 = words[i], words[i + 1]
        phones1, phones2 = word_spans[i][-1], word_spans[i + 1][0]

        if not phones1 or not phones2:
            continue

        # 获取第一个单词的最后一个音素和第二个单词的第一个音素
        last_phoneme = phones1["token"]
        first_phoneme = phones2["token"]
        last_phoneme_prob = phones1["score"]
        gap = phones2["start"] - phones1["end"]

        # 使用LiaisonRules检查是否可能连读
        liaison_type = LiaisonRules.check_liaison(
            last_phoneme,
            first_phoneme,
            word2=word2,
            position='middle'
        )

        if liaison_type == 'SAME_CONSONANT':
            possible_liaisons.append({
                "word1": word1,
                "word2": word2,
                "phoneme1": last_phoneme,
                "phoneme2": first_phoneme,
                "liaison_type": liaison_type,
                "last_phoneme_prob": last_phoneme_prob,
                "gap": gap,
                "is_linking": False
            })

    return possible_liaisons

def process_alignments(token_spans, frame_duration, processor):
    """处理对齐结果，只保留音素的时间和置信度信息"""
    alignment_data = []
    
    for span in token_spans:
        if span.token == 0:  # 跳过空白token
            continue
            
        token = processor.tokenizer.convert_ids_to_tokens(span.token)
        start_time = span.start * frame_duration
        end_time = span.end * frame_duration
        
        phoneme = {
            "token": token, "start": float(start_time),"end": float(end_time),"score": float(span.score)
        }
        alignment_data.append(phoneme)

    return alignment_data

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
        
        # 设置音频文件夹路径——
        audio_dir = Path(r"D:\study\研究生\研究方向\新的文件\数据集\TIMIT 方言录音数据集\data\lisa\data\timit\raw\liaison_results\train\SAME_CONSONANT")
        
        # 存储结果的字典
        results = {}
        
        # 遍历所有音频文件（同时处理WAV和wav）
        wav_files = list(audio_dir.glob("*.WAV")) + list(audio_dir.glob("*.wav"))
        logging.info(f"Found {len(wav_files)} audio files")
        
        for wav_file in wav_files:
            try:
                # 根据音频文件后缀确定对应的文本文件
                if wav_file.suffix == '.WAV':
                    txt_file = wav_file.parent / f"{wav_file.stem.replace('_', '')}.TXT"
                else:  # .wav
                    txt_file = wav_file.parent / f"{wav_file.stem}.lab"
                
                logging.info(f"\nProcessing file: {wav_file}")
                logging.info(f"Looking for text file: {txt_file}")
                
                # 读取音频
                waveform, sample_rate = torchaudio.load(str(wav_file))
                if sample_rate != 16000:
                    waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                logging.info(f"Audio loaded successfully. Sample rate: {sample_rate}, Waveform shape: {waveform.shape}")
                
                # 准备输入
                inputs = processor(waveform.squeeze().numpy(), sampling_rate=16000, return_tensors="pt", padding=True)
                input_values = inputs.input_values.to(device)
                
                # 获取模型输出
                with torch.no_grad():
                    logits = model(input_values).logits
                    
                # 解码
                predicted_ids = torch.argmax(logits, dim=-1)
                decoded_text = processor.batch_decode(predicted_ids)[0]
                logging.info(f"Decoded text: {decoded_text}")
                
                # 读取原始文本（如果存在）
                original_text = ""
                original_phones = ""
                if txt_file.exists():
                    logging.info(f"Found text file: {txt_file}")
                     # 读取文本文件
                    with open(txt_file, "r", encoding="utf-8") as f:
                        lines = f.readlines()
                        line = lines[0].strip()
                        parts = line.split()
                        if len(parts) > 2 and parts[0].isdigit() and parts[1].isdigit():
                            original_text = ' '.join(parts[2:])
                        else:
                            original_text = line
                        
                        logging.info(f"Processed text content: {original_text}")
                        
                        if original_text:
                            original_phones = text_to_phones_wav2vec2(original_text)
                            logging.info(f"Converted to phones: {original_phones}")
                else:
                    logging.warning(f"Text file not found: {txt_file}")

                # 执行强制对齐
                alignment_data = None
                if original_text and original_phones:
                    logging.info("Starting forced alignment")
                    # 准备目标音素序列
                    target_phones = [p for w in original_phones.split() for p in w.split('-')]
                    target_phonemes = [processor.tokenizer.convert_tokens_to_ids(p) for p in target_phones]
                    logging.info(f"Target phones: {target_phones}")
                    logging.info(f"Target phoneme IDs: {target_phonemes}")
                    
                    targets = torch.tensor(target_phonemes, dtype=torch.int32)
                    
                    # 获取log probabilities
                    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
                    emission = log_probs[0].cpu().detach()

                    # 输出每一帧的token、概率和时间，跳过pad
                    frame_tokens = []
                    emission_np = emission.numpy()
                    num_frames = emission_np.shape[0]
                    duration = waveform.shape[1] / sample_rate
                    frame_duration = duration / num_frames
                    pad_token_id = 0
                    for frame_idx, frame_probs in enumerate(emission_np):
                        token_id = int(np.argmax(frame_probs))
                        if pad_token_id is not None and token_id == pad_token_id:
                            continue
                        token = processor.tokenizer.convert_ids_to_tokens(token_id)
                        prob = float(np.exp(frame_probs[token_id]))
                        time = frame_idx * frame_duration
                        frame_tokens.append({
                            "frame_idx": frame_idx,
                            "token": token,
                            "token_id": token_id,
                            "prob": prob,
                            "time": time
                        })
                    
                    
                    try:
                        # 执行CTC对齐
                        aligned_tokens, scores = F.forced_align(emission.unsqueeze(0), targets.unsqueeze(0), blank=0)
                        aligned_tokens = aligned_tokens[0]
                        scores = scores[0].exp()
                        
                        # 获取音素级别对齐
                        token_spans = F.merge_tokens(aligned_tokens, scores)
                        
                        # 计算帧持续时间
                        duration = waveform.shape[1] / sample_rate
                        frame_duration = duration / emission.size(0)
                        
                        # 处理对齐结果
                        alignment_data = process_alignments(token_spans, frame_duration, processor)
                        logging.info("Forced alignment completed successfully")
                    except Exception as align_error:
                        logging.error(f"Alignment error: {str(align_error)}")
                        alignment_data = None
                else:
                    logging.warning("Skipping forced alignment - missing text or phones")
                
                # 存储结果
                results[wav_file.name] = {
                    "wav_path": str(wav_file),
                    "original_text": original_text,
                    "original_phones": original_phones,
                    "decoded_text": decoded_text,
                    "possible_liaisons": find_possible_liaisons(token_spans_to_word_spans(alignment_data, original_text, original_phones),original_text) if alignment_data else [],
                    "alignment_data": alignment_data,
                    "frame_tokens": frame_tokens,
                    # "IS_LINKING": None
                }
                
                logging.info(f"Processed {wav_file.name} successfully")
                
            except Exception as e:
                logging.error(f"Error processing {wav_file.name}: {str(e)}")
                results[wav_file.name] = {
                    "wav_path": str(wav_file),
                    "error": str(e)
                }
        
        # 保存结果到JSON文件（在代码文件同级目录）
        output_file = Path(__file__).parent / "decode_results_SAME_C_TIMIT_LINKING.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        # 保存结果到Markdown文件，便于查阅
        md_file = Path(__file__).parent / "decode_results_SAME_C_TIMIT_LINKING.md"
        with open(md_file, "w", encoding="utf-8") as f:
            for fname, info in results.items():
                f.write(f"## {fname}\n\n")
                if "error" in info:
                    f.write(f"**错误**: {info['error']}\n\n")
                    continue
                f.write(f"- **音频路径**: {info['wav_path']}\n")
                f.write(f"- **原始文本**: {info['original_text']}\n")
                f.write(f"- **解码文本**: {info['decoded_text']}\n")
                f.write(f"- **原始音素**: {info['original_phones']}\n")
                # 增加possible_liaisons展示
                f.write(f"- **possible_liaisons**: ")
                if info.get('possible_liaisons'):
                    f.write("\n")
                    for lia in info['possible_liaisons']:
                        f.write(f"  - word1: {lia.get('word1')}, word2: {lia.get('word2')}, phoneme1: {lia.get('phoneme1')}, phoneme2: {lia.get('phoneme2')}, type: {lia.get('liaison_type')}, prob: {lia.get('last_phoneme_prob'):.4f}, gap: {lia.get('gap')}, is_linking: {lia.get('is_linking')}\n")
                else:
                    f.write("无\n")
                f.write("\n### 每一帧token概率和时间:\n")
                f.write("| frame_idx | token | prob | time | id |\n")
                f.write("|-----------|-------|------|------|----|\n")
                for item in info.get('frame_tokens', []):
                    f.write(f"| {item['frame_idx']} | {item['token']} | {item['prob']:.4f} | {item['time']:.4f} | {item['token_id']} |\n")
                f.write("\n---\n\n")
        
        logging.info(f"Results saved to {output_file}")
        print(f"Results saved to {output_file}")
        
        # 打印统计信息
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
    # 配置更详细的日志记录
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('decode_test.log', encoding='utf-8'),
            logging.StreamHandler()  # 同时输出到控制台
        ]
    )
    process_audio_files()
