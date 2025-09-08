from tracemalloc import start
import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import IPython.display as ipd
import torchaudio.functional as F
import subprocess
from typing import List
from collections import Counter
import time
import matplotlib
matplotlib.use('TkAgg')
from phonemizer import phonemize
from phonemizer.separator import Separator
import json
from pathlib import Path
# **1. 设备设置**
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# **2. 加载 Hugging Face 预训练模型**
model_name = "facebook/wav2vec2-lv-60-espeak-cv-ft"
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
model.eval()

# **3. 目标文本及其音素转换**
target_text = "THE DEFENDANTS ALSO WOULD HAVE TO SIGN THE STATEMENT"

def text_to_phones_wav2vec2(text: str) -> List[str]:
    
    phones_str = phonemize(
        text,
        language='en-us',
        backend='espeak',
        separator=Separator(phone='-', word=' '),  # 单词间空格，音素间-
        strip=True
    )
    # 返回音素序列（去除多余空格，按单词分组，每个单词为一个音素列表）
    # 例如 'ˈ-əʊ-n-l-i ð-ə b-əʊ-t-s ɑː-m-d l-aɪ-t-l-i'
    # 返回 ['ˈ', 'əʊ', 'n', 'l', 'i', 'ð', 'ə', ...]
    return phones_str

# 获取目标音素序列
target_text = target_text.lower()
phones_str = text_to_phones_wav2vec2(target_text)
# 'ð-ɛ-ɹ ɪ-z n-oʊ ɹ-uː-m f-ɚ-ɹ-ə p-iː-s-f-əl s-t-ɹ-ʌ-ɡ-əl'
# 将 f-ɚ-ɹ-ə 替换为 f-ɚ-ə
# phones_str = phones_str.replace('f-ɚ-ɹ-ə', 'f-ɚ-ə')

target_phones = [p for w in phones_str.split() for p in w.split('-')]



# 新增：将音素转为对应的id
target_phonemes = [processor.tokenizer.convert_tokens_to_ids(p) for p in target_phones]



print("\nTarget text:", target_text)
print("Corresponding phonemes:", " ".join(target_phones))
print("Corresponding phoneme IDs:", target_phonemes)

# **4. 读取和预处理音频**
local_audio_path = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\speakers\speaker1420\014200087.wav"
waveform, sample_rate = torchaudio.load(local_audio_path)
        
if sample_rate != 16000:
            waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
            sample_rate = 16000
      
# **5. 获取模型输出并计算平均推理时间**
# num_iterations = 10  # 运行次数
# total_time = 0.0


# start_time = time.time()
inputs = processor(waveform.squeeze().numpy(), sampling_rate=sample_rate, return_tensors="pt", padding=True)
# 使用模型进行解码，直接输出解码文本和音素


with torch.inference_mode():
    pred = model(inputs.input_values.to(device))
    pred_ids = torch.argmax(pred.logits, dim=-1)
    # 解码为文本
    decoded_text = processor.batch_decode(pred_ids)[0]
    print("模型解码文本:", decoded_text)

# 输出decode_text中的每个音素对应的置信度和时间
print("\n解码文本中每个音素的置信度和时间：")
# 先将pred_ids转为token序列
pred_tokens = [processor.tokenizer.convert_ids_to_tokens(t.item()) for t in pred_ids[0]]
# 将连续重复的token合并（CTC解码规则），并去除blank
ctc_tokens = []
ctc_indices = []
prev_token = None
for idx, token in enumerate(pred_tokens):
    if token != prev_token and token != processor.tokenizer.convert_ids_to_tokens(0):  # 0为blank
        ctc_tokens.append(token)
        ctc_indices.append(idx)
    prev_token = token

# 计算每帧的时间
duration = waveform.shape[1] / sample_rate
frame_duration = duration / len(pred_tokens)

# 对应每个decode_text中的音素，输出其置信度和时间
for i, (token, idx) in enumerate(zip(ctc_tokens, ctc_indices)):
    confidence = torch.softmax(pred.logits[0, idx], dim=-1)[pred_ids[0, idx]].item()
    time = idx * frame_duration
    print(f"音素: {token}，时间: {time:.3f}s，置信度: {confidence:.3f}")

with torch.inference_mode():
    logits = model(inputs.input_values.to(device)).logits
log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
# end_time = time.time()
# iteration_time = end_time - start_time
# print(f"推理时间: {iteration_time:.4f}秒")


# start_time = time.time() 
# inputs = processor(waveform.squeeze().numpy(), sampling_rate=sample_rate, return_tensors="pt", padding=True)
# with torch.inference_mode():
#     logits = model(inputs.input_values.to(device)).logits

# **6. 准备CTC对齐**
# log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
# end_time = time.time()
emission = log_probs[0].cpu().detach()

# 准备目标序列
targets = torch.tensor(target_phonemes, dtype=torch.int32)
input_lengths = torch.tensor([emission.size(0)], dtype=torch.int32)
target_lengths = torch.tensor([len(target_phonemes)], dtype=torch.int32)

# **7. 执行CTC对齐**
aligned_tokens, scores = F.forced_align(emission.unsqueeze(0), targets.unsqueeze(0), blank=0)
aligned_tokens = aligned_tokens[0]  # 移除batch维度
scores = scores[0].exp()  # 转换回概率

# **8. 打印帧级别对齐结果**
print("\nFrame-level alignments:")
duration = waveform.shape[1] / sample_rate
frame_duration = duration / emission.size(0)

for i, (token_id, score) in enumerate(zip(aligned_tokens, scores)):
    frame_time = i * frame_duration
    token = processor.tokenizer.convert_ids_to_tokens(token_id.item())
    print(f"Frame {i} ({frame_time:.3f}s): {token} (confidence: {score:.3f})")

# **9. 获取音素级别对齐**
token_spans = F.merge_tokens(aligned_tokens, scores)

print("\nPhoneme-level alignments:")
for span in token_spans:
    start_time = span.start * frame_duration
    end_time = span.end * frame_duration
    token = processor.tokenizer.convert_ids_to_tokens(span.token)
    print(f"{token}: {start_time:.3f}s - {end_time:.3f}s (confidence: {span.score:.3f})")


ipd.Audio(waveform.numpy(), rate=sample_rate)

def find_silence_frames(waveform: torch.Tensor, frame_duration: float, threshold: float = 0.01) -> list:
    """通过音频能量找到静音帧的位置"""
    frame_length = int(16000 * frame_duration)
    num_frames = waveform.shape[1] // frame_length
    silence_frames = []
    for i in range(num_frames):
        start = i * frame_length
        end = start + frame_length
        frame = waveform[0, start:end]
        energy = torch.mean(frame.abs())
        if energy < threshold:
            silence_frames.append(i)
    return silence_frames

def process_alignments(token_spans, frame_duration, tokenizer, text, waveform, aligned_tokens, text_to_phones_wav2vec2):
    """处理对齐结果，计算正确的时间间隔和音素持续时间"""
    alignment_data = {
        "phonemes": [],
        "words": [],
        "gaps": []
    }
    words = text.split()
    word_phones = []
    word_phone_lengths = []
    phones_str = text_to_phones_wav2vec2(text)
    word_phones_split = [w.split('-') for w in phones_str.split()]
    if len(words) != len(word_phones_split):
        # 用merge_dict拆分连起来的音素
        merge_dict_path = Path("连读数据集筛选/global_merge_dict.json")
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
        if len(words) != len(word_phones_split):
            raise ValueError(f"Mismatch between number of words and phoneme groups after merge_dict fix. words={len(words)}, phones={len(word_phones_split)}, text: '{text}'")
    for w_phs in word_phones_split:
        word_phones.append(w_phs)
        word_phone_lengths.append(len(w_phs))
    def unflatten(spans, lengths):
        assert len(spans) == sum(lengths)
        i = 0
        result = []
        for l in lengths:
            result.append(spans[i : i + l])
            i += l
        return result
    
  
    
    word_spans = unflatten(token_spans, word_phone_lengths)

    silence_frames = find_silence_frames(waveform, frame_duration)
    for word_idx, (word_text, word_span, phones) in enumerate(zip(words, word_spans, word_phones)):
        word_phonemes = []
        for i, span in enumerate(word_span):
            if span.token == 0:
                continue
            token =processor.tokenizer.convert_ids_to_tokens(span.token)
            start_time = span.start * frame_duration
            if i < len(word_span) - 1:
                next_span = word_span[i + 1]
                duration = (next_span.start * frame_duration) - start_time
                end_time = start_time + duration
            else:
                silence_found = False
                if word_idx < len(words) - 1:
                    next_word_frame = word_spans[word_idx + 1][0].start
                    for frame_idx in range(span.end, next_word_frame):
                        if frame_idx in silence_frames:
                            silence_found = True
                            duration = (frame_idx * frame_duration) - start_time
                            end_time = start_time + duration
                            break
                    if not silence_found:
                        duration = (next_word_frame * frame_duration) - start_time
                        end_time = start_time + duration
                else:
                    max_frames = len(aligned_tokens)
                    for frame_idx in range(span.end + 1, max_frames):
                        if frame_idx in silence_frames:
                            silence_found = True
                            duration = (frame_idx * frame_duration) - start_time
                            end_time = start_time + duration
                            break
                    if not silence_found:
                        duration = (max_frames * frame_duration) - start_time
                        end_time = start_time + duration
            phoneme = {
                "token": token,
                "start": start_time,
                "end": end_time,
                "duration": duration,
                "score": span.score
            }
            alignment_data["phonemes"].append(phoneme)
            word_phonemes.append(phoneme)
        word_start = word_phonemes[0]["start"]
        word_end = word_phonemes[-1]["end"]
        word_info = {
            "word": word_text,
            "start": word_start,
            "end": word_end,
            "duration": word_end - word_start,
            "phonemes": word_phonemes
        }
        alignment_data["words"].append(word_info)
        if word_idx < len(words) - 1:
            current_word_end = word_phonemes[-1]["end"]
            next_word_start = word_spans[word_idx + 1][0].start * frame_duration
            gap = next_word_start - word_spans[word_idx][-1].end * frame_duration
            last_phoneme_duration = word_phonemes[-1]["duration"]
            next_word_first_phoneme = word_spans[word_idx + 1][0]
            next_phoneme_duration = (next_word_first_phoneme.end - next_word_first_phoneme.start) * frame_duration
            gap_info = {
                "word1": word_text,
                "word2": words[word_idx + 1],
                "gap": gap
            }
            alignment_data["gaps"].append(gap_info)
    return alignment_data

# 处理对齐结果
alignment_data = process_alignments(token_spans, frame_duration, processor, target_text, waveform, aligned_tokens, text_to_phones_wav2vec2)

# 打印结果
print("\nPhoneme alignments:")
for phoneme in alignment_data["phonemes"]:
    print(f"Token: {phoneme['token']}, Start: {phoneme['start']:.3f}s, End: {phoneme['end']:.3f}s, "
          f"Duration: {phoneme['duration']:.3f}s, Score: {phoneme['score']:.3f}")

print("\nWord timings:")
for word in alignment_data["words"]:
    print(f"Word '{word['word']}': {word['start']:.3f}s - {word['end']:.3f}s "
          f"(duration: {word['duration']:.3f}s)")

print("\nGaps between words:")
for gap in alignment_data["gaps"]:
    print(f"Gap between '{gap['word1']}' and '{gap['word2']}': {gap['gap']:.3f}s")

def plot_alignments(waveform, token_spans, emission, sample_rate, alignment_data):
    """可视化对齐结果"""
    # 设置全局字体
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建字体对象
    from matplotlib.font_manager import FontProperties
    ipa_font = FontProperties(fname='DejaVuSans.ttf')
    chinese_font = FontProperties(family='Microsoft YaHei')
    
    # 创建图形和子图，调整图形大小和子图间距
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))  # 缩小整体大小
    plt.subplots_adjust(hspace=0.4)  # 增加子图之间的间距
    
    # 1. 绘制频谱图和音素对齐
    Pxx, freqs, bins, im = axes[0].specgram(
        waveform[0].numpy(), 
        Fs=sample_rate,
        NFFT=2048,
        noverlap=1024,
        cmap='viridis'
    )
    axes[0].set_title("音素级别对齐", fontproperties=chinese_font, pad=10)  # 增加标题和图之间的距离
    axes[0].set_xlabel("时间 (秒)", fontproperties=chinese_font)
    axes[0].set_ylabel("频率 (Hz)", fontproperties=chinese_font)
    
    # 添加音素标注
    max_freq = freqs[-1]
    for phoneme in alignment_data["phonemes"]:
        axes[0].axvline(phoneme["start"], color='r', alpha=0.2)
        axes[0].text(
            (phoneme["start"] + phoneme["end"])/2, 
            max_freq * 0.9,
            phoneme["token"],
            horizontalalignment='center',
            verticalalignment='top',
            rotation=45,
            fontproperties=ipa_font
        )
        axes[0].text(
            (phoneme["start"] + phoneme["end"])/2,
            max_freq * 0.7,
            f'{phoneme["duration"]:.3f}s',
            horizontalalignment='center',
            verticalalignment='top',
            color='red',
            fontsize=8,
            fontproperties=chinese_font
        )
    
    # 2. 绘制波形图和词级别对齐
    duration = len(waveform[0]) / sample_rate
    times = np.linspace(0, duration, len(waveform[0]))
    axes[1].plot(times, waveform[0].numpy(), color='b', alpha=0.6)
    axes[1].set_title("词级别对齐", fontproperties=chinese_font, pad=10)  # 增加标题和图之间的距离
    axes[1].set_xlabel("时间 (秒)", fontproperties=chinese_font)
    axes[1].set_ylabel("振幅", fontproperties=chinese_font)
    
    # 添加词级别标注
    ymin, ymax = axes[1].get_ylim()
    yrange = ymax - ymin
    axes[1].set_ylim(ymin - yrange * 0.2, ymax + yrange * 0.2)  # 扩大y轴范围，为标注留出空间
    
    for word in alignment_data["words"]:
        axes[1].axvline(word["start"], color='g', linestyle='--', alpha=0.5)
        axes[1].axvline(word["end"], color='g', linestyle='--', alpha=0.5)
        axes[1].axvspan(word["start"], word["end"], color='g', alpha=0.1)
        axes[1].text(
            (word["start"] + word["end"])/2,
            ymax + yrange * 0.1,  # 调整标签位置
            f'{word["word"]}\n{word["duration"]:.3f}s',
            horizontalalignment='center',
            verticalalignment='bottom',
            fontproperties=ipa_font
        )
    
    # 添加间隔标注
    for gap in alignment_data["gaps"]:
        word1 = next(w for w in alignment_data["words"] if w["word"] == gap["word1"])
        word2 = next(w for w in alignment_data["words"] if w["word"] == gap["word2"])
        
        mid_point = (word1["end"] + word2["start"]) / 2
        axes[1].text(
            mid_point,
            ymin - yrange * 0.1,  # 调整标签位置
            f'间隔: {gap["gap"]:.3f}s',
            horizontalalignment='center',
            verticalalignment='top',
            color='r',
            fontproperties=chinese_font
        )
        axes[1].axvspan(word1["end"], word2["start"], color='r', alpha=0.1)
    
    # 设置所有子图的x轴范围
    for ax in axes:
        ax.set_xlim(0, duration)
    
    # 调整布局
    plt.tight_layout()
    plt.show()

# 在主代码最后添加：
plot_alignments(waveform, token_spans, emission, sample_rate, alignment_data)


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
        merge_dict_path = Path("连读数据集筛选/global_merge_dict.json")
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
            raise ValueError(f"Mismatch between number of words and phoneme groups after merge_dict fix. words={len(words)}, phones={len(word_phones_split)}, text: '{text}'")
    for w_phs in word_phones_split:
        word_phones.append(w_phs)
        word_phone_lengths.append(len(w_phs))
    word_spans = unflatten(token_spans, word_phone_lengths)
   
    return word_spans


def apply_assimilation_rules(word_spans):
    """应用同化规则转换音素序列，使用word_spans进行定位"""
    assimilation_positions = []  # 记录同化发生的位置
    converted_spans = []
    
    for i in range(len(word_spans) - 1):
        current_word_spans = word_spans[i]
        next_word_spans = word_spans[i + 1]
        
        if current_word_spans and next_word_spans:
            # 获取当前单词最后一个音素和下一个单词第一个音素
            last_span = current_word_spans[-1]
            first_span = next_word_spans[0]
            # 获取当前单词倒数第二个音素（如果存在）
            penult_span = None
            if len(current_word_spans) >= 2:
                penult_span = current_word_spans[-2]
            start_idx = penult_span.end  if penult_span else int(last_span.start)
            # 获取下一个单词的第二个音素（如果存在）
            second_span = None
            if len(next_word_spans) >= 2:
                second_span = next_word_spans[1]
            end_idx = second_span.start if second_span else first_span.end
            # 获取音素标识
            last_phoneme = processor.tokenizer.convert_ids_to_tokens(last_span.token)
            first_phoneme = processor.tokenizer.convert_ids_to_tokens(first_span.token)
            
            # 应用同化规则
            assimilated = False
            assimilated_phoneme = None
            
            if last_phoneme == 's' and first_phoneme == 'j':
                assimilated_phoneme = 'ʃ'
                assimilated = True
            elif last_phoneme == 'z' and first_phoneme == 'j':
                assimilated_phoneme = 'ʒ'
                assimilated = True
            elif last_phoneme == 't' and first_phoneme == 'j':
                assimilated_phoneme = 'tʃ'
                assimilated = True
            elif last_phoneme == 'd' and first_phoneme == 'j':
                assimilated_phoneme = 'dʒ'
                assimilated = True
                
            if assimilated:
                # 记录同化位置和相关信息
                assimilation_positions.append({
                    'word_index': i,
                    'phoneme_position': len(current_word_spans) - 1,
                    'original': [last_phoneme, first_phoneme],
                    'assimilated': assimilated_phoneme,
                    'span': {
                        'start': int(start_idx),
                        'end': int(end_idx)
                    }
                })
    
    return assimilation_positions

def analyze_assimilation_probabilities(emission, word_spans, assimilation_positions, processor):
    """分析同化位置的音素概率"""
    assimilation_probs = []
    
    # 获取所有音素的ID映射
    dj_id = processor.tokenizer.convert_tokens_to_ids('dʒ')
    tj_id = processor.tokenizer.convert_tokens_to_ids('tʃ')
    zj_id = processor.tokenizer.convert_tokens_to_ids('ʒ')
    sj_id = processor.tokenizer.convert_tokens_to_ids('ʃ')
    d_id = processor.tokenizer.convert_tokens_to_ids('d')
    t_id = processor.tokenizer.convert_tokens_to_ids('t')
    s_id = processor.tokenizer.convert_tokens_to_ids('s')
    z_id = processor.tokenizer.convert_tokens_to_ids('z')
    j_id = processor.tokenizer.convert_tokens_to_ids('j')
    
    for pos in assimilation_positions:
        # 直接使用记录的span信息
        start_idx = pos['span']['start']
        end_idx = pos['span']['end']
        
        # 计算这个范围内的概率
        probs = []
        for i in range(start_idx, end_idx):
            if i < len(emission):
                frame_probs = torch.softmax(emission[i], dim=-1)
                # 获取相关音素的概率
                prob_dict = {
                    'frame_idx': i,
                    'dʒ': frame_probs[dj_id].item(),
                    'tʃ': frame_probs[tj_id].item(),
                    'ʒ': frame_probs[zj_id].item(),
                    'ʃ': frame_probs[sj_id].item(),
                    'd': frame_probs[d_id].item(),
                    't': frame_probs[t_id].item(),
                    's': frame_probs[s_id].item(),
                    'z': frame_probs[z_id].item(),
                    'j': frame_probs[j_id].item()
                }
                probs.append(prob_dict)
        
        assimilation_probs.append({
            'position': pos,
            'probabilities': probs,
            'start_frame': start_idx,
            'end_frame': end_idx
        })
    
    return assimilation_probs

# 在主代码中添加分析部分
print("\n应用同化规则前的音素序列:", phones_str)
# 在获取token_spans后，先转换为word_spans
word_spans = token_spans_to_word_spans(token_spans, target_text, phones_str)

# 应用同化规则
assimilation_positions = apply_assimilation_rules(word_spans)

# 分析概率
assimilation_probs = analyze_assimilation_probabilities(emission, word_spans, assimilation_positions, processor)

# 输出同化分析结果
print("\n同化位置的概率分析:")
for prob in assimilation_probs:
    print(f"\n位置: 第{prob['position']['word_index']+1}个单词的第{prob['position']['phoneme_position']+1}个音素")
    print(f"原始音素: {prob['position']['original'][0]}+{prob['position']['original'][1]} -> {prob['position']['assimilated']}")
    print(f"帧范围: {prob['start_frame']} - {prob['end_frame']}")
    print("帧级别概率:")
    for frame_prob in prob['probabilities']:
        print(f"帧 {frame_prob['frame_idx']}:")
        # 根据原始音素类型显示相关概率
        original_phoneme = prob['position']['original'][0]
        if original_phoneme == 'd':
            print(f"  dʒ: {frame_prob['dʒ']:.3f}")
            print(f"  d: {frame_prob['d']:.3f}")
            print(f"  j: {frame_prob['j']:.3f}")
        elif original_phoneme == 't':
            print(f"  tʃ: {frame_prob['tʃ']:.3f}")
            print(f"  t: {frame_prob['t']:.3f}")
            print(f"  j: {frame_prob['j']:.3f}")
        elif original_phoneme == 's':
            print(f"  ʃ: {frame_prob['ʃ']:.3f}")
            print(f"  s: {frame_prob['s']:.3f}")
            print(f"  j: {frame_prob['j']:.3f}")
        elif original_phoneme == 'z':
            print(f"  ʒ: {frame_prob['ʒ']:.3f}")
            print(f"  z: {frame_prob['z']:.3f}")
            print(f"  j: {frame_prob['j']:.3f}")
