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
matplotlib.use('Agg')
from phonemizer import phonemize
from phonemizer.separator import Separator
# **1. 设备设置**
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# **2. 加载 Hugging Face 预训练模型**
model_name = "facebook/wav2vec2-lv-60-espeak-cv-ft"
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = Wav2Vec2ForCTC.from_pretrained(model_name).to(device)
model.eval()

# **3. 目标文本及其音素转换**
target_text = "IT'S REALLY A GOOD ONE"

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
phones_str = text_to_phones_wav2vec2(target_text)
target_phones = [p for w in phones_str.split() for p in w.split('-')]
# 新增：将音素转为对应的id
target_phonemes = [processor.tokenizer.convert_tokens_to_ids(p) for p in target_phones]

print("\nTarget text:", target_text)
print("Corresponding phonemes:", " ".join(target_phones))
print("Corresponding phoneme IDs:", target_phonemes)

# **4. 读取和预处理音频**
local_audio_path = r"D:\study\研究生\研究方向\新的文件\数据集\speechocean762-main2.0\WAVE\SPEAKER1029\010290094.wav"
waveform, sample_rate = torchaudio.load(local_audio_path)
        
if sample_rate != 16000:
            waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
            sample_rate = 16000
      
# **5. 获取模型输出并计算平均推理时间**
# num_iterations = 10  # 运行次数
# total_time = 0.0


# start_time = time.time()
inputs = processor(waveform.squeeze().numpy(), sampling_rate=sample_rate, return_tensors="pt", padding=True)
with torch.inference_mode():
    logits = model(inputs.input_values.to(device)).logits
log_probs = torch.nn.functional.log_softmax(logits, dim=-1)

 # 解码
predicted_ids = torch.argmax(logits, dim=-1)
decoded_text = processor.batch_decode(predicted_ids)[0]
# 直接打印每帧最大得分对应的音素
# 跳过pad字符

decoded_phones = [processor.tokenizer.convert_ids_to_tokens(i.item()) for i in predicted_ids[0] if i.item() != 0]
print("每帧最大得分音素序列：", decoded_phones)
print(f"解码结果: {decoded_text}")

# end_time = time.time()
# iteration_time = end_time - start_time
# print(f"推理时间: {iteration_time:.4f}秒")


# start_time = time.time() 
# inputs = processor(waveform.squeeze().numpy(), sampling_rate=sample_rate, return_tensors="pt", padding=True)
# with torch.inference_mode():
#     logits = model(inputs.input_values.to(device)).logits

# # **6. 准备CTC对齐**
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

def find_silence_frames(waveform: torch.Tensor, frame_duration: float, threshold: float = 0.005) -> List[int]:
    """通过音频能量找到静音帧的位置"""
    # 计算每一帧的能量
    frame_length = int(16000 * frame_duration)  # 采样率 * 帧持续时间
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


def process_alignments(token_spans, frame_duration, processor, target_text, phones_str):
    """处理对齐结果，计算正确的时间间隔和音素持续时间"""
    phonemes = []
    words = []
    gaps = []
    
    # 1. 获取每个单词的音素序列（使用phones_str进行单词级别对齐）
    words_text = phones_str.split()
    word_phones = []
    word_phone_lengths = []
    word_phones_split = [w.split('-') for w in phones_str.split()]
    for w_phs in word_phones_split:
        word_phones.append(w_phs)
        word_phone_lengths.append(len(w_phs))
    
    # 2. 先进行单词级别的对齐
    def unflatten(spans, lengths):
        # 断言spans的长度等于lengths所有元素之和，保证后续分组不会越界或缺失
        assert len(spans) == sum(lengths)
        i = 0
        result = []
        for l in lengths:
            result.append(spans[i : i + l])
            i += l
        return result
    
    # 将token_spans按照每个单词的音素数量分组
    word_spans = unflatten(token_spans, word_phone_lengths)
    
    # 获取静音帧（使用音频能量方法）
    silence_frames = find_silence_frames(waveform, frame_duration)
    print("静音帧位置:", silence_frames)
    print("总帧数:", len(aligned_tokens))  # 添加调试信息
    
    # 3. 处理每个单词及其音素
    for word_idx, (word_text, word_span, phones) in enumerate(zip(words_text, word_spans, word_phones)):
        word_phonemes = []
        
        for i, span in enumerate(word_span):
            if span.token == 0:
                continue
                
            token = processor.tokenizer.convert_ids_to_tokens(span.token)
            start_time = span.start * frame_duration
            
            print(f"\n处理音素 '{token}' (start: {span.start}, end: {span.end})")
            
            # 计算音素持续时间
            if i < len(word_span) - 1:
                # 非末尾音素，使用下一个音素的开始时间
                next_span = word_span[i + 1]
                duration = (next_span.start * frame_duration) - start_time
                end_time = start_time + duration  # 更新end_time
            else:
                # 末尾音素，寻找下一个静音段
                silence_found = False
                
                if word_idx < len(words_text) - 1:
                    # 如果不是最后一个单词，获取下一个单词的开始时间
                    next_word_frame = word_spans[word_idx + 1][0].start
                    
                    print(f"检查静音段: 从帧 {span.end} 到帧 {next_word_frame}")
                    
                    # 在当前音素结束和下一个单词开始之间寻找静音段
                    for frame_idx in range(span.end, next_word_frame):
                        if frame_idx in silence_frames:
                            silence_found = True
                            duration = (frame_idx * frame_duration) - start_time
                            end_time = start_time + duration  # 更新end_time
                            print(f"找到静音帧: {frame_idx}")
                            break
                    
                    if not silence_found:
                        print(f"未找到静音段，使用下一个单词开始时间: {next_word_frame}")
                        duration = (next_word_frame * frame_duration) - start_time
                        end_time = start_time + duration  # 更新end_time
                else:
                    # 最后一个单词的最后一个音素
                    max_frames = len(aligned_tokens)
                    print(f"最后一个单词，检查静音段: 从帧 {span.end} 到帧 {max_frames}")
                    
                    for frame_idx in range(span.end, max_frames):
                        if frame_idx in silence_frames:
                            silence_found = True
                            duration = (frame_idx * frame_duration) - start_time
                            end_time = start_time + duration  # 更新end_time
                            print(f"找到静音帧: {frame_idx}")
                            break
                    
                    if not silence_found:
                        print("未找到静音段，使用音频结束时间")
                        end_time = span.end * frame_duration
                        duration = end_time - start_time
            
            phoneme = {
                "token": token,
                "start": start_time,
                "end": end_time,
                "duration": duration,
                "score": span.score
            }
            
            # 验证时间计算的一致性
            time_diff = abs((end_time - start_time) - duration)
            if time_diff > 1e-6:  # 允许小的浮点数误差
                print(f"警告: 时间计算不一致! 差异: {time_diff:.6f}秒")
            
            print(f"音素时间: start={start_time:.3f}s, end={end_time:.3f}s, duration={duration:.3f}s")
            phonemes.append(phoneme)
            word_phonemes.append(phoneme)
        
        # 添加单词信息
        word = {
            "word": word_text,
            "start": word_phonemes[0]["start"],
            "end": word_phonemes[-1]["end"],
            "duration": word_phonemes[-1]["end"] - word_phonemes[0]["start"]
        }
        words.append(word)
        
        # 计算与下一个单词的间隔
        if word_idx < len(words_text) - 1:
            # 当前单词最后一个音素的结束时间（已经考虑了静音）
            current_word_end = word_phonemes[-1]["end"]
            # 下一个单词第一个音素的开始时间
            next_word_start = word_spans[word_idx + 1][0].start * frame_duration
            # 计算间隔
            gap_duration = next_word_start - current_word_end
            gaps.append({
                "word1": word_text,
                "word2": words_text[word_idx + 1],
                "gap": gap_duration
            })
    
    return {"phonemes": phonemes, "words": words, "gaps": gaps}

# 处理对齐结果
alignment_data = process_alignments(token_spans, frame_duration, processor, target_text, phones_str)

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
