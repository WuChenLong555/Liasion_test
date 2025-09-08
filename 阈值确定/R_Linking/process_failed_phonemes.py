import os
from pathlib import Path
from phonemizer import phonemize
from phonemizer.separator import Separator
# import nltk
import torch
import torchaudio
import numpy as np
import matplotlib.pyplot as plt
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import IPython.display as ipd
from transformers import Wav2Vec2FeatureExtractor


# # 若未安装nltk分词器，需先下载
# try:
#     nltk.data.find('tokenizers/punkt')
# except LookupError:
#     nltk.download('punkt')

# 路径配置
FAILED_LIST_PATH = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\R_LINKING\failed_files.txt"
TEXT_DIR = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\speakers\liaison_types\R_LINKING"

# 加载processor

# **1. 设备设置**
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
model.eval()

def processor_phonemize(text):
    encoded = processor.tokenizer(text)
    phone_ids = encoded.input_ids
    phones = processor.tokenizer.convert_ids_to_tokens(phone_ids)
    return " ".join(phones)

def read_failed_filenames(failed_list_path):
    with open(failed_list_path, 'r', encoding='utf-8') as f:
        return [line.strip().replace('.wav', '') for line in f if line.strip()]

def read_text_file(txt_path):
    with open(txt_path, 'r', encoding='utf-8') as f:
        return f.read().strip()

def phonemize_sentence(text, engine='phonemizer'):
    if engine == 'phonemizer':
        return phonemize(
            text,
            language='en-us',
            backend='espeak',
            separator=Separator(phone='-', word=' '),  # 自定义分隔符
            strip=True
        )
    elif engine == 'processor':
        return processor_phonemize(text)
    else:
        raise ValueError("Unknown engine")

def phonemize_by_word(text, engine='phonemizer'):
    # 英文直接用空格分词
    words = text.strip().split()
    phonemes = []
    for word in words:
        phonemes.append(phonemize_sentence(word, engine=engine))
    return ' '.join(phonemes)

def decode_audio_to_phonemes(audio_path):
    # 参考 ForceAlignment_CTC_noText 的解码方式
    waveform, sample_rate = torchaudio.load(audio_path)
    if sample_rate != 16000:
        waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
        sample_rate = 16000
    # # 归一化
    # waveform = waveform - waveform.mean()
    # waveform = waveform / (waveform.std() + 1e-7)
    inputs = processor(waveform.squeeze().numpy(), sampling_rate=sample_rate, return_tensors="pt", padding=True)
    with torch.inference_mode():
        logits = model(inputs.input_values.to(device)).logits  # (1, time_steps, vocab_size)
    logits = logits[0].cpu().numpy()  # (time_steps, vocab_size)
    time_steps = logits.shape[0]
    duration = waveform.shape[1] / sample_rate
    frame_duration = duration / time_steps
    predicted_ids = np.argmax(logits, axis=-1)
    tokens = processor.tokenizer.convert_ids_to_tokens(predicted_ids)
    # 对齐时间戳，忽略重复和pad
    aligned_phonemes = []
    prev_token = None
    start_time = 0
    for i, token in enumerate(tokens):
        current_time = i * frame_duration
        if token != prev_token and token != "[PAD]" and token != processor.tokenizer.pad_token:
            if prev_token is not None:
                aligned_phonemes.append((prev_token, start_time, current_time))
            start_time = current_time
            prev_token = token
    if prev_token is not None:
        aligned_phonemes.append((prev_token, start_time, duration))
    # 返回音素序列字符串
    return " ".join([p[0] for p in aligned_phonemes])

def main():
    failed_files = read_failed_filenames(FAILED_LIST_PATH)
    results = []
    for fname in failed_files:
        txt_path = os.path.join(TEXT_DIR, fname + '.lab')
        wav_path = os.path.join(TEXT_DIR, fname + '.wav')
        if not os.path.exists(txt_path):
            print(f"Text file not found: {txt_path}")
            continue
        text = read_text_file(txt_path)
        print(f"\nProcessing: {fname}")

        # 使用Phonemizer进行音素化
        phonemizer_sentence = phonemize_sentence(text, engine='phonemizer')
        phonemizer_by_word = phonemize_by_word(text, engine='phonemizer')
        print("Phonemizer (sentence):", phonemizer_sentence)
        print("Phonemizer (by word):", phonemizer_by_word)
       
        # 使用Processor进行音素化
        processor_sentence = phonemize_sentence(text, engine='processor')
        processor_by_word = phonemize_by_word(text, engine='processor')
        print("Processor (sentence):", processor_sentence)
        print("Processor (by word):", processor_by_word)

        # 输出模型解码的音素（音频解码）
        if os.path.exists(wav_path):
            try:
                decoded_phonemes = decode_audio_to_phonemes(wav_path)
                print("Model decoded phonemes from audio:", decoded_phonemes)
            except Exception as e:
                decoded_phonemes = f"Error: {e}"
                print("Model decoded phonemes from audio: Error:", e)
        else:
            decoded_phonemes = "Audio file not found"
            print("Audio file not found:", wav_path)

        # 记录结果
        results.append({
            "file": fname,
            "sentence": text,
            "phonemizer_sentence": phonemizer_sentence,
            "phonemizer_by_word": phonemizer_by_word,
            "processor_sentence": processor_sentence,
            "processor_by_word": processor_by_word,
            "model_decoded_phonemes_from_audio": decoded_phonemes
        })

    # 保存到文件
    output_path = os.path.join(os.path.dirname(FAILED_LIST_PATH), "phoneme_results.txt")
    with open(output_path, "w", encoding="utf-8") as f:
        for item in results:
            f.write(f"File: {item['file']}\n")
            f.write(f"Sentence: {item['sentence']}\n")
            f.write(f"Phonemizer (sentence): {item['phonemizer_sentence']}\n")
            f.write(f"Phonemizer (by word): {item['phonemizer_by_word']}\n")
            f.write(f"Processor (sentence): {item['processor_sentence']}\n")
            f.write(f"Processor (by word): {item['processor_by_word']}\n")
            f.write(f"Model decoded phonemes from audio: {item['model_decoded_phonemes_from_audio']}\n")
            f.write("="*40 + "\n")

if __name__ == '__main__':
    main()
