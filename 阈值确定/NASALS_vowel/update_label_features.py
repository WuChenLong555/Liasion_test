import json
from pathlib import Path
from phonemizer import phonemize
from phonemizer.separator import Separator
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

# 文件夹路径
base_dir = Path(r'D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL_withSilence__withOpenSmile_noFixedWindow')
labels_dir = base_dir / 'labels'
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
processor = Wav2Vec2Processor.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft")
model = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft").to(device)
model.eval()
def update_label_features(alignment_file: Path, label_file: Path, text_dir: Path):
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

    # 获取原始文本和音素
    stem = label_file.stem.replace("_labels", "")
    txt_file = text_dir / f"{stem}.lab"
    text = ""
    phonemes = ""
    if txt_file.exists():
        with open(txt_file, 'r', encoding='utf-8') as f:
            text = f.read().strip()
        phonemes = phonemize(
            text,
            language='en-us',
            backend='espeak',
            separator=Separator(phone='-', word=' '),
            strip=True
        )
    # 更新特征和文本、音素
    updated = False
    for k, v in label_data.items():
        if 'features' in v and k in gap_features:
            if v['features'] != gap_features[k]:
                v['features'] = gap_features[k]
                updated = True
        # 添加额外字段说明标注文本和音素（不覆盖原有字段）
        if text:
            if v.get('label_text', '') != text:
                v['label_text'] = text
                updated = True
            if v.get('label_phonemes', '') != phonemes:
                v['label_phonemes'] = phonemes
                updated = True
    # 新增：添加音频解码音素序列
    wav_file = text_dir / f"{stem}.wav"
    decoded_phonemes = ""
    if wav_file.exists():
        try:
            waveform, sample_rate = torchaudio.load(str(wav_file))
            if sample_rate != 16000:
                waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
                sample_rate = 16000
            inputs = processor(waveform.squeeze().numpy(), sampling_rate=sample_rate, return_tensors="pt", padding=True)
            with torch.inference_mode():
                logits = model(inputs.input_values.to(device)).logits
            logits = logits[0].cpu().numpy()
            predicted_ids = np.argmax(logits, axis=-1)
            tokens = processor.tokenizer.convert_ids_to_tokens(predicted_ids)
            # 去除特殊token
            aligned_phonemes = []
            prev_token = None
            start_time = 0
            # 计算每帧持续时间
            frame_duration = waveform.shape[-1] / logits.shape[0] / sample_rate
            duration = waveform.shape[-1] / sample_rate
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
            decoded_phonemes = " ".join([p[0] for p in aligned_phonemes])
        except Exception as e:
            decoded_phonemes = f"Error: {e}"
    if v.get('audio_decoded_phonemes', '') != decoded_phonemes:
        v['audio_decoded_phonemes'] = decoded_phonemes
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
    text_dir = Path(r'D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\CONSONANT_VOWEL_withSilence_Newfeatures')
    for label_file in labels_dir.glob("*.json"):
        stem = label_file.stem.replace("_labels", "")
        alignment_file = base_dir / f"{stem}_alignment.txt"
        if alignment_file.exists():
            update_label_features(alignment_file, label_file, text_dir)
        else:
            print(f"Alignment file not found for {label_file.name}")
