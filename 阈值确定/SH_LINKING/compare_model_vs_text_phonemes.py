import os
import json
from pathlib import Path
import torchaudio
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC

# 配置路径
base_dir = Path(r'D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\PLOSIVE_ELISION_with_FormerPhonefeatures')
labels_dir = base_dir / 'labels-副本'

# 加载模型和处理器
model_name = "facebook/wav2vec2-lv-60-espeak-cv-ft"
processor = Wav2Vec2Processor.from_pretrained(model_name)
model = Wav2Vec2ForCTC.from_pretrained(model_name)
model.eval()

def decode_audio_to_phonemes(waveform, sample_rate):
    """直接用模型解码音频得到音素序列"""
    inputs = processor(waveform.squeeze().numpy(), sampling_rate=sample_rate, return_tensors="pt", padding=True)
    with torch.no_grad():
        logits = model(inputs.input_values).logits
    pred_ids = logits.argmax(dim=-1)[0].cpu().numpy().tolist()
    pred_phones = processor.tokenizer.convert_ids_to_tokens(pred_ids)
    # 去除重复和blank
    result = []
    prev = None
    for p in pred_phones:
        if p != prev and p != processor.tokenizer.pad_token and p != processor.tokenizer.eos_token and p != "<pad>":
            result.append(p)
        prev = p
    return result

def text_to_phones(text):
    """用processor将文本转为音素序列"""
    encoded = processor.tokenizer(text)
    phone_ids = encoded.input_ids
    phones = processor.tokenizer.convert_ids_to_tokens(phone_ids)
    return phones

def compare_phoneme_sequences(seq1, seq2):
    """简单对比两个音素序列，返回相同和不同的部分"""
    min_len = min(len(seq1), len(seq2))
    same = [i for i in range(min_len) if seq1[i] == seq2[i]]
    diff = [i for i in range(min_len) if seq1[i] != seq2[i]]
    return same, diff

if __name__ == "__main__":
    import torch

    results = []
    for label_file in labels_dir.glob("*.json"):
        stem = label_file.stem.replace("_labels", "")
        wav_file = base_dir / f"{stem}.wav"
        lab_file = base_dir / f"{stem}.lab"
        if not wav_file.exists() or not lab_file.exists():
            print(f"缺少音频或文本: {stem}")
            continue
        # 读取文本
        with open(lab_file, "r", encoding="utf-8") as f:
            text = f.read().strip()
        # 读取音频
        waveform, sample_rate = torchaudio.load(str(wav_file))
        if sample_rate != 16000:
            waveform = torchaudio.transforms.Resample(orig_freq=sample_rate, new_freq=16000)(waveform)
            sample_rate = 16000
        # 模型解码音素
        model_phones = decode_audio_to_phonemes(waveform, sample_rate)
        # 文本转音素
        text_phones = text_to_phones(text)
        # 对比
        same, diff = compare_phoneme_sequences(model_phones, text_phones)
        print(f"\n文件: {stem}")
        print("文本:", text)
        print("模型音素:", " ".join(model_phones))
        print("文本音素:", " ".join(text_phones))
        print(f"前{min(len(model_phones), len(text_phones))}个音素中, 相同: {len(same)}, 不同: {len(diff)}")
        # 读取label文件，获取is_liaison和full_info
        with open(label_file, "r", encoding="utf-8") as f_label:
            label_json = json.load(f_label)
        # 只取第一个key（通常只有一个句子）
        first_key = next(iter(label_json))
        is_liaison = label_json[first_key].get("is_liaison", None)
        full_info = label_json[first_key].get("full_info", "")
        results.append({          
            "file": stem,
            "text": text,
            "is_liaison": is_liaison,
            "full_info": full_info,
            "model_phones": model_phones,
            "text_phones": text_phones,
            "same_count": len(same),
            "diff_count": len(diff)
        })
    # 可选：保存对比结果
    save_dir = Path(__file__).parent  # 当前脚本所在目录
    with open(save_dir / "phoneme_compare_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
