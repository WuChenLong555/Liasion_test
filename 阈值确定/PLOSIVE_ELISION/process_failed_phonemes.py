import os
from pathlib import Path
from phonemizer import phonemize
# import nltk

from transformers import Wav2Vec2Processor

# # 若未安装nltk分词器，需先下载
# try:
#     nltk.data.find('tokenizers/punkt')
# except LookupError:
#     nltk.download('punkt')

# 路径配置
FAILED_LIST_PATH = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\alignments_liaison_types\PLOSIVE_ELISION_with_FormerPhonefeatures\failed_files.txt"
TEXT_DIR = r"D:\study\研究生\研究方向\新的文件\数据集\filtered_prosodylab_corpus 2.0\speakers\liaison_types - 副本\PLOSIVE_ELISION"

# 加载processor
MODEL_NAME = "facebook/wav2vec2-lv-60-espeak-cv-ft"
processor = Wav2Vec2Processor.from_pretrained(MODEL_NAME)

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
            strip=True,
            preserve_punctuation=False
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

def main():
    failed_files = read_failed_filenames(FAILED_LIST_PATH)
    results = []
    for fname in failed_files:
        txt_path = os.path.join(TEXT_DIR, fname + '.lab')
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

        # 记录结果
        results.append({
            "file": fname,
            "sentence": text,
            "phonemizer_sentence": phonemizer_sentence,
            "phonemizer_by_word": phonemizer_by_word,
            "processor_sentence": processor_sentence,
            "processor_by_word": processor_by_word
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
            f.write("="*40 + "\n")

if __name__ == '__main__':
    main()
