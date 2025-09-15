#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
从指定JSON读取语料，使用DTW对 original_phones 与 decoded_text 做对齐，
统计匹配/替换/删除/插入数量，输出包含 original_text、IS_LINKING、wav_path 等字段的结果。
"""

import os
import sys
import json
from typing import Any, Dict, List

# 允许作为独立脚本运行
CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.append(CUR_DIR)

from phone_alignment_dtw_packages_copy import analyze_phone_sequences_dtw, PhoneAlignmentDTW
split_mapping = {
    "aɪə": ["aɪ", "ə"],
    "aɪɚ": ["aɪ", "ɚ"],
    "iə":["i", "ə"],
}

def normalize_is_linking(item: Dict[str, Any]) -> Any:
    if 'IS_LINKING' in item:
        return item['IS_LINKING']
    # if 'is_linking' in item:
    #     return item['is_linking']
    return None


def normalize_phones(phoneme_sequence: List[str], mapping: Dict[str, Any]) -> List[str]:
    """统一规范化：同时支持 1→1 和 1→多 的映射。"""
    standardized: List[str] = []
    for p in phoneme_sequence:
        mapped = mapping.get(p, p)
        if isinstance(mapped, list):
            standardized.extend(mapped)
        else:
            standardized.append(mapped)
    return standardized


def insert_pad_between_phones(phoneme_sequence: List[str], pad_token: str = "PAD") -> List[str]:
    """在每个音素之间（含首尾）插入 pad token，得到形如: PAD a PAD m PAD。"""
    padded: List[str] = [pad_token]
    for p in phoneme_sequence:
        padded.append(p)
        padded.append(pad_token)
    return padded


def run_batch_dtw(input_json_path: str, output_json_path: str) -> None:
    with open(input_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    results: Dict[str, Any] = {}

    for utt_id, item in data.items():
        original_text = item.get('original_text')
        original_phones = item.get('original_phones')
        original_phones = original_phones.replace("-", " ")
        original_phones_list = original_phones.split()
        original_phones_list = normalize_phones(original_phones_list, split_mapping)
        # 在标准序列音素之间插入 PAD
        original_phones_list = insert_pad_between_phones(original_phones_list, pad_token="PAD")
        original_phones_pad = " ".join(original_phones_list)
        decoded_text = item.get('decoded_text')
        # 在解码序列音素之间插入 PAD（不做映射）
        decoded_list = decoded_text.split() if decoded_text else []
        decoded_list = insert_pad_between_phones(decoded_list, pad_token="PAD")
        decoded_text_pad = " ".join(decoded_list)
        wav_path = item.get('wav_path')
        is_linking = normalize_is_linking(item)

        if not original_phones or not decoded_text:
            results[utt_id] = {
                'wav_path': wav_path,
                'original_text': original_text,
                'IS_LINKING': is_linking,
                'error': 'missing original_phones or decoded_text'
            }
            continue

        # 使用已有DTW分析器；不显示可视化
        analyzer: PhoneAlignmentDTW = analyze_phone_sequences_dtw(
            original_phones_pad, decoded_text_pad, method='auto', visualize=False
        )

        if analyzer is None or analyzer.alignment_result is None:
            results[utt_id] = {
                'wav_path': wav_path,
                'original_text': original_text,
                'IS_LINKING': is_linking,
                'error': 'alignment failed'
            }
            continue

        align_res = analyzer.alignment_result
        stats = align_res.get('statistics', {})
        alignments = align_res.get('alignments', [])

        # 明细：替换/删除/插入列表（含位置与音素）
        substitutions: List[Dict[str, Any]] = []
        deletions: List[Dict[str, Any]] = []
        insertions: List[Dict[str, Any]] = []

        for al in alignments:
            t = al.get('type')
            # 过滤掉 PAD 字符，只统计真正的音素变化
            phone1 = al.get('phone1')
            phone2 = al.get('phone2')
            
            if t == 'substitution' and phone1 != 'PAD' and phone2 != 'PAD':
                substitutions.append({
                    'pos1': al.get('pos1'),
                    'pos2': al.get('pos2'),
                    'from': phone1,
                    'to': phone2,
                })
            elif t == 'deletion' and phone1 != 'PAD':
                deletions.append({
                    'pos1': al.get('pos1'),
                    'phone': phone1,
                })
            elif t == 'insertion' and phone2 != 'PAD':
                insertions.append({
                    'pos2': al.get('pos2'),
                    'phone': phone2,
                })

        # 收敛到需要的关键信息
        results[utt_id] = {
            'wav_path': wav_path,
            'original_text': original_text,
            'original_phones': original_phones,
            'decoded_text': decoded_text,
            'IS_LINKING': is_linking,
            'counts': {
                'match': int(stats.get('matched_count', 0)),
                'substitution': int(stats.get('substitution_count', 0)),
                'deletion': int(stats.get('deletion_count', 0)),
                'insertion': int(stats.get('insertion_count', 0)),
            },
            'details': {
                'substitutions': substitutions,
                'deletions': deletions,
                'insertions': insertions,
            },
            'lengths': {
                'standard_phones_len': int(stats.get('total_phones1', 0)),
                'decoded_phones_len': int(stats.get('total_phones2', 0)),
            },
            'accuracy': float(stats.get('alignment_accuracy', 0.0)),
            'cost_per_phone': float(stats.get('cost_per_phone', 0.0)),
        }

    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"✅ 批处理完成，结果已保存到: {output_json_path}")


if __name__ == '__main__':
    # 改为直接在代码中设置路径（不使用命令行参数）
    input_path = r"D:\\Python\\AppData\\PhoneAlignCTC2.0\\DecodeTest\\decode_results_SAME_C_TIMIT_LINKING.json"
    output_path = r"D:\\Python\\AppData\\PhoneAlignCTC2.0\\DTW\\SAME_C_TIMIT_dtw_results.json"

    print(f"input_path: {input_path}")
    print(f"output_path: {output_path}")

    run_batch_dtw(input_path, output_path)


