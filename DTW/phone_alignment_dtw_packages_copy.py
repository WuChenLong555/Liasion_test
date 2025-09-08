#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基于DTW的音素序列对齐分析器
使用现有Python包实现，包含详细对齐分析、可视化和错误处理功能
"""

import numpy as np
import json
from typing import List, Tuple, Dict, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import warnings
import os
    
# 尝试导入DTW相关包
try:
    from fastdtw import fastdtw
    from scipy.spatial.distance import euclidean
    FASTDTW_AVAILABLE = True
    print("✅ fastdtw包可用")
except ImportError:
    FASTDTW_AVAILABLE = False
    print("⚠️  fastdtw包未安装，将使用scipy的DTW实现")

try:
    from scipy.spatial.distance import cdist
    from scipy.optimize import linear_sum_assignment
    SCIPY_AVAILABLE = True
    print("✅ scipy包可用")
except ImportError:
    SCIPY_AVAILABLE = False
    print("❌ scipy包未安装，请安装: pip install scipy")

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    PLOT_AVAILABLE = True
    print("✅ matplotlib和seaborn包可用")
except ImportError:
    PLOT_AVAILABLE = False
    print("⚠️  matplotlib或seaborn包未安装，将跳过可视化功能")

class PhoneAlignmentDTW:
    """
    基于DTW的音素序列对齐分析器
    """
    
    def __init__(self):
        self.alignment_result = None
        self.phones1 = None
        self.phones2 = None
        
    def phone_similarity_matrix(self, phones1: List[str], phones2: List[str]) -> np.ndarray:
        """
        创建音素相似度矩阵
        
        Args:
            phones1: 第一个音素序列
            phones2: 第二个音素序列
            
        Returns:
            相似度矩阵
        """
        n, m = len(phones1), len(phones2)
        similarity_matrix = np.zeros((n, m))
        
        for i, phone1 in enumerate(phones1):
            for j, phone2 in enumerate(phones2):
                if phone1 == phone2:
                    similarity_matrix[i, j] = 1.0
                else:
                    similarity_matrix[i, j] = self._calculate_phone_similarity(phone1, phone2)
        
        return similarity_matrix
    
    def _calculate_phone_similarity(self, phone1: str, phone2: str) -> float:
        """
        计算两个音素的相似度
        
        Args:
            phone1: 第一个音素
            phone2: 第二个音素
            
        Returns:
            相似度分数 (0-1)
        """
        if phone1 == phone2:
            return 1.0
        
        # 音素分类特征
        vowels = {'i', 'ɪ', 'e', 'ɛ', 'æ', 'ɑ', 'ɒ', 'ɔ', 'o', 'ʊ', 'u', 'ɜ', 'ɚ', 'ʌ', 'ə', 'aɪ', 'aʊ', 'ɔɪ'}
        consonants = {'p', 'b', 't', 'd', 'k', 'ɡ', 'f', 'v', 'θ', 'ð', 's', 'z', 'ʃ', 'ʒ', 'h', 'm', 'n', 'ŋ', 'l', 'r', 'w', 'j'}
        
        # 判断音素类型
        is_vowel1 = any(v in phone1 for v in vowels)
        is_vowel2 = any(v in phone2 for v in vowels)
        is_consonant1 = any(c in phone1 for c in consonants)
        is_consonant2 = any(c in phone2 for c in consonants)
        
        # 计算相似度
        if is_vowel1 and is_vowel2:
            return 0.4  # 都是元音
        elif is_consonant1 and is_consonant2:
            return 0.3  # 都是辅音
        elif (is_vowel1 and is_consonant2) or (is_consonant1 and is_vowel2):
            return 0.0  # 元音vs辅音
        else:
            return 0.1  # 其他情况
    
    def align_with_fastdtw(self, phones1: List[str], phones2: List[str]) -> Dict:
        """
        使用fastdtw包进行DTW对齐
        
        Args:
            phones1: 第一个音素序列
            phones2: 第二个音素序列
            
        Returns:
            对齐结果字典
        """
        if not FASTDTW_AVAILABLE:
            raise ImportError("fastdtw包未安装，请安装: pip install fastdtw")
        
        # 使用 one-hot 对音素编码。词表来自两序列的并集，保证维度一致。
        all_phones = sorted(set(phones1) | set(phones2))
        stoi = {p: i for i, p in enumerate(all_phones)}
        V = len(stoi)

        def phone_to_vector(phone: str) -> np.ndarray:
            vec = np.zeros(V, dtype=np.float32)
            if phone in stoi:
                vec[stoi[phone]] = 1.0
            return vec

        # 转换为向量
        vectors1 = [phone_to_vector(p) for p in phones1]
        vectors2 = [phone_to_vector(p) for p in phones2]
        
        # 使用fastdtw进行对齐
        distance, path = fastdtw(vectors1, vectors2, dist=euclidean)
        
        return self._process_dtw_path(path, phones1, phones2, distance)
    
    def align_with_scipy(self, phones1: List[str], phones2: List[str]) -> Dict:
        """
        使用scipy进行对齐（如果没有fastdtw）
        
        Args:
            phones1: 第一个音素序列
            phones2: 第二个音素序列
            
        Returns:
            对齐结果字典
        """
        if not SCIPY_AVAILABLE:
            raise ImportError("scipy包未安装，请安装: pip install scipy")
        
        # 使用匈牙利算法进行最优匹配
        similarity_matrix = self.phone_similarity_matrix(phones1, phones2)
        cost_matrix = 1 - similarity_matrix  # 转换为成本矩阵
        
        # 使用匈牙利算法找到最优匹配
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        
        # 构建对齐路径
        path = [(row_ind[i], col_ind[i]) for i in range(len(row_ind))]
        path.sort(key=lambda x: x[0])  # 按第一个序列排序
        
        total_cost = cost_matrix[row_ind, col_ind].sum()
        
        return self._process_dtw_path(path, phones1, phones2, total_cost)
    
    def _process_dtw_path(self, path: List[Tuple[int, int]], phones1: List[str], phones2: List[str], total_cost: float) -> Dict:
        """
        处理DTW路径，生成详细的对齐结果
        
        Args:
            path: DTW对齐路径
            phones1: 第一个音素序列
            phones2: 第二个音素序列
            total_cost: 总对齐成本
            
        Returns:
            详细的对齐结果字典
        """
        result = {
            'total_cost': total_cost,
            'alignment_path': path,
            'alignments': [],
            'matches': [],
            'substitutions': [],
            'deletions': [],
            'insertions': [],
            'statistics': {}
        }
        
        # 将路径展开为单位步，以便准确识别插入/删除/对齐
        if not path:
            self.alignment_result = result
            self.phones1 = phones1
            self.phones2 = phones2
            return result

        expanded: List[Tuple[int, int]] = []
        prev_i, prev_j = path[0]
        for cur_i, cur_j in path[1:]:
            di = cur_i - prev_i
            dj = cur_j - prev_j
            # 逐步走到下一点（只允许 0/1 步）
            while di != 0 or dj != 0:
                step_i = 1 if di > 0 else 0
                step_j = 1 if dj > 0 else 0
                prev_i += step_i
                prev_j += step_j
                expanded.append((prev_i, prev_j))
                di -= step_i
                dj -= step_j

        # 使用起点前的“影子”坐标，便于判断第一步
        last_i, last_j = path[0][0] - 1, path[0][1] - 1
        # 把第一点也纳入处理序列的起点
        process_seq = [path[0]] + expanded

        for cur_i, cur_j in process_seq:
            di = cur_i - last_i
            dj = cur_j - last_j

            if di == 1 and dj == 1:
                # 对齐（可能匹配或替换）
                if 0 <= cur_i < len(phones1) and 0 <= cur_j < len(phones2):
                    if phones1[cur_i] == phones2[cur_j]:
                        result['matches'].append((cur_i, cur_j))
                        result['alignments'].append({
                            'type': 'match',
                            'pos1': cur_i, 'pos2': cur_j,
                            'phone1': phones1[cur_i], 'phone2': phones2[cur_j],
                            'cost': 0.0
                        })
                    else:
                        result['substitutions'].append((cur_i, cur_j))
                        result['alignments'].append({
                            'type': 'substitution',
                            'pos1': cur_i, 'pos2': cur_j,
                            'phone1': phones1[cur_i], 'phone2': phones2[cur_j],
                            'cost': 1.0
                        })
            elif di == 1 and dj == 0:
                # 删除（标准序列前进一步，解码不动）
                if 0 <= cur_i < len(phones1):
                    result['deletions'].append(cur_i)
                    result['alignments'].append({
                        'type': 'deletion',
                        'pos1': cur_i, 'pos2': None,
                        'phone1': phones1[cur_i], 'phone2': None,
                        'cost': 1.0
                    })
            elif di == 0 and dj == 1:
                # 插入（解码序列前进一步，标准不动）
                if 0 <= cur_j < len(phones2):
                    result['insertions'].append(cur_j)
                    result['alignments'].append({
                        'type': 'insertion',
                        'pos1': None, 'pos2': cur_j,
                        'phone1': None, 'phone2': phones2[cur_j],
                        'cost': 1.0
                    })
            else:
                # 异常大步（理论上不会出现），尽量分解
                pass

            last_i, last_j = cur_i, cur_j
        
        # 修复启发：当出现“替换 + 若干连续删除”，且替换的phone2等于这些删除中某一位的phone1，
        # 倾向于将其解释为：前面的若干标准音素缺失（删除），而该位与phone2匹配。
        # 这样可避免把元音误记为缺失，符合人类直觉（例如 s、ɡ 缺失，ɜː 实际匹配）。
        def repair_shifted_matches(res: Dict):
            align_list = res['alignments']
            if not align_list:
                return
            # 快速索引：deletion pos1 -> 对齐列表中的索引
            pos1_to_del_idx = {}
            for idx, item in enumerate(align_list):
                if item['type'] == 'deletion' and item['pos1'] is not None:
                    pos1_to_del_idx[item['pos1']] = idx
            i = 0
            while i < len(align_list):
                item = align_list[i]
                if item['type'] == 'substitution':
                    sub_i = item['pos1']
                    sub_j = item['pos2']
                    phone2 = item['phone2']
                    # 在后续的连续 deletions 中查找 phones1[k] == phone2 的位置 k
                    # 限制窗口，避免过度匹配
                    max_lookahead = 4
                    r = 1
                    found_k = None
                    while r <= max_lookahead:
                        k = sub_i + r
                        if k in pos1_to_del_idx and 0 <= k < len(phones1):
                            if phones1[k] == phone2:
                                found_k = k
                                break
                            r += 1
                            continue
                        else:
                            break
                    if found_k is not None:
                        # 将当前替换改写为：删除 sub_i
                        # 更新统计辅助集合
                        if (sub_i, sub_j) in res['substitutions']:
                            try:
                                res['substitutions'].remove((sub_i, sub_j))
                            except ValueError:
                                pass
                        res['deletions'].append(sub_i)
                        # 改写当前项
                        align_list[i] = {
                            'type': 'deletion',
                            'pos1': sub_i, 'pos2': None,
                            'phone1': phones1[sub_i], 'phone2': None,
                            'cost': 1.0
                        }
                        # 将 found_k 的 deletion 改写为 match 到 sub_j
                        del_idx = pos1_to_del_idx.get(found_k)
                        if del_idx is not None:
                            try:
                                res['deletions'].remove(found_k)
                            except ValueError:
                                pass
                            res['matches'].append((found_k, sub_j))
                            align_list[del_idx] = {
                                'type': 'match',
                                'pos1': found_k, 'pos2': sub_j,
                                'phone1': phones1[found_k], 'phone2': phones2[sub_j],
                                'cost': 0.0
                            }
                            # 更新索引映射，避免后续误用
                            pos1_to_del_idx.pop(found_k, None)
                            # 继续下一项
                            i += 1
                            continue
                i += 1

        repair_shifted_matches(result)

        # 计算统计信息（过滤掉PAD字符）
        def count_non_pad_alignments(alignments, phone1_list, phone2_list):
            """统计非PAD字符的对齐数量"""
            match_count = 0
            sub_count = 0
            del_count = 0
            ins_count = 0
            
            for al in alignments:
                t = al.get('type')
                phone1 = al.get('phone1')
                phone2 = al.get('phone2')
                
                if t == 'match' and phone1 != 'PAD' and phone2 != 'PAD':
                    match_count += 1
                elif t == 'substitution' and phone1 != 'PAD' and phone2 != 'PAD':
                    sub_count += 1
                elif t == 'deletion' and phone1 != 'PAD':
                    del_count += 1
                elif t == 'insertion' and phone2 != 'PAD':
                    ins_count += 1
            
            return match_count, sub_count, del_count, ins_count
        
        # 计算非PAD音素的总数
        non_pad_phones1 = [p for p in phones1 if p != 'PAD']
        non_pad_phones2 = [p for p in phones2 if p != 'PAD']
        
        match_count, sub_count, del_count, ins_count = count_non_pad_alignments(result['alignments'], phones1, phones2)
        
        result['statistics'] = {
            'total_phones1': len(non_pad_phones1),
            'total_phones2': len(non_pad_phones2),
            'matched_count': match_count,
            'substitution_count': sub_count,
            'deletion_count': del_count,
            'insertion_count': ins_count,
            'alignment_accuracy': match_count / len(non_pad_phones1) if non_pad_phones1 else 0,
            'cost_per_phone': total_cost / max(len(non_pad_phones1), len(non_pad_phones2)) if max(len(non_pad_phones1), len(non_pad_phones2)) > 0 else 0
        }
        
        self.alignment_result = result
        self.phones1 = phones1
        self.phones2 = phones2
        return result
    
    def visualize_alignment(self, save_path: Optional[str] = None, show_plot: bool = True):
        """
        可视化对齐结果
        
        Args:
            save_path: 保存图片的路径（可选）
            show_plot: 是否显示图片
        """
        if not PLOT_AVAILABLE:
            print("⚠️  可视化功能不可用，请安装matplotlib和seaborn")
            return
        
        if self.alignment_result is None:
            print("❌ 请先运行对齐分析")
            return
        
        # 创建对齐矩阵
        n, m = len(self.phones1), len(self.phones2)
        alignment_matrix = np.zeros((n, m))
        
        for i, j in self.alignment_result['alignment_path']:
            alignment_matrix[i, j] = 1
        
        # 设置字体（与batch_alignmen_liaison_CONSTANT_VOWEL中一致风格）
        try:
            plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei', 'DejaVu Sans']
            plt.rcParams['axes.unicode_minus'] = False
            from matplotlib.font_manager import FontProperties
            # 尝试寻找项目中自带的 DejaVuSans.ttf（支持 IPA）
            font_candidates = [
                'DejaVuSans.ttf',
                os.path.join('dejavu-fonts-ttf-2.37', 'ttf', 'DejaVuSans.ttf')
            ]
            ipa_font = None
            for fp in font_candidates:
                if os.path.exists(fp):
                    ipa_font = FontProperties(fname=fp)
                    break
            if ipa_font is None:
                # 回退到系统的 DejaVu Sans 字体族
                ipa_font = FontProperties(family='DejaVu Sans')
            chinese_font = FontProperties(family='Microsoft YaHei')
        except Exception:
            ipa_font = None
            chinese_font = None
        
        # 创建图形
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 热力图
        sns.heatmap(alignment_matrix, 
                    xticklabels=self.phones2, 
                    yticklabels=self.phones1,
                    cmap='YlOrRd',
                    cbar_kws={'label': '对齐状态'},
                    ax=ax1)
        
        if chinese_font is not None:
            ax1.set_title('音素序列DTW对齐热力图', fontsize=14, fontweight='bold', fontproperties=chinese_font)
            ax1.set_xlabel('解码音素序列', fontsize=12, fontproperties=chinese_font)
            ax1.set_ylabel('标准音素序列', fontsize=12, fontproperties=chinese_font)
        else:
            ax1.set_title('音素序列DTW对齐热力图', fontsize=14, fontweight='bold')
            ax1.set_xlabel('解码音素序列', fontsize=12)
            ax1.set_ylabel('标准音素序列', fontsize=12)

        # 强制刻度标签使用 IPA 友好字体，避免部分音素不显示
        try:
            if ipa_font is not None:
                for label in ax1.get_xticklabels():
                    label.set_fontproperties(ipa_font)
                for label in ax1.get_yticklabels():
                    label.set_fontproperties(ipa_font)
            # 设置色条标签字体
            cbar = ax1.collections[0].colorbar
            if cbar is not None and chinese_font is not None:
                cbar.set_label(cbar.ax.get_ylabel(), fontproperties=chinese_font)
        except Exception:
            pass
        ax1.tick_params(axis='x', rotation=45)
        ax1.tick_params(axis='y', rotation=0)
        
        # 统计柱状图
        stats = self.alignment_result['statistics']
        categories = ['匹配', '替换', '删除', '插入']
        values = [stats['matched_count'], stats['substitution_count'], 
                 stats['deletion_count'], stats['insertion_count']]
        colors = ['green', 'orange', 'red', 'blue']
        
        bars = ax2.bar(categories, values, color=colors, alpha=0.7)
        if chinese_font is not None:
            ax2.set_title('对齐结果统计', fontsize=14, fontweight='bold', fontproperties=chinese_font)
            ax2.set_ylabel('数量', fontsize=12, fontproperties=chinese_font)
        else:
            ax2.set_title('对齐结果统计', fontsize=14, fontweight='bold')
            ax2.set_ylabel('数量', fontsize=12)
        
        # 在柱状图上添加数值标签
        for bar, value in zip(bars, values):
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{value}', ha='center', va='bottom', fontweight='bold')
        
        # 添加准确率信息
        accuracy = stats['alignment_accuracy'] * 100
        if chinese_font is not None:
            ax2.text(0.5, 0.95, f'对齐准确率: {accuracy:.1f}%', 
                    transform=ax2.transAxes, ha='center', va='top',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7),
                    fontproperties=chinese_font)
        else:
            ax2.text(0.5, 0.95, f'对齐准确率: {accuracy:.1f}%', 
                    transform=ax2.transAxes, ha='center', va='top',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"✅ 图片已保存到: {save_path}")
        
        if show_plot:
            plt.show()
    
    def print_detailed_analysis(self):
        """
        打印详细的对齐分析结果
        """
        if self.alignment_result is None:
            print("❌ 请先运行对齐分析")
            return
        
        result = self.alignment_result
        stats = result['statistics']
        
        print("=" * 80)
        print("🎯 DTW音素序列对齐分析详细报告")
        print("=" * 80)
        
        # 基本信息
        print(f"📊 序列信息:")
        print(f"   标准音素序列长度: {stats['total_phones1']}")
        print(f"   解码音素序列长度: {stats['total_phones2']}")
        print(f"   长度差异: {abs(stats['total_phones1'] - stats['total_phones2'])}")
        
        # 统计信息
        print(f"\n📈 对齐统计:")
        print(f"   总对齐成本: {result['total_cost']:.3f}")
        print(f"   平均每音素成本: {stats['cost_per_phone']:.3f}")
        print(f"   对齐准确率: {stats['alignment_accuracy']*100:.1f}%")
        
        # 详细分类
        print(f"\n🔍 详细分类:")
        print(f"   ✅ 匹配的音素: {stats['matched_count']} 个")
        print(f"   🔄 替换的音素: {stats['substitution_count']} 个")
        print(f"   ❌ 删除的音素: {stats['deletion_count']} 个")
        print(f"   ➕ 插入的音素: {stats['insertion_count']} 个")
        
        # 详细对齐信息
        print(f"\n📋 详细对齐信息:")
        print("-" * 80)
        
        for alignment in result['alignments']:
            if alignment['type'] == 'match' and alignment['phone1'] != 'PAD' and alignment['phone2'] != 'PAD':
                print(f"✅ 位置({alignment['pos1']:2d}, {alignment['pos2']:2d}): "
                      f"'{alignment['phone1']}' = '{alignment['phone2']}'")
            elif alignment['type'] == 'substitution' and alignment['phone1'] != 'PAD' and alignment['phone2'] != 'PAD':
                print(f"🔄 位置({alignment['pos1']:2d}, {alignment['pos2']:2d}): "
                      f"'{alignment['phone1']}' → '{alignment['phone2']}'")
            elif alignment['type'] == 'deletion' and alignment['phone1'] != 'PAD':
                print(f"❌ 位置({alignment['pos1']:2d},  - ): "
                      f"'{alignment['phone1']}' (解码序列中缺失)")
            elif alignment['type'] == 'insertion' and alignment['phone2'] != 'PAD'  :
                print(f"➕ 位置( - , {alignment['pos2']:2d}): "
                      f"'{alignment['phone2']}' (标准序列中没有)")
        
        # 未对齐音素总结
        if result['deletions']:
            print(f"\n❌ 标准序列中未对齐的音素:")
            for pos in result['deletions']:
                print(f"   位置{pos:2d}: {self.phones1[pos]}")
        
        if result['insertions']:
            print(f"\n➕ 解码序列中多余的音素:")
            for pos in result['insertions']:
                print(f"   位置{pos:2d}: {self.phones2[pos]}")
        
        print("=" * 80)
    
    def save_results_to_json(self, file_path: str):
        """
        保存对齐结果到JSON文件
        
        Args:
            file_path: 保存路径
        """
        if self.alignment_result is None:
            print("❌ 请先运行对齐分析")
            return
        
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(self.alignment_result, f, ensure_ascii=False, indent=2)
            print(f"✅ 对齐结果已保存到: {file_path}")
        except Exception as e:
            print(f"❌ 保存失败: {e}")
def insert_pad_between_phones(phoneme_sequence: List[str], pad_token: str = "PAD") -> List[str]:
    """在每个音素之间（含首尾）插入 pad token，得到形如: PAD a PAD m PAD。"""
    padded: List[str] = [pad_token]
    for p in phoneme_sequence:
        padded.append(p)
        padded.append(pad_token)
    return padded
def analyze_phone_sequences_dtw(standard_phones_str: str, decoded_phones_str: str, 
                               method: str = 'auto', visualize: bool = True) -> Optional[PhoneAlignmentDTW]:
    """
    使用DTW分析两个音素序列的对齐情况
    
    Args:
        standard_phones_str: 标准音素序列字符串（带连字符）
        decoded_phones_str: 解码音素序列字符串（空格分隔）
        method: 对齐方法 ('fastdtw', 'scipy', 'auto')
        visualize: 是否显示可视化结果
        
    Returns:
        PhoneAlignmentDTW对象或None
    """
    # 解析音素序列
    standard_phones = []
    for word in standard_phones_str.split():
        phones = word.split('-')
        standard_phones.extend(phones)
    
    decoded_phones = decoded_phones_str.split()
    
    print("=" * 60)
    print("🎯 音素序列DTW对齐分析")
    print("=" * 60)
    
    print(f"📝 标准音素序列: {len(standard_phones)} 个音素")
    print(f"🔊 解码音素序列: {len(decoded_phones)} 个音素")
    # 给每个字符之间添加pad字符，形如 pad a m pad


    standard_phones = insert_pad_between_phones(standard_phones)
    print(f"🔊 标准音素序列: {len(standard_phones)} 个音素")
    decoded_phones = insert_pad_between_phones(decoded_phones)  
    print(f"🔊 解码音素序列: {len(decoded_phones)} 个音素")
    
    
    # 创建分析器
    analyzer = PhoneAlignmentDTW()
    
    # 选择对齐方法
    if method == 'auto':
        if FASTDTW_AVAILABLE:
            method = 'fastdtw'
        elif SCIPY_AVAILABLE:
            method = 'scipy'
        else:
            raise ImportError("❌ 没有可用的DTW包，请安装fastdtw或scipy")
    
    try:
        if method == 'fastdtw':
            print("🚀 使用fastdtw进行DTW对齐...")
            result = analyzer.align_with_fastdtw(standard_phones, decoded_phones)
        elif method == 'scipy':
            print("🔧 使用scipy进行对齐...")
            result = analyzer.align_with_scipy(standard_phones, decoded_phones)
        else:
            raise ValueError(f"❌ 不支持的对齐方法: {method}")
        
        # 打印详细分析结果
        analyzer.print_detailed_analysis()
        
        # 可视化（如果可用且需要）
        if visualize and PLOT_AVAILABLE:
            analyzer.visualize_alignment()
        elif visualize and not PLOT_AVAILABLE:
            print("⚠️  可视化功能不可用，跳过")
        
        return analyzer
        
    except Exception as e:
        print(f"❌ 对齐过程中出现错误: {e}")
        return None

# 测试示例
if __name__ == "__main__":
    print("🔍 检查可用的Python包...")
    
    # 测试数据
    # 原始带短横杠的音素序列
    standard_phones = "aɪ ɐ s uː m m ɔɪ s tʃ ɚ w ɪ l d æ m ɪ dʒ ð ɪ s ʃ ɪ p s h ʌ l"
    # 新增：去除短横杠，得到无短横杠的音素序列
    standard_phones = standard_phones.replace("-", " ")
    
    decoded_phones = "aɪ ɐ ɐ s uː m m oɪ s t ɚ w ɪ l d æ m ɪ dʒ ð ɪ ʃ ʃ ɪ p s h oʊ l"
    
    print(f"\n📊 测试数据:")
    print(f"标准序列: {standard_phones}")
    print(f"解码序列: {decoded_phones}")
    
    # 运行分析
    try:
        analyzer = analyze_phone_sequences_dtw(standard_phones, decoded_phones)
        
        if analyzer:
            # 保存结果到JSON文件
            analyzer.save_results_to_json("phone_alignment_results.json")
            
            print("\n✅ 分析完成！")
        else:
            print("\n❌ 分析失败！")
            
    except Exception as e:
        print(f"\n❌ 程序执行失败: {e}")
        print("💡 请检查是否安装了必要的Python包")
        print("   安装命令: pip install fastdtw scipy numpy matplotlib seaborn")
