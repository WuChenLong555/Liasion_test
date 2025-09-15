/*
 * C++数据结构定义
 * 用于后续C++移植的参考
 */

#ifndef CPP_DATA_STRUCTURES_H
#define CPP_DATA_STRUCTURES_H

#include <vector>
#include <string>
#include <map>
#include <unordered_map>

// 音素评分结果
struct PhonemeScoreResult {
    int word_idx;
    int phone_idx;
    float original_score;
    float corrected_score;
    std::string liaison_type;
    std::string correction_reason;
    
    PhonemeScoreResult() : word_idx(0), phone_idx(0), original_score(0.0f), 
                          corrected_score(0.0f) {}
};

// TokenSpan结构
struct TokenSpan {
    int token;
    int start;
    int end;
    float score;
    
    TokenSpan() : token(0), start(0), end(0), score(0.0f) {}
};

// 连读判断结果
struct LiaisonResult {
    std::string liaison_type;
    std::string word1;
    std::string word2;
    int first_word_index;
    int second_word_index;
    float gap;
    float rythem_gap;
    float rythem_gap_sub;
    bool is_liaison;
    std::string text;
    float audspecRasta_lengthL1norm_sma_peakMeanMeanDist;
    
    LiaisonResult() : first_word_index(0), second_word_index(0), gap(0.0f),
                     rythem_gap(0.0f), rythem_gap_sub(0.0f), is_liaison(false),
                     audspecRasta_lengthL1norm_sma_peakMeanMeanDist(0.0f) {}
};

// 对齐数据
struct AlignmentData {
    std::vector<std::vector<TokenSpan>> words;
    std::vector<LiaisonResult> gaps;
    
    AlignmentData() {}
};

// 音素映射器类
class PhonemeMapper {
private:
    std::unordered_map<int, std::string> id_to_phoneme_;
    std::unordered_map<std::string, int> phoneme_to_id_;
    
public:
    PhonemeMapper();  // 不再需要文件路径参数
    ~PhonemeMapper() = default;
    
    std::string id_to_phoneme_text(int token_id) const;
    int phoneme_to_id(const std::string& phoneme) const;
    size_t get_vocab_size() const;
    std::vector<std::string> get_all_phonemes() const;
    bool is_valid_phoneme(const std::string& phoneme) const;
    bool is_valid_id(int token_id) const;
    
private:
    void init_hardcoded_mappings();  // 初始化硬编码映射
};

// 连读规则类
class LiaisonRules {
public:
    LiaisonRules() = default;
    ~LiaisonRules() = default;
    
    std::string check_liaison(const std::string& phoneme1, 
                             const std::string& phoneme2, 
                             const std::string& word2 = "") const;
    
private:
    bool is_vowel(const std::string& phoneme) const;
    bool is_consonant(const std::string& phoneme) const;
    bool is_plosive(const std::string& phoneme) const;
    bool is_fricative(const std::string& phoneme) const;
    bool is_liquid(const std::string& phoneme) const;
    bool is_nasal(const std::string& phoneme) const;
};

// 音素评分器类
class PhonemeScorer {
private:
    PhonemeMapper phoneme_mapper_;
    LiaisonRules liaison_rules_;
    std::map<std::string, std::map<std::string, std::string>> scoring_rules_;
    
public:
    PhonemeScorer();
    ~PhonemeScorer() = default;
    
    std::vector<PhonemeScoreResult> score_phonemes(
        const std::vector<std::vector<float>>& emission,
        const std::vector<std::vector<TokenSpan>>& word_spans,
        const std::string& text,
        const std::vector<LiaisonResult>& liaison_results
    );
    
    std::map<std::string, float> get_score_summary(
        const std::vector<PhonemeScoreResult>& results
    );
    
    std::vector<std::vector<TokenSpan>> update_word_spans_scores(
        const std::vector<std::vector<TokenSpan>>& word_spans,
        const std::vector<PhonemeScoreResult>& score_results
    );
    
private:
    void init_scoring_rules();
    std::map<std::pair<int, int>, std::string> create_liaison_map(
        const std::vector<LiaisonResult>& liaison_results
    );
    std::string check_phoneme_liaison(
        int word_idx, int phone_idx,
        const std::vector<std::vector<TokenSpan>>& word_spans,
        const std::map<std::pair<int, int>, std::string>& liaison_map
    );
    std::pair<float, std::string> apply_liaison_correction(
        float original_score, const std::string& phoneme_text,
        const std::string& liaison_type,
        const std::vector<std::vector<float>>& emission,
        int word_idx, int phone_idx,
        const std::vector<std::vector<TokenSpan>>& word_spans
    );
    std::pair<float, std::string> max_score_correction(
        float original_score, const std::string& phoneme_text,
        const std::string& liaison_type,
        const std::vector<std::vector<float>>& emission,
        int word_idx, int phone_idx,
        const std::vector<std::vector<TokenSpan>>& word_spans
    );
    std::pair<float, std::string> silence_penalty_correction(
        float original_score, const std::string& phoneme_text,
        const std::string& liaison_type,
        const std::vector<std::vector<float>>& emission,
        int word_idx, int phone_idx,
        const std::vector<std::vector<TokenSpan>>& word_spans
    );
    std::pair<float, std::string> linking_boost_correction(
        float original_score, const std::string& phoneme_text,
        const std::string& liaison_type,
        const std::vector<std::vector<float>>& emission,
        int word_idx, int phone_idx,
        const std::vector<std::vector<TokenSpan>>& word_spans
    );
    std::pair<float, std::string> same_consonant_boost_correction(
        float original_score, const std::string& phoneme_text,
        const std::string& liaison_type,
        const std::vector<std::vector<float>>& emission,
        int word_idx, int phone_idx,
        const std::vector<std::vector<TokenSpan>>& word_spans
    );
};

#endif // CPP_DATA_STRUCTURES_H
