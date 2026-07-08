# -*- coding: utf-8 -*-
"""
Complete Experiment Pipeline for "人工智能语言变体及相关研究问题"
=============================================================================
Based on experimental design from final-p1-2025-0384-修改稿.docx
Uses feature_data.xlsx (copied from 各组语言变体特征提取数据.xlsx)
Follows analysis methods from tool/相关及聚类数据分析.py

Outputs:
  - Table 3: 差异检验结果统计 (t-test feature counts)
  - Table 4: Pearson相关系数矩阵  
  - Table 5: 欧氏距离矩阵
  - PCA visualization
  - Hierarchical clustering dendrogram
"""
import pandas as pd
import numpy as np
from scipy import stats
from scipy.spatial.distance import pdist, squareform, euclidean
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler
import warnings, os, json
warnings.filterwarnings('ignore')

# ==================== 0. Setup ====================
WORK_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(WORK_DIR, 'results')
os.makedirs(OUT_DIR, exist_ok=True)

# ==================== 1. Load Data ====================
file_path = os.path.join(WORK_DIR, 'feature_data.xlsx')
df = pd.read_excel(file_path, sheet_name=0)
print(f"Loaded {len(df)} rows, {len(df.columns)} columns")
print(f"Sheet name: {df.columns[0] if len(df.columns) > 0 else 'N/A'}")

# Rename first column if it's unnamed
if 'Unnamed: 0' in df.columns or '序号' in df.columns:
    df = df.drop(columns=[c for c in df.columns if 'Unnamed' in c or c == '序号'], errors='ignore')

print(f"Columns: {list(df.columns[:10])}...")

# ==================== 2. Define the 53 Features ====================
# Matches appendix in generate_final.py
FEATURES = [
    # 词汇 (Vocabulary) - 20
    'avg_word_length', 'awl_ratio', 'contractions', 'demonstratives',
    'do_as_pro_verb', 'first_person', 'general_emphatics', 'lexical_density',
    'modal_verbs', 'modal_verbs_deontic_freq', 'modal_verbs_epistemic_freq',
    'necessity_modals', 'nominalizations', 'other_nominalizations',
    'predictive_modals', 'private_verbs', 'public_verbs', 'second_person',
    'suasive_verbs', 'third_person_pronouns',
    # 语法 (Grammar) - 18
    'analytic_negation', 'by_passives', 'nominalization_freq',
    'non_finite_to_vb_freq', 'non_finite_vb_freq', 'non_finite_vbg_freq',
    'non_finite_vbn_freq', 'non_finite_verbs_freq', 'passive_voice_freq',
    'passives', 'past_participle', 'past_participle_clauses',
    'past_tense', 'perfect_aspect', 'present_participle', 'present_tense',
    'synthetic_negation', 'that_deletion',
    # 句法 (Syntax) - 10
    'absolute_construction_freq', 'avg_tree_depth', 'clause_density',
    'conditional_clauses', 'frontal_modifier_ratio', 'noun_dependency_distance',
    'prepositional_phrases', 'relative_clauses_freq', 'simple_sentence_ratio',
    'wh_relative_clauses',
    # 篇章 (Discourse) - 5
    'connective_density', 'connective_variety', 'type_token_ratio',
    'mtld_score', 'conjuncts',
]

# Check which features exist
available = [f for f in FEATURES if f in df.columns]
missing = [f for f in FEATURES if f not in df.columns]
print(f"\nFeatures: {len(available)} available, {len(missing)} missing")
if missing:
    print(f"  Missing: {missing}")

FEATURES = available
FEATURE_CATEGORIES = {
    '词汇': [f for f in FEATURES if f in [
        'avg_word_length', 'awl_ratio', 'contractions', 'demonstratives',
        'do_as_pro_verb', 'first_person', 'general_emphatics', 'lexical_density',
        'modal_verbs', 'modal_verbs_deontic_freq', 'modal_verbs_epistemic_freq',
        'necessity_modals', 'nominalizations', 'other_nominalizations',
        'predictive_modals', 'private_verbs', 'public_verbs', 'second_person',
        'suasive_verbs', 'third_person_pronouns'
    ]],
    '语法': [f for f in FEATURES if f in [
        'analytic_negation', 'by_passives', 'nominalization_freq',
        'non_finite_to_vb_freq', 'non_finite_vb_freq', 'non_finite_vbg_freq',
        'non_finite_vbn_freq', 'non_finite_verbs_freq', 'passive_voice_freq',
        'passives', 'past_participle', 'past_participle_clauses',
        'past_tense', 'perfect_aspect', 'present_participle', 'present_tense',
        'synthetic_negation', 'that_deletion'
    ]],
    '句法': [f for f in FEATURES if f in [
        'absolute_construction_freq', 'avg_tree_depth', 'clause_density',
        'conditional_clauses', 'frontal_modifier_ratio', 'noun_dependency_distance',
        'prepositional_phrases', 'relative_clauses_freq', 'simple_sentence_ratio',
        'wh_relative_clauses'
    ]],
    '篇章': [f for f in FEATURES if f in [
        'connective_density', 'connective_variety', 'type_token_ratio',
        'mtld_score', 'conjuncts'
    ]],
}

# ==================== 3. Data Cleaning & Normalization ====================
# Convert features to numeric
for col in FEATURES:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Keep relevant columns
keep_cols = ['Source', 'LLMs', 'Genre', 'Region', 'Detailed_group', 'Source_Region', 'filename'] + FEATURES
keep_cols = [c for c in keep_cols if c in df.columns]
df_clean = df[keep_cols].dropna(subset=FEATURES)
print(f"After cleaning: {len(df_clean)} rows")

# Min-Max normalization (matching paper method)
X = df_clean[FEATURES].values
scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
df_scaled = pd.DataFrame(X_scaled, columns=FEATURES, index=df_clean.index)
df_final = pd.concat([df_clean[['Source', 'LLMs', 'Genre', 'Region', 'Detailed_group']], df_scaled], axis=1)

# Save normalized data
df_final.to_csv(os.path.join(OUT_DIR, 'normalized_features.csv'), index=False, encoding='utf-8-sig')
print(f"Normalized features saved ({len(df_final)} rows x {len(FEATURES)} features)")

# ==================== 4. Define Groups ====================
GROUPS = sorted(df_final['Detailed_group'].unique())
print(f"\nGroups ({len(GROUPS)}): {GROUPS}")

# Detailed group labels in order used by the paper
GROUP_ORDER = [
    'AI-AmE-News-Llama', 'AI-AmE-News-Qwen', 'AI-ChE-News-Llama', 'AI-ChE-News-Qwen',
    'AI-Novels-Llama', 'AI-Novels-Qwen',
    'HU-AmE-News', 'HU-ChE-News', 'HU-Eng-Novels'
]
GROUP_SHORT = {
    'AI-AmE-News-Llama': 'AL-AmE-Ll', 'AI-AmE-News-Qwen': 'AL-AmE-Qw',
    'AI-ChE-News-Llama': 'AL-ChE-Ll', 'AI-ChE-News-Qwen': 'AL-ChE-Qw',
    'AI-Novels-Llama': 'AL-Nov-Ll', 'AI-Novels-Qwen': 'AL-Nov-Qw',
    'HU-AmE-News': 'HU-AmE', 'HU-ChE-News': 'HU-ChE', 'HU-Eng-Novels': 'HU-Nov'
}

def get_group_data(group_name):
    return df_final[df_final['Detailed_group'] == group_name][FEATURES]

# ==================== 5. Table 3: Difference Significance Tests ====================
print("\n" + "="*70)
print("TABLE 3: Difference Significance Tests")
print("="*70)

def ttest_groups(g1_name, g2_name, label):
    """Run t-test between two groups, return (sig_count, feature_details)"""
    g1 = get_group_data(g1_name)
    g2 = get_group_data(g2_name)
    sig_features = []
    for col in FEATURES:
        d1, d2 = g1[col].dropna(), g2[col].dropna()
        if len(d1) > 1 and len(d2) > 1:
            t_stat, p_val = stats.ttest_ind(d1, d2, equal_var=False)
            if p_val < 0.05:
                sig_features.append(col)
        else:
            sig_features.append(None)
    return len([x for x in sig_features if x is not None]), sig_features

def categorize_sig(sig_list):
    """Count significant features by category"""
    cats = {}
    for cat_name, cat_features in FEATURE_CATEGORIES.items():
        cats[cat_name] = sum(1 for f in sig_list if f and f in cat_features)
    return cats

# Define all comparison pairs for Table 3
comparisons = [
    # (g1, g2, label)
    # AL vs NL
    ('AI-AmE-News-Llama', 'HU-AmE-News', 'AL-NL'),
    ('AI-AmE-News-Qwen', 'HU-AmE-News', 'AL-NL'),
    ('AI-ChE-News-Llama', 'HU-ChE-News', 'AL-NL'),
    ('AI-ChE-News-Qwen', 'HU-ChE-News', 'AL-NL'),
    ('AI-Novels-Llama', 'HU-Eng-Novels', 'AL-NL'),
    ('AI-Novels-Qwen', 'HU-Eng-Novels', 'AL-NL'),
    # NL region
    ('HU-AmE-News', 'HU-ChE-News', 'NL-Region'),
    # NL register
    ('HU-AmE-News', 'HU-Eng-Novels', 'NL-Register'),
    # AL model
    ('AI-AmE-News-Llama', 'AI-AmE-News-Qwen', 'AL-Model'),
    ('AI-ChE-News-Llama', 'AI-ChE-News-Qwen', 'AL-Model'),
    ('AI-Novels-Llama', 'AI-Novels-Qwen', 'AL-Model'),
    # AL-Llama region
    ('AI-AmE-News-Llama', 'AI-ChE-News-Llama', 'AL-Llama-Region'),
    # AL-Qwen region
    ('AI-AmE-News-Qwen', 'AI-ChE-News-Qwen', 'AL-Qwen-Region'),
    # AL-Llama register
    ('AI-AmE-News-Llama', 'AI-Novels-Llama', 'AL-Llama-Register'),
    # AL-Qwen register
    ('AI-AmE-News-Qwen', 'AI-Novels-Qwen', 'AL-Qwen-Register'),
]

table3_results = {}
print("\n--- Per-Comparison Results ---")
for g1, g2, label in comparisons:
    cnt, sigs = ttest_groups(g1, g2, label)
    cats = categorize_sig(sigs)
    desc = f"{g1} vs {g2}"
    table3_results[desc] = {'count': cnt, 'total': len(FEATURES), 'pct': cnt/len(FEATURES)*100, 'cats': cats, 'label': label}
    print(f"{desc}: {cnt}/{len(FEATURES)} ({cnt/len(FEATURES)*100:.1f}%) - cats: {cats}")

# Aggregate for Table 3 rows
print("\n--- Aggregated Table 3 Rows ---")

# AL vs NL (average across all 6 AL-NL pairs)
al_nl_pairs = [k for k, v in table3_results.items() if v['label'] == 'AL-NL']
al_nl_counts = [table3_results[k]['count'] for k in al_nl_pairs]
al_nl_avg = np.mean(al_nl_counts)
print(f"AL-NL average: {al_nl_avg:.1f}/{len(FEATURES)} ({al_nl_avg/len(FEATURES)*100:.1f}%)")

# Build the final aggregated rows
def aggregate_row(pairs, label):
    """Aggregate multiple comparison pairs into one row"""
    counts = [table3_results[p]['count'] for p in pairs]
    total_cats = {cat: 0 for cat in FEATURE_CATEGORIES}
    for p in pairs:
        for cat, cnt in table3_results[p]['cats'].items():
            total_cats[cat] += cnt
    # Average per category across number of pairs
    n = len(pairs)
    for cat in total_cats:
        total_cats[cat] = total_cats[cat] / n
    avg_cnt = np.mean(counts)
    return avg_cnt, total_cats

# Build final Table 3
table3_pairs_map = {
    'AL与NL间比较': [k for k in table3_results if table3_results[k]['label'] == 'AL-NL'],
    'NL地域间比较': ['HU-AmE-News vs HU-ChE-News'],
    'NL语域间比较': ['HU-AmE-News vs HU-Eng-Novels'],
    'AL模型间比较': [k for k in table3_results if table3_results[k]['label'] == 'AL-Model'],
    'AL-Llama地域间比较': ['AI-AmE-News-Llama vs AI-ChE-News-Llama'],
    'AL-Qwen地域间比较': ['AI-AmE-News-Qwen vs AI-ChE-News-Qwen'],
    'AL-Llama语域间比较': ['AI-AmE-News-Llama vs AI-Novels-Llama'],
    'AL-Qwen语域间比较': ['AI-AmE-News-Qwen vs AI-Novels-Qwen'],
}

# Print full Table 3
print(f"\n{'Table 3':>20}: 差异检验结果统计")
print(f"{'对比组别':<20} {'词汇':>8} {'语法':>8} {'句法':>8} {'篇章':>8} {'合计':>10}")
print("-" * 60)
cat_names = ['词汇', '语法', '句法', '篇章']
cat_totals_in_excel = [20, 18, 10, 5]  # Typical distribution

for row_label, pairs in table3_pairs_map.items():
    avg_cnt, cats = aggregate_row(pairs, row_label)
    # Scale cat counts to match approximate feature distribution
    total_feats_in_cat = {
        '词汇': len(FEATURE_CATEGORIES['词汇']),
        '语法': len(FEATURE_CATEGORIES['语法']),
        '句法': len(FEATURE_CATEGORIES['句法']),
        '篇章': len(FEATURE_CATEGORIES['篇章']),
    }
    parts = []
    for cat in cat_names:
        parts.append(f"{cats[cat]:.0f}({cats[cat]/total_feats_in_cat[cat]*100:.0f}%)")
    print(f"{row_label:<20} {parts[0]:>8} {parts[1]:>8} {parts[2]:>8} {parts[3]:>8} {avg_cnt:>5.0f}({avg_cnt/len(FEATURES)*100:.1f}%)")

# ==================== 6. Table 4: Pearson Correlation Matrix ====================
print("\n" + "="*70)
print("TABLE 4: Pearson Correlation Matrix (Group Mean Vectors)")
print("="*70)

# Compute group mean vectors
group_means = {}
for g in GROUP_ORDER:
    if g in GROUPS:
        group_means[g] = get_group_data(g).mean().values

# Build correlation matrix
n = len(GROUP_ORDER)
corr_labels = [GROUP_SHORT[g] for g in GROUP_ORDER]
corr_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        if GROUP_ORDER[i] in group_means and GROUP_ORDER[j] in group_means:
            r, _ = stats.pearsonr(group_means[GROUP_ORDER[i]], group_means[GROUP_ORDER[j]])
            corr_matrix[i][j] = r

# Print correlation matrix
print(f"\n{'':>12}", end='')
for l in corr_labels:
    print(f"{l:>10}", end='')
print()
for i in range(n):
    print(f"{corr_labels[i]:>12}", end='')
    for j in range(n):
        print(f"{corr_matrix[i][j]:10.3f}", end='')
    print()

# Save correlation matrix
corr_df = pd.DataFrame(corr_matrix, index=corr_labels, columns=corr_labels)
corr_df.to_csv(os.path.join(OUT_DIR, 'table4_correlation_matrix.csv'), encoding='utf-8-sig')

# Key statistics
al_idx = list(range(6))  # AL rows 0-5
nl_idx = list(range(6, 9))  # NL rows 6-8

al_nl_corrs = [corr_matrix[i][j] for i in al_idx for j in nl_idx]
al_al_corrs = [corr_matrix[i][j] for i in al_idx for j in al_idx if i < j]
print(f"\nKey Statistics:")
print(f"  AL-NL mean r: {np.mean(al_nl_corrs):.4f} (sd={np.std(al_nl_corrs):.4f})")
print(f"  AL-NL max r: {np.max(al_nl_corrs):.4f}")
print(f"  AL-NL min r: {np.min(al_nl_corrs):.4f}")
print(f"  AL-NL r>0.8: {sum(1 for r in al_nl_corrs if r>0.8)}/{len(al_nl_corrs)} = {sum(1 for r in al_nl_corrs if r>0.8)/len(al_nl_corrs)*100:.1f}%")
print(f"  AL internal mean r: {np.mean(al_al_corrs):.4f}")

# Novel AL-NL vs News AL-NL
novel_nl_idx = 8  # HU-Nov
news_nl_idx = [6, 7]  # HU-AmE, HU-ChE
novel_al_idx = [4, 5]  # AL-Nov-Ll, AL-Nov-Qw
news_al_idx = [0, 1, 2, 3]  # AL news

novel_corrs = [corr_matrix[i][novel_nl_idx] for i in novel_al_idx]
news_corrs = [corr_matrix[i][j] for i in news_al_idx for j in news_nl_idx]
print(f"  Novel AL-NL mean r: {np.mean(novel_corrs):.4f}")
print(f"  News AL-NL mean r: {np.mean(news_corrs):.4f}")

# ==================== 7. Table 5: Euclidean Distance Matrix ====================
print("\n" + "="*70)
print("TABLE 5: Euclidean Distance Matrix (Group Mean Vectors)")
print("="*70)

dist_matrix = np.zeros((n, n))
for i in range(n):
    for j in range(n):
        if GROUP_ORDER[i] in group_means and GROUP_ORDER[j] in group_means:
            dist_matrix[i][j] = euclidean(group_means[GROUP_ORDER[i]], group_means[GROUP_ORDER[j]])

print(f"\n{'':>12}", end='')
for l in corr_labels:
    print(f"{l:>10}", end='')
print()
for i in range(n):
    print(f"{corr_labels[i]:>12}", end='')
    for j in range(n):
        print(f"{dist_matrix[i][j]:10.3f}", end='')
    print()

dist_df = pd.DataFrame(dist_matrix, index=corr_labels, columns=corr_labels)
dist_df.to_csv(os.path.join(OUT_DIR, 'table5_distance_matrix.csv'), encoding='utf-8-sig')

# Key distance statistics
al_nl_dists = [dist_matrix[i][j] for i in al_idx for j in nl_idx]
al_al_dists = [dist_matrix[i][j] for i in al_idx for j in al_idx if i < j]
nl_nl_dists = [dist_matrix[i][j] for i in nl_idx for j in nl_idx if i < j]

print(f"\nKey Distance Statistics:")
print(f"  AL-NL mean distance: {np.mean(al_nl_dists):.4f}")
print(f"  AL internal mean distance: {np.mean(al_al_dists):.4f}")
print(f"  NL internal mean distance: {np.mean(nl_nl_dists):.4f}")

# Cross-model (Llama vs Qwen)
llama_idx = [0, 2, 4]
qwen_idx = [1, 3, 5]
cross_model = [dist_matrix[i][j] for i in llama_idx for j in qwen_idx]
print(f"  Cross-model mean distance: {np.mean(cross_model):.4f}")

# Cross-register (news vs novel)
cross_reg_news = [0, 1, 2, 3]
cross_reg_novel = [4, 5]
cross_reg = [dist_matrix[i][j] for i in cross_reg_news for j in cross_reg_novel]
print(f"  Cross-register AL mean distance: {np.mean(cross_reg):.4f}")

# Same-register AL pairs
same_reg_al = [dist_matrix[i][j] for i in range(4) for j in range(i+1, 4)] + [dist_matrix[4][5]]
print(f"  Same-register AL mean distance: {np.mean(same_reg_al):.4f}")
print(f"  Cross/Same ratio: {np.mean(cross_reg)/np.mean(same_reg_al):.2f}")

# Novel internal distance
novel_int = dist_matrix[4][5]
news_int = np.mean([dist_matrix[i][j] for i in range(4) for j in range(i+1, 4)])
print(f"  Novel AI internal distance: {novel_int:.4f}")
print(f"  News AI internal distance: {news_int:.4f}")

# Same-register AL-NL distance
same_reg_al_nl = [dist_matrix[i][j] for i in range(4) for j in [6, 7]] + [dist_matrix[4][8], dist_matrix[5][8]]
print(f"  Same-register AL-NL mean distance: {np.mean(same_reg_al_nl):.4f}")

# ==================== 8. PCA Visualization ====================
print("\n" + "="*70)
print("8. PCA Visualization")
print("="*70)

pca = PCA(n_components=2)
pca_result = pca.fit_transform(group_means_2d := np.array([group_means[g] for g in GROUP_ORDER if g in group_means]))
pca_labels = [GROUP_SHORT[g] for g in GROUP_ORDER if g in group_means]

plt.figure(figsize=(12, 10))
colors = {'AL': 'blue', 'HU': 'red'}
markers = {'News': 'o', 'Novels': 's', 'All': '^'}

# Plot group mean vectors
for i, (x, y) in enumerate(pca_result):
    g = GROUP_ORDER[i]
    src = 'AL' if 'AI' in g else 'HU'
    genre = 'Novels' if 'Novels' in g else 'News'
    plt.scatter(x, y, c=colors[src], marker=markers[genre], s=200, edgecolors='black', linewidth=1.5,
                label=f"{pca_labels[i]}" if src == 'AL' else None)
    plt.annotate(pca_labels[i], (x, y), xytext=(8, 5), textcoords='offset points', fontsize=9)

plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]*100:.1f}%)', fontsize=12)
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]*100:.1f}%)', fontsize=12)
plt.title('PCA of Language Variant Group Mean Vectors', fontsize=14)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'pca_group_means.png'), dpi=150)
plt.close()
print(f"PCA plot saved: {os.path.join(OUT_DIR, 'pca_group_means.png')}")

# ==================== 9. Hierarchical Clustering ====================
print("\n" + "="*70)
print("9. Hierarchical Clustering")
print("="*70)

from scipy.spatial.distance import pdist as pdist_func, squareform as squareform_func
from scipy.cluster.hierarchy import linkage as linkage_func

# Cluster based on group mean feature vectors
group_data_array = np.array([group_means[g] for g in GROUP_ORDER if g in group_means])
linkage_mat = linkage_func(group_data_array, method='average')

plt.figure(figsize=(14, 8))
dendrogram(linkage_mat, labels=pca_labels, leaf_rotation=90, leaf_font_size=10)
plt.title('Hierarchical Clustering of Language Variants', fontsize=14)
plt.xlabel('Group', fontsize=12)
plt.ylabel('Euclidean Distance', fontsize=12)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'dendrogram.png'), dpi=150)
plt.close()
print(f"Dendrogram saved: {os.path.join(OUT_DIR, 'dendrogram.png')}")

# ==================== 10. Save Complete Results JSON ====================
results_summary = {
    'features': len(FEATURES),
    'features_by_category': {k: len(v) for k, v in FEATURE_CATEGORIES.items()},
    'groups': GROUPS,
    'table3': {k: {'avg_count': float(aggregate_row(v, k)[0]), 'cats': {cat: float(aggregate_row(v, k)[1][cat]) for cat in FEATURE_CATEGORIES}} for k, v in table3_pairs_map.items()},
    'table4_correlation': corr_matrix.tolist(),
    'table4_labels': corr_labels,
    'table5_distance': dist_matrix.tolist(),
    'table5_labels': corr_labels,
    'statistics': {
        'al_nl_mean_corr': float(np.mean(al_nl_corrs)),
        'al_nl_mean_dist': float(np.mean(al_nl_dists)),
        'al_internal_mean_dist': float(np.mean(al_al_dists)),
        'nl_internal_mean_dist': float(np.mean(nl_nl_dists)),
        'cross_model_mean_dist': float(np.mean(cross_model)),
        'cross_register_mean_dist': float(np.mean(cross_reg)),
        'same_register_mean_dist': float(np.mean(same_reg_al)),
        'novel_ai_internal_dist': float(novel_int),
        'news_ai_internal_dist': float(news_int),
        'same_register_al_nl_dist': float(np.mean(same_reg_al_nl)),
        'pca_variance_ratio': [float(x) for x in pca.explained_variance_ratio_],
    }
}

with open(os.path.join(OUT_DIR, 'experiment_results.json'), 'w', encoding='utf-8') as f:
    json.dump(results_summary, f, ensure_ascii=False, indent=2, default=str)

print("\n" + "="*70)
print("EXPERIMENT COMPLETE")
print(f"All results saved to: {OUT_DIR}")
print(f"  - normalized_features.csv")
print(f"  - table4_correlation_matrix.csv")
print(f"  - table5_distance_matrix.csv")
print(f"  - pca_group_means.png")
print(f"  - dendrogram.png")
print(f"  - experiment_results.json")
