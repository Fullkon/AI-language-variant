import pandas as pd
import numpy as np
import os

# 读取Excel文件
file_path = '10+个特征数据.xlsx'
df = pd.read_excel(file_path, sheet_name='总表 (2)', engine='openpyxl')

# 指定分类变量列表
grouping_vars = ['Source', 'LLMs', 'Genre', 'Region', 'Detailed_group', 'Source_Region']

# 指定要统计的10个特征列
feature_cols2 = [
    'lexical_density', 'awl_ratio', 'connective_density', 'third_person_pronouns',
    'demonstratives', 'avg_dependency_distance', 'frontal_modifier_ratio',
    'noun_dependency_distance', 'simple_sentence_ratio', 'clause_density'
]

feature_cols = [
'lexical_density','awl_ratio','connective_density','third_person_pronouns','demonstratives','frontal_modifier_ratio','simple_sentence_ratio','clause_density','passive_voice_freq','relative_clauses_freq','non_finite_to_vb_freq','clause_density','connective_variety','mtld_score','private_verbs','contractions','second_person','analytic_negation','first_person','public_verbs','synthetic_negation','present_participle','prepositional_phrases','nominalizations','type_token_ratio','word_length','modal_verbs','suasive_verbs','conditional_clauses','past_participle'
]
# 确保特征列为数值型
for col in feature_cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 创建输出文件夹
output_dir = 'analysis_output'
os.makedirs(output_dir, exist_ok=True)

# 对每个分类变量分别处理
for var in grouping_vars:
    # 按变量分组计算各特征均值
    means_df = df.groupby(var)[feature_cols].mean().reset_index()
    # 保存均值表CSV
    means_file = os.path.join(output_dir, f'means_by_{var}.csv')
    means_df.to_csv(means_file, index=False, encoding='utf-8-sig')
    print(f'保存均值表: {means_file}')

    # 计算各组间的相关系数（即均值表行的相关性）
    # 如果组数大于1，则计算行间相关系数
    n_groups = means_df.shape[0]
    if n_groups > 1:
        # 将组别列设置为索引，取特征列为数据
        corr_df = means_df.set_index(var)[feature_cols].T.corr()
        # 保存相关系数矩阵CSV
        corr_file = os.path.join(output_dir, f'corr_between_groups_by_{var}.csv')
        corr_df.to_csv(corr_file, encoding='utf-8-sig')
        print(f'保存组间相关系数: {corr_file}')
    else:
        print(f'注意: {var} 只有一个组，无法计算组间相关系数。')

print('所有分析完成。')