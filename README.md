# AI-Language-Variant

## AI 生成语言与人类自然语言对比分析 — 实验数据与工具

本仓库提供一套用于大语言模型生成语言（AL）与人类自然语言（NL）对比分析的完整实验数据、工具和结果。研究采用多因素实验设计（来源 × 语域 × 地域/模型），涵盖 1290 篇文本、53 个语言特征，支持差异检验、相关性分析、距离测量、PCA 降维与层次聚类等统计方法。

---

## 目录结构

```
experiment/
├── README.md                        # 本文件
├── README_实验说明.md                # 详细实验说明（中文）
├── 实验报告.txt                      # 实验完成报告
├── .gitignore
│
├── 实验数据/
│   └── feature_data.xlsx            # 核心特征数据集（1290×53）
│
├── 实验工具/
│   ├── 01原始语料获取.py              # 语料采集脚本
│   ├── 02语言特征提取.py              # 特征提取脚本
│   ├── 03特征分组统计并相关计算.py     # 分组统计与相关计算
│   └── run_experiment.py            # 完整实验流水线主脚本
│
├── 实验结果/
│   ├── normalized_features.csv      # Min-Max 归一化特征矩阵
│   ├── table4_correlation_matrix.csv # 9×9 Pearson 相关系数矩阵
│   ├── table5_distance_matrix.csv   # 9×9 欧氏距离矩阵
│   ├── AL_vs_NL_feature_comparison.csv # AL vs NL 逐特征比较
│   ├── experiment_results.json      # 完整统计结果汇总
│   ├── pca_group_means.png          # PCA 二维散点图
│   └── dendrogram.png               # 层次聚类树状图
│
└── 原始语料/
    ├── AI_AmE/
    │   ├── AI-AmE-News-Llama/       # 125 篇：Llama 生成美国英语新闻
    │   └── AI-AmE-News-Qwen/        # 125 篇：Qwen 生成美国英语新闻
    ├── AI_ChE/
    │   ├── AI-ChE-News-Llama/       # 125 篇：Llama 生成中国英语新闻
    │   └── AI-ChE-News-Qwen/        # 125 篇：Qwen 生成中国英语新闻
    ├── AI-Novels/
    │   ├── AI-Novels-Llama/         # 180 篇：Llama 生成英文小说
    │   └── AI-Novels-Qwen/          # 180 篇：Qwen 生成英文小说
    └── Human/
        ├── HU-AmE-News/             # 125 篇：人类撰写美国英语新闻
        ├── HU-ChE-News/             # 125 篇：人类撰写中国英语新闻
        └── HU-Eng-Novels/           # 180 篇：人类撰写英文小说
```

---

## 语料库设计

采用 **2 × 2 × 2 多因素实验设计**：

| 因素 | 水平 |
|------|------|
| 来源（Source） | 人类（HU）、AI 生成（AI） |
| 语域（Genre） | 新闻（News）、小说（Novels） |
| 地域/模型 | AmE（美国英语）、ChE（中国英语）；Llama3.1、Qwen3-max |

**总计 9 组，1290 篇文本。**

| 组别 | 来源 | 语域 | 地域 | 模型 | 篇数 |
|------|------|------|------|------|------|
| HU-AmE-News | Human | News | AmE | — | 125 |
| HU-ChE-News | Human | News | ChE | — | 125 |
| HU-Eng-Novels | Human | Novels | — | — | 180 |
| AI-AmE-News-Llama | AI | News | AmE | Llama3.1 | 125 |
| AI-AmE-News-Qwen | AI | News | AmE | Qwen3-max | 125 |
| AI-ChE-News-Llama | AI | News | ChE | Llama3.1 | 125 |
| AI-ChE-News-Qwen | AI | News | ChE | Qwen3-max | 125 |
| AI-Novels-Llama | AI | Novels | — | Llama3.1 | 180 |
| AI-Novels-Qwen | AI | Novels | — | Qwen3-max | 180 |

---

## 53 个语言特征

| 类别 | 数量 | 特征名称 |
|------|------|----------|
| **词汇** | 20 | `avg_word_length`, `awl_ratio`, `contractions`, `demonstratives`, `do_as_pro_verb`, `first_person`, `general_emphatics`, `lexical_density`, `modal_verbs`, `modal_verbs_deontic_freq`, `modal_verbs_epistemic_freq`, `necessity_modals`, `nominalizations`, `other_nominalizations`, `predictive_modals`, `private_verbs`, `public_verbs`, `second_person`, `suasive_verbs`, `third_person_pronouns` |
| **语法** | 18 | `analytic_negation`, `by_passives`, `nominalization_freq`, `non_finite_to_vb_freq`, `non_finite_vb_freq`, `non_finite_vbg_freq`, `non_finite_vbn_freq`, `non_finite_verbs_freq`, `passive_voice_freq`, `passives`, `past_participle`, `past_participle_clauses`, `past_tense`, `perfect_aspect`, `present_participle`, `present_tense`, `synthetic_negation`, `that_deletion` |
| **句法** | 10 | `absolute_construction_freq`, `avg_tree_depth`, `clause_density`, `conditional_clauses`, `frontal_modifier_ratio`, `noun_dependency_distance`, `prepositional_phrases`, `relative_clauses_freq`, `simple_sentence_ratio`, `wh_relative_clauses` |
| **篇章** | 5 | `connective_density`, `connective_variety`, `type_token_ratio`, `mtld_score`, `conjuncts` |

---

## 实验工具说明

| 脚本 | 功能 |
|------|------|
| `01原始语料获取.py` | 基于 Streamlit + DashScope API 的语料采集工具，支持新闻网页内容抓取 |
| `02语言特征提取.py` | 基于 spaCy / NLTK / textstat 的语言特征提取流水线，输出 53 维特征向量 |
| `03特征分组统计并相关计算.py` | 按分组变量计算特征均值及组间 Pearson 相关系数 |
| `run_experiment.py` | **完整实验流水线**：Min-Max 归一化 → t 检验 → 相关矩阵 → 距离矩阵 → PCA → 层次聚类 → 全部结果汇总输出 |

---

## 实验结果输出

| 输出文件 | 说明 |
|------|------|
| `normalized_features.csv` | Min-Max 归一化后的 1290×53 特征矩阵 |
| `table4_correlation_matrix.csv` | 9×9 Pearson 相关系数矩阵 |
| `table5_distance_matrix.csv` | 9×9 欧氏距离矩阵 |
| `AL_vs_NL_feature_comparison.csv` | AL 与 NL 逐特征均值比较及显著性（p 值） |
| `experiment_results.json` | 完整统计结果汇总（含关键统计量） |
| `pca_group_means.png` | PCA 二维散点图（PC1: 67.6%, PC2: 13.3%） |
| `dendrogram.png` | 层次聚类树状图 |

### 图表

![PCA 散点图](实验结果/pca_group_means.png)

*PCA 二维散点图。蓝色 = AL，红色 = NL；圆形 = 新闻，三角形 = 小说。*

![层次聚类](实验结果/dendrogram.png)

*层次聚类树状图，展示 9 组间的距离关系。*

---

## 实验工作流

```
语料采集 → AI 文本生成 → 特征提取 → 统计分析 → 可视化
    ↓              ↓               ↓             ↓            ↓
01原始语料   Llama3.1/Qwen   02语言特征   run_experiment   PCA/聚类
  获取.py     + prompt模板    提取.py         .py           散点/树状图
```

1. **语料采集**：`01原始语料获取.py` 采集新闻和小说的原始文本
2. **AI 文本生成**：基于 NL 文本的标题/首句/词数，使用 Llama3.1 和 Qwen3-max 生成对应 AL 文本（temperature = 0.7, Top-P = 0.9）
3. **特征提取**：`02语言特征提取.py`（spaCy, NLTK, textstat）提取 53 个语言特征
4. **实验执行**：`run_experiment.py`，执行归一化、t 检验、相关矩阵、距离矩阵、PCA、聚类
5. **结果输出**：所有统计结果和图表输出至 `实验结果/` 目录

---

## 复现指南

### 环境要求

- Python 3.10+
- 依赖库：`pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `spacy`, `nltk`, `openpyxl`

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn spacy nltk openpyxl
python -m spacy download en_core_web_sm
```

### 运行实验

```bash
cd experiment/实验工具
python run_experiment.py
```

### 查看结果

所有输出位于 `experiment/实验结果/` 目录：

| 文件 | 说明 |
|------|------|
| `experiment_results.json` | 完整统计结果 |
| `normalized_features.csv` | 归一化特征矩阵 |
| `table4_correlation_matrix.csv` | 相关系数矩阵 |
| `table5_distance_matrix.csv` | 距离矩阵 |
| `AL_vs_NL_feature_comparison.csv` | AL vs NL 特征比较 |
| `pca_group_means.png` | PCA 散点图 |
| `dendrogram.png` | 层次聚类图 |

---

## License

This repository is made available for academic research and peer review purposes. Please contact the author for reuse permissions.
