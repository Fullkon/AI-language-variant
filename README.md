# AI-Language-Variant

## 人工智能语言变体：概念界定、特征分析与实证研究

本研究围绕论文《人工智能语言变体：概念界定、特征分析与实证研究》展开，通过多维度量化分析验证大语言模型生成语言（AL）是否构成一类独立的语言变体，并探究语域、地域、模型类型等因素对 AL 语言特征的影响。

---

## 研究摘要

> 大语言模型生成的语言（AL）在生成主体、演化动力等方面与人类自然语言（NL）有本质区别。本文将 AL 作为一类语言变体，通过与 NL 的多维度对比界定其内涵，并构建涵盖两类语域、两种地域英语的 NL 语料库，利用 Llama3.1 与 Qwen3-max 生成对应 AL 文本，NL 与 AL 两类文本合计 1290 篇，提取 53 个语言特征，采用差异检验、相关性分析与文本距离测量等方法进行量化对比。
>
> 结果显示：
> - AL 与 NL 高度相关（平均 r = 0.855），但非完全趋同
> - AL 内部距离均值 0.793，NL 为 0.781，二者基本一致
> - 不同大模型生成的 AL 文本特征空间距离极小，具有显著的跨模型稳定性
> - AL 与 NL 的全量距离为 0.730，差异特征数 35 个（占 66%）
> - 语域是导致内部差异的主要因素，跨语域/同语域距离比达 2.05 倍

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

**总计 9 组语言变体，1290 篇文本。**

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

## 关键实验结果

| 指标 | 数值 | 含义 |
|------|------|------|
| AL-NL 平均相关系数 | **r = 0.855** | 高度相关但非完全趋同 |
| AL-NL 全量距离 | **0.730** | 中等相似水平 |
| AL 差异特征数 | **35/53 (66.0%)** | 存在可区分边界 |
| 跨语域/同语域距离比 | **2.05 倍** | 语域是最强影响因素 |
| 跨模型 AL 相关 | **r = 0.952** | 极强跨模型稳定性 |
| 跨模型 AL 距离 | **0.452** | 模型影响微弱 |
| AL 内部距离 | **0.793** | 与 NL 内部 (0.781) 高度一致 |

### 图表输出

![PCA 散点图](实验结果/pca_group_means.png)

*PCA 二维散点图（PC1: 67.6%, PC2: 13.3%）。蓝色 = AL，红色 = NL；圆形 = 新闻，三角形 = 小说。*

![层次聚类](实验结果/dendrogram.png)

*层次聚类树状图，展示 9 个语言变体组间的距离关系。*

---

## 实验工作流

```
语料采集 → AI 文本生成 → 特征提取 → 统计分析 → 可视化
    ↓              ↓               ↓             ↓            ↓
01原始语料   Llama3.1/Qwen   02语言特征   run_experiment   PCA/聚类
  获取.py     + prompt模板    提取.py         .py           散点/树状图
```

### 详细步骤

1. **语料采集**：使用 `01原始语料获取.py` 采集新闻和小说的原始文本
2. **AI 文本生成**：基于 NL 文本的标题/首句/词数，使用 Llama3.1 和 Qwen3-max 生成对应 AL 文本（temperature = 0.7, Top-P = 0.9）
3. **特征提取**：使用 `02语言特征提取.py`（spaCy, NLTK, textstat）提取 53 个语言特征
4. **实验执行**：运行 `run_experiment.py`，执行归一化、t 检验、相关矩阵、距离矩阵、PCA 降维、层次聚类
5. **结果输出**：所有统计结果和图表输出至 `实验结果/` 目录

---

## 复现指南

### 环境要求

- Python 3.10+
- 依赖库：`pandas`, `numpy`, `scipy`, `scikit-learn`, `matplotlib`, `seaborn`, `spacy`, `nltk`, `openpyxl`, `python-docx`

```bash
pip install pandas numpy scipy scikit-learn matplotlib seaborn spacy nltk openpyxl python-docx
python -m spacy download en_core_web_sm
```

### 运行实验

```bash
cd experiment/实验工具
python run_experiment.py
```

### 查看结果

所有输出位于 `experiment/实验结果/` 目录：
- `experiment_results.json` — 完整统计结果
- `normalized_features.csv` — 归一化特征矩阵
- `table4_correlation_matrix.csv` — 相关系数矩阵
- `table5_distance_matrix.csv` — 距离矩阵
- `AL_vs_NL_feature_comparison.csv` — AL vs NL 特征比较
- `pca_group_means.png` — PCA 散点图
- `dendrogram.png` — 层次聚类图

---

## 引用

> 人工智能语言变体：概念界定、特征分析与实证研究[J]. 《外语教学与研究》（投稿中）.

---

## License

This repository is made available for academic research and peer review purposes. Please contact the author for reuse permissions.
