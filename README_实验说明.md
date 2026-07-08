# 实验数据与工具说明文档

## 项目概述

本实验围绕论文《人工智能语言变体：概念界定、特征分析与实证研究》展开，旨在通过多维度量化分析，验证大语言模型生成语言（AL）是否构成一类独立的语言变体，并探究语域、地域、模型类型等因素对 AL 语言特征的影响。

---

## 实验目录结构

```
experiment/
├── 实验报告.txt                 # 实验完成报告
├── 实验数据/                    # 核心特征数据
├── 实验工具/                    # 实验执行脚本
├── 实验结果/                    # 实验输出（矩阵、图表、统计结果）
└── 原始语料/                    # 1290 篇语料文本（9 个子目录）
    ├── AI_AmE/                  # AI 生成的美国英语新闻
    ├── AI_ChE/                  # AI 生成的中国英语新闻
    ├── AI-Novels/               # AI 生成的英文小说
    └── Human/                   # 人类撰写的文本（对照组）
```

**文件总数**：experiment 目录下共 **1291 个文件**（1 个根级文件 + 1290 个语料 txt 文件），外加实验结果图表、数据文件和实验脚本。

---

## 一、实验数据（experiment/实验数据/）

| 文件 | 格式 | 大小 | 说明 |
|------|------|------|------|
| `feature_data.xlsx` | .xlsx | 1290 行 × 60+ 列 | **核心特征数据集**，是 `\data\各组语言变体特征提取数据.xlsx` 的实验用副本。包含 1290 篇文本的 53 个语言特征值，以及 Source（AI/HU）、LLMs（Llama/Qwen）、Genre（News/Novels）、Region（AmE/ChE）、Detailed_group、filename 等元数据列。 |

**特征分类（53 个）**：

| 类别 | 数量 | 示例特征 |
|------|------|----------|
| 词汇 | 20 | avg_word_length, awl_ratio, contractions, demonstratives, first_person, modal_verbs, nominalizations, private_verbs, suasive_verbs... |
| 语法 | 18 | analytic_negation, by_passives, non_finite_verbs_freq, passive_voice_freq, past_tense, perfect_aspect, present_tense, that_deletion... |
| 句法 | 10 | absolute_construction_freq, avg_tree_depth, clause_density, conditional_clauses, noun_dependency_distance, simple_sentence_ratio... |
| 篇章 | 5 | connective_density, connective_variety, type_token_ratio, mtld_score, conjuncts |

---

## 二、实验工具（experiment/实验工具/）

### 2.1 `01原始语料获取.py`
- **功能**：原始语料采集脚本
- **技术栈**：Streamlit Web 应用 + Qwen 大模型（DashScope API）
- **输入**：网页新闻 URL
- **输出**：JSON 格式的文章内容
- **说明**：支持自动翻页和内容抓取，用于采集新闻和小说的原始文本

### 2.2 `02语言特征提取.py`
- **功能**：语言特征提取脚本（4139 行）
- **技术栈**：spaCy、NLTK、textstat、wordfreq
- **输入**：原始 .txt 语料文件
- **输出**：包含 53 个语言特征的 Excel 数据表
- **说明**：对原始文本进行词语切分、词性标注、依存句法分析，提取词汇、语法、句法、篇章四个维度的语言特征，支持因子分析、PCA 和层次聚类

### 2.3 `03特征分组统计并相关计算.py`
- **功能**：特征分组统计与相关性计算
- **输入**：特征数据 Excel 文件
- **输出**：各组特征均值和 Pearson 相关系数矩阵
- **说明**：按 Source / LLMs / Genre / Region / Detailed_group 等分组变量计算特征均值，并计算各分组间的相关系数矩阵，输出为 CSV 文件

### 2.4 `run_experiment.py`
- **功能**：**完整实验流水线主脚本**（485 行）
- **输入**：`实验数据/feature_data.xlsx`
- **输出**（全部写入 `实验结果/` 目录）：
  - `normalized_features.csv`：Min-Max 归一化后的 1290×53 特征矩阵
  - `table4_correlation_matrix.csv`：9×9 Pearson 相关系数矩阵（Table 4）
  - `table5_distance_matrix.csv`：9×9 欧氏距离矩阵（Table 5）
  - `pca_group_means.png`：PCA 二维散点图
  - `dendrogram.png`：层次聚类树状图
  - `experiment_results.json`：所有统计结果汇总 JSON
  - `AL_vs_NL_feature_comparison.csv`：AL 与 NL 逐特征比较
- **执行流程**：
  1. 加载 1290×53 特征数据
  2. Min-Max 归一化
  3. 定义 9 个语言变体组
  4. 独立样本 t 检验（9 组间共 36 对比较）
  5. 计算 9×9 Pearson 相关系数矩阵
  6. 计算 9×9 欧氏距离矩阵
  7. PCA 降维可视化（二维散点图）
  8. 层次聚类分析（树状图）
  9. 汇总输出所有统计结果

---

## 三、实验结果（experiment/实验结果/）

| 文件 | 格式 | 对应论文 | 说明 |
|------|------|----------|------|
| `normalized_features.csv` | .csv | — | 归一化后的 1290×53 特征矩阵（数据基础） |
| `table4_correlation_matrix.csv` | .csv | 论文 Table 4 | 9×9 Pearson 相关系数矩阵，反映各组语言变体间的整体相关性 |
| `table5_distance_matrix.csv` | .csv | 论文 Table 5 | 9×9 欧氏距离矩阵，反映各组语言变体间的特征空间距离 |
| `AL_vs_NL_feature_comparison.csv` | .csv | 论文 Table 3/3b | AL 与 NL 逐特征均值比较，标注显著性（p 值）和差异方向 |
| `experiment_results.json` | .json | 论文全部表格 | 完整统计结果汇总，包含关键统计量（平均相关、内部/外部距离、跨模型/跨语域距离等） |
| `pca_group_means.png` | .png | 论文可视化 | PCA 二维散点图（PC1: 67.6%，PC2: 13.3%），颜色区分 AL/HU，形状区分 News/Novels |
| `dendrogram.png` | .png | 论文可视化 | 层次聚类树状图，展示 9 个语言变体组的距离聚类关系 |


## 四、原始语料（experiment/原始语料/）

### 4.1 语料库设计

采用 **2（Source）× 2（LLMs）× 2（Region）× 2（Genre）** 的多因素实验设计：

| 组别标识 | Source | 语域 | 地域 | 模型 | 篇数 | 说明 |
|----------|--------|------|------|------|------|------|
| HU-AmE-News | Human | 新闻 | 美国英语 | — | 125 | 人类撰写的美国英语新闻 |
| HU-ChE-News | Human | 新闻 | 中国英语 | — | 125 | 人类撰写的中国英语新闻 |
| HU-Eng-Novels | Human | 小说 | 不区分 | — | 180 | 人类撰写的英文小说 |
| AI-AmE-News-Llama | AI | 新闻 | 美国英语 | Llama3.1 | 125 | Llama 生成的美国英语新闻 |
| AI-AmE-News-Qwen | AI | 新闻 | 美国英语 | Qwen3-max | 125 | Qwen 生成的美国英语新闻 |
| AI-ChE-News-Llama | AI | 新闻 | 中国英语 | Llama3.1 | 125 | Llama 生成的中国英语新闻 |
| AI-ChE-News-Qwen | AI | 新闻 | 中国英语 | Qwen3-max | 125 | Qwen 生成的中国英语新闻 |
| AI-Novels-Llama | AI | 小说 | 不区分 | Llama3.1 | 180 | Llama 生成的英文小说 |
| AI-Novels-Qwen | AI | 小说 | 不区分 | Qwen3-max | 180 | Qwen 生成的英文小说 |
| **合计** | — | — | — | — | **1290** | — |

### 4.2 语料来源

- **美国英语新闻**：MIT Technology Review、CNN Business、CNBC 等
- **中国英语新闻**：Chinadaily.com.cn、People's Daily Online 等
- **英文小说**：Royal Road 平台的开源原创作品（"DROPPED-Return of the Archmage"、"Voices Of The Eternity"、"The Queen City Siphon"、"A Wave of Life"、"The Veritas Decree"）
- **时间控制**：所有 NL 文本发布日期均在 2026 年 1 月 1 日之后，晚于所用大语言模型（Llama3.1: 2024 年发布；Qwen3-max: 2025 年发布）的训练数据截止日期，确保无数据污染。

### 4.3 AL 文本生成方式

1. 提取每篇 NL 文本的标题、首句和总词数
2. 使用统一提示词模板生成 AL 文本：

> 请续写以下文本，保持风格和逻辑一致，总长度约{word_count}个单词：  
> 标题：{title}  
> 首句：{first_sentence}  
> 要求：只输出生成内容，不输出任何解释性内容，不输出markdown标记等。

3. 模型参数：temperature = 0.7，Top-P = 0.9

### 4.4 文件命名规范

`{日期}_{文章标题}_{来源}_{模型后缀}.txt`

示例：
- `20251215_A_brief_history_of_Sam_Altman's_hype___MIT_Technology_Review_Llama.txt`
- `Ch_10-The_merry_tune_of_Gorax_the_Inmortal_-_DROPPED-Return_of_the_Archmage_Llama.txt`

---

## 五、实验工作流

```
┌─────────────────────────────────────────────────────────────────┐
│  Step 1: 语料采集                                               │
│  工具：01原始语料获取.py (Streamlit + DashScope API)              │
│  输出：原始新闻/小说 .txt 文件                                   │
├─────────────────────────────────────────────────────────────────┤
│  Step 2: AI 文本生成                                             │
│  方法：基于 NL 标题/首句/词数，使用 Llama3.1 和 Qwen3-max 生成    │
│  输出：AI 对照文本 .txt 文件                                     │
├─────────────────────────────────────────────────────────────────┤
│  Step 3: 特征提取                                               │
│  工具：02语言特征提取.py (spaCy, NLTK, textstat)                  │
│  输出：各组语言变体特征提取数据.xlsx (1290×53)                    │
├─────────────────────────────────────────────────────────────────┤
│  Step 4: 实验执行                                               │
│  工具：run_experiment.py                                        │
│  操作：归一化 → t检验 → 相关矩阵 → 距离矩阵 → PCA → 聚类          │
│  输出：normalized_features.csv, table4/5, experiment_results.json│
├─────────────────────────────────────────────────────────────────┤
```

---

## 六、data/tool 目录（上游工具库）

位于项目根目录 `..\..\data\tool\`，包含语料处理的原始工具：

| 文件 | 说明 |
|------|------|
| `01原始语料获取.py` | 原始语料采集脚本（与 experiment/实验工具/ 中同名文件功能相同） |
| `02Features.py` | 特征提取原始版本（与 experiment 中版本对应） |
| `03特征分组统计并相关计算.py` | 分组统计与相关计算原始版本 |
| `相关及聚类数据分析.py` | 相关性分析和聚类分析的方法论源文件，被 run_experiment.py 参考 |
| `特征聚类分析.py` | 特征层面的聚类分析工具 |
| `pca维度.py` | PCA 降维分析工具 |
| `js2txt.py` | JSON 到 TXT 格式转换工具（语料格式预处理） |

---

## 七、实验复现说明

要完全复现本实验，需按以下步骤操作：

1. **环境准备**：Python 3.10+，安装依赖库（spaCy, NLTK, pandas, scipy, scikit-learn, matplotlib, seaborn, openpyxl, python-docx）
2. **数据准备**：将 `\data\各组语言变体特征提取数据.xlsx` 复制为 `experiment\实验数据\feature_data.xlsx`
3. **执行实验**：运行 `experiment\实验工具\run_experiment.py`
4. **查看结果**：所有输出位于 `experiment\实验结果\` 目录


