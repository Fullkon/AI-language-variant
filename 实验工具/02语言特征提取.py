import streamlit as st
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import defaultdict
import spacy
from spacy.matcher import Matcher
import re
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import math
from scipy import stats
from statsmodels.stats.anova import anova_lm
from statsmodels.formula.api import ols
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from scipy.stats import f_oneway
import warnings
from factor_analyzer import FactorAnalyzer
from sklearn.preprocessing import StandardScaler
import scipy.cluster.hierarchy as sch
from sklearn.decomposition import PCA
import textstat
from wordfreq import word_frequency
import nltk
from nltk.corpus import stopwords
import pickle
import hashlib
import time

warnings.filterwarnings('ignore')

# 设置页面配置
st.set_page_config(
    page_title="高级语言特征分析工具",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 下载NLTK资源
try:
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
except:
    pass


# 加载Spacy模型
@st.cache_resource
def load_spacy_model():
    try:
        nlp = spacy.load("en_core_web_sm")
        return nlp
    except:
        st.error("请先安装英文模型: python -m spacy download en_core_web_sm")
        return None


nlp = load_spacy_model()

# ==================== 中国英语本土化词汇库 ====================
CHINESE_ENGLISH_LEXICON = {
    # 音译词
    "qigong", "jiaozi", "kungfu", "taiji", "yuan", "renminbi",
    # 译借词
    "four modernizations", "one country two systems", "paper tiger",
    "socialist market economy", "vegetable basket project"
}


# ==================== BIBER多维度分析器 ====================
class BiberMultiDimensionalAnalyzer:
    """Biber多维度分析器，基于Douglas Biber的MD分析框架"""

    def __init__(self):
        self.dimensions = {
            'Dimension1': '交互性 vs 信息性 (Involved vs Informational Production)',
            'Dimension2': '叙事性 vs 非叙事性 (Narrative vs Non-narrative Concerns)',
            'Dimension3': '明晰性 vs 情境依赖 (Explicit vs Situation-dependent Reference)',
            'Dimension4': '说服性 vs 非说服性 (Overt Expression of Persuasion)',
            'Dimension5': '抽象性 vs 非抽象性 (Abstract vs Non-abstract Information)'
        }

        # Biber特征定义（基于1988年研究）
        self.biber_features = {
            # 维度1特征
            'Dimension1': {
                'private_verbs': {'positives': ['think', 'believe', 'feel', 'know'], 'weight': 0.85},
                'that_deletion': {'pattern': ['that'], 'context': 'clause', 'weight': 0.82},
                'contractions': {'pattern': ["'s", "'re", "'ve", "'ll", "n't"], 'weight': 0.79},
                'present_tense': {'pos': ['VBZ', 'VBP'], 'weight': 0.76},
                'second_person': {'pos': ['PRP'], 'texts': ['you', 'your', 'yours'], 'weight': 0.73},
                'do_as_pro_verb': {'pattern': ['do', 'does', 'did'], 'context': 'pro-verb', 'weight': 0.71},
                'analytic_negation': {'pattern': ['not', "n't"], 'weight': 0.69},
                'demonstratives': {'pos': ['DT'], 'texts': ['this', 'that', 'these', 'those'], 'weight': 0.67},
                'general_emphatics': {'pos': ['RB'], 'texts': ['really', 'very', 'so', 'quite'], 'weight': 0.65},
                'first_person': {'pos': ['PRP'], 'texts': ['I', 'me', 'my', 'mine', 'we', 'us', 'our', 'ours'],
                                 'weight': 0.63}
            },

            # 维度2特征
            'Dimension2': {
                'past_tense': {'pos': ['VBD'], 'weight': 0.89},
                'third_person_pronouns': {'pos': ['PRP'],
                                          'texts': ['he', 'him', 'his', 'she', 'her', 'it', 'its', 'they', 'them',
                                                    'their'], 'weight': 0.86},
                'perfect_aspect': {'pattern': ['have', 'has', 'had'], 'context': 'auxiliary', 'weight': 0.84},
                'public_verbs': {'positives': ['say', 'tell', 'ask', 'announce', 'declare'], 'weight': 0.81},
                'synthetic_negation': {'pattern': ['no', 'neither', 'nor', 'never'], 'weight': 0.78},
                'present_participle': {'pos': ['VBG'], 'weight': 0.75},
                'attributive_adjectives': {'pos': ['JJ'], 'context': 'attributive', 'weight': 0.72}
            },

            # 维度3特征
            'Dimension3': {
                'wh_relative_clauses': {'pattern': ['which', 'who', 'whom', 'whose', 'where', 'when'],
                                        'context': 'relative', 'weight': 0.87},
                'prepositional_phrases': {'pos': ['IN'], 'weight': 0.85},
                'nominalizations': {'suffixes': ['tion', 'sion', 'ment', 'ness', 'ity', 'ance', 'ence'],
                                    'weight': 0.83},
                'attributive_adjectives': {'pos': ['JJ'], 'context': 'attributive', 'weight': 0.80},
                'type_token_ratio': {'metric': 'ttr', 'weight': 0.77},
                'word_length': {'metric': 'avg_word_length', 'weight': 0.74}
            },

            # 维度4特征
            'Dimension4': {
                'conjuncts': {'pos': ['RB'],
                              'texts': ['therefore', 'however', 'nevertheless', 'moreover', 'furthermore'],
                              'weight': 0.86},
                'modal_verbs': {'pos': ['MD'], 'weight': 0.83},
                'suasive_verbs': {'positives': ['suggest', 'recommend', 'propose', 'advise', 'urge'], 'weight': 0.81},
                'conditional_clauses': {'pattern': ['if', 'unless', 'provided', 'assuming'], 'weight': 0.78},
                'necessity_modals': {'pattern': ['must', 'should', 'ought', 'need'], 'weight': 0.76},
                'predictive_modals': {'pattern': ['will', 'would', 'shall'], 'weight': 0.73}
            },

            # 维度5特征
            'Dimension5': {
                'passives': {'pos': ['VBN'], 'context': 'passive', 'weight': 0.88},
                'past_participle': {'pos': ['VBN'], 'context': 'non-passive', 'weight': 0.85},
                'by_passives': {'pattern': ['by'], 'context': 'passive', 'weight': 0.83},
                'past_participle_clauses': {'pos': ['VBN'], 'context': 'clausal', 'weight': 0.80},
                'other_nominalizations': {
                    'suffixes': ['age', 'al', 'ance', 'ence', 'ancy', 'ency', 'dom', 'hood', 'ism', 'ist', 'ity',
                                 'ment', 'ness', 'ship', 'tion', 'sion', 'ure'], 'weight': 0.77},
                'conjuncts_d5': {'pos': ['RB'], 'texts': ['thus', 'hence', 'consequently'], 'weight': 0.74}
            }
        }

    def extract_biber_features(self, text, doc=None):
        """提取Biber分析的所有特征"""
        if doc is None:
            doc = nlp(text)

        features = {}

        # 维度1：交互性 vs 信息性
        features.update(self._extract_dimension1_features(doc))

        # 维度2：叙事性 vs 非叙事性
        features.update(self._extract_dimension2_features(doc))

        # 维度3：明晰性 vs 情境依赖
        features.update(self._extract_dimension3_features(doc, text))

        # 维度4：说服性 vs 非说服性
        features.update(self._extract_dimension4_features(doc))

        # 维度5：抽象性 vs 非抽象性
        features.update(self._extract_dimension5_features(doc))

        return features

    def _extract_dimension1_features(self, doc):
        """提取维度1特征"""
        features = {}
        tokens = [token for token in doc]

        # 私动词
        private_verbs = ['think', 'believe', 'feel', 'know', 'understand', 'mean']
        features['private_verbs'] = sum(1 for token in tokens if token.lemma_.lower() in private_verbs)

        # that省略检测（简化版）
        features['that_deletion'] = self._count_that_deletion(doc)

        # 缩略形式
        contractions = ["'s", "'re", "'ve", "'ll", "n't"]
        features['contractions'] = sum(1 for token in tokens if token.text.lower() in contractions)

        # 现在时动词
        features['present_tense'] = sum(1 for token in tokens if token.tag_ in ['VBZ', 'VBP'] and token.pos_ == 'VERB')

        # 第二人称代词
        second_person = ['you', 'your', 'yours', 'yourself', 'yourselves']
        features['second_person'] = sum(1 for token in tokens if token.text.lower() in second_person)

        # Do作代词（简化检测）
        features['do_as_pro_verb'] = sum(1 for token in tokens if token.lemma_.lower() == 'do' and token.dep_ == 'ROOT')

        # 分析性否定
        features['analytic_negation'] = sum(1 for token in tokens if token.text.lower() in ['not', "n't"])

        # 指示词
        demonstratives = ['this', 'that', 'these', 'those']
        features['demonstratives'] = sum(1 for token in tokens if token.text.lower() in demonstratives)

        # 强调词
        emphatics = ['really', 'very', 'so', 'quite', 'absolutely', 'extremely', 'totally']
        features['general_emphatics'] = sum(1 for token in tokens if token.text.lower() in emphatics)

        # 第一人称代词
        first_person = ['i', 'me', 'my', 'mine', 'we', 'us', 'our', 'ours']
        features['first_person'] = sum(1 for token in tokens if token.text.lower() in first_person)

        return features

    def _extract_dimension2_features(self, doc):
        """提取维度2特征"""
        features = {}
        tokens = [token for token in doc]

        # 过去时
        features['past_tense'] = sum(1 for token in tokens if token.tag_ == 'VBD' and token.pos_ == 'VERB')

        # 第三人称代词
        third_person = ['he', 'him', 'his', 'she', 'her', 'hers', 'it', 'its', 'they', 'them', 'their', 'theirs']
        features['third_person_pronouns'] = sum(1 for token in tokens if token.text.lower() in third_person)

        # 完成体
        features['perfect_aspect'] = self._count_perfect_aspect(doc)

        # 公共动词
        public_verbs = ['say', 'tell', 'ask', 'announce', 'declare', 'report', 'state', 'mention']
        features['public_verbs'] = sum(1 for token in tokens if token.lemma_.lower() in public_verbs)

        # 合成否定
        synthetic_neg = ['no', 'neither', 'nor', 'never', 'none']
        features['synthetic_negation'] = sum(1 for token in tokens if token.text.lower() in synthetic_neg)

        # 现在分词
        features['present_participle'] = sum(1 for token in tokens if token.tag_ == 'VBG' and token.pos_ == 'VERB')

        # 定语形容词
        features['attributive_adjectives_dim2'] = sum(
            1 for token in tokens if token.pos_ == 'ADJ' and token.dep_ in ['amod', 'compound'])

        return features

    def _extract_dimension3_features(self, doc, text):
        """提取维度3特征"""
        features = {}
        tokens = [token for token in doc]

        # WH关系从句
        wh_relatives = ['which', 'who', 'whom', 'whose', 'where', 'when']
        features['wh_relative_clauses'] = sum(
            1 for token in tokens if token.text.lower() in wh_relatives and token.dep_ == 'relcl')

        # 介词短语
        features['prepositional_phrases'] = sum(1 for token in tokens if token.pos_ == 'ADP')

        # 名词化
        nominalization_suffixes = ['tion', 'sion', 'ment', 'ness', 'ity', 'ance', 'ence', 'acy', 'cy', 'dom', 'hood',
                                   'ism', 'ist', 'ity', 'ment', 'ness', 'ship', 'ty', 'ure']
        features['nominalizations'] = sum(
            1 for token in tokens if any(token.text.lower().endswith(suffix) for suffix in nominalization_suffixes))

        # 定语形容词（维度3）
        features['attributive_adjectives_dim3'] = sum(
            1 for token in tokens if token.pos_ == 'ADJ' and token.dep_ == 'amod')

        # 类符形符比
        words = [token.text.lower() for token in tokens if token.is_alpha]
        features['type_token_ratio'] = len(set(words)) / len(words) if words else 0

        # 平均词长
        features['word_length'] = sum(len(token.text) for token in tokens if token.is_alpha) / len(
            [t for t in tokens if t.is_alpha]) if any(t.is_alpha for t in tokens) else 0

        return features

    def _extract_dimension4_features(self, doc):
        """提取维度4特征"""
        features = {}
        tokens = [token for token in doc]

        # 连接状语
        conjuncts = ['therefore', 'however', 'nevertheless', 'moreover', 'furthermore', 'thus', 'hence', 'consequently',
                     'accordingly']
        features['conjuncts'] = sum(1 for token in tokens if token.text.lower() in conjuncts)

        # 情态动词
        features['modal_verbs'] = sum(1 for token in tokens if token.tag_ == 'MD')

        # 劝说性动词
        suasive_verbs = ['suggest', 'recommend', 'propose', 'advise', 'urge', 'insist', 'demand', 'require']
        features['suasive_verbs'] = sum(1 for token in tokens if token.lemma_.lower() in suasive_verbs)

        # 条件从句
        conditionals = ['if', 'unless', 'provided', 'assuming', 'given']
        features['conditional_clauses'] = sum(
            1 for token in tokens if token.text.lower() in conditionals and token.dep_ in ['mark', 'advcl'])

        # 必要性情态
        necessity_modals = ['must', 'should', 'ought', 'need']
        features['necessity_modals'] = sum(1 for token in tokens if token.text.lower() in necessity_modals)

        # 预测性情态
        predictive_modals = ['will', 'would', 'shall']
        features['predictive_modals'] = sum(1 for token in tokens if token.text.lower() in predictive_modals)

        return features

    def _extract_dimension5_features(self, doc):
        """提取维度5特征"""
        features = {}
        tokens = [token for token in doc]

        # 被动语态
        features['passives'] = self._count_passives(doc)

        # 过去分词
        features['past_participle'] = sum(1 for token in tokens if token.tag_ == 'VBN' and token.pos_ == 'VERB')

        # By被动
        features['by_passives'] = sum(
            1 for token in tokens if token.text.lower() == 'by' and self._is_by_passive(token, doc))

        # 过去分词从句
        features['past_participle_clauses'] = sum(
            1 for token in tokens if token.tag_ == 'VBN' and token.dep_ in ['acl', 'advcl'])

        # 其他名词化
        other_nominalizations = ['age', 'al', 'ance', 'ence', 'ancy', 'ency', 'dom', 'hood', 'ism', 'ist', 'ity',
                                 'ment', 'ness', 'ship', 'tion', 'sion', 'ure']
        features['other_nominalizations'] = sum(
            1 for token in tokens if any(token.text.lower().endswith(suffix) for suffix in other_nominalizations))

        # 连接状语（维度5）
        conjuncts_d5 = ['thus', 'hence', 'consequently', 'accordingly']
        features['conjuncts_d5'] = sum(1 for token in tokens if token.text.lower() in conjuncts_d5)

        return features

    def _count_that_deletion(self, doc):
        """检测that省略（简化版）"""
        count = 0
        for sent in doc.sents:
            sent_text = sent.text.lower()
            # 检测可能省略that的位置（动词+从句）
            verbs = ['think', 'believe', 'say', 'know', 'feel']
            for verb in verbs:
                if verb in sent_text:
                    # 简化检测：检查动词后是否直接跟从句
                    count += 0.5  # 简化估计
        return count

    def _count_perfect_aspect(self, doc):
        """检测完成体"""
        count = 0
        tokens = list(doc)
        for i, token in enumerate(tokens):
            if token.lemma_.lower() in ['have', 'has', 'had'] and token.pos_ == 'AUX':
                # 检查后面是否有过去分词
                if i + 1 < len(tokens) and tokens[i + 1].tag_ == 'VBN':
                    count += 1
        return count

    def _count_passives(self, doc):
        """检测被动语态"""
        count = 0
        for token in doc:
            if token.dep_ == 'auxpass' or token.tag_ == 'VBN' and self._is_passive_voice(token):
                count += 1
        return count

    def _is_passive_voice(self, token):
        """判断是否为被动语态"""
        for child in token.children:
            if child.dep_ == 'auxpass':
                return True
        return False

    def _is_by_passive(self, token, doc):
        """判断是否为by被动"""
        # 检查by是否在被动结构中
        for child in token.children:
            if child.dep_ == 'agent':
                return True
        return False

    def calculate_dimension_scores(self, features, normalize=True):
        """计算维度得分"""
        dimension_scores = {}

        for dim_name, dim_features in self.biber_features.items():
            score = 0
            total_weight = 0

            for feature_name, feature_config in dim_features.items():
                if feature_name in features:
                    # 获取特征值
                    feature_value = features[feature_name]

                    # 标准化处理（基于典型文本长度）
                    if normalize and 'weight' in feature_config:
                        # 简单的标准化：除以100（假设文本长度约100词）
                        normalized_value = feature_value / 100.0
                    else:
                        normalized_value = feature_value

                    # 加权得分
                    weight = feature_config.get('weight', 1.0)
                    score += normalized_value * weight
                    total_weight += weight

            # 计算平均得分
            if total_weight > 0:
                dimension_scores[dim_name] = score / total_weight
            else:
                dimension_scores[dim_name] = 0

        return dimension_scores

    def interpret_dimension_scores(self, dimension_scores):
        """解释维度得分"""
        interpretations = {}

        for dim, score in dimension_scores.items():
            if dim == 'Dimension1':
                if score > 0.5:
                    interpretations[dim] = f"交互性特征强 (得分: {score:.3f}) - 对话式、口语化、人际互动特征明显"
                else:
                    interpretations[dim] = f"信息性特征强 (得分: {score:.3f}) - 信息密集、正式、事实性特征明显"

            elif dim == 'Dimension2':
                if score > 0.5:
                    interpretations[dim] = f"叙事性特征强 (得分: {score:.3f}) - 时间顺序、事件描述、故事性特征明显"
                else:
                    interpretations[dim] = f"非叙事性特征强 (得分: {score:.3f}) - 说明性、解释性、非时间性特征明显"

            elif dim == 'Dimension3':
                if score > 0.5:
                    interpretations[dim] = f"明晰性特征强 (得分: {score:.3f}) - 指代明确、结构清晰、上下文独立特征明显"
                else:
                    interpretations[dim] = f"情境依赖特征强 (得分: {score:.3f}) - 上下文依赖、隐含信息、情境化特征明显"

            elif dim == 'Dimension4':
                if score > 0.5:
                    interpretations[dim] = f"说服性特征强 (得分: {score:.3f}) - 劝说、论证、观点表达特征明显"
                else:
                    interpretations[dim] = f"非说服性特征强 (得分: {score:.3f}) - 中立、描述性、事实陈述特征明显"

            elif dim == 'Dimension5':
                if score > 0.5:
                    interpretations[dim] = f"抽象性特征强 (得分: {score:.3f}) - 抽象概念、理论化、概括性特征明显"
                else:
                    interpretations[dim] = f"非抽象性特征强 (得分: {score:.3f}) - 具体、实例化、操作性特征明显"

        return interpretations

    def create_biber_profile(self, dimension_scores):
        """创建Biber维度剖面图"""
        fig = go.Figure()

        dimensions = list(dimension_scores.keys())
        scores = list(dimension_scores.values())

        # 创建雷达图
        fig.add_trace(go.Scatterpolar(
            r=scores + [scores[0]],  # 闭合雷达图
            theta=dimensions + [dimensions[0]],
            fill='toself',
            name='Biber维度剖面',
            line=dict(color='royalblue', width=2),
            fillcolor='rgba(65, 105, 225, 0.3)'
        ))

        fig.update_layout(
            polar=dict(
                radialaxis=dict(
                    visible=True,
                    range=[0, 1],
                    tickfont=dict(size=10)
                ),
                angularaxis=dict(
                    tickfont=dict(size=11)
                )
            ),
            title=dict(
                text='Biber多维度分析剖面图',
                font=dict(size=16)
            ),
            height=500,
            showlegend=True,
            margin=dict(l=80, r=80, t=80, b=80)
        )

        return fig


# ==================== 词汇复杂度分析器 ====================
class LexicalSophisticationAnalyzer:
    def __init__(self):
        # 加载词汇表文件
        self.stopwords = set()
        self.awl_words = set()
        self.basic_vocab = set()
        self.connectives_dict = {}

        # 从文件加载词汇表
        self.load_vocabulary_files()

    def load_vocabulary_files(self):
        """从文件加载各种词汇表"""
        try:
            # 加载停用词
            self.stopwords = set(stopwords.words('english'))
        except:
            self.stopwords = {'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i',
                              'it', 'for', 'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at',
                              'this', 'but', 'his', 'by', 'from', 'they', 'we', 'say', 'her', 'she',
                              'or', 'an', 'will', 'my', 'one', 'all', 'would', 'there', 'their'}

        # 加载学术词汇表 (AWL)
        try:
            awl_path = "resources/awl_words.txt"
            if os.path.exists(awl_path):
                with open(awl_path, 'r', encoding='utf-8') as f:
                    self.awl_words = set(line.strip().lower() for line in f if line.strip())
                    print ("AWL loaded!\n")
            else:
                # 备用：内置常见的学术词汇
                self.awl_words = {
                    'analyze', 'approach', 'area', 'assess', 'assume', 'authority',
                    'available', 'benefit', 'concept', 'consist', 'constitute',
                    'context', 'contract', 'create', 'data', 'define', 'derive',
                    'distribute', 'economy', 'environment', 'establish', 'estimate',
                    'evident', 'export', 'factor', 'finance', 'formula', 'function',
                    'identify', 'income', 'indicate', 'individual', 'interpret',
                    'involve', 'issue', 'labour', 'legal', 'legislate', 'major',
                    'method', 'occur', 'percent', 'period', 'policy', 'principle',
                    'proceed', 'process', 'require', 'research', 'respond', 'role',
                    'section', 'sector', 'significant', 'similar', 'source', 'specific',
                    'structure', 'theory', 'vary', 'achieve', 'acquisition', 'administration',
                    'affect', 'appropriate', 'aspect', 'assistance', 'category',
                    'chapter', 'commission', 'community', 'complex', 'computer',
                    'conclusion', 'conduct', 'consequences', 'construction', 'consumer',
                    'credit', 'culture', 'design', 'distinction', 'element', 'equation',
                    'evaluation', 'feature', 'final', 'focus', 'impact', 'injury',
                    'institute', 'investment', 'item', 'journal', 'maintenance',
                    'normal', 'obtain', 'participate', 'perceive', 'positive',
                    'potential', 'previous', 'primary', 'purchase', 'range',
                    'region', 'regulation', 'relevant', 'resident', 'resource',
                    'restrict', 'secure', 'seek', 'select', 'site', 'strategy',
                    'survey', 'text', 'traditional', 'transfer'
                }
        except Exception as e:
            st.warning(f"加载学术词汇表时出错: {str(e)}")
            self.awl_words = set()

        # 加载基础词汇表
        try:
            basic_path = "resources/common_words.txt"
            if os.path.exists(basic_path):
                with open(basic_path, 'r', encoding='utf-8') as f:
                    self.basic_vocab = set(line.strip().lower() for line in f if line.strip())
            else:
                # 备用：CEFR A1-B1基础词汇
                self.basic_vocab = {
                    'the', 'be', 'to', 'of', 'and', 'a', 'in', 'that', 'have', 'i',
                    'it', 'for', 'not', 'on', 'with', 'he', 'as', 'you', 'do', 'at',
                    'this', 'but', 'his', 'by', 'from', 'they', 'we', 'say', 'her', 'she',
                    'or', 'an', 'will', 'my', 'one', 'all', 'would', 'there', 'their',
                    'what', 'so', 'up', 'out', 'if', 'about', 'who', 'get', 'which',
                    'go', 'me', 'when', 'make', 'can', 'like', 'time', 'no', 'just',
                    'him', 'know', 'take', 'people', 'into', 'year', 'your', 'good',
                    'some', 'could', 'them', 'see', 'other', 'than', 'then', 'now',
                    'look', 'only', 'come', 'its', 'over', 'think', 'also', 'back',
                    'after', 'use', 'two', 'how', 'our', 'work', 'first', 'well',
                    'way', 'even', 'new', 'want', 'because', 'any', 'these', 'give',
                    'day', 'most', 'us', 'person', 'also', 'each', 'many', 'then',
                    'them', 'these', 'two', 'may', 'down', 'side', 'been', 'now',
                    'find', 'any', 'new', 'work', 'part', 'take', 'get', 'place', 'made',
                    'live', 'where', 'after', 'back', 'little', 'only', 'round', 'man',
                    'year', 'came', 'show', 'every', 'good', 'me', 'give', 'our', 'under',
                    'name', 'very', 'through', 'just', 'form', 'sentence', 'great', 'think',
                    'say', 'help', 'low', 'line', 'differ', 'turn', 'cause', 'much', 'mean',
                    'before', 'move', 'right', 'boy', 'old', 'too', 'same', 'tell', 'does',
                    'set', 'three', 'want', 'air', 'well', 'also', 'play', 'small', 'end',
                    'put', 'home', 'read', 'hand', 'port', 'large', 'spell', 'add', 'even',
                    'land', 'here', 'must', 'big', 'high', 'such', 'follow', 'act', 'why',
                    'ask', 'men', 'change', 'went', 'light', 'kind', 'off', 'need', 'house',
                    'picture', 'try', 'us', 'again', 'animal', 'point', 'mother', 'world',
                    'near', 'build', 'self', 'earth', 'father', 'head', 'stand', 'own', 'page',
                    'should', 'country', 'found', 'answer', 'school', 'grow', 'study', 'still',
                    'learn', 'plant', 'cover', 'food', 'sun', 'four', 'between', 'state', 'keep',
                    'eye', 'never', 'last', 'let', 'thought', 'city', 'tree', 'cross', 'farm',
                    'hard', 'start', 'might', 'story', 'saw', 'far', 'sea', 'draw', 'left',
                    'late', 'run', 'don\'t', 'while', 'press', 'close', 'night', 'real', 'life',
                    'few', 'north', 'book', 'carry', 'took', 'science', 'eat', 'room', 'friend',
                    'began', 'idea', 'fish', 'mountain', 'stop', 'once', 'base', 'hear', 'horse',
                    'cut', 'sure', 'watch', 'color', 'face', 'wood', 'main', 'open', 'seem',
                    'together', 'next', 'white', 'children', 'begin', 'got', 'walk', 'example',
                    'ease', 'paper', 'group', 'always', 'music', 'those', 'both', 'mark', 'often',
                    'letter', 'until', 'mile', 'river', 'car', 'feet', 'care', 'second', 'enough',
                    'plain', 'girl', 'usual', 'young', 'ready', 'above', 'ever', 'red', 'list',
                    'though', 'feel', 'talk', 'bird', 'soon', 'body', 'dog', 'family', 'direct',
                    'pose', 'leave', 'song', 'measure', 'door', 'product', 'black', 'short', 'numeral',
                    'class', 'wind', 'question', 'happen', 'complete', 'ship', 'area', 'half',
                    'rock', 'order', 'fire', 'south', 'problem', 'piece', 'told', 'knew', 'pass',
                    'since', 'top', 'whole', 'king', 'street', 'inch', 'multiply', 'nothing', 'course',
                    'stay', 'wheel', 'full', 'force', 'blue', 'object', 'decide', 'surface', 'deep',
                    'moon', 'island', 'foot', 'system', 'busy', 'test', 'record', 'boat', 'common',
                    'gold', 'possible', 'plane', 'stead', 'dry', 'wonder', 'laugh', 'thousand', 'ago',
                    'ran', 'check', 'game', 'shape', 'equate', 'hot', 'miss', 'brought', 'heat',
                    'snow', 'tire', 'bring', 'yes', 'distant', 'fill', 'east', 'paint', 'language',
                    'among', 'unit', 'power', 'town', 'fine', 'certain', 'fly', 'fall', 'lead',
                    'cry', 'dark', 'machine', 'note', 'wait', 'plan', 'figure', 'star', 'box',
                    'noun', 'field', 'rest', 'correct', 'able', 'pound', 'done', 'beauty', 'drive',
                    'stood', 'contain', 'front', 'teach', 'week', 'final', 'gave', 'green', 'oh',
                    'quick', 'develop', 'ocean', 'warm', 'free', 'minute', 'strong', 'special',
                    'mind', 'behind', 'clear', 'tail', 'produce', 'fact', 'space', 'heard', 'best',
                    'hour', 'better', 'true', 'during', 'hundred', 'five', 'remember', 'step',
                    'early', 'hold', 'west', 'ground', 'interest', 'reach', 'fast', 'verb', 'sing',
                    'listen', 'six', 'table', 'travel', 'less', 'morning', 'ten', 'simple', 'several',
                    'vowel', 'toward', 'war', 'lay', 'against', 'pattern', 'slow', 'center', 'love',
                    'person', 'money', 'serve', 'appear', 'road', 'map', 'rain', 'rule', 'govern',
                    'pull', 'cold', 'notice', 'voice', 'energy', 'hunt', 'probable', 'bed', 'brother',
                    'egg', 'ride', 'cell', 'believe', 'perhaps', 'pick', 'sudden', 'count', 'square',
                    'reason', 'length', 'represent', 'art', 'subject', 'region', 'size', 'vary',
                    'settle', 'speak', 'weight', 'general', 'ice', 'matter', 'circle', 'pair',
                    'include', 'divide', 'syllable', 'felt', 'grand', 'ball', 'yet', 'wave',
                    'drop', 'heart', 'am', 'present', 'heavy', 'dance', 'engine', 'position',
                    'arm', 'wide', 'sail', 'material', 'fraction', 'forest', 'sit', 'race',
                    'window', 'store', 'summer', 'train', 'sleep', 'prove', 'lone', 'leg',
                    'exercise', 'wall', 'catch', 'mount', 'wish', 'sky', 'board', 'joy',
                    'winter', 'sat', 'written', 'wild', 'instrument', 'kept', 'glass', 'grass',
                    'cow', 'job', 'edge', 'sign', 'visit', 'past', 'soft', 'fun', 'bright',
                    'gas', 'weather', 'month', 'million', 'bear', 'finish', 'happy', 'hope',
                    'flower', 'clothes', 'strange', 'gone', 'trade', 'melody', 'trip', 'office',
                    'receive', 'row', 'mouth', 'exact', 'symbol', 'die', 'least', 'trouble',
                    'shout', 'except', 'wrote', 'seed', 'tone', 'join', 'suggest', 'clean',
                    'break', 'lady', 'yard', 'rise', 'bad', 'blow', 'oil', 'blood', 'touch',
                    'grew', 'cent', 'mix', 'team', 'wire', 'cost', 'lost', 'brown', 'wear',
                    'garden', 'equal', 'sent', 'choose', 'fell', 'fit', 'flow', 'fair', 'bank',
                    'collect', 'save', 'control', 'decimal', 'ear', 'else', 'quite', 'broke',
                    'case', 'middle', 'kill', 'son', 'lake', 'moment', 'scale', 'loud',
                    'spring', 'observe', 'child', 'straight', 'consonant', 'nation', 'dictionary',
                    'milk', 'speed', 'method', 'organ', 'pay', 'age', 'section', 'dress',
                    'cloud', 'surprise', 'quiet', 'stone', 'tiny', 'climb', 'cool', 'design',
                    'poor', 'lot', 'experiment', 'bottom', 'key', 'iron', 'single', 'stick',
                    'flat', 'twenty', 'skin', 'smile', 'crease', 'hole', 'jump', 'baby', 'eight',
                    'village', 'meet', 'root', 'buy', 'raise', 'solve', 'metal', 'whether',
                    'push', 'seven', 'paragraph', 'third', 'shall', 'held', 'hair', 'describe',
                    'cook', 'floor', 'either', 'result', 'burn', 'hill', 'safe', 'cat', 'century',
                    'consider', 'type', 'law', 'bit', 'coast', 'copy', 'phrase', 'silent',
                    'tall', 'sand', 'soil', 'roll', 'temperature', 'finger', 'industry', 'value',
                    'fight', 'lie', 'beat', 'excite', 'natural', 'view', 'sense', 'capital',
                    'won\'t', 'chair', 'danger', 'fruit', 'rich', 'thick', 'soldier', 'process',
                    'operate', 'practice', 'separate', 'difficult', 'doctor', 'please', 'protect',
                    'noon', 'crop', 'modern', 'element', 'hit', 'student', 'corner', 'party',
                    'supply', 'whose', 'locate', 'ring', 'character', 'insect', 'caught', 'period',
                    'indicate', 'radio', 'spoke', 'atom', 'human', 'history', 'effect', 'electric',
                    'expect', 'bone', 'rail', 'imagine', 'provide', 'agree', 'thus', 'gentle',
                    'woman', 'captain', 'guess', 'necessary', 'sharp', 'wing', 'create', 'neighbor',
                    'wash', 'bat', 'rather', 'crowd', 'corn', 'compare', 'poem', 'string', 'bell',
                    'depend', 'meat', 'rub', 'tube', 'famous', 'dollar', 'stream', 'fear', 'sight',
                    'thin', 'triangle', 'planet', 'hurry', 'chief', 'colony', 'clock', 'mine',
                    'tie', 'enter', 'major', 'fresh', 'search', 'send', 'yellow', 'gun', 'allow',
                    'print', 'dead', 'spot', 'desert', 'suit', 'current', 'lift', 'rose',
                    'arrive', 'master', 'track', 'parent', 'shore', 'division', 'sheet', 'substance',
                    'favor', 'connect', 'post', 'spend', 'chord', 'fat', 'glad', 'original', 'share',
                    'station', 'dad', 'bread', 'charge', 'proper', 'bar', 'offer', 'segment',
                    'slave', 'duck', 'instant', 'market', 'degree', 'populate', 'chick', 'dear',
                    'enemy', 'reply', 'drink', 'occur', 'support', 'speech', 'nature', 'range',
                    'steam', 'motion', 'path', 'liquid', 'log', 'meant', 'quotient', 'teeth',
                    'shell', 'neck'
                }
        except Exception as e:
            st.warning(f"加载基础词汇表时出错: {str(e)}")
            self.basic_vocab = set()

        # 加载连接词表
        try:
            conn_path = "resources/connectives.txt"
            if os.path.exists(conn_path):
                self.connectives_dict = self._load_connectives_from_file(conn_path)
            else:
                # 备用：内置连接词分类
                self.connectives_dict = {
                    'additive': ['and', 'also', 'moreover', 'furthermore', 'in addition', 'besides'],
                    'adversative': ['but', 'however', 'nevertheless', 'nonetheless', 'yet', 'although'],
                    'causal': ['because', 'since', 'as', 'so', 'therefore', 'thus', 'consequently'],
                    'temporal': ['then', 'next', 'afterwards', 'subsequently', 'meanwhile'],
                    'exemplification': ['for example', 'for instance', 'such as', 'namely'],
                    'advanced': ['notwithstanding', 'conversely', 'accordingly', 'henceforth']
                }
        except Exception as e:
            st.warning(f"加载连接词表时出错: {str(e)}")
            self.connectives_dict = {}

    def _load_connectives_from_file(self, filepath):
        """从文件加载连接词分类"""
        connectives = {}
        current_category = None

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    if line.startswith('[') and line.endswith(']'):
                        current_category = line[1:-1]
                        connectives[current_category] = []
                    elif current_category:
                        connectives[current_category].append(line)
        except Exception as e:
            st.warning(f"解析连接词文件时出错: {str(e)}")

        return connectives

    def analyze_text_lexical(self, text):
        """分析文本的词汇复杂度"""
        doc = nlp(text)

        # 提取所有非停用词的词汇
        words = [token.text.lower() for token in doc
                 if token.is_alpha and token.text.lower() not in self.stopwords]

        total_words = len(words)
        if total_words == 0:
            return {
                'awl_ratio': 0,
                'off_list_ratio': 0,
                'lexical_density': 0,
                'rare_word_ratio': 0
            }

        # 1. 学术词汇比例
        awl_count = sum(1 for w in words if w in self.awl_words)
        awl_ratio = awl_count / total_words if total_words > 0 else 0

        # 2. 非常用词汇比例 (Off-list words)
        off_list_count = sum(1 for w in words if w not in self.basic_vocab)
        off_list_ratio = off_list_count / total_words if total_words > 0 else 0

        # 3. 词汇密度 (实词比例)
        content_words = [token for token in doc if token.pos_ in ['NOUN', 'VERB', 'ADJ', 'ADV']]
        lexical_density = len(content_words) / len(doc) if len(doc) > 0 else 0

        # 4. 罕见词比例 (使用词频信息，简化版)
        rare_word_ratio = 0
        try:
            rare_threshold = 1e-6  # 频率低于此值的词为罕见词
            rare_count = sum(1 for w in words if word_frequency(w, 'en') < rare_threshold)
            rare_word_ratio = rare_count / total_words if total_words > 0 else 0
        except:
            # 备用方法：基于词汇表判断
            rare_count = sum(1 for w in words if w not in self.basic_vocab and w not in self.awl_words)
            rare_word_ratio = rare_count / total_words if total_words > 0 else 0

        return {
            'awl_ratio': round(awl_ratio, 4),
            'off_list_ratio': round(off_list_ratio, 4),
            'lexical_density': round(lexical_density, 4),
            'rare_word_ratio': round(rare_word_ratio, 4)
        }


# ==================== 衔接与连贯分析器 ====================
class CohesionAnalyzer:
    def __init__(self, lexical_analyzer=None):
        self.lexical_analyzer = lexical_analyzer or LexicalSophisticationAnalyzer()
        self.connectives = self.lexical_analyzer.connectives_dict

    def analyze_cohesion(self, text):
        """分析文本的衔接与连贯"""
        doc = nlp(text)
        sentences = list(doc.sents)

        if len(sentences) == 0:
            return {
                'connective_density': 0,
                'advanced_connective_ratio': 0,
                'connective_variety': 0,
                'connective_distribution': {}
            }

        # 统计各类连接词
        connective_counts = {category: 0 for category in self.connectives}
        total_connectives = 0

        for sent in sentences:
            sent_text = sent.text.lower()
            for category, words in self.connectives.items():
                for word in words:
                    # 检查连接词是否出现在句子中（精确匹配）
                    if re.search(r'\b' + re.escape(word) + r'\b', sent_text):
                        connective_counts[category] += 1
                        total_connectives += 1

        # 连接词密度（每句的连接词数量）
        connective_density = total_connectives / len(sentences) if len(sentences) > 0 else 0

        # 高级连接词比例
        advanced_count = connective_counts.get('advanced', 0)
        advanced_ratio = advanced_count / total_connectives if total_connectives > 0 else 0

        # 连接词多样性（使用的不同连接词类型）
        used_categories = sum(1 for count in connective_counts.values() if count > 0)
        connective_variety = used_categories / len(self.connectives) if self.connectives else 0

        return {
            'connective_density': round(connective_density, 4),
            'advanced_connective_ratio': round(advanced_ratio, 4),
            'connective_variety': round(connective_variety, 4),
            'connective_distribution': connective_counts
        }


# ==================== 拟人性分析器 ====================
class HumanLikenessAnalyzer:
    def __init__(self):
        self.initialize_metrics()

    def initialize_metrics(self):
        """初始化AI特征检测器"""
        # AI典型特征模式
        self.ai_patterns = [
            r'as an AI', r'artificial intelligence', r'language model',
            r'I am trained', r'my capabilities', r'please note that',
            r'it is important to', r'keep in mind', r'however, it is',
            r'on the other hand', r'in conclusion', r'to sum up',
            r'it is worth noting', r'additionally', r'furthermore',
            r'moreover', r'consequently', r'therefore', r'thus',
            r'as a result', r'in summary', r'overall', r'in general'
        ]

        # 人类典型特征（情感表达、口语化等）
        self.human_patterns = [
            r'I feel', r'personally', r'in my opinion', r'to be honest',
            r'frankly speaking', r'you know', r'well,', r'actually',
            r'guess what', r'by the way', r'I think', r'I believe',
            r'in my experience', r'from my perspective', r'as far as I know',
            r'honestly', r'to tell the truth', r'between you and me'
        ]

    def analyze_human_likeness(self, text):
        """分析文本的拟人程度"""
        doc = nlp(text)
        sentences = list(doc.sents)

        # 1. 句式重复率分析
        sentence_structures = []
        for sent in sentences:
            # 提取句子结构模式（POS序列）
            pos_pattern = ' '.join([token.pos_ for token in sent])
            sentence_structures.append(pos_pattern)

        # 计算句式多样性
        unique_patterns = set(sentence_structures)
        pattern_repetition_rate = 1 - (len(unique_patterns) / len(sentence_structures)) if sentence_structures else 0

        # 2. AI模式检测
        ai_pattern_count = 0
        for pattern in self.ai_patterns:
            ai_pattern_count += len(re.findall(pattern, text.lower()))

        # 3. 人类模式检测
        human_pattern_count = 0
        for pattern in self.human_patterns:
            human_pattern_count += len(re.findall(pattern, text.lower()))

        # 4. 情感表达分析
        sentiment_polarity = 0
        sentiment_subjectivity = 0
        try:
            from textblob import TextBlob
            blob = TextBlob(text)
            sentiment_polarity = blob.sentiment.polarity
            sentiment_subjectivity = blob.sentiment.subjectivity
        except:
            # 备用情感分析：简单规则
            positive_words = ['good', 'great', 'excellent', 'wonderful', 'happy', 'positive']
            negative_words = ['bad', 'poor', 'terrible', 'awful', 'sad', 'negative']

            words = text.lower().split()
            positive_count = sum(1 for word in words if word in positive_words)
            negative_count = sum(1 for word in words if word in negative_words)

            if len(words) > 0:
                sentiment_polarity = (positive_count - negative_count) / len(words)
                sentiment_subjectivity = (positive_count + negative_count) / len(words)

        # 5. 词汇多样性
        words = [token.text.lower() for token in doc if token.is_alpha]
        if len(words) > 0:
            ttr = len(set(words)) / len(words)

            # 计算MTLD（词汇多样性的更稳健指标）
            mtld_score = self.calculate_mtld(words)
        else:
            ttr = 0
            mtld_score = 0

        # 6. AI/Human模式比例
        ai_human_ratio = ai_pattern_count / max(human_pattern_count, 1)

        return {
            'pattern_repetition_rate': round(pattern_repetition_rate, 4),
            'ai_pattern_count': ai_pattern_count,
            'human_pattern_count': human_pattern_count,
            'ai_human_ratio': round(ai_human_ratio, 2),
            'sentiment_polarity': round(sentiment_polarity, 4),
            'sentiment_subjectivity': round(sentiment_subjectivity, 4),
            'ttr': round(ttr, 4),
            'mtld_score': round(mtld_score, 2)
        }

    def calculate_mtld(self, words, threshold=0.72):
        """计算MTLD（Measure of Textual Lexical Diversity）"""
        if not words or len(words) < 2:
            return 0

        def factor_count(word_list):
            factors = 0
            current_ttr = 1.0
            types = set()

            for i, word in enumerate(word_list):
                types.add(word)
                current_ttr = len(types) / (i + 1)

                if current_ttr <= threshold:
                    factors += 1
                    types = set()
                    current_ttr = 1.0

            # 处理剩余部分
            if types:
                partial_factor = (1 - current_ttr) / (1 - threshold)
                factors += max(0, partial_factor)

            return max(factors, 1)

        # 前向和后向计算取平均
        forward_factors = factor_count(words)
        backward_factors = factor_count(words[::-1])

        mtld = len(words) / ((forward_factors + backward_factors) / 2)
        return mtld


# ==================== LLM策略分析器 ====================
class LLMStrategyAnalyzer:
    def __init__(self):
        self.cefr_descriptors = {
            'A1': ['simple sentences', 'basic vocabulary', 'present tense'],
            'A2': ['routine matters', 'simple descriptions', 'past tense'],
            'B1': ['clear standard input', 'main points', 'reasoned opinions'],
            'B2': ['complex text', 'technical discussions', 'detailed viewpoints'],
            'C1': ['implicit meaning', 'flexible language use', 'social demands'],
            'C2': ['effortless understanding', 'summarize information', 'coherent reconstruction']
        }

    def analyze_prompt_sensitivity(self, df):
        """分析不同LLM对提示词的敏感性"""

        results = []

        for source in df['source'].unique():
            source_data = df[df['source'] == source]

            # 计算该LLM在不同等级上的表现稳定性
            stability_metrics = {}

            for feature in ['avg_sentence_length', 'lexical_density', 'connective_density']:
                if feature in source_data.columns:
                    # 计算跨等级的变异系数
                    level_means = source_data.groupby('level')[feature].mean()
                    if len(level_means) > 1 and level_means.mean() > 0:
                        cv = level_means.std() / level_means.mean()
                        stability_metrics[f'{feature}_cv'] = round(cv, 4)

            # 计算与人类的距离（每个特征）
            human_data = df[df['source'] == 'Human']
            if not human_data.empty:
                distance_metrics = {}
                for feature in ['avg_sentence_length', 'ttr', 'nominalization_count']:
                    if feature in source_data.columns and feature in human_data.columns:
                        llm_mean = source_data[feature].mean()
                        human_mean = human_data[feature].mean()
                        # 标准化距离
                        distance = abs(llm_mean - human_mean) / human_mean if human_mean != 0 else 0
                        distance_metrics[f'{feature}_distance'] = round(distance, 4)

            # 识别"越级"现象
            level_performance = {}
            level_order = {'A1': 0, 'A2': 1, 'B1': 2, 'B2': 3, 'C1': 4, 'C2': 5}

            for level in sorted(df['level'].unique(), key=lambda x: level_order.get(x, 6)):
                level_data = source_data[source_data['level'] == level]
                if not level_data.empty:
                    # 计算该等级下的综合复杂度
                    complexity_score = self.calculate_complexity_score(level_data)
                    level_performance[level] = complexity_score

            results.append({
                'source': source,
                'stability_metrics': stability_metrics,
                'distance_metrics': distance_metrics if 'distance_metrics' in locals() else {},
                'level_performance': level_performance,
                'level_coherence': self.assess_level_coherence(level_performance)
            })

        return results

    def calculate_complexity_score(self, df):
        """计算文本复杂度综合得分"""
        if df.empty:
            return 0

        # 权重分配
        weights = {
            'avg_sentence_length': 0.2,
            'lexical_density': 0.25,
            'connective_density': 0.15,
            'nominalization_count': 0.2,
            'clause_density': 0.2
        }

        score = 0
        for feature, weight in weights.items():
            if feature in df.columns:
                # 归一化处理
                feature_mean = df[feature].mean()
                # 简单的归一化：假设最大值不会超过平均值的3倍
                normalized_value = min(feature_mean / (df[feature].max() or 1), 1.0)
                score += normalized_value * weight

        return round(score, 4)

    def assess_level_coherence(self, level_performance):
        """评估LLM是否表现出连贯的难度等级"""
        levels = list(level_performance.keys())
        scores = [level_performance[level] for level in levels]

        if len(scores) < 2:
            return "insufficient_data"

        # 检查是否单调递增
        is_increasing = all(scores[i] <= scores[i + 1] for i in range(len(scores) - 1))
        is_decreasing = all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

        if is_increasing:
            return "coherent_increasing"
        elif is_decreasing:
            return "coherent_decreasing"
        else:
            # 识别跳跃点
            jumps = []
            for i in range(1, len(scores)):
                if abs(scores[i] - scores[i - 1]) > max(scores) * 0.3:  # 30%的变化
                    jumps.append((levels[i - 1], levels[i]))

            if jumps:
                return f"incoherent_with_jumps: {jumps}"
            else:
                return "moderately_coherent"


# ==================== 易读性计算公式 ====================
def count_syllables(word):
    """计算单词的音节数（简化版）"""
    word = word.lower()
    vowels = "aeiouy"
    count = 0
    if word[0] in vowels:
        count += 1
    for index in range(1, len(word)):
        if word[index] in vowels and word[index - 1] not in vowels:
            count += 1
    if word.endswith("e"):
        count -= 1
    if word.endswith("le") and len(word) > 2 and word[-3] not in vowels:
        count += 1
    if count == 0:
        count = 1
    return count


def flesch_reading_ease(text):
    """计算Flesch Reading Ease易读性分数"""
    # 解析文本
    doc = nlp(text)
    sentences = list(doc.sents)
    num_sentences = len(sentences)
    if num_sentences == 0:
        return 0

    words = [token for token in doc if token.is_alpha]
    num_words = len(words)
    if num_words == 0:
        return 0

    # 计算总音节数
    total_syllables = 0
    for token in words:
        total_syllables += count_syllables(token.text)

    # Flesch Reading Ease公式
    score = 206.835 - 1.015 * (num_words / num_sentences) - 84.6 * (total_syllables / num_words)
    return max(0, min(100, score))


def flesch_kincaid_grade_level(text):
    """计算Flesch-Kincaid Grade Level"""
    doc = nlp(text)
    sentences = list(doc.sents)
    num_sentences = len(sentences)
    if num_sentences == 0:
        return 0

    words = [token for token in doc if token.is_alpha]
    num_words = len(words)
    if num_words == 0:
        return 0

    total_syllables = 0
    for token in words:
        total_syllables += count_syllables(token.text)

    # Flesch-Kincaid公式
    score = 0.39 * (num_words / num_sentences) + 11.8 * (total_syllables / num_words) - 15.59
    return max(0, score)


def smog_index(text):
    """计算SMOG指数"""
    doc = nlp(text)
    sentences = list(doc.sents)
    num_sentences = len(sentences)
    if num_sentences < 30:
        return 0

    words = [token for token in doc if token.is_alpha]
    polysyllable_count = 0
    for token in words:
        syllables = count_syllables(token.text)
        if syllables >= 3:
            polysyllable_count += 1

    # SMOG公式
    score = 1.043 * math.sqrt(polysyllable_count * (30 / num_sentences)) + 3.1291
    return score


def coleman_liau_index(text):
    """计算Coleman-Liau指数"""
    doc = nlp(text)
    sentences = list(doc.sents)
    num_sentences = len(sentences)
    if num_sentences == 0:
        return 0

    words = [token for token in doc if token.is_alpha]
    num_words = len(words)
    if num_words == 0:
        return 0

    # 计算字母数
    num_letters = sum(len(token.text) for token in words)

    # Coleman-Liau公式
    L = (num_letters / num_words) * 100  # 平均每100词的字母数
    S = (num_sentences / num_words) * 100  # 平均每100词的句子数
    score = 0.0588 * L - 0.296 * S - 15.8
    return score


# ==================== 高级特征提取函数（集成Biber分析 & 中国英语变体） ====================
def extract_advanced_features_enhanced(text, nlp_model):
    """增强版特征提取函数，集成Biber分析和中国英语变体特征"""
    doc = nlp_model(text)
    sentences = list(doc.sents)

    # 计算基础统计数据
    total_sentences = len(sentences)
    total_words = sum(1 for token in doc if token.is_alpha)

    # 初始化特征字典
    features = {
        # 基本统计
        'total_tokens': len(doc),
        'total_sentences': total_sentences,
        'total_words': total_words,  # 新增：总单词数（用于频率计算）
        'total_types': len(set([token.text.lower() for token in doc if not token.is_punct])),

        # 句子级别特征
        'avg_sentence_length': 0,
        'avg_word_length': 0,
        'avg_dependency_distance': 0,
        'avg_tree_depth': 0,

        # 语法特征频率（句子层面）
        'passive_voice_freq': 0,  # 改为频率
        'relative_clauses_freq': 0,  # 改为频率
        'non_finite_verbs_freq': 0,  # 改为频率
        'inversion_freq': 0,  # 改为频率

        # 新增高级特征
        'nominalization_freq': 0,  # 改为频率
        'absolute_construction_freq': 0,  # 改为频率
        'max_clause_nesting_depth': 0,
        'avg_clause_nesting_depth': 0,

        # 易读性指标
        'flesch_reading_ease': 0,
        'flesch_kincaid_grade': 0,
        'smog_index': 0,
        'coleman_liau_index': 0,

        # 其他详细特征
        'pos_counts': defaultdict(int),
        'dep_counts': defaultdict(int),
        'entity_counts': defaultdict(int),
        'ttr': 0,

        # 新增：句法成分详细统计
        'non_finite_vbg_freq': 0,  # 改为频率
        'non_finite_vbn_freq': 0,  # 改为频率
        'non_finite_vb_freq': 0,  # 改为频率
        'non_finite_to_vb_freq': 0,  # 改为频率

        # 名词化后缀统计（单词层面频率）
        'nominalization_tion_freq': 0,
        'nominalization_sion_freq': 0,
        'nominalization_ment_freq': 0,
        'nominalization_ness_freq': 0,
        'nominalization_ity_freq': 0,
        'nominalization_ance_freq': 0,
        'nominalization_ence_freq': 0,
        'nominalization_ism_freq': 0,
        'nominalization_ship_freq': 0,
        'nominalization_hood_freq': 0,
        'nominalization_dom_freq': 0,

        # 新增：从句类型统计（句子层面频率）
        'nominal_clauses_freq': 0,  # 名词性从句频率
        'adverbial_clauses_freq': 0,  # 状语从句频率
        'relative_clauses_detailed_freq': 0,  # 定语从句频率
        'conditional_clauses_freq': 0,  # 条件从句频率

        # 新增：从句类型分布（句子层面）
        'clause_type_nominal': 0,  # 名词性从句数量
        'clause_type_adverbial': 0,  # 状语从句数量
        'clause_type_relative': 0,  # 定语从句数量

        # 新增：句首开启结构
        'sentence_openers_subject': 0,  # 主语开启句子数量
        'sentence_openers_non_subject': 0,  # 非主语开启句子数量
        'non_subject_opener_ratio': 0,  # 非主语开启比例

        # 新增：虚拟语气检测
        'subjunctive_mood_count': 0,  # 虚拟语气数量
        'subjunctive_mood_freq': 0,  # 虚拟语气频率（句子层面）

        # 新增：情态动词详细分类
        'modal_verbs_deontic': 0,  # 道义情态动词数量
        'modal_verbs_epistemic': 0,  # 认识情态动词数量
        'modal_verbs_deontic_freq': 0,  # 道义情态动词频率（单词层面）
        'modal_verbs_epistemic_freq': 0,  # 认识情态动词频率（单词层面）

        'clause_density': 0,
    }

    if features['total_sentences'] > 0:
        features['avg_sentence_length'] = len(doc) / features['total_sentences']

    # 计算平均词长
    if len(doc) > 0:
        total_chars = sum(len(token.text) for token in doc if not token.is_space)
        features['avg_word_length'] = total_chars / len(doc)

    # 计算TTR
    if features['total_tokens'] > 0:
        features['ttr'] = features['total_types'] / features['total_tokens']

    # 创建Matcher
    matcher = Matcher(nlp_model.vocab)

    # 被动语态模式
    passive_pattern = [
        {'DEP': 'nsubjpass', 'OP': '+'},
        {'DEP': 'aux', 'OP': '*'},
        {'DEP': 'auxpass'},
        {'TAG': 'VBN'}
    ]
    matcher.add('PASSIVE_VOICE', [passive_pattern])

    # 定语从句检测模式
    relative_pattern = [
        {'POS': 'DET', 'OP': '*'},
        {'TAG': {'IN': ['WDT', 'WP', 'WP$', 'WRB']}, 'OP': '+'},
        {'POS': 'VERB', 'OP': '+'}
    ]
    matcher.add('RELATIVE_CLAUSE', [relative_pattern])

    # 独立主格结构模式（简化版）
    absolute_pattern = [
        {'POS': 'NOUN', 'OP': '+'},
        {'POS': 'VERB', 'TAG': {'IN': ['VBG', 'VBN']}}
    ]
    matcher.add('ABSOLUTE_CONSTRUCTION', [absolute_pattern])

    # 从句嵌套深度分析
    def get_clause_depth(token, doc, visited=None):
        """递归计算从句嵌套深度"""
        if visited is None:
            visited = set()

        if token.i in visited:
            return 0

        visited.add(token.i)

        # 检查是否为从句引导词
        clause_keywords = {'that', 'which', 'who', 'whom', 'whose', 'where', 'when', 'why', 'how', 'if', 'whether'}
        is_clause = (token.text.lower() in clause_keywords) or (token.dep_ in ['relcl', 'ccomp', 'advcl', 'mark'])

        if not is_clause:
            return 0

        # 找到从句的范围
        clause_tokens = []
        stack = [token]

        while stack:
            current = stack.pop()
            clause_tokens.append(current)

            # 添加子节点
            for child in current.children:
                if child.i not in visited:
                    visited.add(child.i)
                    stack.append(child)

        # 递归计算嵌套深度
        max_child_depth = 0
        for t in clause_tokens:
            if t != token:
                child_depth = get_clause_depth(t, doc, visited)
                max_child_depth = max(max_child_depth, child_depth)

        return 1 + max_child_depth

    # 处理每个句子
    total_dep_distance = 0
    total_dep_distance_count = 0
    total_tree_depth = 0
    clause_depths = []

    # 初始化计数器
    passive_count = 0
    relative_clauses_count = 0
    non_finite_verbs_count = 0
    inversion_count = 0
    nominalization_count = 0
    absolute_construction_count = 0
    non_finite_vbg_count = 0
    non_finite_vbn_count = 0
    non_finite_vb_count = 0
    non_finite_to_vb_count = 0

    # 新增特征计数器
    nominal_clauses_count = 0
    adverbial_clauses_count = 0
    relative_clauses_detailed_count = 0
    conditional_clauses_count = 0

    # 句首开启结构计数器
    sentence_openers_subject_count = 0
    sentence_openers_non_subject_count = 0

    # 虚拟语气计数器
    subjunctive_mood_count = 0

    # 情态动词分类计数器
    modal_verbs_deontic_count = 0  # 道义情态：must, should, ought to, need to
    modal_verbs_epistemic_count = 0  # 认识情态：may, might, could, would

    # 名词化后缀计数器（单词层面）
    nominalization_tion_count = 0
    nominalization_sion_count = 0
    nominalization_ment_count = 0
    nominalization_ness_count = 0
    nominalization_ity_count = 0
    nominalization_ance_count = 0
    nominalization_ence_count = 0
    nominalization_ism_count = 0
    nominalization_ship_count = 0
    nominalization_hood_count = 0
    nominalization_dom_count = 0

    # ========== 中国英语变体特征计数器 ==========
    frontal_modifier_count = 0      # 前置修饰语数量
    total_modifier_count = 0        # 总修饰语数量
    simple_sentence_count = 0       # 无从句句子数量
    noun_modifier_distance_sum = 0  # 名词修饰距离总和
    noun_modifier_count = 0         # 名词修饰对数量

    for sent in sentences:
        sent_tokens = list(sent)

        # 计算依存距离
        for token in sent_tokens:
            if token.head != token:
                distance = abs(token.i - token.head.i)
                total_dep_distance += distance
                total_dep_distance_count += 1

        # 计算句法树深度
        max_depth = 0
        for token in sent_tokens:
            depth = len(list(token.ancestors)) + 1
            max_depth = max(max_depth, depth)

        total_tree_depth += max_depth

        # 检测被动语态
        passive_matches = matcher(sent.as_doc())
        if len(passive_matches) > 0:
            passive_count += 1

        # 检测定语从句
        for token in sent_tokens:
            if token.dep_ == 'relcl':
                relative_clauses_count += 1
                relative_clauses_detailed_count += 1

        # 检测非谓语动词
        for token in sent_tokens:
            if token.tag_ in ['VBG', 'VBN', 'VB'] and token.dep_ not in ['ROOT', 'conj']:
                non_finite_verbs_count += 1

                # 详细分类
                if token.tag_ == 'VBG':
                    non_finite_vbg_count += 1
                elif token.tag_ == 'VBN':
                    non_finite_vbn_count += 1
                elif token.tag_ == 'VB':
                    non_finite_vb_count += 1

        # 检测to + 动词结构
        for token in sent_tokens:
            if token.text.lower() == 'to' and token.i + 1 < len(doc):
                next_token = doc[token.i + 1]
                if next_token.tag_ in ['VB', 'VBP', 'VBZ', 'VBD', 'VBN', 'VBG']:
                    non_finite_to_vb_count += 1

        # 检测倒装句（简化版）
        if len(sent_tokens) > 1:
            first_token = sent_tokens[0]
            second_token = sent_tokens[1] if len(sent_tokens) > 1 else None

            # 检查是否以助动词或副词开头
            if first_token.tag_ in ['VBP', 'VBZ', 'VBD', 'MD', 'RB'] and second_token and second_token.dep_ == 'nsubj':
                inversion_count += 1

        # 检测名词化（单词层面特征）
        for token in sent_tokens:
            if token.pos_ == 'NOUN':
                # 检查常见名词化后缀
                text_lower = token.text.lower()
                if text_lower.endswith('tion'):
                    nominalization_count += 1
                    nominalization_tion_count += 1
                elif text_lower.endswith('sion'):
                    nominalization_count += 1
                    nominalization_sion_count += 1
                elif text_lower.endswith('ment'):
                    nominalization_count += 1
                    nominalization_ment_count += 1
                elif text_lower.endswith('ness'):
                    nominalization_count += 1
                    nominalization_ness_count += 1
                elif text_lower.endswith('ity'):
                    nominalization_count += 1
                    nominalization_ity_count += 1
                elif text_lower.endswith('ance'):
                    nominalization_count += 1
                    nominalization_ance_count += 1
                elif text_lower.endswith('ence'):
                    nominalization_count += 1
                    nominalization_ence_count += 1
                elif text_lower.endswith('ism'):
                    nominalization_count += 1
                    nominalization_ism_count += 1
                elif text_lower.endswith('ship'):
                    nominalization_count += 1
                    nominalization_ship_count += 1
                elif text_lower.endswith('hood'):
                    nominalization_count += 1
                    nominalization_hood_count += 1
                elif text_lower.endswith('dom'):
                    nominalization_count += 1
                    nominalization_dom_count += 1

        # 检测独立主格结构
        absolute_matches = matcher(sent.as_doc())
        absolute_construction_count += len(
            [m for m in absolute_matches if m[0] == nlp_model.vocab.strings['ABSOLUTE_CONSTRUCTION']])

        # 计算从句嵌套深度
        for token in sent_tokens:
            depth = get_clause_depth(token, doc)
            if depth > 0:
                clause_depths.append(depth)

        # 检测从句类型
        sent_has_clause = False  # 用于单句判断
        for token in sent_tokens:
            # 名词性从句：ccomp, csubj, csubjpass
            if token.dep_ in ['ccomp', 'csubj', 'csubjpass']:
                nominal_clauses_count += 1
                sent_has_clause = True
            # 状语从句：advcl
            elif token.dep_ == 'advcl':
                adverbial_clauses_count += 1
                sent_has_clause = True
            # 定语从句：relcl（已统计）
            elif token.dep_ == 'relcl':
                relative_clauses_detailed_count += 1
                sent_has_clause = True
            # 条件从句
            elif token.text.lower() in ['if', 'unless'] and token.head.pos_ == 'VERB':
                conditional_clauses_count += 1
                sent_has_clause = True

        # 检测虚拟语气
        subjunctive_mood_count += detect_subjunctive_mood(sent_tokens)

        # 检测情态动词并分类
        for token in sent_tokens:
            if token.tag_ == 'MD':
                modal_text = token.text.lower()
                # 道义情态：must, should, ought, need
                if modal_text in ['must', 'should', 'ought', 'need']:
                    modal_verbs_deontic_count += 1
                # 认识情态：may, might, could, would, will, shall, can
                elif modal_text in ['may', 'might', 'could', 'would', 'will', 'shall', 'can']:
                    modal_verbs_epistemic_count += 1

        # 检测句首开启结构
        if len(sent_tokens) > 0:
            first_token = sent_tokens[0]
            # 主语开启：nsubj, nsubjpass, pron
            if first_token.dep_ in ['nsubj', 'nsubjpass'] or first_token.pos_ == 'PRON':
                sentence_openers_subject_count += 1
            # 非主语开启：prep, advmod, verb (分词状语)等
            elif first_token.dep_ in ['prep', 'advmod'] or (
                    first_token.pos_ == 'VERB' and first_token.tag_ in ['VBG', 'VBN']):
                sentence_openers_non_subject_count += 1

        # ========== 中国英语变体特征：前置修饰成分检测 ==========
        for token in sent_tokens:
            # 定语：amod, partmod 修饰名词，且在名词前
            if token.dep_ in ['amod', 'partmod'] and token.head.pos_ == 'NOUN':
                total_modifier_count += 1
                if token.i < token.head.i:
                    frontal_modifier_count += 1
            # 状语：advmod 修饰动词/形容词/副词，且在修饰词前
            elif token.dep_ == 'advmod':
                total_modifier_count += 1
                if token.i < token.head.i:
                    frontal_modifier_count += 1

        # ========== 中国英语变体特征：名词修饰成分距离 ==========
        for token in sent_tokens:
            if token.pos_ == 'NOUN':
                for child in token.children:
                    if child.dep_ in ['amod', 'partmod', 'nmod']:
                        distance = abs(child.i - token.i)
                        noun_modifier_distance_sum += distance
                        noun_modifier_count += 1

        # ========== 中国英语变体特征：单句判断 ==========
        if not sent_has_clause:
            simple_sentence_count += 1

    # 计算频率特征（句子层面特征除以句子总数）
    if total_sentences > 0:
        features['passive_voice_freq'] = passive_count / total_sentences
        features['relative_clauses_freq'] = relative_clauses_count / total_sentences
        features['non_finite_verbs_freq'] = non_finite_verbs_count / total_sentences
        features['inversion_freq'] = inversion_count / total_sentences
        features['nominalization_freq'] = nominalization_count / total_sentences
        features['absolute_construction_freq'] = absolute_construction_count / total_sentences

        # 新增从句类型频率
        features['nominal_clauses_freq'] = nominal_clauses_count / total_sentences
        features['adverbial_clauses_freq'] = adverbial_clauses_count / total_sentences
        features['relative_clauses_detailed_freq'] = relative_clauses_detailed_count / total_sentences
        features['conditional_clauses_freq'] = conditional_clauses_count / total_sentences

        # 虚拟语气频率
        features['subjunctive_mood_freq'] = subjunctive_mood_count / total_sentences

        # 从句类型分布（绝对数量）
        features['clause_type_nominal'] = nominal_clauses_count
        features['clause_type_adverbial'] = adverbial_clauses_count
        features['clause_type_relative'] = relative_clauses_detailed_count

        # 句首开启结构
        features['sentence_openers_subject'] = sentence_openers_subject_count
        features['sentence_openers_non_subject'] = sentence_openers_non_subject_count
        features['non_subject_opener_ratio'] = sentence_openers_non_subject_count / total_sentences if total_sentences > 0 else 0

    # 计算频率特征（单词层面特征除以单词总数）
    if total_words > 0:
        features['non_finite_vbg_freq'] = non_finite_vbg_count / total_words
        features['non_finite_vbn_freq'] = non_finite_vbn_count / total_words
        features['non_finite_vb_freq'] = non_finite_vb_count / total_words
        features['non_finite_to_vb_freq'] = non_finite_to_vb_count / total_words

        # 名词化后缀频率
        features['nominalization_tion_freq'] = nominalization_tion_count / total_words
        features['nominalization_sion_freq'] = nominalization_sion_count / total_words
        features['nominalization_ment_freq'] = nominalization_ment_count / total_words
        features['nominalization_ness_freq'] = nominalization_ness_count / total_words
        features['nominalization_ity_freq'] = nominalization_ity_count / total_words
        features['nominalization_ance_freq'] = nominalization_ance_count / total_words
        features['nominalization_ence_freq'] = nominalization_ence_count / total_words
        features['nominalization_ism_freq'] = nominalization_ism_count / total_words
        features['nominalization_ship_freq'] = nominalization_ship_count / total_words
        features['nominalization_hood_freq'] = nominalization_hood_count / total_words
        features['nominalization_dom_freq'] = nominalization_dom_count / total_words

        # 情态动词分类频率
        features['modal_verbs_deontic_freq'] = modal_verbs_deontic_count / total_words
        features['modal_verbs_epistemic_freq'] = modal_verbs_epistemic_count / total_words

    # 虚拟语气数量
    features['subjunctive_mood_count'] = subjunctive_mood_count

    # 情态动词分类数量
    features['modal_verbs_deontic'] = modal_verbs_deontic_count
    features['modal_verbs_epistemic'] = modal_verbs_epistemic_count

    # 计算平均依存距离
    if total_dep_distance_count > 0:
        features['avg_dependency_distance'] = total_dep_distance / total_dep_distance_count

    # 计算平均树深度
    if features['total_sentences'] > 0:
        features['avg_tree_depth'] = total_tree_depth / features['total_sentences']

    # 计算从句嵌套深度
    if clause_depths:
        features['max_clause_nesting_depth'] = max(clause_depths)
        features['avg_clause_nesting_depth'] = sum(clause_depths) / len(clause_depths)

    # 计算从句密度
    total_clauses = (features['clause_type_nominal'] + features['clause_type_adverbial'] +
                     features['clause_type_relative'] + conditional_clauses_count)
    if features['total_sentences'] > 0:
        features['clause_density'] = total_clauses / features['total_sentences']
    else:
        features['clause_density'] = 0

    # 计算易读性指标
    features['flesch_reading_ease'] = flesch_reading_ease(text)
    features['flesch_kincaid_grade'] = flesch_kincaid_grade_level(text)
    features['smog_index'] = smog_index(text)
    features['coleman_liau_index'] = coleman_liau_index(text)

    # 统计词性
    for token in doc:
        features['pos_counts'][token.pos_] += 1

    # 统计依存关系
    for token in doc:
        features['dep_counts'][token.dep_] += 1

    # 统计命名实体
    for ent in doc.ents:
        features['entity_counts'][ent.label_] += 1

    # ========== 新增：词汇复杂度分析 ==========
    lexical_analyzer = LexicalSophisticationAnalyzer()
    lexical_features = lexical_analyzer.analyze_text_lexical(text)
    features.update(lexical_features)

    # ========== 新增：衔接与连贯分析 ==========
    cohesion_analyzer = CohesionAnalyzer(lexical_analyzer)
    cohesion_features = cohesion_analyzer.analyze_cohesion(text)
    features.update(cohesion_features)

    # ========== 新增：拟人性分析 ==========
    humanlikeness_analyzer = HumanLikenessAnalyzer()
    human_features = humanlikeness_analyzer.analyze_human_likeness(text)
    features.update(human_features)

    # ========== 新增：Biber多维度分析 ==========
    biber_analyzer = BiberMultiDimensionalAnalyzer()
    biber_features = biber_analyzer.extract_biber_features(text, doc)

    # 将Biber特征也转换为频率
    for key in list(biber_features.keys()):
        # 句子层面Biber特征
        if key in ['private_verbs', 'that_deletion', 'contractions', 'present_tense',
                   'second_person', 'do_as_pro_verb', 'analytic_negation', 'demonstratives',
                   'general_emphatics', 'first_person', 'past_tense', 'third_person_pronouns',
                   'perfect_aspect', 'public_verbs', 'synthetic_negation', 'present_participle',
                   'attributive_adjectives_dim2', 'wh_relative_clauses', 'prepositional_phrases',
                   'nominalizations', 'attributive_adjectives_dim3', 'conjuncts', 'modal_verbs',
                   'suasive_verbs', 'conditional_clauses', 'necessity_modals', 'predictive_modals',
                   'passives', 'past_participle', 'by_passives', 'past_participle_clauses',
                   'other_nominalizations', 'conjuncts_d5']:
            if total_sentences > 0:
                biber_features[key] = biber_features[key] / total_sentences

    features.update(biber_features)

    # 计算Biber维度得分
    dimension_scores = biber_analyzer.calculate_dimension_scores(biber_features)
    for dim, score in dimension_scores.items():
        features[f'biber_{dim}'] = round(score, 4)

    # ========== 新增：计算综合复杂度得分 ==========
    complexity_score = calculate_complexity_score(features)
    features['complexity_score'] = complexity_score

    # ========== 中国英语变体特征 ==========
    # 前置修饰成分占比
    features['frontal_modifier_ratio'] = frontal_modifier_count / total_modifier_count if total_modifier_count > 0 else 0
    # 单句占比
    features['simple_sentence_ratio'] = simple_sentence_count / total_sentences if total_sentences > 0 else 0
    # 名词修饰成分平均依赖距离
    features['noun_dependency_distance'] = noun_modifier_distance_sum / noun_modifier_count if noun_modifier_count > 0 else 0
    # 平均从句数（MLC）—— 复用 clause_density
    features['mlc'] = features['clause_density']
    # 本土化词汇使用频率
    text_lower = text.lower()
    local_lexicon_count = 0
    for lex in CHINESE_ENGLISH_LEXICON:
        pattern = r'\b' + re.escape(lex) + r'\b'
        local_lexicon_count += len(re.findall(pattern, text_lower))
    features['local_lexicon_freq'] = local_lexicon_count / total_words if total_words > 0 else 0

    return features


def detect_subjunctive_mood(sent_tokens):
    """检测虚拟语气"""
    count = 0

    # 检测条件句中的虚拟语气
    for i, token in enumerate(sent_tokens):
        # 如果句子以if开头，检查动词形式
        if token.text.lower() == 'if' and i + 1 < len(sent_tokens):
            # 检查if从句中的动词是否为过去式或过去完成体
            for j in range(i + 1, len(sent_tokens)):
                if sent_tokens[j].dep_ == 'mark' and sent_tokens[j].text.lower() != 'if':
                    break
                if sent_tokens[j].tag_ == 'VBD' or (sent_tokens[j].tag_ == 'VBN' and
                                                    any(child.dep_ == 'aux' and child.text.lower() == 'had'
                                                        for child in sent_tokens[j].children)):
                    count += 1
                    break

    # 检测特定动词后的虚拟语气（动词原形）
    subjunctive_triggers = ['suggest', 'recommend', 'propose', 'insist', 'demand',
                            'request', 'require', 'advise', 'urge']

    for i, token in enumerate(sent_tokens):
        if token.lemma_.lower() in subjunctive_triggers and i + 1 < len(sent_tokens):
            # 检查后面是否跟着that从句
            for j in range(i + 1, min(i + 5, len(sent_tokens))):
                if sent_tokens[j].text.lower() == 'that':
                    # 检查that从句中的动词是否为原形
                    for k in range(j + 1, len(sent_tokens)):
                        if sent_tokens[k].pos_ == 'VERB' and sent_tokens[k].tag_ == 'VB':
                            count += 1
                            break
                    break

    # 检测wish后的虚拟语气
    for i, token in enumerate(sent_tokens):
        if token.text.lower() == 'wish' and i + 1 < len(sent_tokens):
            # 检查后面是否跟着that从句
            for j in range(i + 1, min(i + 5, len(sent_tokens))):
                if sent_tokens[j].text.lower() == 'that':
                    # 检查that从句中的动词是否为过去式
                    for k in range(j + 1, len(sent_tokens)):
                        if sent_tokens[k].pos_ == 'VERB' and sent_tokens[k].tag_ == 'VBD':
                            count += 1
                            break
                    break

    return count


def calculate_complexity_score(features):
    """计算文本复杂度综合得分"""
    # 权重分配
    weights = {
        'avg_sentence_length': 0.15,
        'lexical_density': 0.20,
        'awl_ratio': 0.15,
        'off_list_ratio': 0.10,
        'connective_density': 0.10,
        'nominalization_freq': 0.10,  # 改为频率
        'clause_density': 0.10,
        'avg_clause_nesting_depth': 0.05,
        'avg_dependency_distance': 0.05
    }

    score = 0
    for feature, weight in weights.items():
        if feature in features:
            # 归一化处理（假设值在合理范围内）
            value = features[feature]
            # 简单的归一化
            if feature in ['avg_sentence_length', 'avg_dependency_distance', 'avg_clause_nesting_depth']:
                normalized = min(value / 20, 1.0)  # 假设最大值20
            elif feature in ['lexical_density', 'awl_ratio', 'off_list_ratio', 'connective_density']:
                normalized = min(value / 0.5, 1.0)  # 假设最大值0.5
            elif feature == 'nominalization_freq':  # 频率特征
                normalized = min(value / 0.3, 1.0)  # 假设最大值0.3
            elif feature == 'clause_density':
                normalized = min(value / 3, 1.0)  # 假设最大值3
            else:
                normalized = min(value, 1.0)

            score += normalized * weight

    return round(score, 4)


def get_group_info(file_path, base_dir):
    """根据文件路径获取组名、来源和等级"""
    relative_path = os.path.relpath(file_path, base_dir)
    path_parts = Path(relative_path).parts

    if len(path_parts) >= 2:
        # 来源：倒数第一层目录
        source = path_parts[-2] if len(path_parts) >= 2 else "Unknown"

        # 等级：倒数第二层目录，提取等级信息
        level = path_parts[-3] if len(path_parts) >= 3 else "Unknown"

        # 组名：来源+等级
        group_name = f"{source}+{level}"

        # 标准化等级标签
        level_labels = {
            'A1': 'A1', 'A2': 'A2', 'B1': 'B1', 'B2': 'B2',
            'C1': 'C1', 'C2': 'C2', '01A1': 'A1', '02B1': 'B1',
            '03B2': 'B2', '04B2': 'B2', '01-72A2': 'A2', '01': 'A1',
            '02': 'B1', '03': 'B2', '04': 'B2'
        }

        for key, value in level_labels.items():
            if key in level:
                level = value
                break

        # 标准化来源标签
        source_labels = {
            'Human': 'Human', 'human': 'Human',
            'Llama': 'Llama', 'llama': 'Llama', 'Llama3.1': 'Llama',
            'Qwen': 'Qwen', 'qwen': 'Qwen', '通义千问': 'Qwen',
            'DeepSeek': 'DeepSeek', 'deepseek': 'DeepSeek',
            'ChatGPT': 'ChatGPT', 'chatgpt': 'ChatGPT',
            'GPT': 'GPT', 'gpt': 'GPT', 'GPT-4': 'GPT', 'GPT4': 'GPT'
        }

        for key, value in source_labels.items():
            if key in source:
                source = value
                break

        return group_name, source, level
    else:
        return "Root", "Unknown", "Unknown"


def compute_directory_snapshot(base_dir, file_extensions):
    """计算目录快照（所有文本文件的相对路径和最后修改时间）"""
    snapshot = {}
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith(file_extensions):
                full_path = os.path.join(root, file)
                rel_path = os.path.relpath(full_path, base_dir)
                mtime = os.path.getmtime(full_path)
                snapshot[rel_path] = mtime
    return snapshot


def snapshot_hash(snapshot):
    """根据快照生成哈希值"""
    # 将快照按路径排序后转换为字符串并计算哈希
    items = sorted(snapshot.items())
    data = str(items).encode('utf-8')
    return hashlib.md5(data).hexdigest()


def process_directory_advanced(base_dir, nlp_model, use_cache=True):
    """处理目录中的所有文本文件（高级版，集成Biber分析和中国英语变体）
       如果 use_cache=True 且存在有效的缓存文件，则直接加载缓存结果。
    """
    cache_file = os.path.join(base_dir, ".feature_cache.pkl")
    file_extensions = ('.txt', '.text', '.TXT', '.md', '.rtf')

    # 如果启用缓存，尝试加载
    if use_cache and os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as f:
                cache_data = pickle.load(f)
            # 检查缓存是否匹配当前目录快照
            current_snapshot = compute_directory_snapshot(base_dir, file_extensions)
            if 'snapshot' in cache_data and cache_data['snapshot'] == snapshot_hash(current_snapshot):
                # 缓存有效，直接返回DataFrame
                st.info(f"检测到有效的缓存文件，直接加载分析结果 (共 {len(cache_data['df'])} 个文件)")
                return cache_data['df']
            else:
                st.info("目录内容已变化，重新分析中...")
        except Exception as e:
            st.warning(f"缓存加载失败，将重新分析: {str(e)}")

    # 否则正常处理
    results = []

    # 首先统计文件总数用于进度条
    all_files = []
    for root, dirs, files in os.walk(base_dir):
        for file in files:
            if file.endswith(file_extensions):
                all_files.append(os.path.join(root, file))

    total_files = len(all_files)
    if total_files == 0:
        return pd.DataFrame()

    # 创建进度条
    progress_bar = st.progress(0)
    status_text = st.empty()

    for idx, file_path in enumerate(all_files):
        # 更新进度
        progress = (idx + 1) / total_files
        progress_bar.progress(progress)
        status_text.text(f"正在处理文件 {idx + 1}/{total_files}: {os.path.basename(file_path)}")

        try:
            with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
                text = f.read()

            if len(text.strip()) > 100:  # 至少100字符
                features = extract_advanced_features_enhanced(text, nlp_model)

                # 获取组信息
                group_name, source, level = get_group_info(file_path, base_dir)

                # 准备结果行 - 基础特征
                result_row = {
                    'group': group_name,
                    'source': source,
                    'level': level,
                    'filename': os.path.basename(file_path),
                    'filepath': file_path,
                    'total_tokens': features['total_tokens'],
                    'total_sentences': features['total_sentences'],
                    'total_words': features['total_words'],  # 新增
                    'total_types': features['total_types'],
                    'avg_sentence_length': features['avg_sentence_length'],
                    'avg_word_length': features['avg_word_length'],
                    'avg_dependency_distance': features['avg_dependency_distance'],
                    'avg_tree_depth': features['avg_tree_depth'],

                    # 改为频率的特征
                    'passive_voice_freq': features['passive_voice_freq'],
                    'relative_clauses_freq': features['relative_clauses_freq'],
                    'non_finite_verbs_freq': features['non_finite_verbs_freq'],
                    'inversion_freq': features['inversion_freq'],
                    'nominalization_freq': features['nominalization_freq'],
                    'absolute_construction_freq': features['absolute_construction_freq'],

                    'max_clause_nesting_depth': features['max_clause_nesting_depth'],
                    'avg_clause_nesting_depth': features['avg_clause_nesting_depth'],
                    'flesch_reading_ease': features['flesch_reading_ease'],
                    'flesch_kincaid_grade': features['flesch_kincaid_grade'],
                    'smog_index': features['smog_index'],
                    'coleman_liau_index': features['coleman_liau_index'],
                    'ttr': features['ttr'],

                    # 改为频率的句法成分详细特征
                    'non_finite_vbg_freq': features['non_finite_vbg_freq'],
                    'non_finite_vbn_freq': features['non_finite_vbn_freq'],
                    'non_finite_vb_freq': features['non_finite_vb_freq'],
                    'non_finite_to_vb_freq': features['non_finite_to_vb_freq'],

                    # 改为频率的名词化后缀特征
                    'nominalization_tion_freq': features['nominalization_tion_freq'],
                    'nominalization_sion_freq': features['nominalization_sion_freq'],
                    'nominalization_ment_freq': features['nominalization_ment_freq'],
                    'nominalization_ness_freq': features['nominalization_ness_freq'],
                    'nominalization_ity_freq': features['nominalization_ity_freq'],
                    'nominalization_ance_freq': features['nominalization_ance_freq'],
                    'nominalization_ence_freq': features['nominalization_ence_freq'],
                    'nominalization_ism_freq': features['nominalization_ism_freq'],
                    'nominalization_ship_freq': features['nominalization_ship_freq'],
                    'nominalization_hood_freq': features['nominalization_hood_freq'],
                    'nominalization_dom_freq': features['nominalization_dom_freq'],

                    # 新增：从句类型频率特征
                    'nominal_clauses_freq': features['nominal_clauses_freq'],
                    'adverbial_clauses_freq': features['adverbial_clauses_freq'],
                    'relative_clauses_detailed_freq': features['relative_clauses_detailed_freq'],
                    'conditional_clauses_freq': features['conditional_clauses_freq'],

                    # 新增：从句类型分布（绝对数量）
                    'clause_type_nominal': features['clause_type_nominal'],
                    'clause_type_adverbial': features['clause_type_adverbial'],
                    'clause_type_relative': features['clause_type_relative'],

                    # 新增：句首开启特征
                    'sentence_openers_subject': features['sentence_openers_subject'],
                    'sentence_openers_non_subject': features['sentence_openers_non_subject'],
                    'non_subject_opener_ratio': features['non_subject_opener_ratio'],

                    # 新增：虚拟语气特征
                    'subjunctive_mood_count': features['subjunctive_mood_count'],
                    'subjunctive_mood_freq': features['subjunctive_mood_freq'],

                    # 新增：情态动词分类特征
                    'modal_verbs_deontic': features['modal_verbs_deontic'],
                    'modal_verbs_epistemic': features['modal_verbs_epistemic'],
                    'modal_verbs_deontic_freq': features['modal_verbs_deontic_freq'],
                    'modal_verbs_epistemic_freq': features['modal_verbs_epistemic_freq'],

                    'clause_density': features['clause_density'],

                    # 新增：词汇复杂度特征
                    'awl_ratio': features['awl_ratio'],
                    'off_list_ratio': features['off_list_ratio'],
                    'lexical_density': features['lexical_density'],
                    'rare_word_ratio': features['rare_word_ratio'],

                    # 新增：衔接与连贯特征
                    'connective_density': features['connective_density'],
                    'advanced_connective_ratio': features['advanced_connective_ratio'],
                    'connective_variety': features['connective_variety'],

                    # 新增：拟人性特征
                    'pattern_repetition_rate': features['pattern_repetition_rate'],
                    'ai_pattern_count': features['ai_pattern_count'],
                    'human_pattern_count': features['human_pattern_count'],
                    'ai_human_ratio': features['ai_human_ratio'],
                    'sentiment_polarity': features['sentiment_polarity'],
                    'sentiment_subjectivity': features['sentiment_subjectivity'],
                    'mtld_score': features['mtld_score'],

                    # 新增：Biber多维度特征（已转换为频率）
                    'private_verbs': features.get('private_verbs', 0),
                    'that_deletion': features.get('that_deletion', 0),
                    'contractions': features.get('contractions', 0),
                    'present_tense': features.get('present_tense', 0),
                    'second_person': features.get('second_person', 0),
                    'do_as_pro_verb': features.get('do_as_pro_verb', 0),
                    'analytic_negation': features.get('analytic_negation', 0),
                    'demonstratives': features.get('demonstratives', 0),
                    'general_emphatics': features.get('general_emphatics', 0),
                    'first_person': features.get('first_person', 0),
                    'past_tense': features.get('past_tense', 0),
                    'third_person_pronouns': features.get('third_person_pronouns', 0),
                    'perfect_aspect': features.get('perfect_aspect', 0),
                    'public_verbs': features.get('public_verbs', 0),
                    'synthetic_negation': features.get('synthetic_negation', 0),
                    'present_participle': features.get('present_participle', 0),
                    'attributive_adjectives_dim2': features.get('attributive_adjectives_dim2', 0),
                    'wh_relative_clauses': features.get('wh_relative_clauses', 0),
                    'prepositional_phrases': features.get('prepositional_phrases', 0),
                    'nominalizations': features.get('nominalizations', 0),
                    'attributive_adjectives_dim3': features.get('attributive_adjectives_dim3', 0),
                    'type_token_ratio': features.get('type_token_ratio', 0),
                    'word_length': features.get('word_length', 0),
                    'conjuncts': features.get('conjuncts', 0),
                    'modal_verbs': features.get('modal_verbs', 0),
                    'suasive_verbs': features.get('suasive_verbs', 0),
                    'conditional_clauses': features.get('conditional_clauses', 0),
                    'necessity_modals': features.get('necessity_modals', 0),
                    'predictive_modals': features.get('predictive_modals', 0),
                    'passives': features.get('passives', 0),
                    'past_participle': features.get('past_participle', 0),
                    'by_passives': features.get('by_passives', 0),
                    'past_participle_clauses': features.get('past_participle_clauses', 0),
                    'other_nominalizations': features.get('other_nominalizations', 0),
                    'conjuncts_d5': features.get('conjuncts_d5', 0),

                    # Biber维度得分
                    'biber_Dimension1': features.get('biber_Dimension1', 0),
                    'biber_Dimension2': features.get('biber_Dimension2', 0),
                    'biber_Dimension3': features.get('biber_Dimension3', 0),
                    'biber_Dimension4': features.get('biber_Dimension4', 0),
                    'biber_Dimension5': features.get('biber_Dimension5', 0),

                    # 新增：综合复杂度得分
                    'complexity_score': features['complexity_score'],

                    # ========== 中国英语变体特征 ==========
                    'frontal_modifier_ratio': features['frontal_modifier_ratio'],
                    'simple_sentence_ratio': features['simple_sentence_ratio'],
                    'noun_dependency_distance': features['noun_dependency_distance'],
                    'mlc': features['mlc'],
                    'local_lexicon_freq': features['local_lexicon_freq'],
                }

                # 添加词性特征（主要类别）
                main_pos_tags = ['NOUN', 'VERB', 'ADJ', 'ADV', 'PROPN']
                for tag in main_pos_tags:
                    result_row[f'POS_{tag}'] = features['pos_counts'].get(tag, 0)

                results.append(result_row)

        except Exception as e:
            st.warning(f"处理文件 {os.path.basename(file_path)} 时出错: {str(e)}")

    # 清除进度条
    progress_bar.empty()
    status_text.empty()

    df = pd.DataFrame(results)

    # 如果启用缓存，保存结果和快照
    if use_cache and not df.empty:
        try:
            # 计算当前快照哈希
            current_snapshot = compute_directory_snapshot(base_dir, file_extensions)
            snapshot_hash_value = snapshot_hash(current_snapshot)
            cache_data = {
                'df': df,
                'snapshot': snapshot_hash_value,
                'timestamp': time.time()
            }
            with open(cache_file, 'wb') as f:
                pickle.dump(cache_data, f)
            st.success(f"分析结果已缓存到: {cache_file}")
        except Exception as e:
            st.warning(f"缓存保存失败: {str(e)}")

    return df


# ==================== BIBER分析可视化 ====================
def create_biber_visualizations(df):
    """创建Biber多维度分析可视化"""
    st.subheader("📊 Biber多维度分析")

    # 检查是否有Biber数据
    biber_columns = [col for col in df.columns if col.startswith('biber_Dimension')]
    if not biber_columns:
        st.warning("未找到Biber分析数据，请确保已启用Biber分析功能")
        return

    # 创建标签页
    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 维度剖面图",
        "🔍 来源对比",
        "📊 特征分析",
        "🎯 聚类分析"
    ])

    with tab1:
        # 创建Biber维度剖面图
        biber_analyzer = BiberMultiDimensionalAnalyzer()

        # 计算平均维度得分
        dimension_means = {}
        for col in biber_columns:
            dim_name = col.replace('biber_', '')
            dimension_means[dim_name] = df[col].mean()

        # 创建剖面图
        fig = biber_analyzer.create_biber_profile(dimension_means)
        st.plotly_chart(fig, use_container_width=True)

        # 解释维度得分
        st.subheader("维度得分解释")
        interpretations = biber_analyzer.interpret_dimension_scores(dimension_means)
        for dim, interpretation in interpretations.items():
            st.write(f"**{dim}**: {interpretation}")

    with tab2:
        # 不同来源的Biber维度对比
        if 'source' in df.columns:
            sources = df['source'].unique()
            if len(sources) > 1:
                # 创建分组柱状图
                dim_data = []
                for source in sources:
                    source_data = df[df['source'] == source]
                    dim_scores = {}
                    for col in biber_columns:
                        dim_name = col.replace('biber_', '')
                        dim_scores[dim_name] = source_data[col].mean()
                    dim_scores['source'] = source
                    dim_data.append(dim_scores)

                dim_df = pd.DataFrame(dim_data)

                # 重塑数据以便绘图
                dim_melted = dim_df.melt(id_vars=['source'],
                                         value_vars=[col for col in dim_df.columns if col != 'source'],
                                         var_name='dimension', value_name='score')

                fig = px.bar(dim_melted, x='dimension', y='score', color='source',
                             barmode='group', title='不同来源的Biber维度得分对比')
                st.plotly_chart(fig, use_container_width=True)

                # 创建热图
                pivot_data = dim_df.set_index('source')
                fig = px.imshow(pivot_data.T,
                                labels=dict(x="来源", y="维度", color="得分"),
                                color_continuous_scale='Viridis',
                                aspect='auto')
                fig.update_layout(title='Biber维度得分热图')
                st.plotly_chart(fig, use_container_width=True)
            else:
                st.info("只有一个来源的数据，无法进行对比分析")

    with tab3:
        # Biber特征详细分析
        st.subheader("Biber特征详细分析")

        # 选择要分析的特征
        biber_features = [col for col in df.columns if col.startswith(('private_verbs', 'that_deletion',
                                                                       'contractions', 'present_tense',
                                                                       'past_tense', 'modal_verbs',
                                                                       'passives', 'nominalizations'))]

        if biber_features:
            selected_features = st.multiselect(
                "选择要分析的Biber特征:",
                biber_features,
                default=biber_features[:3] if len(biber_features) >= 3 else biber_features
            )

            if selected_features:
                # 按来源分组统计
                if 'source' in df.columns:
                    source_stats = df.groupby('source')[selected_features].mean().round(3)
                    st.write("**按来源分组的Biber特征均值:**")
                    st.dataframe(source_stats, use_container_width=True)

                # 创建特征分布图
                fig = make_subplots(rows=len(selected_features), cols=1,
                                    subplot_titles=selected_features,
                                    vertical_spacing=0.1)

                for i, feature in enumerate(selected_features, 1):
                    fig.add_trace(
                        go.Box(y=df[feature], name=feature),
                        row=i, col=1
                    )

                fig.update_layout(height=300 * len(selected_features), showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

    with tab4:
        # Biber维度聚类分析
        st.subheader("基于Biber维度的文本聚类")

        # 准备数据
        biber_data = df[biber_columns].dropna()

        if len(biber_data) > 3:
            # 标准化数据
            scaler = StandardScaler()
            scaled_data = scaler.fit_transform(biber_data)

            # 执行层次聚类
            linkage_matrix = sch.linkage(scaled_data, method='ward')

            # 创建树状图
            fig, ax = plt.subplots(figsize=(12, 6))
            dendrogram = sch.dendrogram(linkage_matrix,
                                        labels=df.iloc[biber_data.index]['source'].values,
                                        ax=ax)
            ax.set_title('基于Biber维度的层次聚类树状图')
            ax.set_xlabel('文本来源')
            ax.set_ylabel('距离')
            ax.tick_params(axis='x', rotation=45)
            st.pyplot(fig)

            # PCA降维可视化
            pca = PCA(n_components=2)
            pca_result = pca.fit_transform(scaled_data)

            pca_df = pd.DataFrame(pca_result, columns=['PC1', 'PC2'])
            pca_df['source'] = df.iloc[biber_data.index]['source'].values
            pca_df['level'] = df.iloc[biber_data.index]['level'].values

            fig = px.scatter(pca_df, x='PC1', y='PC2', color='source',
                             hover_data=['level'],
                             title='Biber维度PCA降维可视化')
            st.plotly_chart(fig, use_container_width=True)

            # 解释方差比
            variance_ratio = pca.explained_variance_ratio_
            st.write(f"**PCA解释方差比**: PC1: {variance_ratio[0]:.2%}, PC2: {variance_ratio[1]:.2%}")
        else:
            st.warning("数据量不足，无法进行聚类分析")


# ==================== 统计分析函数 ====================
def perform_anova_analysis(df, feature_col):
    """执行单因素方差分析"""
    if df.empty or feature_col not in df.columns:
        return None

    # 按来源分组
    sources = df['source'].unique()
    if len(sources) < 2:
        return None

    # 准备数据 - 确保每个组的数据是数组形式
    data_groups = []
    valid_sources = []

    for source in sources:
        group_data = df[df['source'] == source][feature_col].dropna()
        # 确保每组至少有2个样本才能进行方差分析
        if len(group_data) >= 2:
            data_groups.append(group_data.values)
            valid_sources.append(source)

    # 需要至少两个有效的组
    if len(data_groups) < 2:
        return None

    # 执行ANOVA
    try:
        f_stat, p_value = f_oneway(*data_groups)

        # 计算自由度
        k = len(data_groups)  # 组数
        N = sum(len(group) for group in data_groups)  # 总样本数

        # 计算效果量（η²）
        # 首先计算总均值和平方和
        all_data = np.concatenate(data_groups)
        total_mean = np.mean(all_data)

        ss_between = 0
        for i, group in enumerate(data_groups):
            group_mean = np.mean(group)
            ss_between += len(group) * (group_mean - total_mean) ** 2

        ss_total = np.sum((all_data - total_mean) ** 2)
        eta_squared = ss_between / ss_total if ss_total > 0 else 0

        # 计算偏η²
        ss_within = ss_total - ss_between
        df_between = k - 1
        df_within = N - k
        partial_eta_squared = ss_between / (ss_between + ss_within) if (ss_between + ss_within) > 0 else 0

        # 计算Cohen's d（成对比较）
        cohen_values = {}
        for i, source1 in enumerate(valid_sources):
            for j, source2 in enumerate(valid_sources):
                if i < j:
                    data1 = df[df['source'] == source1][feature_col].dropna()
                    data2 = df[df['source'] == source2][feature_col].dropna()

                    if len(data1) >= 2 and len(data2) >= 2:
                        # Cohen's d
                        mean_diff = data1.mean() - data2.mean()
                        pooled_std = math.sqrt(
                            ((len(data1) - 1) * data1.std() ** 2 + (len(data2) - 1) * data2.std() ** 2) / (
                                    len(data1) + len(data2) - 2))
                        cohen_d = mean_diff / pooled_std if pooled_std > 0 else 0
                        cohen_values[f"{source1} vs {source2}"] = cohen_d

        return {
            'feature': feature_col,
            'f_statistic': f_stat,
            'p_value': p_value,
            'df_between': df_between,
            'df_within': df_within,
            'eta_squared': eta_squared,
            'partial_eta_squared': partial_eta_squared,
            'significant': p_value < 0.05,
            'cohen_values': cohen_values,
            'valid_sources': valid_sources
        }
    except Exception as e:
        st.error(f"ANOVA分析出错: {str(e)}")
        return None


def perform_tukey_hsd(df, feature_col):
    """执行Tukey HSD事后检验"""
    if df.empty or feature_col not in df.columns:
        return None

    # 准备数据
    data = df[['source', feature_col]].dropna()

    # 确保每个来源至少有2个样本
    source_counts = data['source'].value_counts()
    valid_sources = source_counts[source_counts >= 2].index.tolist()

    if len(valid_sources) < 2:
        return None

    data = data[data['source'].isin(valid_sources)]

    # 执行Tukey HSD
    try:
        tukey = pairwise_tukeyhsd(data[feature_col], data['source'], alpha=0.05)
        return tukey
    except Exception as e:
        st.error(f"Tukey HSD分析出错: {str(e)}")
        return None


def perform_two_way_anova_enhanced(df, feature_col):
    """增强版双因素方差分析，包括交互作用和简单效应分析"""
    if df.empty or feature_col not in df.columns:
        return None

    # 准备数据
    data = df[['source', 'level', feature_col]].dropna()

    # 确保每个来源×等级组合至少有2个样本
    group_counts = data.groupby(['source', 'level']).size()
    valid_groups = group_counts[group_counts >= 2].index.tolist()

    if len(valid_groups) < 4:  # 至少需要4个有效组合
        return None

    # 筛选有效数据
    data['group'] = list(zip(data['source'], data['level']))
    data = data[data['group'].isin(valid_groups)]
    data = data.drop(columns=['group'])

    if len(data['source'].unique()) < 2 or len(data['level'].unique()) < 2:
        return None

    try:
        # 包含交互项的双因素ANOVA
        model = ols(f'{feature_col} ~ C(source) + C(level) + C(source):C(level)', data=data).fit()
        anova_table = anova_lm(model, typ=2)

        # 计算效果量 (Partial Eta Squared)
        ss_source = anova_table.loc['C(source)', 'sum_sq'] if 'C(source)' in anova_table.index else 0
        ss_level = anova_table.loc['C(level)', 'sum_sq'] if 'C(level)' in anova_table.index else 0
        ss_interaction = anova_table.loc[
            'C(source):C(level)', 'sum_sq'] if 'C(source):C(level)' in anova_table.index else 0
        ss_residual = anova_table.loc['Residual', 'sum_sq']
        ss_total = ss_source + ss_level + ss_interaction + ss_residual

        # 偏η²计算
        partial_eta2_source = ss_source / (ss_source + ss_residual) if (ss_source + ss_residual) > 0 else 0
        partial_eta2_level = ss_level / (ss_level + ss_residual) if (ss_level + ss_residual) > 0 else 0
        partial_eta2_interaction = ss_interaction / (ss_interaction + ss_residual) if (
                                                                                              ss_interaction + ss_residual) > 0 else 0

        # 获取p值
        p_source = anova_table.loc['C(source)', 'PR(>F)'] if 'C(source)' in anova_table.index else None
        p_level = anova_table.loc['C(level)', 'PR(>F)'] if 'C(level)' in anova_table.index else None
        p_interaction = anova_table.loc[
            'C(source):C(level)', 'PR(>F)'] if 'C(source):C(level)' in anova_table.index else None

        # 简单效应分析（如果交互作用显著）
        simple_effects = None
        if p_interaction and p_interaction < 0.05:
            simple_effects = perform_simple_effects_analysis(data, feature_col)

        return {
            'feature': feature_col,
            'anova_table': anova_table,
            'source_effect': {
                'F': anova_table.loc['C(source)', 'F'] if 'C(source)' in anova_table.index else None,
                'p': p_source,
                'partial_eta2': partial_eta2_source
            },
            'level_effect': {
                'F': anova_table.loc['C(level)', 'F'] if 'C(level)' in anova_table.index else None,
                'p': p_level,
                'partial_eta2': partial_eta2_level
            },
            'interaction_effect': {
                'F': anova_table.loc['C(source):C(level)', 'F'] if 'C(source):C(level)' in anova_table.index else None,
                'p': p_interaction,
                'partial_eta2': partial_eta2_interaction
            },
            'simple_effects': simple_effects,
            'model_summary': model.summary(),
            'n_samples': len(data),
            'n_sources': len(data['source'].unique()),
            'n_levels': len(data['level'].unique())
        }

    except Exception as e:
        st.error(f"双因素ANOVA分析失败: {str(e)}")
        return None


def perform_simple_effects_analysis(data, feature_col):
    """执行简单效应分析"""
    simple_effects_results = {
        'fixed_source': {},  # 固定来源，分析等级差异
        'fixed_level': {}  # 固定等级，分析来源差异
    }

    # 固定来源，分析不同等级间的差异
    for source in data['source'].unique():
        source_data = data[data['source'] == source]
        if len(source_data['level'].unique()) >= 2:
            # 单因素方差分析
            try:
                f_stat, p_value = f_oneway(*[source_data[source_data['level'] == level][feature_col].values
                                             for level in source_data['level'].unique()])

                # Tukey HSD事后检验
                tukey_data = source_data[['level', feature_col]].dropna()
                if len(tukey_data) >= 3:
                    tukey = pairwise_tukeyhsd(tukey_data[feature_col], tukey_data['level'], alpha=0.05)
                    tukey_summary = tukey.summary()
                    tukey_df = pd.DataFrame(tukey_summary.data[1:], columns=tukey_summary.data[0])
                else:
                    tukey_df = None

                simple_effects_results['fixed_source'][source] = {
                    'F': f_stat,
                    'p': p_value,
                    'tukey_results': tukey_df,
                    'significant': p_value < 0.05
                }
            except:
                pass

    # 固定等级，分析不同来源间的差异
    for level in data['level'].unique():
        level_data = data[data['level'] == level]
        if len(level_data['source'].unique()) >= 2:
            # 单因素方差分析
            try:
                f_stat, p_value = f_oneway(*[level_data[level_data['source'] == source][feature_col].values
                                             for source in level_data['source'].unique()])

                # Tukey HSD事后检验
                tukey_data = level_data[['source', feature_col]].dropna()
                if len(tukey_data) >= 3:
                    tukey = pairwise_tukeyhsd(tukey_data[feature_col], tukey_data['source'], alpha=0.05)
                    tukey_summary = tukey.summary()
                    tukey_df = pd.DataFrame(tukey_summary.data[1:], columns=tukey_summary.data[0])
                else:
                    tukey_df = None

                simple_effects_results['fixed_level'][level] = {
                    'F': f_stat,
                    'p': p_value,
                    'tukey_results': tukey_df,
                    'significant': p_value < 0.05
                }
            except:
                pass

    return simple_effects_results


def interpret_effect_size(partial_eta2):
    """解释偏η²效果量"""
    if partial_eta2 >= 0.14:
        return "大效应", "效应量很大，自变量解释了因变量14%以上的变异"
    elif partial_eta2 >= 0.06:
        return "中效应", "效应量中等，自变量解释了因变量6%-14%的变异"
    elif partial_eta2 >= 0.01:
        return "小效应", "效应量较小，自变量解释了因变量1%-6%的变异"
    else:
        return "可忽略效应", "效应量非常小，可以忽略不计"


def perform_two_way_anova(df, feature_col):
    """执行双因素方差分析（来源 × 等级）"""
    if df.empty or feature_col not in df.columns:
        return None

    # 准备数据
    data = df[['source', 'level', feature_col]].dropna()

    # 确保每个来源×等级组合至少有2个样本
    group_counts = data.groupby(['source', 'level']).size()
    valid_groups = group_counts[group_counts >= 2].index.tolist()

    if len(valid_groups) < 4:  # 至少需要4个有效组合才能进行交互分析
        return None

    # 筛选有效数据
    data['group'] = list(zip(data['source'], data['level']))
    data = data[data['group'].isin(valid_groups)]
    data = data.drop(columns=['group'])

    if len(data['source'].unique()) < 2 or len(data['level'].unique()) < 2:
        return None

    # 执行双因素ANOVA
    try:
        # 只分析主效应，确保模型可以运行
        model = ols(f'{feature_col} ~ C(source) + C(level)', data=data).fit()
        anova_table = anova_lm(model, typ=2)

        return {
            'feature': feature_col,
            'anova_table': anova_table,
            'source_effect': anova_table.loc['C(source)', 'PR(>F)'] if 'C(source)' in anova_table.index else None,
            'level_effect': anova_table.loc['C(level)', 'PR(>F)'] if 'C(level)' in anova_table.index else None,
            'model_summary': model.summary(),
            'n_samples': len(data)
        }
    except Exception as e:
        st.error(f"双因素ANOVA分析失败: {str(e)}")
        return None


# ==================== 结果解释函数 ====================
def interpret_anova_results(result):
    """解释ANOVA统计结果"""
    if not result:
        return "无法进行ANOVA分析。"

    interpretations = []

    # 显著性解释
    if result['significant']:
        interpretations.append(
            f"**组间差异显著 (p={result['p_value']:.4f})**：不同来源的文本在该特征上存在统计学上的显著差异。")
    else:
        interpretations.append(f"**组间差异不显著 (p={result['p_value']:.4f})**：不同来源的文本在该特征上没有显著差异。")

    # 效果量解释
    eta2 = result['eta_squared']
    if eta2 >= 0.14:
        interpretations.append(
            f"**大效应量 (η²={eta2:.3f})**：来源因素解释了约{eta2 * 100:.1f}%的方差，表明来源对特征有很强的解释力。")
    elif eta2 >= 0.06:
        interpretations.append(
            f"**中效应量 (η²={eta2:.3f})**：来源因素解释了约{eta2 * 100:.1f}%的方差，表明来源对特征有中等程度的解释力。")
    elif eta2 >= 0.01:
        interpretations.append(
            f"**小效应量 (η²={eta2:.3f})**：来源因素解释了约{eta2 * 100:.1f}%的方差，表明来源对特征的解释力有限。")
    else:
        interpretations.append(f"**微小效应量 (η²={eta2:.3f})**：来源因素对特征的解释力非常有限。")

    # Cohen's d解释
    if result['cohen_values']:
        interpretations.append("**成对比较效果量分析：**")
        for pair, d in result['cohen_values'].items():
            if abs(d) >= 0.8:
                size = "大"
            elif abs(d) >= 0.5:
                size = "中"
            elif abs(d) >= 0.2:
                size = "小"
            else:
                size = "可忽略"
            interpretations.append(f"- {pair}: Cohen's d={d:.3f} ({size}效应)")

    return "\n\n".join(interpretations)


def interpret_comparison_results(df, feature, source_stats, level_stats):
    """解释不同来源特征对比结果"""
    interpretations = []

    # 找到最大值和最小值的来源
    if not source_stats.empty:
        max_source = source_stats['平均值'].idxmax()
        min_source = source_stats['平均值'].idxmin()
        max_val = source_stats.loc[max_source, '平均值']
        min_val = source_stats.loc[min_source, '平均值']
        diff = max_val - min_val

        interpretations.append(f"**{feature}在不同来源间的差异：**")
        interpretations.append(f"- **{max_source}** 的平均值最高 ({max_val:.3f})")
        interpretations.append(f"- **{min_source}** 的平均值最低 ({min_val:.3f})")
        interpretations.append(f"- 最大差异: {diff:.3f} (相对差异: {diff / min_val * 100:.1f}% if min_val != 0 else 0)")

    # 找到最大值和最小值的等级
    if not level_stats.empty:
        max_level = level_stats['平均值'].idxmax()
        min_level = level_stats['平均值'].idxmin()
        max_val_l = level_stats.loc[max_level, '平均值']
        min_val_l = level_stats.loc[min_level, '平均值']
        diff_l = max_val_l - min_val_l

        interpretations.append(f"\n**{feature}在不同等级间的差异：**")
        interpretations.append(f"- **{max_level}** 等级的平均值最高 ({max_val_l:.3f})")
        interpretations.append(f"- **{min_level}** 等级的平均值最低 ({min_val_l:.3f})")
        interpretations.append(
            f"- 最大差异: {diff_l:.3f} (相对差异: {diff_l / min_val_l * 100:.1f}% if min_val_l != 0 else 0)")

    return "\n".join(interpretations)


def interpret_group_statistics(group_stats, feature_category):
    """解释分组统计结果"""
    interpretations = []

    interpretations.append(f"**{feature_category}分组统计结果分析：**")

    # 计算整体变异性
    overall_variability = group_stats.groupby(['source', 'level'])['mean'].std().mean()
    interpretations.append(f"- **整体变异性**: {overall_variability:.3f} (值越小表示不同组间差异越小)")

    # 分析各来源在不同等级上的表现
    for source in group_stats['source'].unique():
        source_data = group_stats[group_stats['source'] == source]
        if len(source_data) > 1:
            level_trend = source_data.sort_values('level')['mean'].values
            if len(level_trend) >= 2:
                trend = "上升" if level_trend[-1] > level_trend[0] else (
                    "下降" if level_trend[-1] < level_trend[0] else "稳定")
                interpretations.append(f"- **{source}** 在不同等级上呈{trend}趋势")

    return "\n".join(interpretations)


# ==================== 新增可视化函数 ====================
def create_strategy_analysis_visualizations(df):
    """创建LLM策略分析可视化"""
    st.subheader("🤖 LLM策略与表现分析")

    tab1, tab2, tab3 = st.tabs([
        "📊 跨模型对比",
        "🔬 等级一致性",
        "🎯 拟人性分析"
    ])

    with tab1:
        # 跨模型特征对比雷达图
        fig = go.Figure()

        # 选择关键特征
        radar_features = [
            'lexical_density', 'connective_density',
            'avg_sentence_length', 'nominalization_freq',  # 改为频率
            'ttr', 'complexity_score'
        ]

        # 检查特征是否存在
        available_features = [f for f in radar_features if f in df.columns]

        if available_features:
            for source in df['source'].unique():
                source_data = df[df['source'] == source]
                values = []

                for feature in available_features:
                    if feature in source_data.columns:
                        values.append(source_data[feature].mean())
                    else:
                        values.append(0)

                # 添加到雷达图
                fig.add_trace(go.Scatterpolar(
                    r=values,
                    theta=available_features,
                    fill='toself',
                    name=source
                ))

            fig.update_layout(
                polar=dict(
                    radialaxis=dict(
                        visible=True,
                        range=[0, 1]  # 假设值在0-1之间
                    )),
                showlegend=True,
                title="跨模型语言特征雷达图",
                height=500
            )

            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("缺少必要的特征数据")

    with tab2:
        # 等级一致性分析
        analyzer = LLMStrategyAnalyzer()
        strategy_results = analyzer.analyze_prompt_sensitivity(df)

        # 创建热图展示各LLM在不同等级的表现
        level_data = []
        sources = []

        for result in strategy_results:
            sources.append(result['source'])
            level_scores = []

            # 定义等级顺序
            level_order = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']
            for level in level_order:
                if level in result['level_performance']:
                    level_scores.append(result['level_performance'][level])
                else:
                    level_scores.append(0)

            level_data.append(level_scores)

        if sources and level_data:
            fig = px.imshow(
                level_data,
                labels=dict(x="CEFR等级", y="LLM模型", color="复杂度得分"),
                x=level_order,
                y=sources,
                color_continuous_scale='Viridis',
                aspect='auto'
            )

            fig.update_layout(
                title="LLM在不同CEFR等级的表现热图",
                height=400
            )
            st.plotly_chart(fig, use_container_width=True)

            # 显示等级一致性评估
            st.subheader("等级一致性评估")
            for result in strategy_results:
                st.write(f"**{result['source']}**: {result['level_coherence']}")
        else:
            st.warning("缺少等级数据")

    with tab3:
        # AI vs Human 特征对比
        ai_sources = [s for s in df['source'].unique() if s != 'Human']

        if ai_sources:
            fig = make_subplots(
                rows=2, cols=2,
                subplot_titles=('句式重复率', '连接词使用', '情感主观性', '词汇多样性'),
                vertical_spacing=0.15
            )

            # 1. 句式重复率
            if 'pattern_repetition_rate' in df.columns:
                for source in ai_sources + ['Human']:
                    source_data = df[df['source'] == source]
                    if not source_data.empty:
                        fig.add_trace(
                            go.Box(y=source_data['pattern_repetition_rate'], name=source),
                            row=1, col=1
                        )

            # 2. 高级连接词比例
            if 'advanced_connective_ratio' in df.columns:
                for source in ai_sources + ['Human']:
                    source_data = df[df['source'] == source]
                    if not source_data.empty:
                        fig.add_trace(
                            go.Box(y=source_data['advanced_connective_ratio'], name=source),
                            row=1, col=2
                        )

            # 3. 情感主观性
            if 'sentiment_subjectivity' in df.columns:
                for source in ai_sources + ['Human']:
                    source_data = df[df['source'] == source]
                    if not source_data.empty:
                        fig.add_trace(
                            go.Box(y=source_data['sentiment_subjectivity'], name=source),
                            row=2, col=1
                        )

            # 4. MTLD词汇多样性
            if 'mtld_score' in df.columns:
                for source in ai_sources + ['Human']:
                    source_data = df[df['source'] == source]
                    if not source_data.empty:
                        fig.add_trace(
                            go.Box(y=source_data['mtld_score'], name=source),
                            row=2, col=2
                        )

            fig.update_layout(height=600, showlegend=True)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.warning("未找到AI模型数据")


# ==================== 优化后的高级可视化函数 ====================
def create_advanced_visualizations(df):
    """创建高级可视化图表"""
    if df.empty:
        st.warning("没有数据可供可视化分析")
        return

    st.subheader("📈 高级数据分析与可视化")

    # 创建标签页
    tab1, tab2, tab3, tab4, tab5, tab6, tab7, tab8, tab9, tab10 = st.tabs([
        "📊 总体统计",
        "📋 分组统计汇总",
        "📈 特征分布",
        "🔍 来源对比",
        "🔬 统计分析",
        "📊 双因素分析",
        "🤖 LLM策略分析",
        "📊 Biber分析",
        "🧩 新增特征分析",
        "📋 数据概览"
    ])

    with tab1:
        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric("总文件数", len(df))
            st.metric("总组数", df['group'].nunique())
            st.metric("来源数", df['source'].nunique())

        with col2:
            avg_tokens = df['total_tokens'].mean()
            avg_sentences = df['total_sentences'].mean()
            st.metric("平均Token数", f"{avg_tokens:.0f}")
            st.metric("平均句子数", f"{avg_sentences:.0f}")

        with col3:
            avg_sent_len = df['avg_sentence_length'].mean()
            avg_word_len = df['avg_word_length'].mean()
            st.metric("平均句长", f"{avg_sent_len:.1f}")
            st.metric("平均词长", f"{avg_word_len:.2f}")

        with col4:
            avg_flesch = df['flesch_reading_ease'].mean()
            avg_fk_grade = df['flesch_kincaid_grade'].mean()
            st.metric("平均易读性", f"{avg_flesch:.1f}")
            st.metric("平均年级水平", f"{avg_fk_grade:.1f}")

        # 新增：高级特征统计
        col5, col6, col7, col8 = st.columns(4)

        with col5:
            if 'lexical_density' in df.columns:
                avg_lexical = df['lexical_density'].mean()
                st.metric("词汇密度", f"{avg_lexical:.3f}")

            if 'awl_ratio' in df.columns:
                avg_awl = df['awl_ratio'].mean()
                st.metric("学术词汇比", f"{avg_awl:.3f}")

        with col6:
            if 'connective_density' in df.columns:
                avg_conn = df['connective_density'].mean()
                st.metric("连接词密度", f"{avg_conn:.3f}")

            if 'complexity_score' in df.columns:
                avg_complexity = df['complexity_score'].mean()
                st.metric("综合复杂度", f"{avg_complexity:.3f}")

        with col7:
            if 'sentiment_subjectivity' in df.columns:
                avg_subjectivity = df['sentiment_subjectivity'].mean()
                st.metric("情感主观性", f"{avg_subjectivity:.3f}")

            if 'mtld_score' in df.columns:
                avg_mtld = df['mtld_score'].mean()
                st.metric("词汇多样性", f"{avg_mtld:.2f}")

        with col8:
            if 'ai_human_ratio' in df.columns:
                avg_ai_ratio = df['ai_human_ratio'].mean()
                st.metric("AI特征比", f"{avg_ai_ratio:.2f}")

            if 'pattern_repetition_rate' in df.columns:
                avg_repetition = df['pattern_repetition_rate'].mean()
                st.metric("句式重复率", f"{avg_repetition:.3f}")

        # 新增：Biber维度统计
        col9, col10 = st.columns(2)

        with col9:
            biber_columns = [col for col in df.columns if col.startswith('biber_Dimension')]
            if biber_columns:
                st.markdown("**Biber维度得分:**")
                for col in biber_columns[:3]:
                    avg_score = df[col].mean()
                    dim_name = col.replace('biber_', '')
                    st.metric(f"{dim_name}", f"{avg_score:.3f}")

        with col10:
            if biber_columns:
                for col in biber_columns[3:]:
                    avg_score = df[col].mean()
                    dim_name = col.replace('biber_', '')
                    st.metric(f"{dim_name}", f"{avg_score:.3f}")

        # 中国英语变体特征统计
        st.markdown("### 🇨🇳 中国英语变体特征")
        col11, col12, col13, col14 = st.columns(4)
        with col11:
            if 'frontal_modifier_ratio' in df.columns:
                st.metric("前置修饰占比", f"{df['frontal_modifier_ratio'].mean():.3f}")
        with col12:
            if 'simple_sentence_ratio' in df.columns:
                st.metric("单句占比", f"{df['simple_sentence_ratio'].mean():.3f}")
        with col13:
            if 'mlc' in df.columns:
                st.metric("平均从句数(MLC)", f"{df['mlc'].mean():.2f}")
        with col14:
            if 'noun_dependency_distance' in df.columns:
                st.metric("名词修饰距离", f"{df['noun_dependency_distance'].mean():.2f}")
        col15, col16 = st.columns(2)
        with col15:
            if 'local_lexicon_freq' in df.columns:
                st.metric("本土词汇频率", f"{df['local_lexicon_freq'].mean():.4f}")
        with col16:
            if 'passive_voice_freq' in df.columns:
                st.metric("被动语态频率", f"{df['passive_voice_freq'].mean():.3f}")

        # 数据概览说明
        st.markdown("### 数据概览说明")
        st.markdown(f"""
        1. **数据规模**: 共分析了{len(df)}个文本文件，涵盖了{df['source'].nunique()}个不同来源和{df['level'].nunique()}个难度等级。
        2. **文本特征**: 平均每个文本包含{avg_tokens:.0f}个token，{avg_sentences:.0f}个句子。
        3. **语言复杂度**: 平均句长为{avg_sent_len:.1f}个token，平均词长为{avg_word_len:.2f}个字母。
        4. **可读性**: 平均Flesch易读性指数为{avg_flesch:.1f}，对应Flesch-Kincaid年级水平为{avg_fk_grade:.1f}级。
        5. **Biber分析**: 集成了Douglas Biber的多维度分析框架，提供5个维度的语言特征分析。
        6. **中国英语变体**: 新增6个指标（前置修饰占比、单句占比、MLC、名词修饰距离、本土词汇频率、被动语态频率）用于测量中国英语特征。
        """)

    with tab2:
        # 分组统计汇总 - 主要特征都给出分组统计数据
        st.subheader("📊 主要特征分组统计汇总")

        # 定义主要特征（包括Biber特征和中国英语特征）
        main_features = {
            '基本统计特征': ['total_tokens', 'total_sentences', 'total_types', 'ttr'],
            '句法复杂度特征': ['avg_sentence_length', 'avg_word_length', 'avg_dependency_distance',
                               'avg_tree_depth', 'avg_clause_nesting_depth'],
            '语法特征频率': ['passive_voice_freq', 'relative_clauses_freq', 'non_finite_verbs_freq',
                             'inversion_freq', 'nominalization_freq'],
            '易读性指标': ['flesch_reading_ease', 'flesch_kincaid_grade', 'smog_index', 'coleman_liau_index'],
            '词汇复杂度特征': ['lexical_density', 'awl_ratio', 'off_list_ratio', 'rare_word_ratio'],
            '衔接与连贯特征': ['connective_density', 'advanced_connective_ratio', 'connective_variety'],
            '拟人性特征': ['pattern_repetition_rate', 'sentiment_subjectivity', 'mtld_score', 'ai_human_ratio'],
            'Biber维度特征': ['biber_Dimension1', 'biber_Dimension2', 'biber_Dimension3',
                              'biber_Dimension4', 'biber_Dimension5'],
            '综合特征': ['complexity_score', 'clause_density'],
            '新增从句特征': ['nominal_clauses_freq', 'adverbial_clauses_freq', 'relative_clauses_detailed_freq'],
            '新增句首特征': ['non_subject_opener_ratio'],
            '新增虚拟语气': ['subjunctive_mood_freq'],
            '新增情态动词': ['modal_verbs_deontic_freq', 'modal_verbs_epistemic_freq'],
            '中国英语变体特征': ['frontal_modifier_ratio', 'simple_sentence_ratio', 'mlc',
                               'noun_dependency_distance', 'local_lexicon_freq', 'passive_voice_freq']
        }

        # 选择要查看的特征类别
        feature_category = st.selectbox(
            "选择特征类别:",
            list(main_features.keys()),
            key="feature_category_selector"
        )

        # 按来源和等级分组统计
        if feature_category:
            features = main_features[feature_category]

            # 创建分组统计表
            group_stats_list = []

            for feature in features:
                if feature in df.columns:
                    # 按来源和等级分组统计
                    stats_by_source_level = df.groupby(['source', 'level'])[feature].agg(
                        ['mean', 'std', 'count']).round(3)
                    stats_by_source_level = stats_by_source_level.reset_index()
                    stats_by_source_level['feature'] = feature
                    group_stats_list.append(stats_by_source_level)

            if group_stats_list:
                combined_stats = pd.concat(group_stats_list, ignore_index=True)

                # 重塑数据以便更好地展示
                pivot_mean = combined_stats.pivot_table(
                    index=['source', 'level'],
                    columns='feature',
                    values='mean'
                ).round(3)

                st.write(f"**{feature_category} - 按来源和等级分组的均值**")
                st.dataframe(pivot_mean, use_container_width=True)

                # 结果解释
                st.markdown("### 分组统计结果说明")
                interpretation = interpret_group_statistics(combined_stats, feature_category)
                st.markdown(interpretation)

                # 可视化：按来源和等级分组的热图
                if len(features) <= 6:  # 限制特征数量以便可视化
                    fig = make_subplots(
                        rows=1, cols=len(features),
                        subplot_titles=features,
                        shared_yaxes=True
                    )

                    for i, feature in enumerate(features, 1):
                        if feature in df.columns:
                            pivot_data = df.pivot_table(
                                index='source',
                                columns='level',
                                values=feature,
                                aggfunc='mean'
                            ).fillna(0)

                            # 创建热图
                            heatmap = go.Heatmap(
                                z=pivot_data.values,
                                x=pivot_data.columns.tolist(),
                                y=pivot_data.index.tolist(),
                                colorscale='Viridis',
                                showscale=(i == len(features))
                            )

                            fig.add_trace(heatmap, row=1, col=i)
                            fig.update_xaxes(title_text="等级", row=1, col=i)

                    fig.update_layout(
                        height=400,
                        title_text=f"{feature_category} - 按来源和等级的热图对比"
                    )
                    st.plotly_chart(fig, use_container_width=True)

                # 下载分组统计数据
                csv_data = combined_stats.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label=f"下载{feature_category}分组统计数据",
                    data=csv_data,
                    file_name=f"{feature_category}_group_statistics.csv",
                    mime="text/csv"
                )

    with tab3:
        # 特征分布图
        st.subheader("特征分布分析")

        col1, col2 = st.columns(2)

        with col1:
            # 易读性指标分布
            fig = make_subplots(rows=2, cols=2,
                                subplot_titles=('Flesch Reading Ease', 'Flesch-Kincaid Grade',
                                                'SMOG Index', 'Coleman-Liau Index'))

            fig.add_trace(go.Histogram(x=df['flesch_reading_ease'], name='Flesch'), row=1, col=1)
            fig.add_trace(go.Histogram(x=df['flesch_kincaid_grade'], name='FK Grade'), row=1, col=2)
            fig.add_trace(go.Histogram(x=df['smog_index'], name='SMOG'), row=2, col=1)
            fig.add_trace(go.Histogram(x=df['coleman_liau_index'], name='Coleman-Liau'), row=2, col=2)

            fig.update_layout(height=600, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # 句法特征分布
            fig = make_subplots(rows=2, cols=2,
                                subplot_titles=('依存距离', '句法树深度',
                                                '从句嵌套深度', '名词化频率'))

            fig.add_trace(go.Histogram(x=df['avg_dependency_distance'], name='依存距离'), row=1, col=1)
            fig.add_trace(go.Histogram(x=df['avg_tree_depth'], name='句法树深度'), row=1, col=2)
            fig.add_trace(go.Histogram(x=df['avg_clause_nesting_depth'], name='从句嵌套'), row=2, col=1)
            fig.add_trace(go.Histogram(x=df['nominalization_freq'], name='名词化'), row=2, col=2)

            fig.update_layout(height=600, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        # 新增：Biber维度分布
        col3, col4 = st.columns(2)

        with col3:
            biber_columns = [col for col in df.columns if col.startswith('biber_Dimension')]
            if len(biber_columns) >= 3:
                fig = make_subplots(rows=1, cols=3,
                                    subplot_titles=biber_columns[:3])

                for i, col in enumerate(biber_columns[:3], 1):
                    fig.add_trace(
                        go.Histogram(x=df[col], name=col),
                        row=1, col=i
                    )

                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

        with col4:
            if len(biber_columns) >= 5:
                fig = make_subplots(rows=1, cols=2,
                                    subplot_titles=biber_columns[3:5])

                for i, col in enumerate(biber_columns[3:5], 1):
                    fig.add_trace(
                        go.Histogram(x=df[col], name=col),
                        row=1, col=i
                    )

                fig.update_layout(height=400, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

        # 分布特征说明
        st.markdown("### 分布特征说明")
        st.markdown("""
        1. **易读性指标分布**: 展示了四个主要易读性指标的分布情况，可以了解文本的整体可读性水平。
        2. **句法特征分布**: 展示了句法复杂度指标的分布，反映文本的句法结构特征。
        3. **Biber维度分布**: 展示了Biber多维度分析的得分分布，反映文本在不同语言维度上的特征。
        4. **分布形态**: 通过直方图可以观察各特征值的集中趋势、离散程度和偏斜度。
        """)

    with tab4:
        # 来源对比分析
        st.subheader("🔍 不同来源的特征对比")

        # 选择对比特征（包括Biber特征和中国英语特征）
        comparison_features = [
            'avg_sentence_length', 'avg_word_length', 'avg_dependency_distance',
            'avg_tree_depth', 'flesch_reading_ease', 'flesch_kincaid_grade',
            'non_finite_verbs_freq', 'nominalization_freq',  # 改为频率
            'passive_voice_freq', 'relative_clauses_freq',  # 改为频率
            'lexical_density', 'awl_ratio', 'connective_density',
            'complexity_score', 'mtld_score', 'sentiment_subjectivity',
            'nominal_clauses_freq', 'adverbial_clauses_freq',  # 新增从句特征
            'non_subject_opener_ratio', 'subjunctive_mood_freq',  # 新增句首和虚拟语气
            'modal_verbs_deontic_freq', 'modal_verbs_epistemic_freq',  # 新增情态动词
            'frontal_modifier_ratio', 'simple_sentence_ratio', 'mlc',
            'noun_dependency_distance', 'local_lexicon_freq'
        ]

        # 添加Biber特征
        biber_features = [col for col in df.columns if col.startswith('biber_Dimension')]
        comparison_features.extend(biber_features)

        selected_feature = st.selectbox(
            "选择要对比的特征:",
            comparison_features,
            key="comparison_feature_selector"
        )

        if selected_feature and selected_feature in df.columns:
            # 创建分组对比图
            fig = px.box(df, x='source', y=selected_feature, color='level',
                         title=f'{selected_feature} - 不同来源和等级的对比',
                         points="all")
            st.plotly_chart(fig, use_container_width=True)

            # 按来源分组统计
            source_stats = df.groupby('source')[selected_feature].agg(['mean', 'std', 'count']).round(3)
            source_stats.columns = ['平均值', '标准差', '样本数']
            st.write("**按来源分组统计:**")
            st.dataframe(source_stats, use_container_width=True)

            # 按等级分组统计
            level_stats = df.groupby('level')[selected_feature].agg(['mean', 'std', 'count']).round(3)
            level_stats.columns = ['平均值', '标准差', '样本数']
            st.write("**按等级分组统计:**")
            st.dataframe(level_stats, use_container_width=True)

            # 按来源和等级交互统计
            source_level_stats = df.groupby(['source', 'level'])[selected_feature].agg(['mean', 'std', 'count']).round(
                3)
            source_level_stats.columns = ['平均值', '标准差', '样本数']
            st.write("**按来源和等级交互统计:**")
            st.dataframe(source_level_stats, use_container_width=True)

            # 结果解释
            st.markdown("### 对比结果说明")
            interpretation = interpret_comparison_results(df, selected_feature, source_stats, level_stats)
            st.markdown(interpretation)

    with tab5:
        st.subheader("🔬 单因素方差分析结果")

        # 选择要分析的特征（包括Biber特征和中国英语特征）
        feature_options = [
            'avg_sentence_length', 'avg_word_length', 'avg_dependency_distance',
            'avg_tree_depth', 'flesch_reading_ease', 'flesch_kincaid_grade',
            'non_finite_verbs_freq', 'nominalization_freq',  # 改为频率
            'passive_voice_freq', 'relative_clauses_freq',  # 改为频率
            'total_tokens', 'total_sentences', 'ttr',
            'lexical_density', 'awl_ratio', 'connective_density',
            'complexity_score', 'mtld_score', 'sentiment_subjectivity',
            'nominal_clauses_freq', 'adverbial_clauses_freq',  # 新增从句特征
            'non_subject_opener_ratio', 'subjunctive_mood_freq',  # 新增句首和虚拟语气
            'modal_verbs_deontic_freq', 'modal_verbs_epistemic_freq',  # 新增情态动词
            'frontal_modifier_ratio', 'simple_sentence_ratio', 'mlc',
            'noun_dependency_distance', 'local_lexicon_freq'
        ]

        # 添加Biber特征
        biber_features = [col for col in df.columns if col.startswith('biber_Dimension')]
        feature_options.extend(biber_features)

        selected_features = st.multiselect(
            "选择要分析的特征:",
            feature_options,
            default=feature_options[:3] if feature_options else [],
            key="anova_features_selector"
        )

        # 使用session_state来跟踪是否点击了按钮
        if 'run_anova' not in st.session_state:
            st.session_state.run_anova = False

        # 添加执行按钮
        if st.button("执行方差分析", key="run_anova_button"):
            st.session_state.run_anova = True

        # 如果按钮被点击，执行分析
        if st.session_state.run_anova and selected_features:
            anova_results = []

            for feature in selected_features:
                result = perform_anova_analysis(df, feature)
                if result:
                    anova_results.append(result)

                    # 显示结果
                    with st.expander(f"特征: {feature}", expanded=True):
                        col1, col2 = st.columns(2)

                        with col1:
                            st.write(f"**ANOVA结果:**")
                            st.write(f"F({result['df_between']}, {result['df_within']}) = {result['f_statistic']:.4f}")
                            st.write(f"P值: {result['p_value']:.6f}")
                            st.write(f"η² (效果量): {result['eta_squared']:.4f}")
                            st.write(f"偏η² (效果量): {result['partial_eta_squared']:.4f}")

                            if result['significant']:
                                st.success("✓ 组间差异显著 (p < 0.05)")
                            else:
                                st.warning("✗ 组间差异不显著")

                        with col2:
                            st.write("**Cohen's d (成对比较):**")
                            if result['cohen_values']:
                                for pair, d in result['cohen_values'].items():
                                    # 根据Cohen's d值判断效应大小
                                    effect_size = "小" if abs(d) < 0.5 else ("中" if abs(d) < 0.8 else "大")
                                    st.write(f"{pair}: {d:.3f} ({effect_size}效应)")
                            else:
                                st.write("无成对比较数据")

                        # 统计检验结果解释
                        st.markdown("### 统计检验结果解释")
                        interpretation = interpret_anova_results(result)
                        st.markdown(interpretation)

                        # 执行Tukey HSD事后检验（仅在ANOVA显著时）
                        if result['significant']:
                            st.write("**Tukey HSD事后检验:**")
                            tukey_result = perform_tukey_hsd(df, feature)
                            if tukey_result:
                                # 创建更友好的显示格式
                                tukey_summary = tukey_result.summary()
                                tukey_df = pd.DataFrame(tukey_summary.data[1:], columns=tukey_summary.data[0])
                                st.dataframe(tukey_df, use_container_width=True)

                                # 解释Tukey HSD结果
                                significant_pairs = tukey_df[tukey_df['reject'] == True]
                                if not significant_pairs.empty:
                                    st.markdown("**事后检验发现以下显著差异：**")
                                    for _, row in significant_pairs.iterrows():
                                        st.write(
                                            f"- {row['group1']} 与 {row['group2']} 存在显著差异 (p={row['p-adj']:.4f})")
                            else:
                                st.warning("无法执行Tukey HSD检验")

            if anova_results:
                # 创建汇总表
                summary_data = []
                for result in anova_results:
                    summary_data.append({
                        '特征': result['feature'],
                        'F值': f"{result['f_statistic']:.4f}",
                        '自由度': f"({result['df_between']}, {result['df_within']})",
                        'P值': f"{result['p_value']:.6f}",
                        'η²': f"{result['eta_squared']:.4f}",
                        '偏η²': f"{result['partial_eta_squared']:.4f}",
                        '显著性': '是' if result['significant'] else '否'
                    })

                summary_df = pd.DataFrame(summary_data)
                st.subheader("方差分析结果汇总")
                st.dataframe(summary_df, use_container_width=True)

                # 下载汇总结果
                csv_data = summary_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8')
                st.download_button(
                    label="下载方差分析结果",
                    data=csv_data,
                    file_name="anova_results.csv",
                    mime="text/csv"
                )
        elif st.session_state.run_anova and not selected_features:
            st.warning("请先选择要分析的特征")
        elif not st.session_state.run_anova:
            st.info("请点击'执行方差分析'按钮开始分析")

    with tab6:
        st.subheader("📊 增强版双因素方差分析（含交互作用与简单效应）")

        # 选择要分析的特征
        two_way_features = st.multiselect(
            "选择双因素分析特征:",
            feature_options,
            default=feature_options[:2] if feature_options else [],
            key="two_way_features_enhanced_selector"
        )

        # 使用session_state来跟踪是否点击了按钮
        if 'run_enhanced_two_way_anova' not in st.session_state:
            st.session_state.run_enhanced_two_way_anova = False

        # 添加执行按钮
        if st.button("执行增强版双因素方差分析", key="run_enhanced_two_way_anova_button"):
            st.session_state.run_enhanced_two_way_anova = True

        # 如果按钮被点击，执行分析
        if st.session_state.run_enhanced_two_way_anova and two_way_features:
            for feature in two_way_features:
                result = perform_two_way_anova_enhanced(df, feature)

                if result:
                    with st.expander(f"特征: {feature}", expanded=True):
                        # 基本信息
                        st.write(f"**样本量**: {result['n_samples']}个有效样本")
                        st.write(f"**来源数**: {result['n_sources']}个")
                        st.write(f"**等级数**: {result['n_levels']}个")

                        # 双因素ANOVA表
                        st.write("**双因素ANOVA表:**")
                        st.dataframe(result['anova_table'], use_container_width=True)

                        # 主效应和交互作用分析
                        col1, col2, col3 = st.columns(3)

                        with col1:
                            if result['source_effect']['F'] is not None:
                                st.write(f"**来源主效应:**")
                                st.write(f"F值: {result['source_effect']['F']:.4f}")
                                st.write(f"P值: {result['source_effect']['p']:.6f}")
                                st.write(f"偏η²: {result['source_effect']['partial_eta2']:.4f}")

                                effect_size, explanation = interpret_effect_size(
                                    result['source_effect']['partial_eta2'])
                                st.write(f"效果量: {effect_size}")
                                st.caption(explanation)

                                if result['source_effect']['p'] < 0.05:
                                    st.success("✓ 来源效应显著")
                                    st.write("**解释**: 不同来源的文本在该特征上存在显著差异。")
                                else:
                                    st.warning("✗ 来源效应不显著")
                                    st.write("**解释**: 不同来源的文本在该特征上没有显著差异。")

                        with col2:
                            if result['level_effect']['F'] is not None:
                                st.write(f"**等级主效应:**")
                                st.write(f"F值: {result['level_effect']['F']:.4f}")
                                st.write(f"P值: {result['level_effect']['p']:.6f}")
                                st.write(f"偏η²: {result['level_effect']['partial_eta2']:.4f}")

                                effect_size, explanation = interpret_effect_size(result['level_effect']['partial_eta2'])
                                st.write(f"效果量: {effect_size}")
                                st.caption(explanation)

                                if result['level_effect']['p'] < 0.05:
                                    st.success("✓ 等级效应显著")
                                    st.write("**解释**: 不同等级的文本在该特征上存在显著差异。")
                                else:
                                    st.warning("✗ 等级效应不显著")
                                    st.write("**解释**: 不同等级的文本在该特征上没有显著差异。")

                        with col3:
                            if result['interaction_effect']['F'] is not None:
                                st.write(f"**交互作用:**")
                                st.write(f"F值: {result['interaction_effect']['F']:.4f}")
                                st.write(f"P值: {result['interaction_effect']['p']:.6f}")
                                st.write(f"偏η²: {result['interaction_effect']['partial_eta2']:.4f}")

                                effect_size, explanation = interpret_effect_size(
                                    result['interaction_effect']['partial_eta2'])
                                st.write(f"效果量: {effect_size}")
                                st.caption(explanation)

                                if result['interaction_effect']['p'] < 0.05:
                                    st.success("✓ 交互作用显著")
                                    st.write(
                                        "**解释**: 来源和等级之间存在交互作用，即来源效应因等级不同而异，或等级效应因来源不同而异。")
                                else:
                                    st.warning("✗ 交互作用不显著")
                                    st.write("**解释**: 来源和等级之间没有显著的交互作用。")

                        # 简单效应分析（如果交互作用显著）
                        if result['interaction_effect']['p'] and result['interaction_effect']['p'] < 0.05:
                            st.markdown("### 🎯 简单效应分析")

                            # 固定来源，分析等级差异
                            st.markdown("**1. 固定来源，分析不同等级间的差异:**")
                            if result['simple_effects'] and 'fixed_source' in result['simple_effects']:
                                for source, analysis in result['simple_effects']['fixed_source'].items():
                                    st.markdown(f"**来源: {source}**")
                                    st.write(f"F值: {analysis['F']:.4f}, P值: {analysis['p']:.6f}")

                                    if analysis['significant']:
                                        st.success(f"✓ 在{source}中，不同等级间存在显著差异")
                                        if analysis['tukey_results'] is not None:
                                            st.write("**Tukey HSD事后检验:**")
                                            st.dataframe(analysis['tukey_results'], use_container_width=True)

                                            # 提取显著差异对
                                            significant_pairs = analysis['tukey_results'][
                                                analysis['tukey_results']['reject'] == True]
                                            if not significant_pairs.empty:
                                                st.write("**显著差异对:**")
                                                for _, row in significant_pairs.iterrows():
                                                    st.write(
                                                        f"- {row['group1']} vs {row['group2']}: p={row['p-adj']:.4f}")
                                    else:
                                        st.warning(f"✗ 在{source}中，不同等级间无显著差异")

                            # 固定等级，分析来源差异
                            st.markdown("**2. 固定等级，分析不同来源间的差异:**")
                            if result['simple_effects'] and 'fixed_level' in result['simple_effects']:
                                for level, analysis in result['simple_effects']['fixed_level'].items():
                                    st.markdown(f"**等级: {level}**")
                                    st.write(f"F值: {analysis['F']:.4f}, P值: {analysis['p']:.6f}")

                                    if analysis['significant']:
                                        st.success(f"✓ 在{level}等级中，不同来源间存在显著差异")
                                        if analysis['tukey_results'] is not None:
                                            st.write("**Tukey HSD事后检验:**")
                                            st.dataframe(analysis['tukey_results'], use_container_width=True)

                                            # 提取显著差异对
                                            significant_pairs = analysis['tukey_results'][
                                                analysis['tukey_results']['reject'] == True]
                                            if not significant_pairs.empty:
                                                st.write("**显著差异对:**")
                                                for _, row in significant_pairs.iterrows():
                                                    st.write(
                                                        f"- {row['group1']} vs {row['group2']}: p={row['p-adj']:.4f}")
                                    else:
                                        st.warning(f"✗ 在{level}等级中，不同来源间无显著差异")

                        # 双因素分析结果总结
                        st.markdown("### 📋 双因素方差分析总结")

                        summary_text = []

                        if result['source_effect']['p'] < 0.05 and result['level_effect']['p'] < 0.05:
                            summary_text.append("✅ **来源和等级均对特征有显著影响**")
                            summary_text.append(
                                f"   - 来源效应: F={result['source_effect']['F']:.2f}, p={result['source_effect']['p']:.4f}, η²={result['source_effect']['partial_eta2']:.3f}")
                            summary_text.append(
                                f"   - 等级效应: F={result['level_effect']['F']:.2f}, p={result['level_effect']['p']:.4f}, η²={result['level_effect']['partial_eta2']:.3f}")
                        elif result['source_effect']['p'] < 0.05:
                            summary_text.append("ℹ️ **只有来源对特征有显著影响**")
                            summary_text.append(
                                f"   - 来源效应显著: F={result['source_effect']['F']:.2f}, p={result['source_effect']['p']:.4f}, η²={result['source_effect']['partial_eta2']:.3f}")
                            summary_text.append(
                                f"   - 等级效应不显著: F={result['level_effect']['F']:.2f}, p={result['level_effect']['p']:.4f}")
                        elif result['level_effect']['p'] < 0.05:
                            summary_text.append("ℹ️ **只有等级对特征有显著影响**")
                            summary_text.append(
                                f"   - 等级效应显著: F={result['level_effect']['F']:.2f}, p={result['level_effect']['p']:.4f}, η²={result['level_effect']['partial_eta2']:.3f}")
                            summary_text.append(
                                f"   - 来源效应不显著: F={result['source_effect']['F']:.2f}, p={result['source_effect']['p']:.4f}")
                        else:
                            summary_text.append("⚠️ **来源和等级对特征均无显著影响**")

                        if result['interaction_effect']['p'] and result['interaction_effect']['p'] < 0.05:
                            summary_text.append(
                                f"🔄 **交互作用显著**: F={result['interaction_effect']['F']:.2f}, p={result['interaction_effect']['p']:.4f}, η²={result['interaction_effect']['partial_eta2']:.3f}")
                            summary_text.append("   - 需要进行简单效应分析来理解交互作用模式")
                        elif result['interaction_effect']['p']:
                            summary_text.append("🔄 **交互作用不显著**")

                        st.markdown("\n".join(summary_text))

                        # 实践意义解释
                        st.markdown("### 🎯 实践意义解释")

                        interpretation = []

                        if result['source_effect']['p'] < 0.05:
                            effect_magnitude, _ = interpret_effect_size(result['source_effect']['partial_eta2'])
                            if effect_magnitude == "大效应":
                                interpretation.append(
                                    f"- **来源差异具有重要实践意义**：不同来源（如不同LLM）在'{feature}'特征上存在实质性差异")
                            elif effect_magnitude == "中效应":
                                interpretation.append(
                                    f"- **来源差异具有中等实践意义**：不同来源在'{feature}'特征上存在可观察的差异")
                            elif effect_magnitude == "小效应":
                                interpretation.append(f"- **来源差异实践意义有限**：虽然统计显著，但实际差异较小")

                        if result['level_effect']['p'] < 0.05:
                            effect_magnitude, _ = interpret_effect_size(result['level_effect']['partial_eta2'])
                            if effect_magnitude == "大效应":
                                interpretation.append(
                                    f"- **等级差异具有重要实践意义**：不同CEFR等级在'{feature}'特征上存在实质性差异")
                            elif effect_magnitude == "中效应":
                                interpretation.append(
                                    f"- **等级差异具有中等实践意义**：不同等级在'{feature}'特征上存在可观察的差异")
                            elif effect_magnitude == "小效应":
                                interpretation.append(f"- **等级差异实践意义有限**：虽然统计显著，但实际差异较小")

                        if result['interaction_effect']['p'] and result['interaction_effect']['p'] < 0.05:
                            interpretation.append(
                                f"- **存在交互作用**：来源对特征的影响因等级不同而异，或等级对特征的影响因来源不同而异")
                            interpretation.append(f"  例如：某些LLM在不同等级上的表现差异较大，而其他LLM的表现相对稳定")

                        if interpretation:
                            st.markdown("\n".join(interpretation))

                        # 下载分析结果
                        st.markdown("---")
                        st.markdown("### 💾 下载分析结果")

                        # 准备下载数据
                        download_data = {
                            '分析特征': [feature],
                            '总样本数': [result['n_samples']],
                            '来源数': [result['n_sources']],
                            '等级数': [result['n_levels']],
                            '来源F值': [result['source_effect']['F']],
                            '来源P值': [result['source_effect']['p']],
                            '来源偏η²': [result['source_effect']['partial_eta2']],
                            '等级F值': [result['level_effect']['F']],
                            '等级P值': [result['level_effect']['p']],
                            '等级偏η²': [result['level_effect']['partial_eta2']],
                            '交互作用F值': [result['interaction_effect']['F']],
                            '交互作用P值': [result['interaction_effect']['p']],
                            '交互作用偏η²': [result['interaction_effect']['partial_eta2']]
                        }

                        download_df = pd.DataFrame(download_data)
                        csv_data = download_df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8')

                        st.download_button(
                            label="下载双因素ANOVA结果",
                            data=csv_data,
                            file_name=f"two_way_anova_{feature}.csv",
                            mime="text/csv"
                        )

                else:
                    st.warning(
                        f"无法对特征 '{feature}' 进行双因素方差分析。可能原因：样本量不足或数据分布不符合方差分析假设。")
        elif st.session_state.run_enhanced_two_way_anova and not two_way_features:
            st.warning("请先选择要分析的特征")
        elif not st.session_state.run_enhanced_two_way_anova:
            st.info("请点击'执行增强版双因素方差分析'按钮开始分析")

    with tab7:
        # 调用LLM策略分析可视化
        create_strategy_analysis_visualizations(df)

    with tab8:
        # 调用Biber分析可视化
        create_biber_visualizations(df)

    with tab9:
        st.subheader("🧩 新增特征分析")

        # 新增特征分类（包括中国英语变体）
        new_features = {
            '从句类型特征': ['nominal_clauses_freq', 'adverbial_clauses_freq', 'relative_clauses_detailed_freq',
                             'clause_type_nominal', 'clause_type_adverbial', 'clause_type_relative'],
            '句首开启特征': ['sentence_openers_subject', 'sentence_openers_non_subject', 'non_subject_opener_ratio'],
            '虚拟语气特征': ['subjunctive_mood_count', 'subjunctive_mood_freq'],
            '情态动词分类': ['modal_verbs_deontic', 'modal_verbs_epistemic', 'modal_verbs_deontic_freq',
                             'modal_verbs_epistemic_freq'],
            '名词化后缀特征': ['nominalization_tion_freq', 'nominalization_sion_freq', 'nominalization_ment_freq',
                               'nominalization_ness_freq', 'nominalization_ity_freq', 'nominalization_ance_freq',
                               'nominalization_ence_freq', 'nominalization_ism_freq', 'nominalization_ship_freq',
                               'nominalization_hood_freq', 'nominalization_dom_freq'],
            '中国英语变体特征': ['frontal_modifier_ratio', 'simple_sentence_ratio', 'mlc',
                               'noun_dependency_distance', 'local_lexicon_freq']
        }

        # 选择特征类别
        selected_category = st.selectbox(
            "选择新增特征类别:",
            list(new_features.keys()),
            key="new_features_category"
        )

        if selected_category:
            features = new_features[selected_category]

            # 创建特征分析图表
            col1, col2 = st.columns(2)

            with col1:
                # 选择具体特征
                selected_feature = st.selectbox(
                    f"选择{selected_category}特征:",
                    [f for f in features if f in df.columns],
                    key=f"new_feature_{selected_category}"
                )

                if selected_feature:
                    # 创建箱线图
                    fig = px.box(df, x='source', y=selected_feature, color='level',
                                 title=f'{selected_feature} - 不同来源和等级的对比',
                                 points="all")
                    st.plotly_chart(fig, use_container_width=True)

                    # 创建小提琴图
                    fig = px.violin(df, x='source', y=selected_feature, color='level',
                                    box=True, points="all",
                                    title=f'{selected_feature} - 分布对比')
                    st.plotly_chart(fig, use_container_width=True)

            with col2:
                if selected_feature:
                    # 按来源分组统计
                    source_stats = df.groupby('source')[selected_feature].agg(['mean', 'std', 'count']).round(3)
                    source_stats.columns = ['平均值', '标准差', '样本数']
                    st.write(f"**{selected_feature} - 按来源分组统计:**")
                    st.dataframe(source_stats, use_container_width=True)

                    # 按等级分组统计
                    level_stats = df.groupby('level')[selected_feature].agg(['mean', 'std', 'count']).round(3)
                    level_stats.columns = ['平均值', '标准差', '样本数']
                    st.write(f"**{selected_feature} - 按等级分组统计:**")
                    st.dataframe(level_stats, use_container_width=True)

                    # 特征解释
                    st.markdown("### 特征解释")
                    if selected_category == '从句类型特征':
                        st.markdown("""
                        **从句类型特征解释:**
                        - **名词性从句频率 (nominal_clauses_freq)**: 每句中名词性从句的平均数量
                        - **状语从句频率 (adverbial_clauses_freq)**: 每句中状语从句的平均数量  
                        - **定语从句频率 (relative_clauses_detailed_freq)**: 每句中定语从句的平均数量
                        - **从句类型数量**: 不同类型从句的绝对数量统计
                        """)
                    elif selected_category == '句首开启特征':
                        st.markdown("""
                        **句首开启特征解释:**
                        - **主语开启句子数量 (sentence_openers_subject)**: 以主语开头的句子数量
                        - **非主语开启句子数量 (sentence_openers_non_subject)**: 以非主语成分开头的句子数量
                        - **非主语开启比例 (non_subject_opener_ratio)**: 非主语开启句子占总句子的比例
                        """)
                    elif selected_category == '虚拟语气特征':
                        st.markdown("""
                        **虚拟语气特征解释:**
                        - **虚拟语气数量 (subjunctive_mood_count)**: 文本中虚拟语气的总数量
                        - **虚拟语气频率 (subjunctive_mood_freq)**: 每句中虚拟语气的平均数量
                        """)
                    elif selected_category == '情态动词分类':
                        st.markdown("""
                        **情态动词分类特征解释:**
                        - **道义情态动词 (modal_verbs_deontic)**: 表示义务、必要性等的情态动词数量
                        - **认识情态动词 (modal_verbs_epistemic)**: 表示可能性、推测等的情态动词数量
                        - **情态动词频率**: 每单词中各类情态动词的平均数量
                        """)
                    elif selected_category == '名词化后缀特征':
                        st.markdown("""
                        **名词化后缀特征解释:**
                        - **各种名词化后缀频率**: 每单词中特定后缀名词化词汇的平均数量
                        - **后缀分析**: 反映文本的抽象性和正式程度
                        """)
                    elif selected_category == '中国英语变体特征':
                        st.markdown("""
                        **中国英语变体特征解释:**
                        - **前置修饰成分占比 (frontal_modifier_ratio)**: 定语/状语出现在被修饰词前的比例，反映汉语前置修饰习惯的影响。
                        - **单句占比 (simple_sentence_ratio)**: 无从句的句子占总句子的比例，反映简单句使用偏好。
                        - **平均从句数 (MLC)**: 每句的平均从句数量，是句法复杂度的核心指标。
                        - **名词修饰成分依赖距离 (noun_dependency_distance)**: 名词与其修饰语的平均位置差，反映修饰语的紧密程度。
                        - **本土化词汇使用频率 (local_lexicon_freq)**: 中国英语特色词汇（音译/译借词）在文本中的出现频率。
                        """)

    with tab10:
        st.subheader("📋 详细数据表格")

        # 显示数据概览
        st.markdown("### 数据概览")
        st.write(f"**总样本数**: {len(df)}")
        st.write(f"**来源分布**:")
        source_dist = df['source'].value_counts()
        st.dataframe(source_dist, use_container_width=True)

        st.write(f"**等级分布**:")
        level_dist = df['level'].value_counts()
        st.dataframe(level_dist, use_container_width=True)

        # 添加数据筛选选项
        col1, col2 = st.columns(2)
        with col1:
            selected_sources = st.multiselect(
                "筛选来源:",
                options=df['source'].unique(),
                default=df['source'].unique()[:min(3, len(df['source'].unique()))] if len(
                    df['source'].unique()) > 0 else [],
                key="source_filter"
            )
        with col2:
            selected_levels = st.multiselect(
                "筛选等级:",
                options=df['level'].unique(),
                default=df['level'].unique()[:min(3, len(df['level'].unique()))] if len(
                    df['level'].unique()) > 0 else [],
                key="level_filter"
            )

        # 应用筛选
        if selected_sources and selected_levels:
            filtered_df = df[
                (df['source'].isin(selected_sources)) &
                (df['level'].isin(selected_levels))
                ]
        elif selected_sources:
            filtered_df = df[df['source'].isin(selected_sources)]
        elif selected_levels:
            filtered_df = df[df['level'].isin(selected_levels)]
        else:
            filtered_df = df

        st.dataframe(filtered_df, use_container_width=True)


def main():
    st.title("🔬 高级语言特征分析工具 (集成Biber多维度分析 & 中国英语变体)")
    st.markdown("""
    ### 功能概述
    本工具使用Spacy提取和分析文本的复杂语言特征，包括：
    - 基本文本统计
    - 句法复杂度分析
    - 易读性评估
    - 词汇丰富度分析
    - 衔接与连贯分析
    - 拟人性与文本风格分析
    - **Biber多维度分析（新增）**
    - **新增特征：从句类型、句首开启结构、虚拟语气、情态动词分类**
    - **中国英语变体测量指标（新增）**
    - LLM策略分析
    - 统计假设检验
    - 双因素方差分析

    ### 频率计算说明
    所有频数特征均已转换为频率：
    - **句子层面特征**: 频数 ÷ 句子总数
    - **单词层面特征**: 频数 ÷ 单词总数

    ### 中国英语变体指标说明
    - **前置修饰占比**：定语/状语出现在被修饰词前的比例
    - **单句占比**：无从句句子比例
    - **平均从句数(MLC)**：句法复杂度核心指标
    - **名词修饰距离**：名词与其修饰语的平均位置差
    - **本土词汇频率**：中国英语特色词汇出现频率
    - **被动语态频率**：被动句比例
    """)

    # 侧边栏
    with st.sidebar:
        st.header("⚙️ 设置")

        # 目录选择
        st.subheader("选择目录")
        directory = st.text_input("输入目录路径:", value="corpus//")

        # 缓存选项
        st.subheader("缓存选项")
        use_cache = st.checkbox("启用分析结果缓存 (加快重复分析)", value=True)

        st.subheader("分析选项")
        show_advanced_features = st.checkbox("启用高级特征提取", value=True)

        # 新增：统计分析选项
        st.subheader("统计分析选项")
        enable_anova_analysis = st.checkbox("启用方差分析", value=True)
        enable_two_way_anova = st.checkbox("启用双因素方差分析（含交互作用）", value=True)
        enable_effect_size = st.checkbox("计算效果量（Cohen's d, η²）", value=True)
        enable_post_hoc = st.checkbox("执行事后多重比较", value=True)
        # 新增：特征选择
        st.subheader("特征选择")
        enable_lexical_analysis = st.checkbox("启用词汇复杂度分析", value=True)
        enable_cohesion_analysis = st.checkbox("启用衔接与连贯分析", value=True)
        enable_humanlikeness_analysis = st.checkbox("启用拟人性分析", value=True)
        enable_biber_analysis = st.checkbox("启用Biber多维度分析", value=True)
        enable_strategy_analysis = st.checkbox("启用LLM策略分析", value=True)
        enable_new_features = st.checkbox("启用新增特征分析", value=True)
        enable_chinese_english_features = st.checkbox("启用中国英语变体特征", value=True)

        process_on_click = st.button("🚀 开始分析", type="primary", use_container_width=True)

    # 主内容区
    if process_on_click and directory and os.path.exists(directory):
        with st.spinner("正在扫描目录并统计文件..."):
            df = process_directory_advanced(directory, nlp, use_cache=use_cache)

            if not df.empty:
                st.success(f"分析完成！共处理 {len(df)} 个文件，来自 {df['group'].nunique()} 个组")
                st.success(f"识别到 {df['source'].nunique()} 个来源: {', '.join(df['source'].unique())}")
                st.success(f"识别到 {df['level'].nunique()} 个等级: {', '.join(df['level'].unique())}")

                # 将数据保存到session_state中，以便其他函数访问
                st.session_state['analysis_df'] = df

                # 显示结果
                create_advanced_visualizations(df)

                # 导出选项
                st.subheader("📥 导出数据")
                col1, col2, col3 = st.columns(3)

                with col1:
                    # CSV导出（完整数据）
                    csv_data = df.to_csv(index=False, encoding='utf-8-sig').encode('utf-8')
                    st.download_button(
                        label="下载完整CSV",
                        data=csv_data,
                        file_name="advanced_language_features.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                with col2:
                    # 原始格式导出
                    output_lines = ["group\tsource\tlevel\tfilename"]

                    # 获取所有特征列（排除group, source, level, filename, filepath）
                    feature_columns = [col for col in df.columns if col not in
                                       ['group', 'source', 'level', 'filename', 'filepath']]

                    output_lines[0] += "\t" + "\t".join(feature_columns)

                    for _, row in df.iterrows():
                        features = [str(row.get(col, 0)) for col in feature_columns]
                        line = f"{row['group']}\t{row['source']}\t{row['level']}\t{row['filename']}\t" + "\t".join(
                            features)
                        output_lines.append(line)

                    output_text = "\n".join(output_lines)
                    st.download_button(
                        label="下载原始格式",
                        data=output_text.encode('utf-8'),
                        file_name="features_output.txt",
                        mime="text/plain",
                        use_container_width=True
                    )

                with col3:
                    # 导出分组统计（包括Biber统计和中国英语特征）
                    group_stats = df.groupby(['source', 'level']).agg({
                        'avg_sentence_length': ['mean', 'std'],
                        'avg_dependency_distance': ['mean', 'std'],
                        'flesch_reading_ease': ['mean', 'std'],
                        'total_tokens': ['mean', 'std'],
                        'nominalization_freq': ['mean', 'std'],
                        'non_finite_verbs_freq': ['mean', 'std'],
                        'lexical_density': ['mean', 'std'],
                        'awl_ratio': ['mean', 'std'],
                        'connective_density': ['mean', 'std'],
                        'complexity_score': ['mean', 'std'],
                        'biber_Dimension1': ['mean', 'std'],
                        'biber_Dimension2': ['mean', 'std'],
                        'biber_Dimension3': ['mean', 'std'],
                        'nominal_clauses_freq': ['mean', 'std'],
                        'non_subject_opener_ratio': ['mean', 'std'],
                        'frontal_modifier_ratio': ['mean', 'std'],
                        'simple_sentence_ratio': ['mean', 'std'],
                        'mlc': ['mean', 'std'],
                        'noun_dependency_distance': ['mean', 'std'],
                        'local_lexicon_freq': ['mean', 'std'],
                        'passive_voice_freq': ['mean', 'std']
                    }).round(3)

                    # 扁平化列名
                    group_stats.columns = ['_'.join(col).strip() for col in group_stats.columns.values]
                    stats_csv = group_stats.reset_index().to_csv(index=False, encoding='utf-8-sig').encode('utf-8')

                    st.download_button(
                        label="下载分组统计",
                        data=stats_csv,
                        file_name="group_statistics.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

            else:
                st.warning("没有找到可处理的文本文件")
                st.info("""
                请确保：
                1. 目录路径正确
                2. 目录中包含.txt等文本文件
                3. 文件路径包含足够的目录层级（用于分组）
                """)

    elif process_on_click:
        st.error("请输入有效的目录路径！")

    # 如果有之前分析的数据，直接显示可视化
    elif 'analysis_df' in st.session_state and not st.session_state['analysis_df'].empty:
        df = st.session_state['analysis_df']
        st.info("显示之前分析的数据结果")
        create_advanced_visualizations(df)

    # 使用说明
    with st.expander("📖 详细使用说明"):
        st.markdown("""
        ### 目录结构要求

        工具会自动递归遍历指定目录下的所有子目录，并按以下规则分组：

        **文件路径示例：
        **corpus/
├── 01A1/
│ ├── Human/
│ │ ├── file1.txt
│ │ └── file2.txt
│ ├── DeepSeek/
│ │ └── file3.txt
│ └── Llama3.1/
│ └── file4.txt
└── 02B2/
├── Human/
└── Qwen/

**分组规则：**
- **来源(Source):** 倒数第一层目录（如Human, DeepSeek, Llama3.1, Qwen）
- **等级(Level):** 倒数第二层目录，自动标准化（A1, B1, B2等）
- **组名(Group):** 来源+等级（如Human+A1, DeepSeek+B2）

### 提取的特征

**1. 基本统计特征:**
- 总token数、总句子数、总type数
- 平均句长、平均词长、类符形符比(TTR)

**2. 句法复杂度特征:**
- 平均依存距离、平均句法树深度
- 被动语态频率、定语从句频率、非谓语动词频率、倒装句频率
- 名词化词语频率、独立主格结构频率
- 从句嵌套最大深度、平均深度

**3. 词汇复杂度特征:**
- 词汇密度（实词比例）
- 学术词汇比例（AWL词汇）
- 非常用词汇比例（Off-list words）
- 罕见词比例

**4. 衔接与连贯特征:**
- 连接词密度
- 高级连接词比例
- 连接词多样性

**5. 拟人性特征:**
- 句式重复率
- AI特征模式检测
- 人类特征模式检测
- 情感主观性
- 词汇多样性（MTLD）

**6. Biber多维度分析特征（新增）:**
- **维度1**: 交互性 vs 信息性 (私动词、that省略、缩略形式等)
- **维度2**: 叙事性 vs 非叙事性 (过去时、第三人称代词、完成体等)
- **维度3**: 明晰性 vs 情境依赖 (wh关系从句、介词短语、名词化等)
- **维度4**: 说服性 vs 非说服性 (连接状语、情态动词、劝说性动词等)
- **维度5**: 抽象性 vs 非抽象性 (被动语态、过去分词、抽象名词化等)

**7. 新增特征:**
- **从句类型**: 名词性从句、状语从句、定语从句（频率）
- **句首开启结构**: 主语开启 vs 非主语开启比例
- **虚拟语气**: 虚拟语气检测与频率
- **情态动词分类**: 道义情态 vs 认识情态（频率）
- **名词化后缀**: 各种名词化后缀的详细频率统计

**8. 中国英语变体特征（新增）:**
- **前置修饰占比**: 定语/状语出现在被修饰词前的比例，反映汉语前置修饰习惯的影响
- **单句占比**: 无从句句子比例，反映简单句使用偏好
- **平均从句数(MLC)**: 句法复杂度核心指标
- **名词修饰距离**: 名词与其修饰语的平均位置差，反映修饰语的紧密程度
- **本土词汇频率**: 中国英语特色词汇（音译/译借词）出现频率
- **被动语态频率**: 被动句比例

**9. 易读性指标:**
- Flesch Reading Ease (0-100，越高越易读)
- Flesch-Kincaid Grade Level (美国年级水平)
- SMOG Index (复杂度指数)
- Coleman-Liau Index (年级水平)

**10. 综合特征:**
- 综合复杂度得分
- 从句密度

**11. 统计分析:**
- 单因素方差分析 (ANOVA)
- 双因素方差分析 (来源 × 等级)
- Tukey HSD事后多重比较
- 效果量计算 (Cohen's d, η²)

### 频率计算方法
- **句子层面特征**: 频数 ÷ 句子总数（如被动语态频率、从句频率等）
- **单词层面特征**: 频数 ÷ 单词总数（如名词化后缀频率、情态动词频率等）

### 输出格式

支持三种输出格式：
1. **完整CSV:** 包含所有特征和元数据
2. **原始格式:** 组名\\t来源\\t等级\\t文件名\\t特征1\\t...\\t特征n
3. **分组统计:** 按来源和等级分组的均值与标准差（包括Biber维度统计和新增特征统计）
""")

with st.expander("🔍 统计方法说明"):
    st.markdown("""
### 双因素方差分析增强功能

**交互作用分析:**
- 检验来源和等级两个因素之间是否存在交互作用
- 交互作用显著意味着：来源对特征的影响因等级不同而异，或等级对特征的影响因来源不同而异
- 计算公式：`特征 ~ C(来源) + C(等级) + C(来源):C(等级)`

**效果量指标（偏η² - Partial Eta Squared）:**
- 表示每个因素独立解释的方差比例
- 计算公式：SS_effect / (SS_effect + SS_residual)
- 解释标准：
  - η² ≥ 0.14：大效应（实践意义重大）
  - 0.06 ≤ η² < 0.14：中效应（有实践意义）
  - 0.01 ≤ η² < 0.06：小效应（实践意义有限）
  - η² < 0.01：可忽略效应

**简单效应分析:**
- 当交互作用显著时进行
- **固定来源**：在每个来源内部，比较不同等级间的差异
- **固定等级**：在每个等级内部，比较不同来源间的差异
- 使用Tukey HSD进行多重比较，控制第一类错误

**结果解释示例:**
1. **主效应显著，交互作用不显著**：因素对特征的影响是独立的
2. **交互作用显著**：需要进行简单效应分析
   - 例如：发现"在Human文本中，不同等级间无显著差异，但在ChatGPT文本中，A1与C2等级差异显著"
3. **只有简单效应显著**：差异只存在于特定条件下
   - 例如："仅在B2等级中，Human与ChatGPT存在显著差异"

**实践意义:**
- 结合统计显著性和效果量进行综合判断
- 大效应量+统计显著：具有重要实践意义
- 小效应量+统计显著：可能需要谨慎解释
- 效应量小：即使统计显著，实际意义可能有限
""")

if __name__ == "__main__":
    main()