#!/usr/bin/env python3
"""
TESOL Journal Data Unsupervised Learning Analyzer
对提取的期刊数据进行无监督学习分析
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import LatentDirichletAllocation, PCA
from sklearn.manifold import TSNE
import umap
from sklearn.metrics import silhouette_score
from wordcloud import WordCloud
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer
import re
from collections import Counter
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

class TESOLDataAnalyzer:
    def __init__(self, excel_file="Linguistics Journal Scoping Review.xlsx"):
        """初始化分析器"""
        self.excel_file = excel_file
        self.data = None
        self.processed_texts = None
        self.tfidf_matrix = None
        self.topics = None
        
        # 下载必要的NLTK数据
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt')
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords')
        try:
            nltk.data.find('corpora/wordnet')
        except LookupError:
            nltk.download('wordnet')
    
    def load_and_prepare_data(self):
        """加载和预处理数据"""
        print("📊 加载数据...")
        
        try:
            self.data = pd.read_excel(self.excel_file)
            print(f"✅ 成功加载 {len(self.data)} 篇文章")
            
            # 数据基本信息
            print(f"📈 数据概览:")
            print(f"  - 时间范围: {self.data['Publication Year'].min()} - {self.data['Publication Year'].max()}")
            print(f"  - 作者数量: {len(self.data['Author(s)'].dropna().unique())}")
            print(f"  - 有摘要的文章: {len(self.data.dropna(subset=['Abstracts']))}")
            
            return True
            
        except Exception as e:
            print(f"❌ 加载数据失败: {e}")
            return False
    
    def preprocess_text(self, text):
        """文本预处理"""
        if pd.isna(text) or text == '':
            return ""
        
        # 转换为小写
        text = str(text).lower()
        
        # 移除特殊字符，保留字母和空格
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # 分词
        tokens = word_tokenize(text)
        
        # 移除停用词
        stop_words = set(stopwords.words('english'))
        # 添加领域特定停用词
        domain_stops = {'study', 'research', 'article', 'paper', 'analysis', 'data', 
                       'results', 'findings', 'students', 'teachers', 'learning', 
                       'teaching', 'language', 'english', 'tesol'}
        stop_words.update(domain_stops)
        
        # 词形还原
        lemmatizer = WordNetLemmatizer()
        
        processed_tokens = []
        for token in tokens:
            if (len(token) > 2 and 
                token not in stop_words and 
                token.isalpha()):
                processed_tokens.append(lemmatizer.lemmatize(token))
        
        return ' '.join(processed_tokens)
    
    def prepare_text_data(self):
        """准备文本数据用于分析"""
        print("🔤 预处理文本数据...")
        
        # 合并标题和摘要
        self.data['combined_text'] = (
            self.data['Title'].fillna('') + ' ' + 
            self.data['Abstracts'].fillna('')
        )
        
        # 预处理文本
        self.processed_texts = [
            self.preprocess_text(text) 
            for text in self.data['combined_text']
        ]
        
        # 过滤空文本
        valid_indices = [i for i, text in enumerate(self.processed_texts) if len(text) > 10]
        self.processed_texts = [self.processed_texts[i] for i in valid_indices]
        self.data = self.data.iloc[valid_indices].reset_index(drop=True)
        
        print(f"✅ 预处理完成，有效文本: {len(self.processed_texts)}")
    
    def create_tfidf_matrix(self, max_features=1000):
        """创建TF-IDF矩阵"""
        print("📊 创建TF-IDF矩阵...")
        
        vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),  # 包含单词和双词组合
            min_df=2,  # 至少出现在2个文档中
            max_df=0.95  # 最多出现在95%的文档中
        )
        
        self.tfidf_matrix = vectorizer.fit_transform(self.processed_texts)
        self.feature_names = vectorizer.get_feature_names_out()
        
        print(f"✅ TF-IDF矩阵创建完成: {self.tfidf_matrix.shape}")
        return vectorizer
    
    def topic_modeling_lda(self, n_topics=8):
        """LDA主题建模"""
        print(f"🎯 进行LDA主题建模 (主题数: {n_topics})...")
        
        # 使用Count Vectorizer for LDA
        count_vectorizer = CountVectorizer(
            max_features=1000,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        
        count_matrix = count_vectorizer.fit_transform(self.processed_texts)
        
        # LDA模型
        lda = LatentDirichletAllocation(
            n_components=n_topics,
            random_state=42,
            max_iter=10
        )
        
        lda.fit(count_matrix)
        
        # 提取主题
        feature_names = count_vectorizer.get_feature_names_out()
        topics = []
        
        for topic_idx, topic in enumerate(lda.components_):
            top_words_idx = topic.argsort()[-10:][::-1]
            top_words = [feature_names[i] for i in top_words_idx]
            topics.append({
                'topic_id': topic_idx,
                'words': top_words,
                'weights': topic[top_words_idx]
            })
        
        self.topics = topics
        
        # 为每篇文章分配主题
        doc_topic_dist = lda.transform(count_matrix)
        self.data['dominant_topic'] = np.argmax(doc_topic_dist, axis=1)
        self.data['topic_probability'] = np.max(doc_topic_dist, axis=1)
        
        print("✅ LDA主题建模完成")
        return lda, topics
    
    def cluster_analysis(self, n_clusters=6):
        """聚类分析"""
        print(f"🎯 进行K-means聚类分析 (聚类数: {n_clusters})...")
        
        if self.tfidf_matrix is None:
            self.create_tfidf_matrix()
        
        # K-means聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(self.tfidf_matrix)
        
        # 计算轮廓系数
        silhouette_avg = silhouette_score(self.tfidf_matrix, cluster_labels)
        
        self.data['cluster'] = cluster_labels
        
        print(f"✅ 聚类完成，轮廓系数: {silhouette_avg:.3f}")
        
        # 分析每个聚类的特征词
        cluster_centers = kmeans.cluster_centers_
        cluster_keywords = []
        
        for i, center in enumerate(cluster_centers):
            top_indices = center.argsort()[-10:][::-1]
            top_words = [self.feature_names[idx] for idx in top_indices]
            cluster_keywords.append({
                'cluster_id': i,
                'keywords': top_words,
                'scores': center[top_indices]
            })
        
        return kmeans, cluster_keywords
    
    def temporal_analysis(self):
        """时间趋势分析"""
        print("📅 进行时间趋势分析...")
        
        # 按年份统计文章数量
        yearly_counts = self.data['Publication Year'].value_counts().sort_index()
        
        # 如果有主题信息，分析主题随时间的变化
        if 'dominant_topic' in self.data.columns:
            topic_yearly = pd.crosstab(
                self.data['Publication Year'], 
                self.data['dominant_topic']
            )
        else:
            topic_yearly = None
        
        return yearly_counts, topic_yearly
    
    def author_analysis(self):
        """作者分析"""
        print("👥 进行作者分析...")
        
        # 处理作者数据
        all_authors = []
        for authors_str in self.data['Author(s)'].dropna():
            # 分割多个作者
            authors = [author.strip() for author in str(authors_str).split(',')]
            all_authors.extend(authors)
        
        # 作者发表频率
        author_counts = Counter(all_authors)
        
        # 合作网络分析
        collaborations = []
        for authors_str in self.data['Author(s)'].dropna():
            authors = [author.strip() for author in str(authors_str).split(',')]
            if len(authors) > 1:
                for i in range(len(authors)):
                    for j in range(i+1, len(authors)):
                        collaborations.append((authors[i], authors[j]))
        
        collaboration_counts = Counter(collaborations)
        
        return author_counts, collaboration_counts
    
    def create_visualizations(self):
        """创建可视化图表"""
        print("📊 创建可视化图表...")
        
        # 设置图表样式
        plt.style.use('seaborn-v0_8')
        fig = plt.figure(figsize=(20, 15))
        
        # 1. 年份分布
        ax1 = plt.subplot(3, 3, 1)
        yearly_counts, _ = self.temporal_analysis()
        yearly_counts.plot(kind='bar', ax=ax1, color='skyblue')
        ax1.set_title('📅 年度发表文章数量')
        ax1.set_xlabel('年份')
        ax1.set_ylabel('文章数量')
        plt.xticks(rotation=45)
        
        # 2. 主题分布 (如果有主题数据)
        if hasattr(self, 'topics') and self.topics:
            ax2 = plt.subplot(3, 3, 2)
            topic_counts = self.data['dominant_topic'].value_counts().sort_index()
            topic_counts.plot(kind='pie', ax=ax2, autopct='%1.1f%%')
            ax2.set_title('🎯 主题分布')
            ax2.set_ylabel('')
        
        # 3. 聚类分布 (如果有聚类数据)
        if 'cluster' in self.data.columns:
            ax3 = plt.subplot(3, 3, 3)
            cluster_counts = self.data['cluster'].value_counts().sort_index()
            cluster_counts.plot(kind='bar', ax=ax3, color='lightcoral')
            ax3.set_title('🎯 聚类分布')
            ax3.set_xlabel('聚类ID')
            ax3.set_ylabel('文章数量')
        
        # 4. 作者发表频率 (前20名)
        ax4 = plt.subplot(3, 3, 4)
        author_counts, _ = self.author_analysis()
        top_authors = dict(author_counts.most_common(20))
        if top_authors:
            plt.barh(range(len(top_authors)), list(top_authors.values()), color='lightgreen')
            plt.yticks(range(len(top_authors)), list(top_authors.keys()))
            ax4.set_title('👥 高产作者 (前20名)')
            ax4.set_xlabel('发表文章数量')
        
        # 5. 词云图
        if self.processed_texts:
            ax5 = plt.subplot(3, 3, 5)
            all_text = ' '.join(self.processed_texts)
            wordcloud = WordCloud(
                width=400, height=300, 
                background_color='white',
                max_words=100
            ).generate(all_text)
            ax5.imshow(wordcloud, interpolation='bilinear')
            ax5.axis('off')
            ax5.set_title('☁️ 词云图')
        
        # 6. TF-IDF降维可视化
        if self.tfidf_matrix is not None:
            ax6 = plt.subplot(3, 3, 6)
            
            # 使用t-SNE降维
            if self.tfidf_matrix.shape[0] > 30:  # 只有足够数据时才做t-SNE
                tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, self.tfidf_matrix.shape[0]-1))
                tsne_results = tsne.fit_transform(self.tfidf_matrix.toarray())
                
                colors = self.data.get('cluster', np.zeros(len(self.data)))
                scatter = ax6.scatter(tsne_results[:, 0], tsne_results[:, 1], 
                                    c=colors, cmap='tab10', alpha=0.7)
                ax6.set_title('📍 t-SNE 可视化')
                ax6.set_xlabel('t-SNE 1')
                ax6.set_ylabel('t-SNE 2')
        
        plt.tight_layout()
        plt.savefig('tesol_analysis_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_insights_report(self):
        """生成分析洞察报告"""
        print("📝 生成分析报告...")
        
        report = []
        report.append("="*60)
        report.append("TESOL期刊数据无监督学习分析报告")
        report.append("="*60)
        report.append("")
        
        # 基本统计
        report.append(f"📊 数据概览:")
        report.append(f"  - 总文章数: {len(self.data)}")
        report.append(f"  - 时间跨度: {self.data['Publication Year'].min()}-{self.data['Publication Year'].max()}")
        report.append(f"  - 独立作者数: {len(set([a.strip() for authors in self.data['Author(s)'].dropna() for a in str(authors).split(',')]))}")
        report.append("")
        
        # 主题分析结果
        if hasattr(self, 'topics') and self.topics:
            report.append("🎯 主要研究主题:")
            for i, topic in enumerate(self.topics):
                words = ', '.join(topic['words'][:5])
                report.append(f"  主题 {i+1}: {words}")
            report.append("")
        
        # 时间趋势
        yearly_counts, _ = self.temporal_analysis()
        peak_year = yearly_counts.idxmax()
        report.append(f"📈 研究趋势:")
        report.append(f"  - 发表高峰年份: {peak_year} ({yearly_counts[peak_year]}篇)")
        report.append(f"  - 近5年平均: {yearly_counts.tail(5).mean():.1f}篇/年")
        report.append("")
        
        # 作者分析
        author_counts, collaboration_counts = self.author_analysis()
        top_author = author_counts.most_common(1)[0] if author_counts else None
        if top_author:
            report.append(f"👥 作者分析:")
            report.append(f"  - 最高产作者: {top_author[0]} ({top_author[1]}篇)")
            report.append(f"  - 合作文章比例: {len([a for a in self.data['Author(s)'].dropna() if ',' in str(a)])/len(self.data)*100:.1f}%")
        
        report_text = '\n'.join(report)
        
        # 保存报告
        with open('tesol_analysis_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(report_text)
        return report_text
    
    def run_complete_analysis(self):
        """运行完整的无监督学习分析"""
        print("🚀 开始TESOL数据无监督学习分析")
        print("="*60)
        
        # 1. 加载数据
        if not self.load_and_prepare_data():
            return
        
        # 2. 文本预处理
        self.prepare_text_data()
        
        # 3. 创建TF-IDF矩阵
        self.create_tfidf_matrix()
        
        # 4. 主题建模
        self.topic_modeling_lda(n_topics=6)
        
        # 5. 聚类分析
        self.cluster_analysis(n_clusters=5)
        
        # 6. 创建可视化
        self.create_visualizations()
        
        # 7. 生成报告
        self.generate_insights_report()
        
        print("\n🎉 分析完成！")
        print("📄 生成的文件:")
        print("  - tesol_analysis_results.png (可视化图表)")
        print("  - tesol_analysis_report.txt (分析报告)")

def main():
    """主函数"""
    analyzer = TESOLDataAnalyzer()
    analyzer.run_complete_analysis()

if __name__ == "__main__":
    main()

# 安装说明:
"""
需要额外安装的包:
pip install scikit-learn matplotlib seaborn wordcloud nltk plotly umap-learn

运行方式:
python3 tesol_analyzer.py
"""