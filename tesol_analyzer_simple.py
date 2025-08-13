cat > tesol_analyzer_simple.py << 'EOF'
#!/usr/bin/env python3
"""
简化版TESOL数据分析器 - 解决NLTK兼容性问题
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.manifold import TSNE
from wordcloud import WordCloud
import re
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

class SimpleTE SOLAnalyzer:
    def __init__(self, excel_file="Linguistics Journal Scoping Review.xlsx"):
        self.excel_file = excel_file
        self.data = None
        self.processed_texts = None
        self.tfidf_matrix = None
        
    def load_data(self):
        """加载数据"""
        print("📊 加载数据...")
        try:
            self.data = pd.read_excel(self.excel_file)
            print(f"✅ 成功加载 {len(self.data)} 篇文章")
            print(f"📈 数据概览:")
            print(f"  - 时间范围: {self.data['Publication Year'].min()} - {self.data['Publication Year'].max()}")
            print(f"  - 有摘要的文章: {len(self.data.dropna(subset=['Abstracts']))}")
            return True
        except Exception as e:
            print(f"❌ 加载数据失败: {e}")
            return False
    
    def simple_preprocess(self, text):
        """简化的文本预处理"""
        if pd.isna(text) or text == '':
            return ""
        
        # 转换为小写并移除特殊字符
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        # 简单的停用词列表
        stop_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those', 'study', 'research', 'article', 'paper', 'analysis', 'data', 'results', 'findings', 'students', 'teachers', 'learning', 'teaching', 'language', 'english', 'tesol'}
        
        # 分词和过滤
        words = text.split()
        filtered_words = [word for word in words if len(word) > 2 and word not in stop_words]
        
        return ' '.join(filtered_words)
    
    def prepare_texts(self):
        """准备文本数据"""
        print("🔤 预处理文本数据...")
        
        # 合并标题和摘要
        self.data['combined_text'] = (
            self.data['Title'].fillna('') + ' ' + 
            self.data['Abstracts'].fillna('')
        )
        
        # 预处理
        self.processed_texts = [
            self.simple_preprocess(text) 
            for text in self.data['combined_text']
        ]
        
        # 过滤空文本
        valid_indices = [i for i, text in enumerate(self.processed_texts) if len(text) > 10]
        self.processed_texts = [self.processed_texts[i] for i in valid_indices]
        self.data = self.data.iloc[valid_indices].reset_index(drop=True)
        
        print(f"✅ 预处理完成，有效文本: {len(self.processed_texts)}")
    
    def create_tfidf(self):
        """创建TF-IDF矩阵"""
        print("📊 创建TF-IDF矩阵...")
        
        vectorizer = TfidfVectorizer(
            max_features=500,
            ngram_range=(1, 2),
            min_df=2,
            max_df=0.95
        )
        
        self.tfidf_matrix = vectorizer.fit_transform(self.processed_texts)
        self.feature_names = vectorizer.get_feature_names_out()
        print(f"✅ TF-IDF矩阵: {self.tfidf_matrix.shape}")
        return vectorizer
    
    def topic_modeling(self, n_topics=6):
        """主题建模"""
        print(f"🎯 LDA主题建模...")
        
        count_vectorizer = CountVectorizer(max_features=500, min_df=2, max_df=0.95)
        count_matrix = count_vectorizer.fit_transform(self.processed_texts)
        
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=10)
        lda.fit(count_matrix)
        
        # 提取主题词
        feature_names = count_vectorizer.get_feature_names_out()
        topics = []
        
        for topic_idx, topic in enumerate(lda.components_):
            top_words_idx = topic.argsort()[-10:][::-1]
            top_words = [feature_names[i] for i in top_words_idx]
            topics.append(top_words)
        
        self.topics = topics
        
        # 分配主题
        doc_topic_dist = lda.transform(count_matrix)
        self.data['dominant_topic'] = np.argmax(doc_topic_dist, axis=1)
        
        print("✅ 主题建模完成")
        return topics
    
    def clustering(self, n_clusters=5):
        """聚类分析"""
        print(f"🎯 K-means聚类...")
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(self.tfidf_matrix)
        self.data['cluster'] = cluster_labels
        
        print("✅ 聚类完成")
        return cluster_labels
    
    def create_visualizations(self):
        """创建可视化"""
        print("📊 创建可视化...")
        
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        fig.suptitle('TESOL期刊数据分析结果', fontsize=16)
        
        # 1. 年度发表数量
        yearly_counts = self.data['Publication Year'].value_counts().sort_index()
        yearly_counts.plot(kind='bar', ax=axes[0, 0], color='skyblue')
        axes[0, 0].set_title('年度发表文章数量')
        axes[0, 0].tick_params(axis='x', rotation=45)
        
        # 2. 主题分布
        if hasattr(self, 'topics'):
            topic_counts = self.data['dominant_topic'].value_counts().sort_index()
            topic_counts.plot(kind='pie', ax=axes[0, 1], autopct='%1.1f%%')
            axes[0, 1].set_title('主题分布')
            axes[0, 1].set_ylabel('')
        
        # 3. 聚类分布
        if 'cluster' in self.data.columns:
            cluster_counts = self.data['cluster'].value_counts().sort_index()
            cluster_counts.plot(kind='bar', ax=axes[0, 2], color='lightcoral')
            axes[0, 2].set_title('聚类分布')
        
        # 4. 词云
        all_text = ' '.join(self.processed_texts)
        wordcloud = WordCloud(width=400, height=300, background_color='white').generate(all_text)
        axes[1, 0].imshow(wordcloud, interpolation='bilinear')
        axes[1, 0].axis('off')
        axes[1, 0].set_title('词云图')
        
        # 5. 作者发表频率
        all_authors = []
        for authors_str in self.data['Author(s)'].dropna():
            authors = [a.strip() for a in str(authors_str).split(',')]
            all_authors.extend(authors)
        author_counts = Counter(all_authors)
        top_authors = dict(author_counts.most_common(15))
        
        if top_authors:
            axes[1, 1].barh(range(len(top_authors)), list(top_authors.values()), color='lightgreen')
            axes[1, 1].set_yticks(range(len(top_authors)))
            axes[1, 1].set_yticklabels(list(top_authors.keys()), fontsize=8)
            axes[1, 1].set_title('高产作者(前15名)')
        
        # 6. t-SNE可视化
        if self.tfidf_matrix.shape[0] > 30:
            tsne = TSNE(n_components=2, random_state=42, perplexity=min(30, self.tfidf_matrix.shape[0]-1))
            tsne_results = tsne.fit_transform(self.tfidf_matrix.toarray())
            colors = self.data.get('cluster', np.zeros(len(self.data)))
            axes[1, 2].scatter(tsne_results[:, 0], tsne_results[:, 1], c=colors, cmap='tab10', alpha=0.7)
            axes[1, 2].set_title('文章聚类可视化(t-SNE)')
        
        plt.tight_layout()
        plt.savefig('tesol_analysis_results.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def generate_report(self):
        """生成报告"""
        print("📝 生成报告...")
        
        report = []
        report.append("TESOL期刊数据分析报告")
        report.append("=" * 50)
        report.append(f"总文章数: {len(self.data)}")
        report.append(f"时间跨度: {self.data['Publication Year'].min()}-{self.data['Publication Year'].max()}")
        
        if hasattr(self, 'topics'):
            report.append(f"\n发现的主要研究主题:")
            for i, topic_words in enumerate(self.topics):
                report.append(f"主题{i+1}: {', '.join(topic_words[:5])}")
        
        yearly_counts = self.data['Publication Year'].value_counts().sort_index()
        peak_year = yearly_counts.idxmax()
        report.append(f"\n发表高峰年份: {peak_year} ({yearly_counts[peak_year]}篇)")
        
        report_text = '\n'.join(report)
        
        with open('tesol_analysis_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(report_text)
    
    def run_analysis(self):
        """运行完整分析"""
        print("🚀 开始TESOL数据分析")
        print("=" * 50)
        
        if not self.load_data():
            return
        
        self.prepare_texts()
        self.create_tfidf()
        self.topic_modeling()
        self.clustering()
        self.create_visualizations()
        self.generate_report()
        
        print("\n🎉 分析完成！")
        print("生成文件:")
        print("- tesol_analysis_results.png")
        print("- tesol_analysis_report.txt")

def main():
    analyzer = SimpleTESOLAnalyzer()
    analyzer.run_analysis()

if __name__ == "__main__":
    main()
EOF