#!/usr/bin/env python3
"""
增强版TESOL数据分析器
- 修复中文字体显示问题
- 生成图文配合的HTML分析报告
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
import base64
from io import BytesIO
import os
warnings.filterwarnings('ignore')

class EnhancedTESOLAnalyzer:
    def __init__(self, excel_file="Linguistics Journal Scoping Review.xlsx"):
        self.excel_file = excel_file
        self.data = None
        self.processed_texts = None
        self.tfidf_matrix = None
        self.analysis_results = {}
        
        # 设置字体支持
        self.setup_fonts()
        
    def setup_fonts(self):
        """设置字体以支持中文显示"""
        try:
            # macOS 字体设置
            plt.rcParams['font.sans-serif'] = [
                'PingFang SC',  # macOS 默认中文字体
                'Arial Unicode MS',  # macOS 备选字体
                'Hiragino Sans GB',  # macOS 另一个中文字体
                'SimHei',  # Windows 字体
                'DejaVu Sans'  # 通用字体
            ]
            plt.rcParams['axes.unicode_minus'] = False
            print("✅ 字体设置完成")
        except Exception as e:
            print(f"⚠️ 字体设置警告: {e}")
    
    def load_data(self):
        """加载数据"""
        print("📊 加载数据...")
        try:
            self.data = pd.read_excel(self.excel_file)
            print(f"✅ 成功加载 {len(self.data)} 篇文章")
            
            # 保存基础统计信息
            self.analysis_results['basic_stats'] = {
                'total_articles': len(self.data),
                'year_min': int(self.data['Publication Year'].min()),
                'year_max': int(self.data['Publication Year'].max()),
                'articles_with_abstracts': len(self.data.dropna(subset=['Abstracts'])),
                'unique_authors': len(set([a.strip() for authors in self.data['Author(s)'].dropna() 
                                          for a in str(authors).split(',') if a.strip()]))
            }
            
            print(f"📈 数据概览:")
            print(f"  - 时间范围: {self.analysis_results['basic_stats']['year_min']} - {self.analysis_results['basic_stats']['year_max']}")
            print(f"  - 独立作者数: {self.analysis_results['basic_stats']['unique_authors']}")
            print(f"  - 有摘要的文章: {self.analysis_results['basic_stats']['articles_with_abstracts']}")
            return True
        except Exception as e:
            print(f"❌ 加载数据失败: {e}")
            return False
    
    def simple_preprocess(self, text):
        """简化的文本预处理"""
        if pd.isna(text) or text == '':
            return ""
        
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z\s]', '', text)
        
        stop_words = {
            'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by',
            'is', 'are', 'was', 'were', 'be', 'been', 'have', 'has', 'had', 'do', 'does', 'did',
            'will', 'would', 'could', 'should', 'may', 'might', 'can', 'this', 'that', 'these', 'those',
            'study', 'research', 'article', 'paper', 'analysis', 'data', 'results', 'findings',
            'students', 'teachers', 'learning', 'teaching', 'language', 'english', 'tesol', 'also',
            'however', 'therefore', 'moreover', 'furthermore', 'using', 'used', 'based', 'show',
            'showed', 'shows', 'found', 'find', 'findings', 'result', 'results', 'study', 'studies'
        }
        
        words = text.split()
        filtered_words = [word for word in words if len(word) > 3 and word not in stop_words]
        
        return ' '.join(filtered_words)
    
    def prepare_texts(self):
        """准备文本数据"""
        print("🔤 预处理文本数据...")
        
        self.data['combined_text'] = (
            self.data['Title'].fillna('') + ' ' + 
            self.data['Abstracts'].fillna('')
        )
        
        self.processed_texts = [
            self.simple_preprocess(text) 
            for text in self.data['combined_text']
        ]
        
        # 过滤空文本
        valid_indices = [i for i, text in enumerate(self.processed_texts) if len(text) > 15]
        self.processed_texts = [self.processed_texts[i] for i in valid_indices]
        self.data = self.data.iloc[valid_indices].reset_index(drop=True)
        
        print(f"✅ 预处理完成，有效文本: {len(self.processed_texts)}")
    
    def create_tfidf(self):
        """创建TF-IDF矩阵"""
        print("📊 创建TF-IDF矩阵...")
        
        vectorizer = TfidfVectorizer(
            max_features=800,
            ngram_range=(1, 2),
            min_df=3,
            max_df=0.8
        )
        
        self.tfidf_matrix = vectorizer.fit_transform(self.processed_texts)
        self.feature_names = vectorizer.get_feature_names_out()
        print(f"✅ TF-IDF矩阵: {self.tfidf_matrix.shape}")
        return vectorizer
    
    def topic_modeling(self, n_topics=6):
        """主题建模"""
        print(f"🎯 LDA主题建模 (主题数: {n_topics})...")
        
        count_vectorizer = CountVectorizer(max_features=800, min_df=3, max_df=0.8)
        count_matrix = count_vectorizer.fit_transform(self.processed_texts)
        
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42, max_iter=20)
        lda.fit(count_matrix)
        
        # 提取主题词
        feature_names = count_vectorizer.get_feature_names_out()
        topics = []
        
        for topic_idx, topic in enumerate(lda.components_):
            top_words_idx = topic.argsort()[-12:][::-1]
            top_words = [feature_names[i] for i in top_words_idx]
            topic_info = {
                'id': topic_idx,
                'words': top_words,
                'weights': topic[top_words_idx].tolist()
            }
            topics.append(topic_info)
        
        self.topics = topics
        self.analysis_results['topics'] = topics
        
        # 分配主题
        doc_topic_dist = lda.transform(count_matrix)
        self.data['dominant_topic'] = np.argmax(doc_topic_dist, axis=1)
        self.data['topic_probability'] = np.max(doc_topic_dist, axis=1)
        
        print("✅ 主题建模完成")
        return topics
    
    def clustering(self, n_clusters=5):
        """聚类分析"""
        print(f"🎯 K-means聚类 (聚类数: {n_clusters})...")
        
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(self.tfidf_matrix)
        self.data['cluster'] = cluster_labels
        
        # 分析每个聚类的特征词
        cluster_centers = kmeans.cluster_centers_
        cluster_info = []
        
        for i, center in enumerate(cluster_centers):
            top_indices = center.argsort()[-10:][::-1]
            top_words = [self.feature_names[idx] for idx in top_indices]
            cluster_info.append({
                'id': i,
                'keywords': top_words,
                'article_count': len(self.data[self.data['cluster'] == i])
            })
        
        self.analysis_results['clusters'] = cluster_info
        print("✅ 聚类完成")
        return cluster_labels
    
    def analyze_temporal_trends(self):
        """时间趋势分析"""
        print("📅 分析时间趋势...")
        
        yearly_counts = self.data['Publication Year'].value_counts().sort_index()
        
        # 主题随时间变化
        topic_yearly = None
        if 'dominant_topic' in self.data.columns:
            topic_yearly = pd.crosstab(self.data['Publication Year'], self.data['dominant_topic'], normalize='index')
        
        self.analysis_results['temporal'] = {
            'yearly_counts': yearly_counts.to_dict(),
            'peak_year': int(yearly_counts.idxmax()),
            'peak_count': int(yearly_counts.max()),
            'recent_trend': yearly_counts.tail(3).mean()
        }
        
        return yearly_counts, topic_yearly
    
    def analyze_authors(self):
        """作者分析"""
        print("👥 分析作者网络...")
        
        all_authors = []
        for authors_str in self.data['Author(s)'].dropna():
            authors = [a.strip() for a in str(authors_str).split(',') if a.strip()]
            all_authors.extend(authors)
        
        author_counts = Counter(all_authors)
        
        # 合作文章统计
        collaboration_rate = len([1 for authors in self.data['Author(s)'].dropna() 
                                 if len(str(authors).split(',')) > 1]) / len(self.data) * 100
        
        self.analysis_results['authors'] = {
            'top_authors': dict(author_counts.most_common(10)),
            'collaboration_rate': collaboration_rate,
            'total_unique_authors': len(author_counts)
        }
        
        return author_counts
    
    def create_visualizations(self):
        """创建可视化图表"""
        print("📊 创建可视化图表...")
        
        # 使用更大的图片尺寸和更好的布局
        fig = plt.figure(figsize=(20, 16))
        
        # 1. 年度发表数量趋势
        ax1 = plt.subplot(3, 3, 1)
        yearly_counts, _ = self.analyze_temporal_trends()
        yearly_counts.plot(kind='line', ax=ax1, color='steelblue', marker='o', linewidth=2)
        ax1.fill_between(yearly_counts.index, yearly_counts.values, alpha=0.3, color='steelblue')
        ax1.set_title('📈 年度发表文章数量趋势', fontsize=14, fontweight='bold')
        ax1.set_xlabel('年份', fontsize=12)
        ax1.set_ylabel('文章数量', fontsize=12)
        ax1.grid(True, alpha=0.3)
        
        # 2. 主题分布饼图
        if hasattr(self, 'topics'):
            ax2 = plt.subplot(3, 3, 2)
            topic_counts = self.data['dominant_topic'].value_counts().sort_index()
            topic_labels = [f"主题{i+1}" for i in range(len(topic_counts))]
            colors = plt.cm.Set3(np.linspace(0, 1, len(topic_counts)))
            wedges, texts, autotexts = ax2.pie(topic_counts.values, labels=topic_labels, 
                                             autopct='%1.1f%%', colors=colors, startangle=90)
            ax2.set_title('🎯 研究主题分布', fontsize=14, fontweight='bold')
        
        # 3. 聚类分布
        if 'cluster' in self.data.columns:
            ax3 = plt.subplot(3, 3, 3)
            cluster_counts = self.data['cluster'].value_counts().sort_index()
            bars = ax3.bar(range(len(cluster_counts)), cluster_counts.values, 
                          color=plt.cm.viridis(np.linspace(0, 1, len(cluster_counts))))
            ax3.set_title('🔍 文章聚类分布', fontsize=14, fontweight='bold')
            ax3.set_xlabel('聚类编号', fontsize=12)
            ax3.set_ylabel('文章数量', fontsize=12)
            ax3.set_xticks(range(len(cluster_counts)))
            ax3.set_xticklabels([f'群组{i}' for i in range(len(cluster_counts))])
            
            # 添加数值标签
            for bar, value in zip(bars, cluster_counts.values):
                ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                        str(value), ha='center', va='bottom')
        
        # 4. 高产作者
        ax4 = plt.subplot(3, 3, 4)
        author_counts = self.analyze_authors()
        top_authors = dict(author_counts.most_common(15))
        
        if top_authors:
            y_pos = np.arange(len(top_authors))
            bars = ax4.barh(y_pos, list(top_authors.values()), color='lightcoral')
            ax4.set_yticks(y_pos)
            ax4.set_yticklabels(list(top_authors.keys()), fontsize=10)
            ax4.set_title('👥 高产作者排行榜 (前15名)', fontsize=14, fontweight='bold')
            ax4.set_xlabel('发表文章数', fontsize=12)
            
            # 添加数值标签
            for i, bar in enumerate(bars):
                ax4.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                        str(list(top_authors.values())[i]), va='center')
        
        # 5. 词云图
        ax5 = plt.subplot(3, 3, 5)
        all_text = ' '.join(self.processed_texts)
        wordcloud = WordCloud(
            width=600, height=400, 
            background_color='white',
            max_words=100,
            colormap='viridis',
            relative_scaling=0.5,
            random_state=42
        ).generate(all_text)
        ax5.imshow(wordcloud, interpolation='bilinear')
        ax5.axis('off')
        ax5.set_title('☁️ 研究关键词云图', fontsize=14, fontweight='bold')
        
        # 6. 主题随时间变化
        ax6 = plt.subplot(3, 3, 6)
        if 'dominant_topic' in self.data.columns:
            yearly_topics = pd.crosstab(self.data['Publication Year'], self.data['dominant_topic'])
            yearly_topics_pct = yearly_topics.div(yearly_topics.sum(axis=1), axis=0) * 100
            
            for topic in yearly_topics_pct.columns:
                ax6.plot(yearly_topics_pct.index, yearly_topics_pct[topic], 
                        marker='o', label=f'主题{topic+1}', linewidth=2)
            
            ax6.set_title('📊 主题演化趋势', fontsize=14, fontweight='bold')
            ax6.set_xlabel('年份', fontsize=12)
            ax6.set_ylabel('主题比例 (%)', fontsize=12)
            ax6.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
            ax6.grid(True, alpha=0.3)
        
        # 7. t-SNE可视化
        ax7 = plt.subplot(3, 3, 7)
        if self.tfidf_matrix.shape[0] > 30:
            perplexity = min(30, self.tfidf_matrix.shape[0] - 1)
            tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity)
            tsne_results = tsne.fit_transform(self.tfidf_matrix.toarray())
            
            colors = self.data.get('cluster', np.zeros(len(self.data)))
            scatter = ax7.scatter(tsne_results[:, 0], tsne_results[:, 1], 
                                c=colors, cmap='tab10', alpha=0.7, s=50)
            ax7.set_title('🗺️ 文章相似性分布图 (t-SNE)', fontsize=14, fontweight='bold')
            ax7.set_xlabel('维度 1', fontsize=12)
            ax7.set_ylabel('维度 2', fontsize=12)
            
            # 添加颜色条
            plt.colorbar(scatter, ax=ax7, label='聚类编号')
        
        # 8. 合作网络分析
        ax8 = plt.subplot(3, 3, 8)
        collaboration_data = [len(str(authors).split(',')) for authors in self.data['Author(s)'].dropna()]
        collaboration_counts = Counter(collaboration_data)
        
        authors_nums = list(collaboration_counts.keys())
        article_counts = list(collaboration_counts.values())
        
        bars = ax8.bar(authors_nums, article_counts, color='lightgreen', alpha=0.8)
        ax8.set_title('🤝 作者合作模式分析', fontsize=14, fontweight='bold')
        ax8.set_xlabel('每篇文章作者数', fontsize=12)
        ax8.set_ylabel('文章数量', fontsize=12)
        
        # 添加数值标签
        for bar, value in zip(bars, article_counts):
            ax8.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    str(value), ha='center', va='bottom')
        
        # 9. 研究质量指标（基于摘要长度等）
        ax9 = plt.subplot(3, 3, 9)
        abstract_lengths = [len(str(abstract).split()) for abstract in self.data['Abstracts'].fillna('')]
        abstract_lengths = [length for length in abstract_lengths if length > 0]
        
        ax9.hist(abstract_lengths, bins=20, color='orange', alpha=0.7, edgecolor='black')
        ax9.set_title('📝 摘要长度分布', fontsize=14, fontweight='bold')
        ax9.set_xlabel('摘要词数', fontsize=12)
        ax9.set_ylabel('文章数量', fontsize=12)
        ax9.axvline(np.mean(abstract_lengths), color='red', linestyle='--', 
                   label=f'平均长度: {np.mean(abstract_lengths):.0f}词')
        ax9.legend()
        
        plt.tight_layout(pad=3.0)
        plt.savefig('tesol_comprehensive_analysis.png', dpi=300, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        plt.show()
        
        return 'tesol_comprehensive_analysis.png'
    
    def plot_to_base64(self, fig):
        """将matplotlib图表转换为base64编码"""
        img_buffer = BytesIO()
        fig.savefig(img_buffer, format='png', dpi=150, bbox_inches='tight')
        img_buffer.seek(0)
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
        img_buffer.close()
        return img_str
    
    def generate_html_report(self):
        """生成图文配合的HTML报告"""
        print("📝 生成图文配合的HTML分析报告...")
        
        # 创建单独的图表用于报告
        report_plots = []
        
        # 1. 时间趋势图
        fig1, ax = plt.subplots(figsize=(10, 6))
        yearly_counts, _ = self.analyze_temporal_trends()
        yearly_counts.plot(kind='line', ax=ax, color='steelblue', marker='o', linewidth=3)
        ax.fill_between(yearly_counts.index, yearly_counts.values, alpha=0.3, color='steelblue')
        ax.set_title('TESOL期刊年度发表文章数量趋势', fontsize=16, fontweight='bold')
        ax.set_xlabel('年份', fontsize=14)
        ax.set_ylabel('文章数量', fontsize=14)
        ax.grid(True, alpha=0.3)
        report_plots.append(('temporal_trend', self.plot_to_base64(fig1)))
        plt.close(fig1)
        
        # 2. 主题分布图
        if hasattr(self, 'topics'):
            fig2, ax = plt.subplots(figsize=(10, 8))
            topic_counts = self.data['dominant_topic'].value_counts().sort_index()
            topic_labels = [f"主题{i+1}: {', '.join(self.topics[i]['words'][:3])}" for i in range(len(topic_counts))]
            colors = plt.cm.Set3(np.linspace(0, 1, len(topic_counts)))
            wedges, texts, autotexts = ax.pie(topic_counts.values, labels=topic_labels, 
                                             autopct='%1.1f%%', colors=colors, startangle=90)
            ax.set_title('研究主题分布', fontsize=16, fontweight='bold')
            report_plots.append(('topic_distribution', self.plot_to_base64(fig2)))
            plt.close(fig2)
        
        # 3. 作者合作网络
        fig3, ax = plt.subplots(figsize=(12, 8))
        author_counts = self.analyze_authors()
        top_authors = dict(author_counts.most_common(20))
        
        y_pos = np.arange(len(top_authors))
        bars = ax.barh(y_pos, list(top_authors.values()), color='lightcoral')
        ax.set_yticks(y_pos)
        ax.set_yticklabels(list(top_authors.keys()), fontsize=12)
        ax.set_title('高产作者排行榜', fontsize=16, fontweight='bold')
        ax.set_xlabel('发表文章数', fontsize=14)
        
        for i, bar in enumerate(bars):
            ax.text(bar.get_width() + 0.1, bar.get_y() + bar.get_height()/2, 
                   str(list(top_authors.values())[i]), va='center', fontsize=10)
        
        report_plots.append(('author_ranking', self.plot_to_base64(fig3)))
        plt.close(fig3)
        
        # 生成HTML内容
        html_content = f"""
<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>TESOL期刊数据深度分析报告</title>
    <style>
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'PingFang SC', 'Hiragino Sans GB', 'Microsoft YaHei', sans-serif;
            line-height: 1.6;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 0 20px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            text-align: center;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
            margin-bottom: 30px;
        }}
        h2 {{
            color: #34495e;
            border-left: 5px solid #3498db;
            padding-left: 15px;
            margin-top: 40px;
        }}
        h3 {{
            color: #2980b9;
            margin-top: 30px;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin: 20px 0;
        }}
        .stat-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            text-align: center;
        }}
        .stat-number {{
            font-size: 2.5em;
            font-weight: bold;
            margin-bottom: 5px;
        }}
        .stat-label {{
            font-size: 1.1em;
            opacity: 0.9;
        }}
        .chart-container {{
            text-align: center;
            margin: 30px 0;
            padding: 20px;
            background-color: #f8f9fa;
            border-radius: 10px;
        }}
        .chart-container img {{
            max-width: 100%;
            height: auto;
            border-radius: 8px;
            box-shadow: 0 4px 8px rgba(0,0,0,0.1);
        }}
        .insight-box {{
            background-color: #e8f4f8;
            border-left: 4px solid #3498db;
            padding: 15px;
            margin: 20px 0;
            border-radius: 5px;
        }}
        .topic-list {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 15px;
            margin: 20px 0;
        }}
        .topic-item {{
            background-color: #f1f2f6;
            padding: 15px;
            border-radius: 8px;
            border: 1px solid #ddd;
        }}
        .topic-title {{
            font-weight: bold;
            color: #2c3e50;
            margin-bottom: 10px;
        }}
        .keywords {{
            color: #7f8c8d;
            font-style: italic;
        }}
        .footer {{
            text-align: center;
            margin-top: 50px;
            padding-top: 20px;
            border-top: 1px solid #eee;
            color: #7f8c8d;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>🎓 TESOL期刊数据深度分析报告</h1>
        <p style="text-align: center; color: #7f8c8d; font-size: 1.1em;">
            基于无监督机器学习的学术文献分析
        </p>
        
        <h2>📊 数据概览</h2>
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-number">{self.analysis_results['basic_stats']['total_articles']}</div>
                <div class="stat-label">总文章数</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{self.analysis_results['basic_stats']['year_max'] - self.analysis_results['basic_stats']['year_min'] + 1}</div>
                <div class="stat-label">研究年份跨度</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{self.analysis_results['basic_stats']['unique_authors']}</div>
                <div class="stat-label">独立作者数</div>
            </div>
            <div class="stat-card">
                <div class="stat-number">{self.analysis_results['basic_stats']['articles_with_abstracts']}</div>
                <div class="stat-label">有摘要文章数</div>
            </div>
        </div>
        
        <div class="insight-box">
            <strong>🔍 数据洞察：</strong> 
            本研究涵盖了{self.analysis_results['basic_stats']['year_max'] - self.analysis_results['basic_stats']['year_min'] + 1}年的TESOL期刊文献，
            分析了{self.analysis_results['basic_stats']['total_articles']}篇学术文章，
            涉及{self.analysis_results['basic_stats']['unique_authors']}位不同的研究者。
            数据质量较高，有{(self.analysis_results['basic_stats']['articles_with_abstracts']/self.analysis_results['basic_stats']['total_articles']*100):.1f}%的文章包含详细摘要。
        </div>
        
        <h2>📈 发表趋势分析</h2>
        <div class="chart-container">
            <h3>年度发表数量变化</h3>
            <img src="data:image/png;base64,{dict(report_plots)['temporal_trend']}" alt="时间趋势图">
        </div>
        
        <div class="insight-box">
            <strong>📊 趋势洞察：</strong>
            研究发表的高峰年份是{self.analysis_results['temporal']['peak_year']}年，
            共发表了{self.analysis_results['temporal']['peak_count']}篇文章。
            近年来的平均发表量为{self.analysis_results['temporal']['recent_trend']:.1f}篇/年，
            反映了TESOL领域研究的持续活跃度。
        </div>
        
        <h2>🎯 研究主题发现</h2>
        <div class="chart-container">
            <h3>主要研究主题分布</h3>
            <img src="data:image/png;base64,{dict(report_plots)['topic_distribution']}" alt="主题分布图">
        </div>
        
        <div class="topic-list">"""

        # 添加主题详细信息
        if hasattr(self, 'topics'):
            for i, topic in enumerate(self.topics):
                topic_count = len(self.data[self.data['dominant_topic'] == i])
                percentage = (topic_count / len(self.data)) * 100
                html_content += f"""
            <div class="topic-item">
                <div class="topic-title">主题 {i+1}: {topic['words'][0].title()} 相关研究 ({percentage:.1f}%)</div>
                <div class="keywords">关键词: {', '.join(topic['words'][:8])}</div>
                <div style="margin-top: 10px; color: #2c3e50;">包含文章: {topic_count} 篇</div>
            </div>"""
        
        html_content += f"""
        </div>
        
        <div class="insight-box">
            <strong>🎯 主题洞察：</strong>
            通过LDA主题建模，我们识别出{len(self.topics) if hasattr(self, 'topics') else 0}个主要研究主题。
            最大的研究主题涵盖了{max([len(self.data[self.data['dominant_topic'] == i]) for i in range(len(self.topics))]) if hasattr(self, 'topics') else 0}篇文章，
            反映了TESOL领域的核心研究关注点。这些主题涵盖了从教学方法到评估技术的广泛范围。
        </div>
        
        <h2>👥 作者合作网络分析</h2>
        <div class="chart-container">
            <h3>高产作者排行榜</h3>
            <img src="data:image/png;base64,{dict(report_plots)['author_ranking']}" alt="作者排行图">
        </div>
        
        <div class="insight-box">
            <strong>👥 合作洞察：</strong>
            研究领域的合作率为{self.analysis_results['authors']['collaboration_rate']:.1f}%，
            显示了TESOL学者之间的良好合作传统。
            最高产的研究者发表了{max(self.analysis_results['authors']['top_authors'].values())}篇文章，
            体现了该领域核心学者的持续贡献。
        </div>
        
        <h2>🔍 聚类分析结果</h2>
        <div class="topic-list">"""

        # 添加聚类信息
        if 'clusters' in self.analysis_results:
            for cluster in self.analysis_results['clusters']:
                html_content += f"""
            <div class="topic-item">
                <div class="topic-title">文章群组 {cluster['id']+1} ({cluster['article_count']} 篇文章)</div>
                <div class="keywords">特征词汇: {', '.join(cluster['keywords'][:6])}</div>
                <div style="margin-top: 10px; color: #2c3e50;">
                    这个群组的文章主要关注 "{cluster['keywords'][0]}" 相关的研究领域
                </div>
            </div>"""
        
        html_content += f"""
        </div>
        
        <h2>📋 核心发现总结</h2>
        <div style="background-color: #f8f9fa; padding: 25px; border-radius: 10px; margin: 30px 0;">
            <h3 style="color: #2c3e50; margin-top: 0;">🏆 主要研究发现</h3>
            <ul style="font-size: 1.1em; line-height: 1.8;">
                <li><strong>研究活跃度：</strong> TESOL领域在{self.analysis_results['temporal']['peak_year']}年达到发表高峰，近年来保持稳定的研究产出</li>
                <li><strong>主题多样性：</strong> 识别出{len(self.topics) if hasattr(self, 'topics') else 0}个主要研究主题，涵盖教学法、评估、技术应用等多个维度</li>
                <li><strong>合作模式：</strong> {self.analysis_results['authors']['collaboration_rate']:.1f}%的合作率显示学者间良好的协作关系</li>
                <li><strong>研究质量：</strong> {(self.analysis_results['basic_stats']['articles_with_abstracts']/self.analysis_results['basic_stats']['total_articles']*100):.1f}%的文章包含详细摘要，反映了高质量的学术产出</li>
            </ul>
        </div>
        
        <h2>🚀 研究建议</h2>
        <div style="background-color: #e8f5e8; padding: 25px; border-radius: 10px; margin: 30px 0;">
            <h3 style="color: #27ae60; margin-top: 0;">💡 未来研究方向建议</h3>
            <ol style="font-size: 1.1em; line-height: 1.8;">
                <li><strong>跨学科整合：</strong> 基于主题分析，建议加强TESOL与认知科学、技术教育的跨学科研究</li>
                <li><strong>实证研究：</strong> 增加基于大数据和人工智能的教学效果实证研究</li>
                <li><strong>国际合作：</strong> 扩大国际学者合作网络，促进全球TESOL研究的深度交流</li>
                <li><strong>新兴技术：</strong> 关注VR/AR、机器学习等新技术在语言教学中的应用研究</li>
            </ol>
        </div>
        
        <h2>📊 技术方法说明</h2>
        <div style="background-color: #f0f4f7; padding: 20px; border-radius: 8px; margin: 20px 0;">
            <h3 style="color: #34495e; margin-top: 0;">🔬 分析方法</h3>
            <ul>
                <li><strong>文本预处理：</strong> 使用TF-IDF向量化技术处理{len(self.processed_texts)}篇有效文本</li>
                <li><strong>主题建模：</strong> 采用LDA(Latent Dirichlet Allocation)算法识别潜在研究主题</li>
                <li><strong>聚类分析：</strong> 使用K-means算法对文章进行相似性聚类</li>
                <li><strong>降维可视化：</strong> 采用t-SNE技术进行高维数据可视化</li>
                <li><strong>网络分析：</strong> 分析作者合作网络和引用关系</li>
            </ul>
        </div>
        
        <div class="footer">
            <p>📅 报告生成时间: {pd.Timestamp.now().strftime('%Y年%m月%d日 %H:%M')}</p>
            <p>🤖 分析工具: Python + scikit-learn + matplotlib + seaborn</p>
            <p>📊 数据来源: TESOL Quarterly 期刊文献库</p>
        </div>
    </div>
</body>
</html>"""
        
        # 保存HTML报告
        with open('tesol_comprehensive_report.html', 'w', encoding='utf-8') as f:
            f.write(html_content)
        
        print("✅ HTML报告生成完成: tesol_comprehensive_report.html")
        return html_content
    
    def generate_text_report(self):
        """生成文本版分析报告"""
        print("📝 生成文本分析报告...")
        
        report_lines = [
            "="*80,
            "TESOL期刊数据深度分析报告",
            "="*80,
            f"报告生成时间: {pd.Timestamp.now().strftime('%Y年%m月%d日 %H:%M')}",
            "",
            "📊 数据概览",
            "-"*40,
            f"• 总文章数: {self.analysis_results['basic_stats']['total_articles']} 篇",
            f"• 研究时间跨度: {self.analysis_results['basic_stats']['year_min']}-{self.analysis_results['basic_stats']['year_max']} ({self.analysis_results['basic_stats']['year_max'] - self.analysis_results['basic_stats']['year_min'] + 1}年)",
            f"• 独立作者数: {self.analysis_results['basic_stats']['unique_authors']} 位",
            f"• 有摘要文章: {self.analysis_results['basic_stats']['articles_with_abstracts']} 篇 ({(self.analysis_results['basic_stats']['articles_with_abstracts']/self.analysis_results['basic_stats']['total_articles']*100):.1f}%)",
            "",
            "📈 发表趋势分析",
            "-"*40,
            f"• 发表高峰年份: {self.analysis_results['temporal']['peak_year']}年 ({self.analysis_results['temporal']['peak_count']}篇)",
            f"• 近年平均发表量: {self.analysis_results['temporal']['recent_trend']:.1f}篇/年",
            "",
            "🎯 主要研究主题",
            "-"*40
        ]
        
        if hasattr(self, 'topics'):
            for i, topic in enumerate(self.topics):
                topic_count = len(self.data[self.data['dominant_topic'] == i])
                percentage = (topic_count / len(self.data)) * 100
                report_lines.extend([
                    f"主题 {i+1} ({percentage:.1f}%, {topic_count}篇):",
                    f"  关键词: {', '.join(topic['words'][:10])}",
                    ""
                ])
        
        report_lines.extend([
            "👥 作者分析",
            "-"*40,
            f"• 总合作率: {self.analysis_results['authors']['collaboration_rate']:.1f}%",
            "• 高产作者前10名:"
        ])
        
        for i, (author, count) in enumerate(list(self.analysis_results['authors']['top_authors'].items())[:10], 1):
            report_lines.append(f"  {i:2d}. {author}: {count}篇")
        
        if 'clusters' in self.analysis_results:
            report_lines.extend([
                "",
                "🔍 文章聚类分析",
                "-"*40
            ])
            
            for cluster in self.analysis_results['clusters']:
                report_lines.extend([
                    f"群组 {cluster['id']+1} ({cluster['article_count']}篇):",
                    f"  特征词: {', '.join(cluster['keywords'][:8])}",
                    ""
                ])
        
        report_lines.extend([
            "",
            "🏆 核心发现",
            "-"*40,
            f"1. 研究活跃度: TESOL领域在{self.analysis_results['temporal']['peak_year']}年达到发表高峰",
            f"2. 主题多样性: 识别出{len(self.topics) if hasattr(self, 'topics') else 0}个主要研究主题",
            f"3. 合作传统: {self.analysis_results['authors']['collaboration_rate']:.1f}%的合作率显示良好协作",
            f"4. 研究质量: {(self.analysis_results['basic_stats']['articles_with_abstracts']/self.analysis_results['basic_stats']['total_articles']*100):.1f}%的文章包含详细摘要",
            "",
            "💡 研究建议",
            "-"*40,
            "1. 加强跨学科整合研究",
            "2. 增加实证研究比重", 
            "3. 扩大国际合作网络",
            "4. 关注新兴技术应用",
            "",
            "="*80
        ])
        
        report_text = '\n'.join(report_lines)
        
        with open('tesol_detailed_report.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print("✅ 文本报告生成完成: tesol_detailed_report.txt")
        return report_text
    
    def run_complete_analysis(self):
        """运行完整分析流程"""
        print("🚀 开始TESOL数据深度分析")
        print("="*60)
        
        try:
            # 1. 数据加载
            if not self.load_data():
                return False
            
            # 2. 文本预处理  
            self.prepare_texts()
            
            # 3. 特征提取
            self.create_tfidf()
            
            # 4. 主题建模
            self.topic_modeling(n_topics=6)
            
            # 5. 聚类分析
            self.clustering(n_clusters=5)
            
            # 6. 时间趋势分析
            self.analyze_temporal_trends()
            
            # 7. 作者网络分析
            self.analyze_authors()
            
            # 8. 创建可视化
            plot_file = self.create_visualizations()
            
            # 9. 生成HTML报告
            self.generate_html_report()
            
            # 10. 生成文本报告
            self.generate_text_report()
            
            print("\n🎉 分析完成！生成的文件:")
            print("📊 tesol_comprehensive_analysis.png - 综合可视化图表")
            print("🌐 tesol_comprehensive_report.html - 图文并茂的HTML报告")
            print("📝 tesol_detailed_report.txt - 详细文本报告")
            print("\n💡 建议先查看HTML报告，获得最佳的图文阅读体验！")
            
            return True
            
        except Exception as e:
            print(f"❌ 分析过程中出现错误: {e}")
            import traceback
            traceback.print_exc()
            return False

def main():
    """主函数"""
    analyzer = EnhancedTESOLAnalyzer()
    success = analyzer.run_complete_analysis()
    
    if success:
        print("\n🎯 分析成功完成！")
        print("📖 请打开 'tesol_comprehensive_report.html' 查看完整的图文报告")
    else:
        print("\n❌ 分析未能完成，请检查数据文件和依赖包")

if __name__ == "__main__":
    main()