cat > test_check.py << 'EOF'
#!/usr/bin/env python3
print("🔍 检查依赖包安装状态...")

packages = [
    ('sklearn', 'scikit-learn'),
    ('matplotlib', 'matplotlib'),
    ('seaborn', 'seaborn'),
    ('wordcloud', 'wordcloud'),
    ('nltk', 'nltk'),
    ('plotly', 'plotly'),
    ('umap', 'umap-learn')
]

all_good = True
for module, name in packages:
    try:
        __import__(module)
        print(f"✅ {name}: 安装成功")
    except ImportError as e:
        print(f"❌ {name}: 安装失败 - {e}")
        all_good = False

if all_good:
    print("\n🎉 所有依赖包都安装成功！")
    print("📊 可以开始数据分析了！")
else:
    print("\n❌ 有包安装失败，请检查")

# 检查Excel文件
import os
print(f"\n📂 当前目录: {os.getcwd()}")

if os.path.exists("Linguistics Journal Scoping Review.xlsx"):
    print("✅ 找到目标Excel数据文件")
else:
    print("⚠️  Excel文件检查:")
    xlsx_files = [f for f in os.listdir('.') if f.endswith('.xlsx')]
    if xlsx_files:
        print("发现的Excel文件:")
        for f in xlsx_files:
            print(f"  📄 {f}")
    else:
        print("  📂 当前目录没有Excel文件")

print(f"\n📁 当前目录所有文件:")
for f in os.listdir('.'):
    print(f"  - {f}")
EOF