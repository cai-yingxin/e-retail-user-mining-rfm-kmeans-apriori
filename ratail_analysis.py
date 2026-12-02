import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from mlxtend.frequent_patterns import apriori, association_rules
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ====================== 1. 读取CSV ======================
df = pd.read_csv(
    "OnlineRetail.csv",
    encoding="latin-1",
    parse_dates=["InvoiceDate"]
)

print("="*50)
print("原始数据形状：", df.shape)
print("原始前5行：")
print(df.head())
print("="*50)

# ====================== 2. 数据清洗 ======================
print("\n===== 开始数据清洗 =====")
df_clean = df.copy()

df_clean = df_clean.dropna(subset=["CustomerID"])
df_clean = df_clean[(df_clean["Quantity"] > 0) & (df_clean["UnitPrice"] > 0)]
df_clean["Amount"] = df_clean["Quantity"] * df_clean["UnitPrice"]
df_clean["CustomerID"] = df_clean["CustomerID"].astype(int)

print("清洗后数据形状：", df_clean.shape)
print("="*50)

# ====================== 3. RFM + K-Means 用户聚类 ======================
print("\n===== 构建RFM指标 =====")
max_date = df_clean["InvoiceDate"].max()

rfm = df_clean.groupby("CustomerID").agg(
    Recency=("InvoiceDate", lambda x: (max_date - x.max()).days),
    Frequency=("InvoiceNo", "nunique"),
    Monetary=("Amount", "sum")
).reset_index()

print("RFM前5行：")
print(rfm.head())

scaler = StandardScaler()
rfm_feature = rfm[["Recency", "Frequency", "Monetary"]]
rfm_scaled = scaler.fit_transform(rfm_feature)

kmeans = KMeans(n_clusters=4, random_state=42, n_init="auto")
rfm["Cluster"] = kmeans.fit_predict(rfm_scaled)

print("\n===== 用户聚类汇总表 =====")
cluster_summary = rfm.groupby("Cluster")[["Recency", "Frequency", "Monetary"]].mean()
cluster_summary["客户数量"] = rfm["Cluster"].value_counts()
print(cluster_summary)

rfm.to_csv("rfm_result.csv", index=False, encoding="utf-8-sig")
print("✅ RFM结果已保存 rfm_result.csv")
print("="*50)

# ====================== 4. Apriori 购物篮关联规则（采样15000，优化转换方式） ======================
print("\n===== Apriori购物篮关联规则挖掘 =====")
basket_df = df_clean[["InvoiceNo", "Description", "Quantity"]].sample(n=15000, random_state=42)

# 构建购物篮矩阵
basket = basket_df.groupby(["InvoiceNo", "Description"])["Quantity"].sum().unstack().fillna(0)
# 更快、低内存：布尔判断转int，替代map
basket = (basket > 0).astype(int)

frequent_itemsets = apriori(basket, min_support=0.01, use_colnames=True)
rules = association_rules(frequent_itemsets, metric="confidence", min_threshold=0.3)

print("频繁项集前5条：")
print(frequent_itemsets.head())
print("\n关联规则前5条：")
print(rules[["antecedents", "consequents", "support", "confidence", "lift"]].head())

rules.to_csv("apriori_rules.csv", index=False, encoding="utf-8-sig")
print("✅ 关联规则结果已保存 apriori_rules.csv")
print("="*50)

# ====================== 5. 可视化 ======================
print("\n===== 生成可视化图片 =====")

# 图1 RFM聚类散点图
plt.figure(figsize=(10,6))
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]
for c in rfm["Cluster"].unique():
    sub = rfm[rfm["Cluster"] == c]
    plt.scatter(sub["Recency"], sub["Frequency"], c=colors[c], alpha=0.6, label=f"Cluster {c}")
plt.xlabel("Recency")
plt.ylabel("Frequency")
plt.title("RFM用户聚类散点图（Recency-Frequency）")
plt.legend()
plt.tight_layout()
plt.savefig("rfm_cluster.png", dpi=300, bbox_inches="tight")
plt.close()

# 图2 各国订单TOP10
country_cnt = df_clean["Country"].value_counts().head(10)
plt.figure(figsize=(10,6))
plt.barh(country_cnt.index, country_cnt.values)
plt.title("订单数量国家TOP10")
plt.tight_layout()
plt.savefig("country_top10.png", dpi=300, bbox_inches="tight")
plt.close()

# 图3 月度销售额趋势
df_clean["Month"] = df_clean["InvoiceDate"].dt.to_period("M")
month_sale = df_clean.groupby("Month")["Amount"].sum()
plt.figure(figsize=(12,5))
month_sale.plot()
plt.title("月度销售额变化趋势")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("month_sale.png", dpi=300, bbox_inches="tight")
plt.close()

# 图4 关联规则散点图
plt.figure(figsize=(10,6))
sc = plt.scatter(rules["support"], rules["confidence"], c=rules["lift"], alpha=0.7, cmap="viridis")
plt.colorbar(sc, label="lift")
plt.xlabel("support")
plt.ylabel("confidence")
plt.title("关联规则 Support-Confidence 散点图（Lift着色）")
plt.tight_layout()
plt.savefig("apriori_rules_plot.png", dpi=300, bbox_inches="tight")
plt.close()

print("✅ 全部图表保存完成！")
print("\n🎉 项目全部执行完毕！")
print("输出文件清单：")
print("1. rfm_result.csv  RFM用户分层数据")
print("2. apriori_rules.csv  商品关联规则")
print("3. rfm_cluster.png、country_top10.png、month_sale.png、apriori_rules_plot.png")
