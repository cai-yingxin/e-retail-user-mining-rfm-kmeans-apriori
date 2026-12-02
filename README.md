# 跨境电商用户行为挖掘与用户分群分析
数据挖掘课程设计｜适配数据分析实习项目
> 数据集：UCI‑Online Retail，跨境礼品电商52万+订单交易数据
> 技术栈：Python｜Pandas｜Numpy｜Matplotlib｜Scikit‑learn｜mlxtend(Apriori)

## 项目业务目标
基于跨境零售订单数据完成完整数据挖掘链路：数据探索EDA、数据清洗预处理、RFM特征工程、K‑Means用户分群、Apriori购物篮频繁模式挖掘，输出客户画像与差异化营销建议。

## 项目文件说明
- retail_analysis.py：主程序代码
- data_readme.txt：数据集来源与字段说明
- output/*.png：可视化输出图表
- rfm_result.csv：RFM用户分层结果
- apriori_rules.csv：购物篮关联规则输出

## 数据集下载
原始数据集不存入仓库
UCI：https://archive.ics.uci.edu/ml/datasets/Online+Retail+II

## 运行依赖
## 实验可视化结果展示
![国家订单TOP10](country_top10.png)

![月度销售额变化趋势](month_sale.png)

![RFM用户聚类散点图](rfm_cluster.png)

![关联规则散点图](apriori_rules_plot.png)
