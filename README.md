# 基于机器学习的信用评分预测

用机器学习方法预测信用卡客户下月违约概率的完整实践：数据清洗 → 特征工程 → 模型对比与调参 → 类别不平衡处理 → AUC/KS 评估。

> **关于本仓库**：这是我 2024–2025 年课程项目「基于机器学习的信用评分预测」的复现重构版。原课程代码已遗失，本仓库使用公开数据集重新实现完整流程，文中指标均为本仓库代码的实际运行结果，可按下方步骤复现。

## 数据集

[UCI Default of Credit Card Clients](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)：台湾信用卡客户数据，30,000 条记录，23 个特征（信用额度、人口属性、近 6 个月还款状态/账单/还款金额），目标为下月是否违约，违约率约 22.1%。

## 方法

1. **数据清洗**：处理 `EDUCATION`（0/5/6）、`MARRIAGE`（0）中的未定义编码，删除 ID 列。
2. **特征工程**：在原始特征外构造
   - `UTIL` 额度使用率 = 最近一期账单 / 信用额度
   - `PAY_RATIO` 还款率 = 最近一期还款额 / 上一期账单额
   - `DELAY_MAX / DELAY_MEAN / DELAY_COUNT` 近 6 个月逾期行为聚合
   - `BILL_MEAN / BILL_TREND / BILL_STD / PAY_MEAN` 账单与还款趋势
   - 类别变量独热编码，工程后共 65 个特征。
3. **模型对比**：逻辑回归（标准化 + L2）、随机森林、XGBoost，均用 `GridSearchCV`（3 折交叉验证，AUC 为评分）调参；训练/测试按 8:2 分层划分。
4. **类别不平衡**：以 XGBoost 最优参数为基准，对比不处理与 SMOTE 过采样（仅对训练集）的效果。
5. **评估**：AUC、KS（信用评分行业常用区分度指标）、Precision / Recall / F1。

## 结果（测试集）

| 模型 | AUC | KS | Precision | Recall | F1 |
|---|---|---|---|---|---|
| XGBoost（无特征工程基线） | 0.755 | 0.395 | 0.618 | 0.350 | 0.447 |
| 逻辑回归 | 0.766 | 0.406 | 0.661 | 0.360 | 0.466 |
| 随机森林 | 0.780 | 0.426 | 0.663 | 0.363 | 0.469 |
| **XGBoost（调参后）** | **0.783** | **0.430** | 0.662 | 0.374 | 0.478 |
| XGBoost + SMOTE | 0.764 | 0.406 | 0.567 | 0.454 | 0.504 |

（测试集 6,000 条，阈值 0.5；XGBoost 最优参数：max_depth=3、learning_rate=0.03、n_estimators=300、subsample=0.8）

最优模型 XGBoost 的 ROC 与 KS 曲线：

![ROC Curves](ROC%E6%9B%B2%E7%BA%BF.png)
![KS Curve](KS%E6%9B%B2%E7%BA%BF.png)

特征重要性（XGBoost）：

![Feature Importance](%E7%89%B9%E5%BE%81%E9%87%8D%E8%A6%81%E6%80%A7.png)

KS 最优阈值下的混淆矩阵：

![Confusion Matrix](%E6%B7%B7%E6%B7%86%E7%9F%A9%E9%98%B5.png)

### 一点观察

- **特征工程是主要增益来源**：无特征工程基线 AUC 0.755 → 完整流程 0.783（+0.028），KS 0.395 → 0.430。重要性前三的特征全部来自工程构造：`DELAY_MAX`（近 6 个月最大逾期等级，重要性 0.355）、`DELAY_COUNT`（逾期月份数，0.133）、`PAY_0_2`（最近一期逾期 2 个月标记，0.079）——逾期行为聚合比原始单月状态更有区分度。
- **SMOTE 是交换而非免费提升**：召回率 0.37 → 0.45、F1 0.48 → 0.50，但 AUC/KS 略降、精确率 0.66 → 0.57。是否采用取决于业务上漏检违约客户与误伤好客户的相对成本。
- **阈值选择影响结论**：KS 最优阈值为 0.27（而非默认 0.5），该阈值下违约召回率 0.59、精确率 0.52。信用评分落地时阈值应由业务成本决定，而非默认 0.5。

## 复现

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
# 数据集下载：https://archive.ics.uci.edu/static/public/350/default+of+credit+card+clients.zip
# 解压后将 xls 文件放入 data/ 目录
python credit_scoring.py
```

运行后在终端输出模型对比表，`results.json` 保存全部指标与最优参数，图表输出到 `figures/`。

## 项目结构

```
├── credit_scoring.py      # 主流程：清洗 → 特征工程 → 建模 → 评估 → 出图
├── requirements.txt
├── results.json           # 运行结果（指标、最优参数、重要特征）
├── ROC曲线.png             # ROC 曲线
├── KS曲线.png              # KS 曲线
├── 特征重要性.png          # 特征重要性
├── 混淆矩阵.png            # 混淆矩阵
└── data/                  # 数据集（需自行下载，见上）
```

## 技术栈

Python · Pandas · NumPy · Scikit-learn · XGBoost · imbalanced-learn（SMOTE）· Matplotlib
