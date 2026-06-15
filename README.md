# WaterQualityForecast · 自来水厂水质预测与评估
本项目为 **2026 年第十六届 APMCM 亚太地区大学生数学建模竞赛 A 题** 的完整求解代码。  
基于连续 15 个月的高时间分辨率水厂运行数据，构建了从数据预处理、特征筛选、时滞辨识到物理‑数据混合驱动预测与风险评价的全流程数学模型。

## 项目结构
```
WaterQualityForecast/
├── raw_data/                        # 原始数据
│   ├── data_2025/                   # 2025 年 12 个月度 Excel 文件 (.xlsx)
│   └── data_2026/                   # 2026 年 1‑3 月 Excel 文件 (.xls)
├── data/                            # 预处理后的主数据表
│   └── master_clean_data.csv        # 供所有问题调用的统一时序数据
├── src/                             # 核心源码
│   ├── preprocess.py                # 全局数据清洗与时序对齐
│   ├── question_1.py                # 问题一：特征筛选与 XGBoost 预测
│   ├── question_2.py                # 问题二：预白化 CCF + PDL‑ARDL 时滞模型
│   ├── question_3.py                # 问题三：HRT‑GRU 混合动态预测模型
│   └── question_4.py                # 问题四：DRRI 风险评价体系
├── figures/                         # 所有生成的高质量图表
├── results/                         # 输出的 Excel 表格
├── requirements.txt                 # Python 依赖清单
└── README.md                        # 本文件
```

## 环境配置

- **Python 版本**：3.9 或以上
- **依赖安装**：在项目根目录执行
  ```bash
  pip install -r requirements.txt
  ```
  主要依赖：`numpy`, `pandas`, `matplotlib`, `scikit-learn`, `xgboost`, `lightgbm`, `shap`, `statsmodels`, `scipy`, `tensorflow`, `openpyxl`, `xlrd`。

## 运行指南

> 所有脚本均需在 `src/` 目录下运行（或将 `src/` 设为工作目录）。

### 1. 数据预处理
```bash
cd src
python preprocess.py
```
- 读取 `raw_data/data_2025/` 中的 12 个月度 Excel 文件；
- 统一时间戳、清洗异常值、构造滞后特征和工艺状态变量；
- 生成 `data/master_clean_data.csv`，作为后续所有问题的统一输入。

### 2. 问题一：特征筛选与出厂水浊度预测
```bash
python question_1.py
```
- 利用 LASSO 筛选影响出厂水浊度（NTU）的主要因素；
- 训练 SVR、LightGBM、XGBoost 模型并对比评估；
- 输出 SHAP 融合图、预测跟踪图；
- 预测 2026 年 2 月 1 日、10 日、20 日的出厂水浊度，结果保存至 `results/Q1_predictions.xlsx`。

### 3. 问题二：滤后水浊度动态时滞模型
```bash
python question_2.py
```
- 预白化 CCF 识别各输入变量的时滞参数；
- 构建 PDL‑ARDL 模型（Almon 多项式约束），估计分布滞后权重；
- 输出时滞参数表、长期乘数、残差诊断图等；
- 结果保存在 `results/Q2_Model_Results.xlsx` 及 `figures/` 中。

### 4. 问题三：HRT‑GRU 混合动态预测模型
```bash
python question_3.py
```
- 构建水力停留时间（HRT）和机理浊度作为物理先验特征；
- 融合自回归历史记忆（NTU_LAG）训练 GRU 网络；
- 进行 1~12 小时多步预测，并在验证集上评估；
- 预测 2026 年 2 月 1/10/20 日 7:00‑19:00 的出厂水浊度，结果写入 `results/Q3_Predictions.xlsx`；
- 生成多步指标图、敏感性分析柱状图、预测细节图、2 月逐日预测图、残差分布图等。

### 5. 问题四：水质风险评价
```bash
python question_4.py
```
- 基于问题三的预测模型自动生成 2026 年 1‑3 月的全量预测序列；
- 计算每日动态风险指数 DRRI，将风险划分为**安全、低风险、中风险、高风险**四个等级；
- 输出风险等级统计表、3 月份详细分类结果、DRRI 时间序列图、阶梯图、散点图、饼图、日历热力图等；
- Excel 结果保存至 `results/Q4_Risk_Classification_DRRI.xlsx`。

## 输出说明

- **`figures/`**：所有代码生成的图表（PNG，300 dpi），包括 SHAP 图、预测对比图、残差诊断图、敏感性分析图、风险评价图等，直接用于论文。
- **`results/`**：各问题输出的 Excel 表格，涵盖预测值、评估指标、时滞参数、风险等级等关键数据。

## 注意事项

1. 所有脚本中的相对路径基于 `src/` 目录设计，请勿移动脚本位置。
2. 问题三和问题四会生成 `best_model.weights.h5` 文件（位于 `src/` 下），该文件是训练好的 GRU 模型权重，运行问题三后会被问题四自动加载。
3. 若需复现完全相同的结果，建议固定随机种子（代码中已固定为 42），并在同一 Python 环境中运行。
4. 数据文件（尤其是 2026 年的 `.xls` 文件）务必保持工作表名格式为 `MM.DD`（如 `02.01`），否则预处理会失败。

## 参考文献
- 赛题：2026 年第十六届 APMCM 亚太地区大学生数学建模竞赛 A 题  
- 核心算法：LASSO, XGBoost, SHAP, CCF, Almon PDL, ARDL, GRU, HRT, DRRI