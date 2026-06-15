import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap
from lightgbm import LGBMRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.linear_model import LassoCV
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.model_selection import TimeSeriesSplit, GridSearchCV
from sklearn.svm import SVR
import xgboost as xgb
import warnings

warnings.filterwarnings('ignore')
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False


def calculate_mape(y_true, y_pred):
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    non_zero = y_true != 0
    return np.mean(np.abs((y_true[non_zero] - y_pred[non_zero]) / y_true[non_zero])) * 100


def load_data(file_path):
    print(f"加载清洗后的数据: {file_path}")
    df = pd.read_csv(file_path)
    df['DATE_TIME'] = pd.to_datetime(df['DATE_TIME'])
    df.set_index('DATE_TIME', inplace=True)
    return df


def feature_selection_lasso(X_train, y_train):
    print("\nLASSO特征降维与筛选")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    lasso_cv = LassoCV(alphas=np.logspace(-6, -3, 100),
                       cv=TimeSeriesSplit(n_splits=5),
                       max_iter=20000, random_state=42)
    lasso_cv.fit(X_train_scaled, y_train)
    print(f"    - 最优惩罚系数 (Lambda): {lasso_cv.alpha_:.6f}")

    coef_dict = dict(zip(X_train.columns, lasso_cv.coef_))
    selected_features = [f for f, c in coef_dict.items() if abs(c) > 1e-6]
    if len(selected_features) < 6:
        print("    - LASSO 惩罚过重，强制提取 Top-10 特征...")
        sorted_f = sorted(coef_dict.items(), key=lambda x: abs(x[1]), reverse=True)
        selected_features = [f[0] for f in sorted_f[:10]]
    print(f"    - 原始特征维度: {X_train.shape[1]}")
    print(f"    - 提纯后保留的特征子集: {selected_features}")
    return selected_features, coef_dict


def train_and_evaluate_models(X_train, X_test, y_train, y_test, y_scaler):
    """
    多模型训练，y_train/y_test 为标准化后的值，
    但评估时使用标准化前的真实值
    """
    print("\n训练基准模型与Proposed_XGB模型")
    results = {}
    predictions_raw = {}   # 标准化尺度上的预测
    predictions = {}       # 原始尺度上的预测

    # 标准化特征，SVR
    scaler_X = StandardScaler()
    X_train_s = scaler_X.fit_transform(X_train)
    X_test_s = scaler_X.transform(X_test)
    svr = SVR(kernel='rbf', C=1.0, epsilon=0.1)
    svr.fit(X_train_s, y_train)
    pred_svr = svr.predict(X_test_s)
    predictions_raw['SVR'] = pred_svr

    # LightGBM
    lgbm = LGBMRegressor(n_estimators=300, learning_rate=0.05, verbose=-1)
    lgbm.fit(X_train, y_train)
    predictions_raw['LightGBM'] = lgbm.predict(X_test)

    # Proposed_XGBoost
    xgb_model = xgb.XGBRegressor(objective='reg:squarederror', random_state=42,
                                 early_stopping_rounds=50, verbosity=0)
    param_grid = {
        'max_depth': [5, 7, 9],
        'learning_rate': [0.01, 0.05],
        'n_estimators': [300, 500],
        'subsample': [0.8, 1.0]
    }
    grid_search = GridSearchCV(xgb_model, param_grid,
                               cv=TimeSeriesSplit(n_splits=3),
                               scoring='neg_root_mean_squared_error',
                               n_jobs=-1)
    grid_search.fit(X_train, y_train,
                    eval_set=[(X_test, y_test)], verbose=False)
    best_xgb = grid_search.best_estimator_
    predictions_raw['Proposed_XGB'] = best_xgb.predict(X_test)

    # 反标准化并计算评估指标
    for name, y_pred_scaled in predictions_raw.items():
        y_pred_orig = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        predictions[name] = y_pred_orig
        y_true_orig = y_scaler.inverse_transform(y_test.values.reshape(-1, 1)).ravel()
        results[name] = {
            'R2': r2_score(y_true_orig, y_pred_orig),
            'RMSE': np.sqrt(mean_squared_error(y_true_orig, y_pred_orig)),
            'MAE': mean_absolute_error(y_true_orig, y_pred_orig),
            'MAPE': calculate_mape(y_true_orig, y_pred_orig)
        }

    print("\n" + "=" * 60)
    print(f"{'模型':<15} | {'R²':<8} | {'RMSE':<8} | {'MAE':<8} | {'MAPE(%)':<8}")
    print("-" * 60)
    for name, m in results.items():
        print(f"{name:<15} | {m['R2']:.4f}   | {m['RMSE']:.4f}   | {m['MAE']:.4f}   | {m['MAPE']:.4f}")
    print("=" * 60)
    return best_xgb, predictions, results


def explain_model_shap(model, X_train, output_dir, sample_size=500):
    print("\n生成SHAP图")
    np.random.seed(42)

    if len(X_train) > sample_size:
        X_sample = X_train.sample(n=sample_size, random_state=42)
    else:
        X_sample = X_train.copy()

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    shap_df = pd.DataFrame(shap_values, columns=X_sample.columns)

    mean_abs_shap = shap_df.abs().mean().sort_values(ascending=False)
    features_order = mean_abs_shap.index.tolist()
    feature_labels = [f"{feat} ({mean_abs_shap[feat]:.4f})" for feat in features_order]

    X_sorted = X_sample[features_order]
    shap_sorted = shap_df[features_order].values
    mean_abs_sorted = mean_abs_shap.values
    n_features = len(features_order)

    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X_sorted)
    cmap = plt.cm.viridis_r

    max_imp = mean_abs_sorted.max()
    bound = max_imp * 1.2
    bound = max(bound, 0.05)

    x_left, x_right = -bound, bound
    if bound <= 0.15:
        step = 0.05
    else:
        step = 0.1
    xticks = np.arange(-bound, bound + step, step)
    xticks = xticks[(xticks >= -bound) & (xticks <= bound)]

    morandi_palette = [
        '#d4a5a5', '#c4b7a6', '#b5c1a8', '#a3b5c6', '#b8a9c9',
        '#e6c4c0', '#d3c5b4', '#b8c9b5', '#a8c3d3', '#c3b5d4'
    ]
    bar_colors = [morandi_palette[i % len(morandi_palette)] for i in range(n_features)]

    fig, ax = plt.subplots(figsize=(14, max(5, n_features * 0.45)))
    ax.set_xlim(x_left, x_right)
    ax.set_xticks(xticks)
    ax.set_ylim(-0.5, n_features - 0.5)
    ax.invert_yaxis()
    y_pos = np.arange(n_features)

    ax.barh(y_pos, width=mean_abs_sorted, left=-bound,
            height=0.6, color=bar_colors, alpha=0.85, edgecolor='none')
    for i, imp in enumerate(mean_abs_sorted):
        bar_right = -bound + imp
        if imp > 0.05 * bound:
            ax.text(-bound + imp * 0.6, i, f'{imp:.4f}',
                    va='center', ha='center', fontsize=8, color='white', fontweight='bold')
        elif imp > 0:
            ax.text(bar_right + 0.01, i, f'{imp:.4f}',
                    va='center', fontsize=8, color='black')

    for i in range(n_features):
        shap_i = shap_sorted[:, i]
        vals_i = X_scaled[:, i]
        jitter = np.random.uniform(-0.35, 0.35, size=len(shap_i))
        ax.scatter(shap_i, i + jitter, c=vals_i, cmap=cmap, s=18, alpha=0.7, edgecolors='none')

    ax.axvline(0, color='gray', linestyle='--', linewidth=0.8, alpha=0.6)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feature_labels, fontsize=10)
    ax.set_xlabel('SHAP value (impact on model output)', fontsize=11, fontweight='bold')
    ax.grid(axis='x', linestyle=':', alpha=0.4)

    ax_top = ax.twiny()
    ax_top.set_xlim(x_left, x_right)
    top_step = 0.02
    top_ticks = np.arange(0, max_imp + top_step, top_step)
    top_ticks_pos = -bound + top_ticks
    ax_top.set_xticks(top_ticks_pos)
    ax_top.set_xticklabels([f'{v:.4f}' for v in top_ticks])
    ax_top.set_xlabel('Mean(|SHAP value|)', fontsize=11, fontweight='bold', labelpad=8, color='#2c7fb8')
    ax_top.tick_params(axis='x', labelsize=9, colors='#2c7fb8')
    ax_top.spines['top'].set_color('#2c7fb8')
    ax_top.spines['top'].set_linewidth(1.5)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 1))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, orientation='vertical', fraction=0.03, pad=0.02)
    cbar.set_label('Feature Value', rotation=270, labelpad=15, fontsize=10)
    cbar.ax.set_yticklabels(['Low', 'Medium', 'High'], fontsize=9)
    cbar.outline.set_visible(False)

    ax.set_title('SHAP Beeswarm + Feature Importance (Zero-Centered)', fontsize=14, fontweight='bold', pad=20)
    plt.tight_layout()

    save_path = os.path.join(output_dir, 'Q1_SHAP_Plot.png')
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"SHAP融合图已保存至: {save_path}")


def plot_prediction_tracking(y_test, predictions, output_dir):
    plot_len = min(len(y_test), 100)
    y_tail = y_test.iloc[-plot_len:]

    plt.figure(figsize=(14, 6))
    plt.plot(y_tail.index, y_tail.values, label='真实值', color='black', linewidth=2, linestyle='--')
    colors = {'SVR': 'green', 'LightGBM': 'blue', 'Proposed_XGB': 'red'}
    for name, pred in predictions.items():
        plt.plot(y_tail.index, pred[-plot_len:], label=name,
                 color=colors.get(name, 'orange'), alpha=0.8)
    plt.title('验证集末端预测效果对比', fontsize=16)
    plt.xlabel('时间')
    plt.ylabel('出厂水浊度 (NTU)')
    plt.legend()
    plt.grid(linestyle=':', alpha=0.6)
    plt.tight_layout()
    fpath = os.path.join(output_dir, 'Q1_Prediction_Tracking.png')
    plt.savefig(fpath, dpi=300)
    plt.close()
    print(f"跟踪曲线图已保存至: {fpath}")


def preprocess_2026_data(file_path, feature_columns):
    """
    解析 2026 年附件，工作表名即为当天日期，可能日月颠倒。
    利用文件名中的月份缩写自动判断正确的月/日顺序。
    """
    import re
    fname = os.path.basename(file_path).lower()
    month_map = {'jan': 1, 'feb': 2, 'mar': 3, 'apr': 4, 'may': 5, 'jun': 6,
                 'jul': 7, 'aug': 8, 'sep': 9, 'oct': 10, 'nov': 11, 'dec': 12}
    expected_month = None
    for abbr, m in month_map.items():
        if abbr in fname:
            expected_month = m
            break

    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == '.xls':
            sheets_dict = pd.read_excel(file_path, sheet_name=None, dtype=str, engine='xlrd')
        else:
            sheets_dict = pd.read_excel(file_path, sheet_name=None, dtype=str, engine='openpyxl')
    except ImportError as e:
        if 'xlrd' in str(e):
            raise ImportError("缺少 xlrd 库，请运行: pip install xlrd")
        else:
            raise
    except Exception as e:
        raise ValueError(f"无法读取文件 {file_path}: {e}")

    all_dfs = []
    for sheet_name, df in sheets_dict.items():
        sheet_str = str(sheet_name).strip()
        if not re.match(r'^\d{1,2}\.\d{1,2}$', sheet_str):
            continue
        parts = sheet_str.split('.')
        a, b = int(parts[0]), int(parts[1])

        if expected_month is not None:
            if a == expected_month:
                month, day = a, b
            elif b == expected_month:
                month, day = b, a
            else:
                month, day = a, b
        else:
            month, day = a, b

        try:
            date_obj = pd.Timestamp(year=2026, month=month, day=day)
        except:
            continue

        df = df.copy()
        df.columns = [str(c).upper().strip() for c in df.columns]
        if 'TIME' not in df.columns:
            continue

        def parse_time(x):
            if pd.isna(x):
                return '00:00'
            s = str(int(float(x)))
            s = s.zfill(4)
            return f"{s[:2]}:{s[2:]}"

        df['TIME_PARSED'] = df['TIME'].apply(parse_time)
        df['DATE_TIME'] = pd.to_datetime(
            date_obj.strftime('%Y-%m-%d') + ' ' + df['TIME_PARSED'],
            errors='coerce'
        )
        df.dropna(subset=['DATE_TIME'], inplace=True)
        df.drop(columns=['TIME', 'TIME_PARSED'], inplace=True, errors='ignore')
        df.set_index('DATE_TIME', inplace=True)
        all_dfs.append(df)

    if not all_dfs:
        raise ValueError(f"未从任何工作表中提取到有效数据，工作表名: {list(sheets_dict.keys())[:5]}")

    df_all = pd.concat(all_dfs, axis=0)
    print(f"   {fname}: 解析日期范围 {df_all.index.min()} ~ {df_all.index.max()}, 行数 {len(df_all)}")

    for c in df_all.columns:
        df_all[c] = pd.to_numeric(df_all[c], errors='coerce')

    df_all['Is_Backwash'] = 0
    if 'REMARKS' in df_all.columns:
        bw = df_all['REMARKS'].astype(str).str.contains(r'B/W|BACKWASH|filter', case=False, na=False)
        df_all.loc[bw, 'Is_Backwash'] = 1
        df_all.drop(columns=['REMARKS'], inplace=True)

    smooth_cols = [c for c in ['RIVER LEVEL', 'R/W FLOW', 'R/W NTU', 'NTU'] if c in df_all.columns]
    for c in smooth_cols:
        df_all[c] = df_all[c].rolling(window=3, min_periods=1).mean()

    df_all['Is_Rainy_Season'] = 0

    if 'ALUM' in df_all.columns:
        for lag in [1, 2, 3]:
            df_all[f'ALUM_LAG_{lag}'] = df_all['ALUM'].shift(lag)
        lag_cols = [f'ALUM_LAG_{l}' for l in [1, 2, 3] if f'ALUM_LAG_{l}' in df_all.columns]
        if lag_cols:
            df_all[lag_cols] = df_all[lag_cols].bfill()

    # 用向后+向前填充，防止丢失数据
    df_all = df_all.bfill().ffill()

    for col in feature_columns:
        if col not in df_all.columns:
            df_all[col] = 0.0

    df_all.index = pd.to_datetime(df_all.index)
    if df_all.index.tz is not None:
        df_all.index = df_all.index.tz_localize(None)
    df_all = df_all.sort_index()

    print(f"    → 处理后形状: {df_all.shape}")
    return df_all[feature_columns]


def main_pipeline():
    current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
    data_path = os.path.join(current_dir, "../data/master_clean_data.csv")
    fig_dir = os.path.join(current_dir, "../figures")
    os.makedirs(fig_dir, exist_ok=True)

    try:
        df = load_data(data_path)
    except FileNotFoundError:
        print(f"未找到数据文件 {data_path}，请先运行 preprocess.py")
        return

    target_col = 'NTU'
    feature_cols = [c for c in df.columns if c != target_col]
    model_df = df.dropna(subset=feature_cols + [target_col])
    X = model_df[feature_cols]
    y = model_df[target_col]

    train_size = int(len(X) * 0.7)
    X_train, X_test = X.iloc[:train_size], X.iloc[train_size:]
    y_train_orig, y_test_orig = y.iloc[:train_size], y.iloc[train_size:]

    y_scaler = StandardScaler()
    y_train = y_scaler.fit_transform(y_train_orig.values.reshape(-1, 1)).ravel()
    y_test = y_scaler.transform(y_test_orig.values.reshape(-1, 1)).ravel()
    y_train = pd.Series(y_train, index=y_train_orig.index, name=target_col)
    y_test = pd.Series(y_test, index=y_test_orig.index, name=target_col)

    print(f"时序划分：训练集 {len(X_train)}，验证集 {len(X_test)}")

    selected_features, _ = feature_selection_lasso(X_train, y_train)
    X_train_clean = X_train[selected_features]
    X_test_clean = X_test[selected_features]

    best_xgb, predictions, results = train_and_evaluate_models(
        X_train_clean, X_test_clean, y_train, y_test, y_scaler
    )

    explain_model_shap(best_xgb, X_train_clean, fig_dir)
    plot_prediction_tracking(y_test_orig, predictions, fig_dir)

    # 将各模型指标保存为Excel
    res_df = pd.DataFrame(results).T      # 转置，模型名作行索引
    res_df.index.name = 'Model'
    res_dir = os.path.join(current_dir, "..", "results")
    os.makedirs(res_dir, exist_ok=True)
    eval_path = os.path.join(res_dir, "Q1_Model_Evaluation.xlsx")
    res_df.to_excel(eval_path)
    print(f"模型评估指标已保存至: {eval_path}")

    # 绘制R²柱状图
    morandi = ['#d4a5a5','#c4b7a6','#b5c1a8','#a3b5c6','#b8a9c9',
               '#e6c4c0','#d3c5b4','#b8c9b5','#a8c3d3','#c3b5d4']
    colors = [morandi[i % len(morandi)] for i in range(len(res_df))]
    fig, ax = plt.subplots(figsize=(6,5))
    bars = ax.bar(res_df.index, res_df['R2'], color=colors, edgecolor='white', width=0.35)
    for bar, val in zip(bars, res_df['R2']):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                f'{val:.4f}', ha='center', va='bottom', fontsize=9)
    ax.set_title('各模型R^2对比', fontsize=14, fontweight='bold')
    ax.set_ylabel('R^2Score')
    ax.grid(axis='y', linestyle=':', alpha=0.6)
    plt.tight_layout()
    bar_path = os.path.join(fig_dir, 'Q1_Model_R2_Comparison.png')
    plt.savefig(bar_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"R^2柱状图已保存至: {bar_path}")

    # 用2025年全部数据重新训练最终预测模型
    print("\n使用2025年全年数据训练最终模型")
    X_all_clean = X[selected_features].fillna(0)
    y_all = y

    best_params = best_xgb.get_params()
    # 移除与全量训练冲突的参数
    for key in ['early_stopping_rounds', 'eval_metric']:
        best_params.pop(key, None)
    final_xgb = xgb.XGBRegressor(**best_params)

    # 用全量数据重新拟合标准化器
    final_scaler = StandardScaler()
    y_all_scaled = final_scaler.fit_transform(y_all.values.reshape(-1, 1)).ravel()
    final_xgb.fit(X_all_clean, y_all_scaled)

    # 替换后续预测用的模型和标准化器
    best_xgb = final_xgb
    y_scaler = final_scaler

    # 预测2026年2月指定日期
    print("\n开始预测2026年2月指定日期")
    data_2026_dir = os.path.join(current_dir, "..", "raw_data", "data_2026")
    if not os.path.exists(data_2026_dir):
        print(f"未找到2026年数据目录 {data_2026_dir}，跳过预测。")
        return

    import glob
    xlsx_files = glob.glob(os.path.join(data_2026_dir, "*.xlsx"))
    xls_files = glob.glob(os.path.join(data_2026_dir, "*.xls"))
    csv_files = glob.glob(os.path.join(data_2026_dir, "*.csv"))
    all_files = xlsx_files + xls_files + csv_files
    if not all_files:
        print("未找到任何2026年数据文件（xls/xlsx/csv），跳过预测。")
        return

    df_list = []
    for f in all_files:
        try:
            temp = preprocess_2026_data(f, selected_features)
            if temp is not None and not temp.empty:
                df_list.append(temp)
            else:
                print(f"   跳过空文件: {os.path.basename(f)}")
        except Exception as e:
            print(f"处理文件 {os.path.basename(f)} 出错: {e}")

    if not df_list:
        print("无法加载2026年数据。")
        return

    df_2026 = pd.concat(df_list)
    df_2026 = df_2026[~df_2026.index.duplicated(keep='first')]

    target_dates = ['2026-02-01', '2026-02-10', '2026-02-20']
    pred_rows = []

    for date_str in target_dates:
        day_data = df_2026[df_2026.index.strftime('%Y-%m-%d') == date_str]
        if day_data.empty:
            print(f"警告：{date_str} 无数据，跳过")
            continue
        X_pred = day_data[selected_features]
        y_pred_scaled = best_xgb.predict(X_pred)
        y_pred_orig = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()
        for i, val in enumerate(y_pred_orig):
            time_str = day_data.index[i].strftime('%H:%M')
            pred_rows.append({
                '日期': date_str,
                '时刻': time_str,
                '预测NTU': round(val, 2)
            })
        print(f"{date_str}: 预测 {len(y_pred_orig)} 个时刻，均值 {np.mean(y_pred_orig):.4f} NTU")

    if pred_rows:
        res_dir = os.path.join(current_dir, "..", "results")
        os.makedirs(res_dir, exist_ok=True)
        out_df = pd.DataFrame(pred_rows)
        out_path = os.path.join(res_dir, "Q1_predictions.xlsx")
        out_df.to_excel(out_path, index=False)
        print(f"\n预测结果已保存至: {out_path}")
    else:
        print("无有效预测结果")

    print("\n图表已生成至 figures/Q1 目录。")


def extract_target_from_2026(file_path):
    """
    从2026年的多工作表xls/xlsx文件中提取目标变量 NTU（出厂水浊度）。
    工作表名格式：MM.DD（日月颠倒），利用文件名月份确定正确日期。
    返回：带 DatetimeIndex 的 Series
    """
    import re
    fname = os.path.basename(file_path).lower()
    month_map = {'jan':1,'feb':2,'mar':3,'apr':4,'may':5,'jun':6,
                 'jul':7,'aug':8,'sep':9,'oct':10,'nov':11,'dec':12}
    expected_month = None
    for abbr, m in month_map.items():
        if abbr in fname:
            expected_month = m
            break

    ext = os.path.splitext(file_path)[1].lower()
    engine = 'xlrd' if ext == '.xls' else 'openpyxl'
    sheets_dict = pd.read_excel(file_path, sheet_name=None, dtype=str, engine=engine)

    y_list = []
    for sheet_name, df in sheets_dict.items():
        sheet_str = str(sheet_name).strip()
        if not re.match(r'^\d{1,2}\.\d{1,2}$', sheet_str):
            continue
        parts = sheet_str.split('.')
        a, b = int(parts[0]), int(parts[1])
        if expected_month is not None:
            if a == expected_month:
                month, day = a, b
            elif b == expected_month:
                month, day = b, a
            else:
                month, day = a, b
        else:
            month, day = a, b
        try:
            date_obj = pd.Timestamp(year=2026, month=month, day=day)
        except:
            continue

        df = df.copy()
        df.columns = [str(c).upper().strip() for c in df.columns]
        if 'TIME' not in df.columns or 'NTU' not in df.columns:
            continue

        def parse_time(x):
            if pd.isna(x):
                return '00:00'
            s = str(int(float(x)))
            s = s.zfill(4)
            return f"{s[:2]}:{s[2:]}"

        df['TIME_PARSED'] = df['TIME'].apply(parse_time)
        df['DATE_TIME'] = pd.to_datetime(
            date_obj.strftime('%Y-%m-%d') + ' ' + df['TIME_PARSED'],
            errors='coerce'
        )
        df.dropna(subset=['DATE_TIME'], inplace=True)
        df.set_index('DATE_TIME', inplace=True)
        df['NTU'] = pd.to_numeric(df['NTU'], errors='coerce')
        y_list.append(df['NTU'])

    if not y_list:
        raise ValueError("未提取到任何目标变量数据")
    y_all = pd.concat(y_list).sort_index()
    return y_all

if __name__ == "__main__":
    main_pipeline()