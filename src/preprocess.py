import os
import glob
import pandas as pd
import numpy as np
import datetime
import warnings

warnings.filterwarnings('ignore', category=UserWarning, module='pandas')

def create_standard_time_grid():
    start_time = "2025-01-01 07:00:00"
    end_time = "2025-12-31 23:00:00"
    time_grid = pd.date_range(start=start_time, end=end_time, freq="2h")
    return pd.DataFrame({"DATE_TIME": time_grid})

def parse_and_align_excel(file_path):
    """解析单个Excel，返回清洗后的DataFrame"""
    try:
        df = pd.read_excel(file_path, engine='openpyxl', na_values=['-', ' ', ''])
    except Exception as e:
        print(f"读取文件失败 {os.path.basename(file_path)}: {str(e)}")
        return None

    df = df.dropna(how='all', axis=0).dropna(how='all', axis=1)
    df = df.loc[:, ~df.columns.astype(str).str.contains('^Unnamed')]

    # 统一列名大写
    rename_dict = {}
    for col in df.columns:
        col_upper = str(col).upper().strip()
        if col_upper == 'DATA':
            rename_dict[col] = 'DATE'
        elif col_upper in ['RIVER LEVEL', 'RIVER_LEVEL']:
            rename_dict[col] = 'RIVER LEVEL'
        else:
            rename_dict[col] = col_upper
    df = df.rename(columns=rename_dict)

    if 'DATE' not in df.columns or 'TIME' not in df.columns:
        return None

    # 时间格式化
    def normalize_time(t_val):
        if pd.isna(t_val):
            return "00:00:00"
        if isinstance(t_val, datetime.time):
            return t_val.strftime('%H:%M:%S')
        t_str = str(t_val).strip()
        if t_str.endswith('.0'):
            t_str = t_str[:-2]
        if t_str.isdigit():
            t_str = t_str.zfill(4)
            return f"{t_str[:2]}:{t_str[2:]}:00"
        if ':' in t_str:
            parts = t_str.split(':')
            return f"{int(parts[0]):02d}:{int(parts[1]):02d}:00"
        return t_str

    df['TIME_CLEAN'] = df['TIME'].apply(normalize_time)

    # 日期纠正
    file_name = os.path.basename(file_path).lower()
    month_map = {'jan':1,'feb':2,'mar':3,'apr':4,'may':5,'jun':6,
                 'jul':7,'aug':8,'sep':9,'oct':10,'nov':11,'dec':12}
    true_month = next((v for k,v in month_map.items() if k in file_name), None)

    def correct_date(d_val):
        if pd.isna(d_val):
            return pd.NaT
        d_str = str(d_val).strip()
        dt = pd.to_datetime(d_str, dayfirst=True, errors='coerce')
        if pd.notna(dt) and true_month is not None and dt.month != true_month:
            try:
                dt = dt.replace(month=dt.day, day=dt.month)
            except:
                pass
        if pd.notna(dt):
            try:
                dt = dt.replace(year=2025)
            except:
                pass
        return dt

    df['DATE_CLEAN'] = df['DATE'].apply(correct_date)
    df['DATE_TIME'] = pd.to_datetime(
        df['DATE_CLEAN'].dt.strftime('%Y-%m-%d') + ' ' + df['TIME_CLEAN'],
        errors='coerce'
    )
    df = df.dropna(subset=['DATE_TIME'])
    # 删除辅助列
    df.drop(columns=['DATE', 'TIME', 'DATE_CLEAN', 'TIME_CLEAN'], inplace=True, errors='ignore')
    return df


def main_preprocessing_pipeline(raw_dir, output_dir):
    print(f"扫描目录: {raw_dir}")
    file_pattern = os.path.join(raw_dir, "JBALB_*.xlsx")
    all_files = glob.glob(file_pattern)
    if not all_files:
        raise FileNotFoundError("未找到任何数据文件")

    # 合并所有月份
    merged_list = []
    for f_path in all_files:
        print(f"  --> 处理: {os.path.basename(f_path)}")
        month_df = parse_and_align_excel(f_path)
        if month_df is not None:
            merged_list.append(month_df)

    df_all = pd.concat(merged_list, axis=0, ignore_index=True)

    # 1. 提取所有变量列
    feature_cols = [c for c in df_all.columns if c != 'DATE_TIME']
    df_master = df_all[['DATE_TIME']].copy()
    for col in feature_cols:
        if col in df_all.columns:
            df_master[col] = df_all[col]
        else:
            df_master[col] = np.nan

    # 2. 备注列提取反冲洗特征
    df_master['Is_Backwash'] = 0
    if 'REMARKS' in df_master.columns:
        remarks = df_master['REMARKS'].astype(str).fillna('')
        bw_mask = remarks.str.contains(r'B/W|BACKWASH|filter', case=False, na=False)
        df_master.loc[bw_mask, 'Is_Backwash'] = 1
        df_master.drop(columns=['REMARKS'], inplace=True)

    # 3. 数值转换
    for col in df_master.columns:
        if col not in ['DATE_TIME', 'Is_Backwash']:
            df_master[col] = pd.to_numeric(df_master[col], errors='coerce')

    # 4. 负数浊度置NaN
    for ntu_col in ['R/W NTU', 'FILT. NTU', 'NTU']:
        if ntu_col in df_master.columns:
            df_master.loc[df_master[ntu_col] < 0, ntu_col] = np.nan

    # 5. 对齐标准网格
    grid = create_standard_time_grid()
    grid = grid.sort_values('DATE_TIME')
    df_master = df_master.dropna(subset=['DATE_TIME']).sort_values('DATE_TIME')
    master = pd.merge_asof(grid, df_master, on='DATE_TIME',
                           direction='nearest', tolerance=pd.Timedelta('1.5h'))
    master = master.drop_duplicates(subset=['DATE_TIME']).reset_index(drop=True)

    # 6. 分类型填补
    # 连续物理量使用线性插值
    continuous_candidates = [
        'RIVER LEVEL', 'R/W FLOW', 'R/W NTU', 'R/W CLR', 'R/W PH',
        'FILT. NTU', 'C/W WELL LEVEL', 'NTU', 'CLR', 'CL2',
        'ALUM', 'F/RIDE', 'T/W FLOW', '18ML LEVEL', '18ML FLOW',
        'T/W PUMP DUTY', 'R/W PUMP DUTY'
    ]
    # 只对实际存在的列进行操作
    for col in continuous_candidates:
        if col in master.columns and master[col].notna().any():
            master[col] = master[col].interpolate(method='linear', limit=3)

    # 布尔状态特征
    bool_cols = ['Is_Backwash']
    for col in bool_cols:
        if col in master.columns:
            master[col] = master[col].ffill().fillna(0)

    # 季节特征
    master['Is_Rainy_Season'] = 0
    master.loc[master['DATE_TIME'].dt.month.isin([1,2,3,4,11,12]), 'Is_Rainy_Season'] = 1

    # 7. 全局残留缺失：仅对非全空列执行前后填充
    all_feat = [c for c in master.columns if c != 'DATE_TIME']
    for col in all_feat:
        if master[col].notna().any():
            master[col] = master[col].ffill().bfill()
        # 全空列保持 NaN

    # 8. 因果滤波去噪
    smooth_targets = ['RIVER LEVEL', 'R/W FLOW', 'R/W NTU', 'NTU']
    for col in smooth_targets:
        if col in master.columns and master[col].notna().any():
            master[col] = master[col].rolling(window=3, min_periods=1).mean()

    # 9. 滞后特征生成（ALUM）
    if 'ALUM' in master.columns and master['ALUM'].notna().any():
        for lag in [1, 2, 3]:
            master[f'ALUM_LAG_{lag}'] = master['ALUM'].shift(lag)
        # 填补滞后产生的开头缺失
        lag_cols = [f'ALUM_LAG_{i}' for i in [1,2,3] if f'ALUM_LAG_{i}' in master.columns]
        if lag_cols:
            master[lag_cols] = master[lag_cols].bfill()
    else:
        # 没有ALUM数据时也创建占位列（NaN）
        for lag in [1,2,3]:
            master[f'ALUM_LAG_{lag}'] = np.nan

    # 10. 保存
    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, "master_clean_data.csv")
    master.to_csv(save_path, index=False, encoding='utf-8-sig')

    print(f"\n预处理完成，最终矩阵: {master.shape[0]} 行 × {master.shape[1]} 列")
    return master


if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
    if os.path.basename(current_dir) == "src":
        RAW_DIR = os.path.abspath(os.path.join(current_dir, "../raw_data/data_2025"))
        OUTPUT_DIR = os.path.abspath(os.path.join(current_dir, "../data"))
    else:
        RAW_DIR = os.path.abspath(os.path.join(current_dir, "raw_data/data_2025"))
        OUTPUT_DIR = os.path.abspath(os.path.join(current_dir, "data"))

    main_preprocessing_pipeline(RAW_DIR, OUTPUT_DIR)