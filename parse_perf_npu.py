import os
import pytest
import pandas as pd
import glob
import re


def process_dtype_str(dtype_raw):
    parts = str(dtype_raw).split(';')
    processed = []
    for seg in parts:
        seg = seg.strip()
        if seg.isdigit():
            processed.append("unified_dtype")
        else:
            processed.append(seg)
    return ";".join(processed)


def get_caseid(filename):
    """Extract caseid from filename. kernel_details.csv -> ''; kernel_details_xxx.csv -> 'xxx'"""
    dir_path = os.path.dirname(filename)
    caseid_file = os.path.join(dir_path, "caseid")
    if os.path.isfile(caseid_file):
        with open(caseid_file, "r", encoding="utf-8") as f:
            first_line = f.readline()
        caseid_from_file = first_line.rstrip("\n\r")
        if caseid_from_file:
            return caseid_from_file
    base = os.path.basename(filename)
    if base == 'kernel_details.csv':
        return ''
    m = re.match(r'^kernel_details_(.+)\.csv$', base)
    if m:
        return m.group(1)
    return ''


def test_performance_comparison():
    """NPU performance summary (extended version, supports kernel_details_*.csv)"""

    # Scan both kernel_details.csv and kernel_details_*.csv
    kernel_files = glob.glob(os.path.join('**', 'kernel_details.csv'), recursive=True)
    kernel_star_files = glob.glob(os.path.join('**', 'kernel_details_*.csv'), recursive=True)
    # kernel_details_*.csv also matches kernel_details.csv, exclude it
    kernel_star_files = [f for f in kernel_star_files if os.path.basename(f) != 'kernel_details.csv']
    all_kernel_files = kernel_files + kernel_star_files

    if not all_kernel_files:
        pytest.fail('No kernel_details.csv or kernel_details_*.csv files found')

    performance_columns = ['Duration(us)', 'aic_mac_ratio', 'aic_mte2_ratio',
                          'aiv_vec_ratio', 'aiv_mte2_ratio', 'aic_mte3_ratio', 'aiv_mte3_ratio', 'aic_scalar_ratio', 'aiv_scalar_ratio', 'aic_fixpipe_ratio']

    npu_data_list = []
    for kernel_file in all_kernel_files:
        try:
            df = pd.read_csv(kernel_file)
        except Exception as e:
            print(f"Failed to read file {kernel_file}: {e}")
            continue

        if df.empty:
            continue

        # Filter out rows where Name starts with 'acln'
        if 'Name' in df.columns:
            df = df[~df['Name'].str.startswith('acln', na=False)]

        if df.empty:
            continue

        required_cols = ['Name', 'Input Shapes', 'Input Data Types', 'Duration(us)']
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            print(f"File {kernel_file} missing columns: {missing}, skip")
            continue

        # Group and aggregate within the current file only
        group_columns = ['Name', 'Input Shapes', 'Input Data Types']
        available_perf = [col for col in performance_columns if col in df.columns]

        grouped = df.groupby(group_columns)[available_perf].mean().reset_index()

        # ========== 新增：Duration(us) 四舍五入保留3位小数 ==========
        if "Duration(us)" in grouped.columns:
            grouped["Duration(us)"] = grouped["Duration(us)"].round(3)

        # Add source info
        caseid = get_caseid(kernel_file)
        source_file = kernel_file.replace('\\', '/')

        grouped.insert(0, 'source_file', source_file)
        grouped.insert(1, 'caseid', caseid)

        npu_data_list.append(grouped)

    if not npu_data_list:
        pytest.fail('All kernel_details files failed to read or are empty')

    npu_data = pd.concat(npu_data_list, ignore_index=True)

    # Save NPU performance summary
    npu_summary_file = 'npu_performance_summary.csv'
    #sort_cols = ["Name", "Input Shapes", "Input Data Types", "caseid"]
    sort_cols = ["Name", "caseid"]
    npu_data = npu_data.sort_values(by=sort_cols, ascending=True, ignore_index=True)
    npu_data.to_csv(npu_summary_file, index=False)
    print(f"NPU performance data summary saved to: {npu_summary_file}")
    print(f"Total records: {len(npu_data)}")


if __name__ == '__main__':
    pytest.main(['-v', __file__])
