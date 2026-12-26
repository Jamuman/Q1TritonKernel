import sys
import pytest
import triton
import torch
import triton.language as tl
import triton.language.extra.libdevice as tldevice
import os
from typing import Optional
from typing import Optional
import shutil
import glob
import re
import time
import pandas as pd

try:
    from triton.language.extra.cann.extension import compile_hint
except ImportError:
    @triton.jit
    def compile_hint(tensor, name: tl.constexpr, value: tl.constexpr):
        """Ascend compilation hints have no effect on other backends."""
        pass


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

def classify(test_val, base_val):
    """Classify a test value against a baseline value.
    Conditions are matched in order and the first hit wins:
      1. -3 < (test - base) <= 3                              -> 波动
      2. (test - base)/base > 0.02                            -> 劣化
      3. (test - base)/base < -0.02                           -> 优化
      4. -0.02 <= (test - base)/base <= 0.02 (inclusive)    -> 波动
      5. otherwise                                             -> 其他
    Special cases:
      - baseline missing        -> 特殊情况1 (test value has no matching baseline)
      - test missing          -> 特殊情况2
    """
    if base_val is None or pd.isna(base_val):
        return '特殊情况1'
    if test_val is None or pd.isna(test_val):
        return '特殊情况2'
    test_val = float(test_val)
    base_val = float(base_val)
    diff_val = test_val - base_val
    if diff_val > -3 and diff_val <= 3:
        return '波动'
    if base_val == 0:
        return '其他'
    ratio = diff_val / base_val
    if ratio > 0.02:
        return '劣化'
    if ratio < -0.02:
        return '优化'
    if -0.02 <= ratio <= 0.02:
        return '波动'
    return '其他'

def performance_data_print(kernel_file):
    """Print the performance summary for a single kernel_details file.
    When the BASELINE_FILE environment variable is set, also compares each test value
    against the baseline value and prints the comparison result. If the result is 劣化
    (degradation), a special result is printed.
    """
    kernel_file = str(kernel_file)
    performance_columns = ['Duration(us)', 'aic_mac_ratio', 'aic_mte2_ratio',
                        'aiv_vec_ratio', 'aiv_mte2_ratio']
    all_kernel_files = [kernel_file]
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
        # Duration(us) rounded to 3 decimal places
        if "Duration(us)" in grouped.columns:
            grouped["Duration(us)"] = grouped["Duration(us)"].round(3)
        # Add source info
        caseid = get_caseid(kernel_file)
        source_file = kernel_file.replace('\\', '/')
        grouped.insert(0, 'source_file', source_file)
        grouped.insert(1, 'caseid', caseid)
        npu_data_list.append(grouped)
    npu_data = pd.concat(npu_data_list, ignore_index=True)
    # Sort by the standard key order
    sort_cols = ["Name", "Input Shapes", "Input Data Types", "caseid"]
    npu_data = npu_data.sort_values(by=sort_cols, ascending=True, ignore_index=True)
    #print(npu_data.to_string(index=False))
    # ==================================================================
    # New feature: if BASELINE_FILE env var exists, compare test vs baseline
    # ==================================================================
    baseline_file = os.environ.get('BASELINE_FILE')
    if not baseline_file:
        print(npu_data.to_string(index=False))
        return
    key_columns = ['caseid', 'Name', 'Input Shapes', 'Input Data Types']
    value_column = 'Duration(us)'
    if not os.path.isfile(baseline_file):
        print(f"BASELINE_FILE {baseline_file} does not exist, skip comparison")
        return
    base_df = pd.read_csv(baseline_file)
    # Ensure key columns exist
    test_df = npu_data.copy()
    for col in key_columns:
        if col not in test_df.columns:
            test_df[col] = ''
    test_df['__key'] = test_df[key_columns].apply(
        lambda r: '|'.join(map(str, r)), axis=1)
    # Only keep baseline entries that have a corresponding test key
    test_keys = set(test_df['__key'].tolist())
    compare_df = test_df[['source_file', 'caseid', 'Name', 'Input Shapes',
                        'Input Data Types', value_column, '__key']].copy()
    # Add baseline value & classification for each test row
    baseline_map = {}
    for col in key_columns:
        if col not in base_df.columns:
            base_df[col] = ''
    base_df['__key'] = base_df[key_columns].apply(
        lambda r: '|'.join(map(str, r)), axis=1)
    for k in base_df['__key'].unique():
        sub = base_df[base_df['__key'] == k]
        vals = pd.to_numeric(sub[value_column], errors='coerce')
        baseline_map[k] = vals.mean()
    compare_df['Baseline(us)'] = compare_df['__key'].map(baseline_map)
    compare_df['compare_result'] = [
        classify(row[value_column], baseline_map.get(row['__key']))
        for _, row in compare_df.iterrows()
    ]
    # 特殊情况2 rows are baseline-only keys -> handled below
    # Detect baseline-only entries (no test) -> 特殊情况2
    baseline_only = [k for k in baseline_map if k not in test_keys]
    test_caseids = set(test_df['caseid'].astype(str).tolist())
    baseline_only = [
        k for k in baseline_map
        if k not in test_keys and str(k).split('|', 1)[0] in test_caseids
    ]
    for k in baseline_only:
        b = baseline_map[k]
        row = {
            'source_file': '(baseline only)',
            'caseid': k,
        }
        # fill remaining key columns from baseline row
        brow = base_df[base_df['__key'] == k].iloc[0]
        for col in key_columns:
            row[col] = brow[col]
        row[value_column] = None
        row['Baseline(us)'] = round(float(b), 3) if b is not None and not pd.isna(b) else None
        row['compare_result'] = '特殊情况2'
        compare_df = pd.concat(
            [compare_df, pd.DataFrame([row])], ignore_index=True)
    # Print the comparison table
    compare_df = compare_df.drop(columns=['__key'])
    print("\n===== Baseline comparison result =====")
    print(compare_df.to_string(index=False))
    # Print a special result for degradation entries
    degraded = compare_df[compare_df['compare_result'] == '劣化']
    if not degraded.empty:
        print("\n===== 劣化 (Degraded) results =====")
        print(degraded.to_string(index=False))

def pytest_nodeid_to_safe_name(nodeid: str) -> str:
    """把pytest nodeid转为linux安全文件名"""
    nodeid0 = nodeid.replace(" (call)","")
    safe = re.sub(r"[.:(), \[\]\/\\]", "_", nodeid0)
    # 把连续下划线合并成一个，避免出现多个___
    safe = re.sub(r"_+", "_", safe)
    safe = safe.rstrip("_")
    print(f"pytest_nodeid_to_safe_name {nodeid} to {safe}")
    return safe

def convert_tensor_with_device_type(indata: dict, device_type: str):
    target_device = torch.device(device_type)
    outdata = {}

    for key, value in indata.items():
        if isinstance(value, torch.Tensor):
            if value.device.type != target_device.type:
                outdata[key] = value.to(target_device)
            else:
                outdata[key] = value
        else:
            outdata[key] = value

    return outdata

# 性能测试函数
def profiling_test_npu(fn_triton, args=(), name="97", shape=(), tiling=()):
    import torch_npu
    caseid_o = os.environ.get("PYTEST_CURRENT_TEST", "")
    caseid = pytest_nodeid_to_safe_name(caseid_o)

    current_time = time.time()
    local_time = time.localtime(current_time)
    date_str = time.strftime("%Y%m%d%H%M%S", local_time)
    # from triton.runtime import driver as _triton_driver
    # l2_flush_buf = _triton_driver.active.get_empty_cache_for_benchmark().float()
    # l2_flush_buf.sum()
    # torch_npu.npu.synchronize()
    experimental_config = torch_npu.profiler._ExperimentalConfig(
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1, l2_cache=False
        )
    with torch_npu.profiler.profile(
            activities=[  # torch_npu.profiler.ProfilerActivity.CPU,
                torch_npu.profiler.ProfilerActivity.NPU],
            with_stack=False,  # 采集torch 算子的函数调用栈的开关，该参数选填，默认关闭
            record_shapes=False,  # 采集torch 算子的input shape和input type的开关，该参数选填，默认关闭
            profile_memory=False,  # 采集memory相关数据的开关，该参数选填，默认关闭
            schedule=torch_npu.profiler.schedule(wait=1,
                                                warmup=1,
                                                active=30,
                                                repeat=1,
                                                skip_first=1),
            # warmup默认为0，老版本torch_npu包该参数为必填项
            experimental_config=experimental_config,  # 该参数选填，默认为Level0
            # 产生的profling文件的位置
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(f"./result_dir/{caseid}_{date_str}")
    ) as prof:
        # prof.start()
        for i in range(35):
            # l2_flush_buf.sum()
            # torch_npu.npu.synchronize()

            fn_triton(*args)
            torch.npu.synchronize()  # 确保 kernel 真正执行完
            prof.step()

    # 轮询等待 kernel_details.csv 生成：最多 10 次，间隔 1s，发现文件即退出
    kernel_details_file = None
    for _ in range(10):
        kernel_details_file_list = glob.glob(
            os.path.join(f"./result_dir/{caseid}_{date_str}", '**', 'kernel_details.csv'), recursive=True
        )
        if kernel_details_file_list:
            kernel_details_file = kernel_details_file_list[0]
            break
        time.sleep(1)

    if kernel_details_file:
        dir_part = os.path.dirname(kernel_details_file)
        # shutil.move(kernel_details_file, os.path.join(dir_part, f"kernel_details_{caseid}.csv"))
        file_path = os.path.join(dir_part, "caseid")
        with open(file_path, "w", encoding="utf-8") as f:
            f.write(caseid_o.replace(" (call)",""))
        performance_data_print(kernel_details_file)
    else:
        print(f"not find kernel_details.csv in ./result_dir/{caseid}_{date_str}")


def profiling_test(fn_triton, device_type, device):
    if device_type == 'npu':
        profiling_test_npu(fn_triton)

    elif device_type == 'cuda':
        with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                with_stack=False,
                record_shapes=False,
                profile_memory=False,
                schedule=torch.profiler.schedule(wait=1,
                                                 warmup=1,
                                                 active=10,
                                                 repeat=1,
                                                 skip_first=1),
                on_trace_ready=torch.profiler.tensorboard_trace_handler("./result_dir")
        ) as prof:
            for i in range(13):
                fn_triton()
                torch.cuda.synchronize()
                prof.step()

        print("\n========== GPU 性能统计 ==========")
        print(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=10))

    else:
        print("警告：未检测到 GPU 或 NPU，跳过性能 profiling")

    print(f"性能 profiling 完成！")

def mask_inf_and_compare(npu_output: torch.Tensor, gpu_output: torch.Tensor):
    npu_output = npu_output.to('cpu').float()
    gpu_output = gpu_output.to('cpu').float()

    npu_inf_mask = torch.isinf(npu_output)
    gpu_inf_mask = torch.isinf(gpu_output)
    npu_inf_count = npu_inf_mask.sum().item()
    gpu_inf_count = gpu_inf_mask.sum().item()

    print(f"NPU -inf 个数: {npu_inf_count}, GPU -inf 个数: {gpu_inf_count}")

    if npu_inf_count != gpu_inf_count:
        raise ValueError(
            f"-inf 数量不一致: NPU={npu_inf_count}, GPU={gpu_inf_count}，存在精度问题"
        )

    if npu_inf_count > 0:
        inf_pos_match = (npu_inf_mask == gpu_inf_mask).all().item()
        if not inf_pos_match:
            mismatch_count = (npu_inf_mask != gpu_inf_mask).sum().item()
            raise ValueError(
                f"-inf 位置不一致: {mismatch_count} 个位置不匹配，存在精度问题"
            )

    finite_mask = ~gpu_inf_mask
    npu_finite = npu_output[finite_mask]
    gpu_finite = gpu_output[finite_mask]

    if gpu_finite.numel() == 0:
        print("所有值均为 -inf，无需计算相对误差")
        return 0.0, 0.0, 0.0

    relative_max = torch.max(torch.abs(npu_finite - gpu_finite) / (torch.abs(gpu_finite) + 1e-7)).item()
    relative_mean = torch.mean(torch.abs(npu_finite - gpu_finite) / (torch.abs(gpu_finite) + 1e-7)).item()
    rmse = torch.sqrt(torch.mean((npu_finite - gpu_finite) ** 2)).item()

    return relative_max, relative_mean, rmse


def validate_cmp(dtype, y_cal, y_ref, overflow_mode: Optional[str] = None, device_type: Optional[str] = None):
    if device_type is not None:
        target_device = torch.device(device_type)
        y_cal = y_cal.to(target_device)
        y_ref = y_ref.to(target_device)
    else:
        y_cal = y_cal.npu()
        y_ref = y_ref.npu()
    if overflow_mode == "saturate":
        if dtype in ['float32', 'float16']:
            min_value = -torch.finfo(dtype).min
            max_value = torch.finfo(dtype).max
        elif dtype in ['int32', 'int16', 'int8']:
            min_value = torch.iinfo(dtype).min
            max_value = torch.iinfo(dtype).max
        elif dtype == 'bool':
            min_value = 0
            max_value = 1
        else:
            raise ValueError('Invalid parameter "dtype" is found : {}'.format(dtype))
        y_ref = torch.clamp(y_ref, min=min_value, max=max_value)
    if dtype == 'float16':
        torch.testing.assert_close(y_ref, y_cal, rtol=1e-03, atol=1e-03, equal_nan=True)
    elif dtype == 'bfloat16':
        torch.testing.assert_close(y_ref.to(torch.float32), y_cal.to(torch.float32), rtol=5e-03, atol=5e-03,
                                   equal_nan=True)
    elif dtype == 'float32':
        torch.testing.assert_close(y_ref, y_cal, rtol=1e-05, atol=1e-05, equal_nan=True)
    elif dtype == 'int32' or dtype == 'int64' or dtype == 'int16' or dtype == 'int8':
        assert torch.equal(y_cal, y_ref)
    elif dtype == 'bool':
        assert torch.equal(y_cal, y_ref)
    else:
        raise ValueError('Invalid parameter \"dtype\" is found : {}'.format(dtype))

def check_nan(tensor, name):
    if torch.isnan(tensor).any():
        raise ValueError(f"NaN detected in {name} tensor")
    else:
        print(f"{name}: {tensor}")


def cal_precision(input: torch.tensor, golden: torch.tensor):
    # 最大相对误差
    relative_max = torch.max(torch.abs(input-golden)/(torch.abs(golden)+float(1e-7)))
    check_nan(relative_max, "max_relative_error")
    # 平均相对误差
    relative_mean = torch.mean(torch.abs(input-golden)/(torch.abs(golden)+float(1e-7)))
    check_nan(relative_mean, "mean_relative_error")
    # 均方根误差
    rmse = torch.sqrt(torch.mean((input-golden)**2))
    check_nan(rmse, "rmse")
    # 小值域绝对误差
    mask = (torch.abs(golden) < float(2e-14) ) & (torch.abs(input-golden) > float(2e-30))
    error = torch.abs(input-golden)
    total_error = torch.sum(error[mask])
    check_nan(total_error, "small_val_error")

    return relative_max, relative_mean, rmse

def compare_data_precision(dict_ref: dict, dict_cal: dict, device_type: str):
    keys_ref, keys_cal = set(dict_ref.keys()), set(dict_cal.keys())
    if not keys_ref.issubset(keys_cal):
        raise ValueError("The keys of dict_ref is not subset of dict_cal")

    for key in dict_ref.keys():
        val_a, val_b = dict_ref[key], dict_cal[key]
        if type(val_a) != type(val_b):
            raise ValueError("The data type of two dicts are different")

        if isinstance(val_a, torch.Tensor):
            validate_cmp(dtype=str(val_a.dtype).split('.')[-1], y_ref=val_a, y_cal=val_b, device_type=device_type)
        else:
            raise ValueError("Non-tensor type is not currently supported")