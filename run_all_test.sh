#!/bin/bash

DIR="customer_shape_autotune"
LOG_DIR="log"
RUN_TS=$(date +%Y%m%d_%H%M%S)
LOG_FILE="$LOG_DIR/run_${RUN_TS}.log"

mkdir -p "$LOG_DIR"

if [ ! -d "$DIR" ]; then
    echo "目录 $DIR 不存在" | tee -a "$LOG_FILE"
    exit 1
fi

shopt -s nullglob
files=("$DIR"/test_*.py)

if [ ${#files[@]} -eq 0 ]; then
    echo "$DIR 下没有 test_*.py 文件" | tee -a "$LOG_FILE"
    exit 0
fi

echo "========== 开始执行测试 $(date '+%Y-%m-%d %H:%M:%S') ==========" | tee -a "$LOG_FILE"

TOTAL_PASS=0
TOTAL_FAIL=0
TOTAL_ERROR=0
FAIL_COUNT=0
FAILED_FILES=()

for file in "${files[@]}"; do
    # 每个测试文件单独的日志
    FILE_LOG="$LOG_DIR/$(basename "$file" .py)_${RUN_TS}.log"
    echo "========== 执行测试: $file ==========" | tee -a "$LOG_FILE" "$FILE_LOG"

    # 运行 pytest 时将输出同时显示在终端并记录到日志文件
    output=$(pytest "$file" -sv 2>&1)
    echo "$output" | tee -a "$LOG_FILE" "$FILE_LOG"
    ret=${PIPESTATUS[0]}

    # 解析 pytest 输出末尾的统计结果，例如: "5 passed, 2 failed in 3.21s"
    summary=$(echo "$output" | grep -E "=+ .*(passed|failed|error).*=+" | tail -1)

    passed=$(echo "$summary" | grep -oP '\d+(?= passed)' || echo 0)
    failed=$(echo "$summary" | grep -oP '\d+(?= failed)' || echo 0)
    error=$(echo "$summary"  | grep -oP '\d+(?= error)'  || echo 0)

    TOTAL_PASS=$((TOTAL_PASS + passed))
    TOTAL_FAIL=$((TOTAL_FAIL + failed))
    TOTAL_ERROR=$((TOTAL_ERROR + error))

    if [ $ret -ne 0 ]; then
        echo "========== 测试失败: $file (exit code: $ret) ==========" | tee -a "$LOG_FILE" "$FILE_LOG"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_FILES+=("$file (exit code: $ret, 失败 $failed 个, 错误 $error 个)")
    else
        echo "========== 测试通过: $file ==========" | tee -a "$LOG_FILE" "$FILE_LOG"
    fi
    echo | tee -a "$LOG_FILE" "$FILE_LOG"
done

echo "================ 测试汇总 ================" | tee -a "$LOG_FILE"
echo "测试文件总数: ${#files[@]} 个, 失败文件总数: $FAIL_COUNT 个" | tee -a "$LOG_FILE"
echo "测试统计: 通过 $TOTAL_PASS 个, 失败 $TOTAL_FAIL 个, 错误 $TOTAL_ERROR 个" | tee -a "$LOG_FILE"

if [ $FAIL_COUNT -eq 0 ]; then
    echo "所有测试文件均通过，无问题文件" | tee -a "$LOG_FILE"
else
    echo "以下文件存在问题:" | tee -a "$LOG_FILE"
    for f in "${FAILED_FILES[@]}"; do
        echo "  ✗ $f" | tee -a "$LOG_FILE"
    done
fi

echo "========== 测试执行完毕 $(date '+%Y-%m-%d %H:%M:%S') ==========" | tee -a "$LOG_FILE"
echo "总日志已保存至: $LOG_FILE"
echo "各测试文件单独日志已保存至: $LOG_DIR/test_*_${RUN_TS}.log"
