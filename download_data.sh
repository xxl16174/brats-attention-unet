#!/bin/bash
# 用直链下载 BraTS 数据，绕开 HuggingFace API 限流（resolve 端点限额宽松得多）
# 已存在的文件会自动跳过，可放心重复运行
# 用法：bash download_data.sh

BASE="https://hf-mirror.com/datasets/rocky93/BraTS_segmentation/resolve/main"
DEST="/workspace/data/train"

# 病例编号（已下载的会自动跳过）
CASES="00000 00002 00003 00005 00006 00008 00009 00011 00012 00014 00016 00017 00018 00019 00020 00021 00022 00024 00025 00026 00028 00030 00031 00032 00033 00035 00036"

echo "开始下载 BraTS 数据到 $DEST"
mkdir -p "$DEST"

for id in $CASES; do
  dir="${DEST}/BraTS2021_${id}"
  mkdir -p "$dir"
  for mod in flair t1 t1ce t2 seg; do
    f="${dir}/BraTS2021_${id}_${mod}.nii.gz"
    if [ -s "$f" ]; then
      echo "  跳过已存在 BraTS2021_${id}_${mod}"
    else
      echo "  下载 BraTS2021_${id}_${mod} ..."
      curl -sL --retry 3 --fail -o "${f}.tmp" \
        "${BASE}/BraTS2021_${id}/BraTS2021_${id}_${mod}.nii.gz?download=true" \
        && mv "${f}.tmp" "$f" \
        || echo "  !! 失败 BraTS2021_${id}_${mod}"
    fi
  done
done

echo "===== 下载完成 ====="
echo "病例数: $(ls -d ${DEST}/BraTS2021_* 2>/dev/null | wc -l)"
echo "文件数: $(find ${DEST} -name '*nii.gz' 2>/dev/null | wc -l)"
