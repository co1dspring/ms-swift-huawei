# 30K DPO Training on Qwen3.5-4B (ms-swift v4.6.2)

本目录随 fork 分支 **`training-30k-dpo-v4.6.2`** 交付，基于上游 [`modelscope/ms-swift`](https://github.com/modelscope/ms-swift) 的 **`v4.6.2`**（commit `4e79e7c13db1a17cd56b1bfc931c9b52e29f635`）。该提交与训练时使用的 ms-swift 4.6.2 安装包逐文件一致（580 个包文件，SHA-256 全部匹配，框架源码未做任何修改）。

> 注：本 fork 的 `main` 分支跟踪上游最新开发版（`5.0.0.dev`），与本次训练使用的 `4.6.2` 有差异；复现训练请使用 `training-30k-dpo-v4.6.2` 分支。

## 1. 改动说明

- **ms-swift 框架本体未改**：没有 patch、没有 fork 修改源码；核验见 `training/reports/swift_source_check.json`（580/580 文件与 wheel RECORD SHA-256 一致，0 mismatch）。
- **本目录只新增我们的训练脚本、配置、合并/验证/数据缩放脚本和说明**，位于 `training/`。
- 训练通过命令行参数调用 `swift sft` / `swift rlhf --rlhf_type dpo`；最终 30K DPO 与 Stage2 30K DPO（lr=1e-4）相比唯一参数变化是 `--learning_rate 5e-5`。
- 数据构建参考脚本在 `training/scripts/data_pipeline/`（依赖原始统一数据布局，仅作来源追溯；使用现成 JSONL 训练时不需要运行）。

## 2. 目录

```text
training/
  README.md                       # 本说明
  environment.json                # 关键版本与环境记录
  requirements-lock.txt           # swift-qwen35 训练环境的完整 pip freeze
  CHECKSUMS.txt                   # 外部数据/权重文件 SHA-256
  configs/
    final_dpo30k_training_config.json   # 最终 30K DPO 配置（数据/超参/配额）
    final_training_actual_args.json     # 最终训练实际 resolved 参数
  reports/
    swift_source_check.json       # ms-swift 4.6.2 源码未改动核验
  scripts/
    final_run_train_dpo30k.sh     # 最终 30K DPO（lr=5e-5，checkpoint-938）
    stage2_run_train_sft5k.sh     # 可选：Stage2 5K SFT（LoRA r16）
    stage2_run_train_dpo30k.sh    # 可选：Stage2 旧 30K DPO（lr=1e-4 对照）
    resize_configB.py             # 从原始 JSONL 生成 Config B 图片资产和 JSONL
    merge_lora_to_hf.py           # 将 LoRA 合并成标准 HF 目录
    validate_merged_model.py      # 合并模型加载与一致性验证
    data_pipeline/                # 数据筛选/构建参考脚本
```

## 3. 环境

训练环境（详见 `environment.json` 与 `requirements-lock.txt`）：

| 项 | 版本 / 配置 |
|---|---|
| Python | 3.11.15 |
| ms-swift | 4.6.2（上游 tag `v4.6.2`） |
| PyTorch | 2.10.0（CUDA 12.8 构建，8 卡可用） |
| transformers | 5.6.2 |
| peft / accelerate / trl | 0.22.0 / 1.13.0 / 0.29.1 |
| flash-attn | 2.8.3.post2 |
| flash-linear-attention / fla-core / causal-conv1d | 0.6.1 / 0.6.1 / 1.7.0 |
| 其他 | datasets 4.8.4、safetensors 0.7.0、tokenizers 0.22.2 |
| 训练硬件 | 8 × NVIDIA A100-SXM4-40GB（单机 `NPROC_PER_NODE=8`，全局 batch 32） |

参考安装方式：

```bash
conda create -n swift-qwen35 python=3.11.15 -y
conda activate swift-qwen35
# 按环境安装与 CUDA 12.8 匹配的 PyTorch 2.10.0 等依赖，再安装其余锁定版本：
pip install -r training/requirements-lock.txt
# 或者直接使用本 fork 的源码（与 4.6.2 一致）：
# pip install --no-deps -e .
```

`requirements-lock.txt` 是训练环境的完整 pip freeze（含 PyTorch/vLLM 等全部依赖版本）；如果只想训练，至少保证 `torch`、`transformers`、`peft`、`accelerate`、`trl`、`flash-attn`、`ms-swift` 与记录版本一致。`swift` 命令行来自该环境（激活环境后为 `swift`，或通过 `SWIFT_BIN` 指定绝对路径）。

## 4. 初始权重

- **基座模型**：`Qwen3.5-4B` 官方原始权重（不是我们微调后的权重），约 8.8GB；训练前未修改权重。
- 获取方式（二选一，遵守模型许可证）：
  - Hugging Face：`hf download Qwen/Qwen3.5-4B --local-dir models/Qwen3.5-4B`
  - ModelScope：`modelscope download --model Qwen/Qwen3.5-4B --local_dir models/Qwen3.5-4B`
- 本仓库不包含该权重；训练脚本默认读取 `$BASE_MODEL`（默认 `$PROJECT_ROOT/models/Qwen3.5-4B`）。

## 5. 训练数据

本仓库不包含大体积数据文件；需要准备以下三个 JSONL（外部下载/放置到 `training_data/` 或通过 `DATASET` 指定）：

| 文件 | 行数 | 大小 | SHA-256 | 说明 |
|---|---:|---:|---|---|
| `dpo_30k.jsonl` | 30,000 | 约 83 MB | `25cbf67b0983895fc0f2e40eb160890a5dcf030419d8e4ccf2ca132d63eee230` | 原始偏好三元组，`images` 指向原图路径 |
| `dpo_30k_configB.jsonl` | 30,000 | 约 85 MB | `8e6dd53dd7c1ec8be2e82cc0a2344e3dc14402772a8514fa35a28af450d8e8e9` | Config B 缩放图片路径，训练脚本使用此文件 |
| `dpo_30k_manifest.jsonl` | 30,000 | 约 22 MB | `e4e3231630fe4b9a53dbe5ec8dc011ff680c3a8838a096bfeb91ee453d24bebe` | 选择/来源/长度/场景等元数据 |

每行结构：

```json
{
  "messages": [
    {"role": "user", "content": "……含图片占位符和题目的文本……"},
    {"role": "assistant", "content": "……chosen（优答）文本……"}
  ],
  "images": ["/path/to/image_or_frame_1.png", "..."],
  "rejected_response": "……rejected（劣答）文本……"
}
```

数据概况：
- 30,000 条偏好对，来自 Stage2 冻结的 30K DPO 选择结果：`cogs_traj` 10,000、`cogs_seed` 2,000、`nat_ad` 9,000、`aa_neg` 5,400、`dd_pos` 2,700、`other_direct` 900。
- 已做去污染/隔离/去重/极端长度过滤；配额、字段和核验细节见 `configs/final_dpo30k_training_config.json`，以及数据选择脚本 `scripts/data_pipeline/`。
- **图片资产不含在仓库内**：Config B 的缩放后图片共约 18GB（768/512 两套 PNG），`dpo_30k_configB.jsonl` 里的 `images` 路径是制作时的路径。换机器后需要：
  1. 上传/下载对应的 Config B `assets` 目录，并把 JSONL 中的图片路径改成你机器上的实际路径；或
  2. 使用 `dpo_30k.jsonl` + 原始图片（同样需要上传或定位原图），用下面命令重新生成 Config B 资产和 JSONL：

```bash
python training/scripts/resize_configB.py   --input /path/to/dpo_30k.jsonl   --output /path/to/dpo_30k_configB.jsonl   --assets-dir /path/to/configB_assets   --image-edge 768 --video-edge 512 --video-min-images 16 --workers 32
```

如果原始 JSONL 中的图片路径已不可用，请先把图片放到新位置并同步修改 `dpo_30k.jsonl` 的 `images` 路径（脚本会校验每个输入图片存在，缺失会直接报错）。

## 6. 训练命令

设置路径环境变量后运行一条命令：

```bash
export PROJECT_ROOT=/path/to/ms-swift-huawei
export SWIFT_BIN=/path/to/conda/envs/swift-qwen35/bin/swift
export BASE_MODEL=/path/to/models/Qwen3.5-4B
export DATASET=/path/to/dpo_30k_configB.jsonl
export OUTPUT_DIR=/path/to/outputs/final_30k_dpo
# 可选：export NPROC_PER_NODE=8 MASTER_PORT=31615
bash training/scripts/final_run_train_dpo30k.sh
```

脚本实际执行的等价命令（LoRA DPO BF16，ms-swift CLI）：

```bash
"$SWIFT_BIN" rlhf \
  --rlhf_type dpo \
  --model "$BASE_MODEL" \
  --dataset "$DATASET" \
  --attn_impl flash_attn \
  --tuner_type lora --lora_rank 8 --lora_alpha 32 --lora_dropout 0.05 --target_modules all-linear \
  --torch_dtype bfloat16 --bf16 true \
  --freeze_llm false --freeze_vit true --freeze_aligner true \
  --num_train_epochs 1 \
  --per_device_train_batch_size 1 --gradient_accumulation_steps 4 \
  --learning_rate 5e-5 --beta 0.1 --loss_type sigmoid --label_smoothing 0 \
  --max_length 32768 --truncation_strategy right \
  --gradient_checkpointing true \
  --logging_steps 1 \
  --save_strategy steps --save_steps 156 --save_total_limit 20 --save_only_model true \
  --dataset_num_proc 8 --dataloader_num_workers 4 \
  --seed 42 \
  --output_dir "$OUTPUT_DIR"
```

- 全局 batch 32（8 GPU × per_device 1 × grad_acc 4）；如果 GPU 数量不同，请按相同全局 batch 调整 `NPROC_PER_NODE` / `gradient_accumulation_steps`。
- 训练 1 个 epoch（约 938 steps），每 156 steps 保存 checkpoint（156/312/468/624/780/936）及最终 step 938；最终选定模型为 `checkpoint-938`。我们当时的运行约 3.07 小时，峰值显存 16.74 GiB/GPU。
- 可选 Stage2 参考脚本：`stage2_run_train_sft5k.sh`（SFT，LoRA r16，lr=1e-5，需要 `SFT_DATASET`）和 `stage2_run_train_dpo30k.sh`（旧 30K DPO，lr=1e-4）；对应超参见脚本。

## 7. 合并与验证

```bash
# 将最终 LoRA adapter 合并导出为标准 HF 目录
python training/scripts/merge_lora_to_hf.py \
  --base-model "$BASE_MODEL" \
  --adapter "$OUTPUT_DIR/.../checkpoint-938" \
  --output-dir /path/to/merged_model \
  --report /path/to/merge_report.json

# 可选：加载与一致性验证（需要 Config B 验证集 JSONL）
python training/scripts/validate_merged_model.py \
  --base-model "$BASE_MODEL" \
  --merged-model /path/to/merged_model \
  --adapter "$OUTPUT_DIR/.../checkpoint-938" \
  --val-data /path/to/val_pref_500_configB.jsonl \
  --output /path/to/merged_model_validation.json
```

说明：
- 合并模型为标准 HF `safetensors` 目录（BF16，tokenizer/processor/config 齐全）；直接用标准 `AutoProcessor` + `Qwen3_5ForConditionalGeneration` 可加载。
- 如果用 ms-swift 加载合并后的模型，部分版本自动识别可能列出多个候选，需显式指定 `model_type=qwen3_5`。

## 8. 训练得到的权重（不随 Git 仓库分发）

最终训练产物（约 8.5GB 合并模型 / 63MB LoRA adapter）不放在本仓库中，可上传到 Hugging Face Hub、ModelScope 或对象存储后下载；文件名和校验值如下（也在 `CHECKSUMS.txt`）：

| 文件 | 大小 | SHA-256 |
|---|---:|---|
| `qwen35_4b_final_30k_dpo_lr5e5/`（合并后标准 HF 模型目录，核心文件 `model.safetensors`） | 约 8.5 GB | `model.safetensors`: `da0a728e57f4d17add40f28c6aeb2862d2e30d0854b036707b484a3c294215d9` |
| `lora_adapter_checkpoint-938/`（PEFT LoRA adapter，核心文件 `adapter_model.safetensors`） | 约 63 MB | `adapter_model.safetensors`: `f75c4a44b426902c28cd43d6bf3e245f72673c5d3b29c01dd5e53e257a097859` |

加载提示：合并模型在本机独立验证中标准 HF 加载 0 missing/unexpected/mismatched keys，tokenizer 与基座一致；与本机 base+LoRA 在 20 条验证对上 top-1 一致率 98.94%、平均绝对 logprob 差 0.0248、偏好方向 20/20 一致。

## 9. 数据构建参考脚本

`training/scripts/data_pipeline/` 包含 `build_enriched_meta.py`、`build_dpo_30k.py`、`make_scene_split.py`，记录了从统一训练数据筛选/隔离/构建 30K DPO 数据的过程；它们依赖原始 Stage2 数据布局和路径占位符，仅作参考。使用本目录提供的 30K JSONL 训练时不需要运行。

## 10. 来源与许可

- ms-swift 上游：`https://github.com/modelscope/ms-swift`，Apache License 2.0（见本仓库根目录 `LICENSE`）。本分支只是在其 `v4.6.2` 上新增 `training/` 目录。
- 基座模型 `Qwen3.5-4B`：遵循其官方模型许可证，需从官方渠道获取。
- 训练数据由我们的 CoGS 偏好三元组数据生产流程生成，涉及的开源数据及其许可证见原始数据来源说明。
