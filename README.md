# DLRM 点击率模型训练与吞吐优化

用 PyTorch 从零实现 DLRM 风格的 CTR 模型，在 Criteo 1M 采样数据上完成训练，并对比训练吞吐 / 显存优化手段的收益。

> 项目仍在迭代中，优化实验和实验报告尚未完成。

## 目录结构

```
src/
  preprocess.py   数据切分与预处理，生成 npz
  dataset.py      Dataset 与 DataLoader
  model.py        DLRM（Embedding + 特征交叉 + MLP）
  metrics.py      AUC / LogLoss（numpy 实现）
  train.py        训练与评估入口
data/
  criteo/         原始数据（需自行放置）
  processed/      预处理产物（npz）
outputs/          日志与实验产物
```

## 数据

使用 Criteo 1M 采样数据，放在 `data/criteo/criteo_1M.parquet`，共 40 列：`label`、13 个连续特征 `I1~I13`、26 个类别特征 `C1~C26`。

数据来源：Criteo 1M 采样数据取自 HuggingFace 数据集 <https://huggingface.co/datasets/eldieguinpo/criteo-1M>，原始数据集为 Criteo Display Advertising Challenge <https://www.kaggle.com/competitions/criteo-display-advertising-challenge>。

预处理：按原始行序 9:1 切分，末 10% 作验证集；embedding 表大小取全量类别 ID 的 `max + 1 = 2086952`。

```bash
python src/preprocess.py
```

生成 `data/processed/train.npz`（90 万行）和 `val.npz`（10 万行）。

## 训练

```bash
python src/train.py
```

默认配置：batch size 1024，Adam，lr 1e-3，3 epoch，单卡。日志输出到 `outputs/baseline.log`。

## 基线结果

环境：RTX 3050 4GB，fp32。

| epoch | train_loss | val_logloss | val_auc | samples/s | 耗时 |
|---|---|---|---|---|---|
| 1 | 0.4965 | 0.5003 | 0.7443 | 19,131 | 47.0s |
| 2 | 0.4696 | 0.4906 | 0.7564 | 24,589 | 36.6s |
| 3 | 0.4507 | 0.4906 | 0.7589 | 25,485 | 35.3s |

峰值显存约 660MB，其中 embedding 的参数、梯度与 Adam 状态占绝大部分。

## 进行中

- AMP 混合精度对比（吞吐 / 显存 / 精度）
- DataLoader 优化（num_workers / pin_memory）
- PyTorch Profiler 瓶颈定位与时间线对比
- 实验报告
