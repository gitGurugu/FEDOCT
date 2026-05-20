## 环境要求
- 主要依赖：`torch`, `torchvision`, `flwr`, `scikit-learn`, `pillow`, `timm`, `numpy`
- 建议在已有虚拟环境（如 `conda activate flwr`）下运行（我之前用的是组里服务器 100.114.114.68 上的 flwr 环境）；若无，需安装上述依赖。

## 数据准备
- `client_datasets` 在 `client.py` 顶部定义：三个客户端各自的空间域 PNG 路径（按标签子文件夹存放：`宫颈炎/外翻/囊肿/高级别病变/宫颈癌`）。频域路径 `client_fft_datasets` 指向预先离线生成好的 FFT 图像目录（同样按标签分子文件夹）。当前训练直接读取这些已处理好的频域图，无需在线 FFT；如需调整频域处理方式，可另写脚本重新生成频域图后替换目录。
- 客户端会在加载后按 8:2 划分 train/test，再在 train 内按 8:2 划分 val。

## 运行步骤
1) 启动服务端（当前脚本无命令行参数）  
   `nohup python server.py > server.log 2>&1 &`
2) 启动三个客户端（不同分区 ID）  
   `nohup python client.py --partition-id 0 > client_0.log 2>&1 &`  
   `nohup python client.py --partition-id 1 > client_1.log 2>&1 &`  
   `nohup python client.py --partition-id 2 > client_2.log 2>&1 &`
3) 观察日志：服务端打印 α_t、样本/损失权重；客户端打印训练/验证/测试指标。

## 关键参数与调整
- `client.py`
  - 训练超参：`modellr=1e-5`，`weight_decay=1e-4`（Adam 内硬编码），`BATCH_SIZE=32`，`EPOCHS=2`。
  - 学习率调度：StepLR(`step_size=5`, `gamma=0.1`)。
  - DataLoader：`num_workers=0`，可按机器调大。
  - 数据路径：`client_datasets/client_fft_datasets`（空间/频域 PNG 目录，频域为离线生成的 FFT 图）。
  - 设备：`DEVICE_0/DEVICE_1/DEVICE` 默认为 `cuda:1`，原因是当时有两卡且避免占用 `cuda:0`，并把双分支分摊到不同卡以减轻显存；若单卡或想用 `cuda:0`，可统一改成同一 GPU。
  - 模型结构：ConvNeXt-Tiny 双分支，SCMA 注意力，MultiheadAttention 头数 4，特征维 256，输出二分类（`LABELS` 将 5 个病理标签映射为阴/阳性）。如需五分类需同步修改 `LABELS` 和分类层。
- `server.py`
  - 聚合：`alpha_max/alpha_min/consistency_rampdown` 控制 α_t 衰减；`num_rounds` 控制轮次；`min_fit_clients/min_available_clients` 控制最小客户端数。

## 注意事项
- 数据路径为硬编码示例，需根据实际服务器路径调整 `client_datasets`/`client_fft_datasets`。

