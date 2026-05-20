import warnings
import timm
import os
import numpy as np
from collections import OrderedDict
from flwr.client import NumPyClient, start_client
import torch
import torch.optim as optim
import torch.nn as nn
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.amp import GradScaler, autocast
from torch.optim.lr_scheduler import StepLR  # 导入学习率调度器

import argparse
import logging
from sklearn.model_selection import train_test_split



import random
import time
import os
import torch.cuda
import torch.optim as optim
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms,datasets
import argparse
# from network import backbone_dict,Projector,Classifier

import pandas as pd
import datetime
import numpy as np

import torch.backends.cudnn as cudnn

import torch.multiprocessing as mp


warnings.filterwarnings("ignore", category=UserWarning)

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s', handlers=[logging.FileHandler("client.log"), logging.StreamHandler()])

# 添加 GPU 设备
DEVICE_0 = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
DEVICE_1 = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

DEVICE = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')
LABELS = {'宫颈炎': 0, '外翻': 0, '囊肿': 0, '高级别病变': 1, '宫颈癌': 1}
modellr = 1e-5
BATCH_SIZE = 32
EPOCHS = 2  # 每个轮次中的训练epoch数量
SAVE_ROUNDS = []  # 要保存权重的轮次




client_datasets = {
    0: '/home/dell/wjy/dataset/oct/tiff_huaxi_modified_frame/',
    1: '/home/dell/wjy/dataset/oct/tiff_wuxi_1_frame/',
    2: '/home/dell/wjy/dataset/oct/tiff_xiangya_frame/'
}
client_fft_datasets = {
    0: '/home/dell/wjy/dataset/fft/client_0',
    1: '/home/dell/wjy/dataset/fft/client_1',
    2: '/home/dell/wjy/dataset/fft/client_2'
}




class MedicalImageDataset(Dataset):
    def __init__(self, paths, labels, transform=None):
        """
        :param paths: 包含 (空间域路径, 频域路径) 的路径元组列表
        :param labels: 对应的标签列表
        :param transform: 图像变换操作
        """
        self.paths = paths  # [(space_path, fft_path), ...]
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        # 获取空间域和频域图像路径
        space_path, fft_path = self.paths[idx]
        # print(f"Loading image pair: {space_path}, {fft_path}")

        # 检查文件是否存在
        if not os.path.exists(space_path):
            print(f"Warning: Space image file not found: {space_path}")
        if not os.path.exists(fft_path):
            print(f"Warning: FFT image file not found: {fft_path}")

        try:
            # 尝试加载图像
            space_image = Image.open(space_path).convert('RGB')
            fft_image = Image.open(fft_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image pair: {space_path}, {fft_path}. Exception: {e}")
            return None, None, None

        # 获取标签
        label = self.labels[idx]

        # 应用图像变换
        if self.transform:
            space_image = self.transform(space_image)
            fft_image = self.transform(fft_image)

        return space_image, fft_image, label



def load_data(data_dir, fft_dir):
    """
    加载空间域和频域图像路径、对应标签，以及数据增强变换。
    :param data_dir: 空间域数据目录
    :param fft_dir: 频域数据目录
    :return: (file_paths, labels, transform_train, transform_test)
    """
    file_paths = []
    fft_paths = []
    labels = []

    # 输出数据集目录
    # print(f"Loading data from {data_dir} and {fft_dir}")

    for label_name, label in LABELS.items():
        class_dir = os.path.join(data_dir, label_name)
        fft_class_dir = os.path.join(fft_dir, label_name)

        # 检查文件夹是否存在
        if not os.path.exists(class_dir):
            print(f"Warning: Space domain directory for label '{label_name}' not found: {class_dir}")
            continue
        if not os.path.exists(fft_class_dir):
            print(f"Warning: FFT domain directory for label '{label_name}' not found: {fft_class_dir}")
            continue

        # print(f"Loading files for label '{label_name}'")

        for file_name in os.listdir(class_dir):
            if file_name.endswith('.png'):
                space_file_path = os.path.join(class_dir, file_name)
                fft_file_path = os.path.join(fft_class_dir, file_name)

                # 检查文件是否存在
                if not os.path.exists(space_file_path):
                    print(f"Warning: Space image file not found: {space_file_path}")
                    continue
                if not os.path.exists(fft_file_path):
                    print(f"Warning: FFT image file not found: {fft_file_path}")
                    continue

                file_paths.append(space_file_path)
                fft_paths.append(fft_file_path)
                labels.append(label)

        # print(f"Loaded {len(file_paths)} files for label '{label_name}'")

    # 输出加载的文件总数
    print(f"Total files loaded: {len(file_paths)}")

    # 数据增强变换
    transform_train = transforms.Compose([
        transforms.Resize((360, 213)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(30),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2),
        transforms.RandomGrayscale(p=0.3),
        transforms.RandomVerticalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    transform_test = transforms.Compose([
        transforms.Resize((360, 213)),
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])

    return file_paths, fft_paths, labels, transform_train, transform_test






"""create model"""

class SCMAAttentionModule(nn.Module):
    def __init__(self, feature_dim):
        super(SCMAAttentionModule, self).__init__()
        self.feature_dim = feature_dim
        # 模拟脉冲整合和发射的两个全连接层
        self.fc1 = nn.Linear(feature_dim, feature_dim)
        self.fc2 = nn.Linear(feature_dim, feature_dim)
        # 使用 sigmoid 激活函数生成注意力权重
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        """
        输入：
        - x: 特征图，形状为 (batch_size, feature_dim)
        
        返回：
        - attention_weight: 注意力权重，形状为 (batch_size, feature_dim)
        """
        # 脉冲整合阶段：通过全连接层生成初步特征
        integrated_features = self.fc1(x)
        # 脉冲发射阶段：通过另一层映射到原始维度
        spiked_features = self.fc2(integrated_features)
        # 使用 sigmoid 激活函数生成每个通道的权重
        attention_weight = self.sigmoid(spiked_features)

        # 输出注意力加权特征
        return x * attention_weight



class MixedInputConvNeXtSCMA(nn.Module):
    def __init__(self, num_classes=2):
        super(MixedInputConvNeXtSCMA, self).__init__()

        # 空间域分支
        self.space_branch = models.convnext_tiny(pretrained=True).to(DEVICE_0)
        in_features_space = self.space_branch.classifier[2].in_features
        self.space_branch.classifier[2] = nn.Linear(in_features_space, 256).to(DEVICE_0)

        # 频域分支
        self.freq_branch = models.convnext_tiny(pretrained=True).to(DEVICE_1)
        in_features_freq = self.freq_branch.classifier[2].in_features
        self.freq_branch.classifier[2] = nn.Linear(in_features_freq, 256).to(DEVICE_1)

        # 使用 SCMA 模块代替注意力模块
        self.attention = SCMAAttentionModule(256).to(DEVICE_0)

        # 融合层改为多头注意力机制
        self.multihead_attention = nn.MultiheadAttention(embed_dim=256, num_heads=4).to(DEVICE_0)

        # 分类层
        self.fc = nn.Sequential(
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, num_classes)
        ).to(DEVICE_0)

    def forward(self, x_space, x_freq):
        # 空间域分支
        x_space = x_space.to(DEVICE_0)
        space_features = self.space_branch(x_space)

        # 频域分支
        x_freq = x_freq.to(DEVICE_1)
        freq_features = self.freq_branch(x_freq)

        # 将频域特征传回 GPU 0 做融合
        freq_features = freq_features.to(DEVICE_0)

        # SCMA 模块进行通道加权
        weighted_space_features = self.attention(space_features)
        weighted_freq_features = self.attention(freq_features)

        # 多头注意力机制融合
        # MultiheadAttention 需要输入 [sequence_length, batch_size, feature_dim]
        weighted_space_features = weighted_space_features.unsqueeze(0)  # 添加序列维度
        weighted_freq_features = weighted_freq_features.unsqueeze(0)

        # 注意力机制动态融合
        fused_features, _ = self.multihead_attention(weighted_space_features, weighted_freq_features, weighted_freq_features)
        fused_features = fused_features.squeeze(0)  # 去掉序列维度

        # 分类输出
        output = self.fc(fused_features)
        return output





def train_model(model, train_loader, val_loader, criterion, optimizer, scaler, epoch, client_id, scheduler=None):
    model.train()
    running_loss = 0.0
    for inputs_space, inputs_freq, labels in train_loader:
        inputs_space, inputs_freq, labels = inputs_space.to(DEVICE), inputs_freq.to(DEVICE), labels.to(DEVICE)

        # 清空梯度
        optimizer.zero_grad()

        # 前向传播
        with torch.cuda.amp.autocast():
            outputs = model(inputs_space, inputs_freq)
            loss = criterion(outputs, labels)

        # 反向传播与优化
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        running_loss += loss.item() * inputs_space.size(0)

    # 更新学习率
    scheduler.step()

    # 输出当前的学习率
    print(f"Client {client_id}, Epoch {epoch}, LR: {scheduler.get_last_lr()[0]:.6f}, Training Loss: {running_loss / len(train_loader.dataset):.4f}")





def evaluate_model(model, loader):
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    running_loss = 0.0
    criterion = nn.CrossEntropyLoss()

    with torch.no_grad():
        for inputs_space, inputs_freq, labels in loader:
            inputs_space, inputs_freq, labels = inputs_space.to(DEVICE), inputs_freq.to(DEVICE), labels.to(DEVICE)

            outputs = model(inputs_space, inputs_freq)
            loss = criterion(outputs, labels)

            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, preds = torch.max(outputs, 1)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

            running_loss += loss.item() * inputs_space.size(0)

    avg_loss = running_loss / len(loader.dataset)
    return all_labels, all_preds, all_probs, avg_loss




def compute_metrics(labels, preds, probs, client_id, round_num, loss):
    cm = confusion_matrix(labels, preds)
    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, pos_label=1)
    recall = recall_score(labels, preds, pos_label=1)
    f1 = f1_score(labels, preds, pos_label=1)
    specificity = cm[0, 0] / (cm[0, 0] + cm[0, 1]) if (cm[0, 0] + cm[0, 1]) > 0 else 0
    npv = cm[0, 0] / (cm[0, 0] + cm[1, 0]) if (cm[0, 0] + cm[1, 0]) > 0 else 0
    auc = roc_auc_score(labels, probs)
    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "specificity": specificity,
        "npv": npv,
        "auc": auc,
        "loss": loss
    }
    print(f"Client {client_id} Round {round_num} Confusion Matrix:")
    print(cm)
    print(f"AUC: {auc:.4f}")
    return cm, metrics

def save_model_weights(round_num, model, client_id):
    if round_num in SAVE_ROUNDS:
        torch.save(model.state_dict(), f"client{client_id}_model_round_{round_num}_id{client_id}.pth")
        print(f"Model weights saved for round {round_num}")

class FlowerClient(NumPyClient):
    def __init__(self):
        super().__init__()
        self.current_round = 0
        self.fit_metrics = None

        # 加载当前客户端的数据集
        space_file_paths, fft_file_paths, labels, self.transform_train, self.transform_test = load_data(
            client_datasets[partition_id], client_fft_datasets[partition_id]
        )
        self.space_file_paths = space_file_paths
        self.fft_file_paths = fft_file_paths
        self.labels = labels

        # 划分训练、验证、测试集
        self.train_paths, self.val_paths, self.test_paths, self.train_labels, self.val_labels, self.test_labels = self._split_train_val_test()

    def _split_train_val_test(self):
        # 按路径同时划分空间域和频域数据
        train_paths, test_paths, train_labels, test_labels = train_test_split(
            list(zip(self.space_file_paths, self.fft_file_paths)), self.labels,
            test_size=0.2, stratify=self.labels, random_state=42
        )
        train_paths, val_paths, train_labels, val_labels = train_test_split(
            train_paths, train_labels, test_size=0.2, stratify=train_labels, random_state=42
        )
        return train_paths, val_paths, test_paths, train_labels, val_labels, test_labels


    def get_parameters(self, config):
        return [val.cpu().numpy() for _, val in net.state_dict().items()]

    def set_parameters(self, parameters):
        params_dict = zip(net.state_dict().keys(), parameters)
        state_dict = OrderedDict({k: torch.tensor(v) for k, v in params_dict})
        net.load_state_dict(state_dict, strict=True)

    def fit(self, parameters, config):
        print("\n》》》FIT启动《《《")
        best_val_loss = float('inf')
        # 加载全局模型参数
        self.set_parameters(parameters)

        # 损失函数、优化器
        
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(net.parameters(), lr=modellr, weight_decay=1e-4)

        # 定义 GradScaler
        scaler = GradScaler()

        # 设定学习率调度器
        scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=5, gamma=0.1)  # 每5个epoch学习率降低10%

        # 加载训练和验证数据集
        train_dataset = MedicalImageDataset(
            self.train_paths, self.train_labels, transform=self.transform_train
        )
        val_dataset = MedicalImageDataset(
            self.val_paths, self.val_labels, transform=self.transform_test
        )
        train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        # 训练过程
        for epoch in range(EPOCHS):
            # 训练模型
            train_model(net, train_loader, val_loader, criterion, optimizer, scaler, epoch, client_id=partition_id, scheduler=scheduler)

            # 在验证集上评估性能
            labels, preds, probs, val_loss = evaluate_model(net, val_loader)

            # 保存最佳模型权重
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_epoch = epoch
                torch.save(net.state_dict(), f"best_model_client_{partition_id}.pth")
                print(f"Client {partition_id}, Epoch {epoch}: Best model saved with validation loss {best_val_loss:.4f}")

        # 最终验证，返回指标
        labels, preds, probs, total_loss = evaluate_model(net, val_loader)
        cm, metrics = compute_metrics(labels, preds, probs, partition_id, self.current_round, total_loss)

        # # 保存模型权重
        # save_model_weights(self.current_round, net, partition_id)

        # 更新轮次
        self.current_round += 1
        metrics["client_id"] = partition_id

        # 返回训练后的模型参数和指标
        return self.get_parameters(config={}), len(self.train_paths), metrics



    def evaluate(self, parameters, config):
        print("\n》》》EVALUATE启动《《《")
        # 加载全局模型参数
        self.set_parameters(parameters)

        # 权重、损失函数
        
        criterion = nn.CrossEntropyLoss()

        # 加载测试集
        test_dataset = MedicalImageDataset(
            self.test_paths, self.test_labels, transform=self.transform_test
        )
        test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

        # 在测试集上评估
        labels, preds, probs, total_loss = evaluate_model(net, test_loader)
        cm, metrics = compute_metrics(labels, preds, probs, partition_id, self.current_round, total_loss)

        # 打印测试结果
        print(f"Client {partition_id} Round {self.current_round} Test Results:")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        # 更新轮次
        self.current_round += 1

        # 返回测试集损失、样本数量和评估指标
        return metrics["loss"], len(test_loader.dataset), metrics


parser = argparse.ArgumentParser(description="Flower Client")
parser.add_argument("--partition-id", choices=[0, 1, 2], default=0, type=int, help="选择当前客户端的数据集分区ID")
partition_id = parser.parse_args().partition_id

net = MixedInputConvNeXtSCMA(
    num_classes=2
).to(DEVICE)

start_client(server_address="127.0.0.1:8080", client=FlowerClient().to_client())
