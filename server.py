from typing import List, Tuple, Optional
from flwr.server import ServerConfig
from flwr.server.strategy import FedAvg
from flwr.common import Parameters, ndarrays_to_parameters, parameters_to_ndarrays
import torch
from flwr.common import FitRes
import numpy as np

DEVICE = torch.device('cuda:1' if torch.cuda.is_available() else 'cpu')


# 定义评估指标聚合函数
def weighted_average(metrics: List[Tuple[int, dict]]) -> dict:
    """
    根据样本数对客户端指标进行加权平均。
    """
    accuracies = [num_examples * m["accuracy"] for num_examples, m in metrics]
    precisions = [num_examples * m["precision"] for num_examples, m in metrics]
    recalls = [num_examples * m["recall"] for num_examples, m in metrics]
    f1_scores = [num_examples * m["f1_score"] for num_examples, m in metrics]
    aucs = [num_examples * m["auc"] for num_examples, m in metrics]
    losses = [num_examples * m["loss"] for num_examples, m in metrics]
    examples = [num_examples for num_examples, _ in metrics]

    aggregated_metrics = {
        "accuracy": sum(accuracies) / sum(examples),
        "precision": sum(precisions) / sum(examples),
        "recall": sum(recalls) / sum(examples),
        "f1_score": sum(f1_scores) / sum(examples),
        "auc": sum(aucs) / sum(examples),
        "loss": sum(losses) / sum(examples),
    }
    print(f"加权后的聚合指标: {aggregated_metrics}")
    return aggregated_metrics



def get_current_consistency_weight(epoch, consistency_rampdown=6, alpha_max=0.85, alpha_min=0.2):
    """
    生成随轮次单调递减的 α_t：早期以样本量为主，后期更多依赖 loss。
    """
    
    
    phase = min(epoch / consistency_rampdown, 1.0)
    # decay = np.exp(-5.0 * phase * phase)  # sigmoid 形衰减
    # consistency_weight = np.exp(-5.0 * phase * phase)  # 基于 sigmoid 函数的加速衰减
    decay = np.exp(-5.0 * phase * phase)  # sigmoid 形衰减
    return alpha_min + (alpha_max - alpha_min) * decay

# 自定义 FedAvg 策略，通过 loss 加权聚合
class WeightedLossFedAvg(FedAvg):
    def aggregate_fit(
        self,
        server_round: int,
        results: List[Tuple[object, FitRes]],  # 将 GrpcClientProxy 替换为 object
        failures: List[BaseException],
    ) -> Tuple[Optional[Parameters], dict]:
        """
        自定义 FedAvg 策略，通过综合样本数量和 loss 加权聚合客户端模型参数。
        """
        print(f"服务端轮次 {server_round}: 开始聚合参数")

        if not results:
            print("未收到任何客户端结果。")
            return None, {}

        for client_proxy, fit_res in results:
            print(f"客户端代理类型: {type(client_proxy)}，客户端返回结果: {fit_res.metrics}")

        # 打印结果结构（限制输出长度）
        for idx, (client, fit_res) in enumerate(results):
            print(f"客户端 {idx} 的结果: {str(fit_res)[:200]}")

        # 提取客户端的 num_examples 和 loss
        num_examples_list = []
        loss_list = []
        for client, fit_res in results:
            if isinstance(fit_res, FitRes):
                num_examples = fit_res.num_examples
                metrics = fit_res.metrics
                loss = metrics.get("loss", 0.0)
                num_examples_list.append(num_examples)
                loss_list.append(loss)
                print(f"客户端样本数: {num_examples}, loss: {loss:.4f}")
            else:
                print(f"跳过无效结果: {fit_res}")

        if not num_examples_list or not loss_list:
            print("错误：未收到有效的客户端样本数或 loss。")
            return None, {}

        # 计算样本数权重
        total_examples = sum(num_examples_list)
        num_weights = [n / total_examples for n in num_examples_list]  # 样本数权重

        # loss 权重使用 softmax(exp(loss))，符合论文描述
        loss_arr = np.array(loss_list, dtype=np.float64)
        loss_weights = np.exp(loss_arr - loss_arr.max())
        loss_weights = (loss_weights / loss_weights.sum()).tolist()

        # 计算递减的 α_t：早期重样本量，后期重困难客户端（loss）
        alpha_t = get_current_consistency_weight(server_round)
        print(f"服务端轮次 {server_round} 的 α_t (样本权重占比): {alpha_t:.4f}")

        # 综合权重：w_i = α_t * Nw_i + (1-α_t) * Lw_i
        combined_weights = [
            alpha_t * n_w + (1 - alpha_t) * l_w
            for n_w, l_w in zip(num_weights, loss_weights)
        ]

        print(f"样本数量权重: {num_weights}")
        print(f"loss 权重: {loss_weights}")
        print(f"综合权重: {combined_weights}")

        # 聚合模型参数
        aggregated_ndarrays = None
        for i, (_, fit_res) in enumerate(results):
            if isinstance(fit_res, FitRes):
                client_weight = combined_weights[i]
                ndarrays = parameters_to_ndarrays(fit_res.parameters)
                print(f"客户端 {i}: 加权值: {client_weight:.4f}")

                if aggregated_ndarrays is None:
                    aggregated_ndarrays = [client_weight * ndarray for ndarray in ndarrays]
                    print(f"客户端 {i}: 初始化聚合参数。")
                else:
                    for j, ndarray in enumerate(ndarrays):
                        aggregated_ndarrays[j] += client_weight * ndarray
                    print(f"客户端 {i}: 第 {j} 层参数已聚合。")

        if aggregated_ndarrays is None:
            print("错误：未能成功初始化聚合参数。")
            return None, {}

        # 将聚合后的参数转换回 Parameters
        aggregated_parameters = ndarrays_to_parameters(aggregated_ndarrays)
        print("参数聚合完成。")

        # 聚合指标（可选，根据原有策略）
        aggregated_metrics = self.evaluate_metrics_aggregation_fn(
            [(fit_res.num_examples, fit_res.metrics) for _, fit_res in results if isinstance(fit_res, FitRes)]
        )
        print(f"聚合后的指标: {aggregated_metrics}")

        return aggregated_parameters, aggregated_metrics


# 配置服务器
config = ServerConfig(num_rounds=17)

# 定义自定义策略
strategy = WeightedLossFedAvg(
    evaluate_metrics_aggregation_fn=weighted_average,
    fraction_fit=1.0,  # 使用所有可用客户端
    min_fit_clients=3,
    min_available_clients=3,
)

# 启动 Flower 服务器应用
if __name__ == "__main__":
    from flwr.server import start_server
    print("服务端启动中...")
    start_server(server_address="0.0.0.0:8080", config=config, strategy=strategy)
