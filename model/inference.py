"""GNN-WTCDL 推理模块 — 与训练时的 evaluate() 完全一致。

核心原则:
    使用 agent.run_episode(data, training=False) 作为唯一的推理入口，
    与 train.py 中的 evaluate() / evaluate_detailed() 完全相同。

用法:
    # 命令行
    python model/inference.py --scale m10_n50 --ratio 1_5 --subset test
    python model/inference.py --scale m10_n50 --ratio 1_5 --single inst_000

    # 编程调用
    from model.inference import InferenceEngine
    engine = InferenceEngine('checkpoints/m10_n50/best_model.pth')
    results = engine.run_batch(data_list)  # 返回 per-instance 结果列表
"""

import sys, os, json, torch

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from env.operators import _compute_coverage
from model.policy import WTCDLSchedulerNet
from model.agent import PPOAgent


class InferenceEngine:
    """GNN-WTCDL 推理引擎。

    加载 checkpoint 后，通过 agent.run_episode(data, training=False) 推理，
    与训练时 evaluate() 的推理路径完全一致。
    """

    def __init__(self, checkpoint_path, device=None, pop_size=None, max_steps=None,
                 T_alpha=None, T_min=None, seed=42, post_optimize_fraction=0.5,
                 post_optimize=True, post_optimize_2=True):
        """初始化推理引擎。

        Args:
            checkpoint_path: best_model.pth 路径
            device: 'cuda' / 'cpu'，None 时自动选择
            pop_size: 种群大小，None 时从 checkpoint 读取
            max_steps: ALNS 步数，None 时从 checkpoint 读取
            T_alpha: SA 初始温度系数，None 时用默认值
            T_min: SA 最低温度，None 时用默认值
            seed: 随机种子
            post_optimize_fraction: 后补旋转传感器比例，默认 0.5（50%）
            post_optimize: 是否启用旋转后补优化，默认 True
            post_optimize_2: 是否启用链路滑动后补优化，默认 True
        """
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = torch.device(device)

        # 加载 checkpoint
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        # 读取配置（兼容 hyperparameters 和 hyperparams）
        hp = ckpt.get('hyperparameters') or ckpt.get('hyperparams') or {}
        self.pop_size = pop_size if pop_size is not None else hp.get('pop_size', 4)
        self.max_steps = max_steps if max_steps is not None else hp.get('max_steps', 12)
        self.T_alpha = T_alpha if T_alpha is not None else hp.get('T_alpha', 0.95)
        self.T_min = T_min if T_min is not None else hp.get('T_min', 0.01)
        # 从 checkpoint 路径或超参提取 scale/ratio
        scale_from_path = None
        for part in checkpoint_path.replace('\\', '/').split('/'):
            if part.startswith('m') and '_n' in part:
                scale_from_path = part
                break

        # 尝试从同目录 training_log.json 回退读取 ratio/scale
        _log_path = os.path.join(os.path.dirname(checkpoint_path), 'training_log.json')
        _log_data = {}
        if os.path.exists(_log_path):
            with open(_log_path, 'r') as _f:
                _log_data = json.load(_f)

        self.scale = (hp.get('scale')
                      or scale_from_path
                      or (_log_data.get('scales') or ['?'])[0])
        self.ratio = (hp.get('ratio')
                      or hp.get('data_ratio')
                      or (_log_data.get('ratios') or ['?'])[0])

        # 初始化策略网络
        self.policy_net = WTCDLSchedulerNet(d_in=5, heads=4).to(self.device)

        # 兼容不同 checkpoint key
        state = ckpt.get('model_state_dict') or ckpt.get('policy_state_dict')
        if state is None:
            raise ValueError(f'Checkpoint 中未找到 model_state_dict 或 policy_state_dict')
        self.policy_net.load_state_dict(state)
        self.policy_net.eval()

        # 初始化 Agent（仅推理，不需要 PPO 超参）
        self.agent = PPOAgent(
            self.policy_net, device=self.device,
            pop_size=self.pop_size, max_steps=self.max_steps,
            T_alpha=self.T_alpha, T_min=self.T_min,
            post_optimize=post_optimize,
            post_optimize_fraction=post_optimize_fraction,
            post_optimize_2=post_optimize_2,
        )

        # 设置种子
        import random, numpy as np
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        print(f'[Inference] loaded {checkpoint_path}')
        print(f'  scale={self.scale}, ratio={self.ratio}, pop_size={self.pop_size}, '
              f'max_steps={self.max_steps}, post_opt_frac={post_optimize_fraction}')

    def run_single(self, data_dict):
        """对单个实例推理，返回 dict。

        与训练时 evaluate_detailed() 中的 run_episode(training=False) 路径完全一致。
        """
        with torch.no_grad():
            result = self.agent.run_episode(data_dict, training=False)

        weight = result['elite_weight']
        total_weight = data_dict['target_weights'].sum().item()

        return {
            'method': 'RL',
            'ratio': data_dict.get('_ratio', '?'),
            'scale': data_dict.get('_scale', '?'),
            'file': data_dict.get('_file', '?'),
            'weight': weight,
            'num_covered': result['num_covered'],
            'total_weight': total_weight,
            'coverage_ratio': weight / max(1.0, total_weight),
            'sensor_positions': result['elite_solution'].cpu().tolist(),
        }

    def run_batch(self, data_list, verbose=True):
        """对一组实例推理，返回 per-instance 结果列表 + 汇总 dict。"""
        results = []
        total_weight_sum = 0.0
        total_elite_sum = 0.0

        for idx, data in enumerate(data_list):
            r = self.run_single(data)
            results.append(r)
            total_weight_sum += r['total_weight']
            total_elite_sum += r['weight']

            if verbose:
                print(f'  [{idx+1}/{len(data_list)}] {r["file"]}: '
                      f'weight={r["weight"]:.1f}, covered={r["num_covered"]}, '
                      f'cov={r["coverage_ratio"]:.1%}')

        summary = {
            'avg_weight': total_elite_sum / len(data_list),
            'avg_coverage': total_elite_sum / max(1.0, total_weight_sum),
            'num_instances': len(data_list),
            'scale': self.scale,
            'ratio': self.ratio,
            'pop_size': self.pop_size,
            'max_steps': self.max_steps,
        }

        if verbose:
            print(f'\n[Inference Summary] avg_weight={summary["avg_weight"]:.1f}, '
                  f'avg_coverage={summary["avg_coverage"]:.1%}, '
                  f'n={summary["num_instances"]}')

        return results, summary


# ============================================================
# CLI
# ============================================================

def main():
    import argparse
    from glob import glob as _glob

    parser = argparse.ArgumentParser(description='GNN-WTCDL Inference')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='模型路径，默认自动查找 checkpoints/<scale>/best_model.pth')
    parser.add_argument('--scale', type=str, default='m10_n50')
    parser.add_argument('--ratio', type=str, default='1_5')
    parser.add_argument('--subset', type=str, default='test')
    parser.add_argument('--single', type=str, default=None,
                        help='单个文件，如 inst_000.pt')
    parser.add_argument('--max_steps', type=int, default=None,
                        help='ALNS 步数，默认使用 checkpoint 中的值')
    parser.add_argument('--pop_size', type=int, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--post_optimize_fraction', type=float, default=0.5,
                        help='后补旋转传感器比例，默认 0.5（贡献最低的 50%%）')
    parser.add_argument('--no_post_optimize', action='store_true', default=False,
                        help='禁用旋转后补优化（默认启用）')
    parser.add_argument('--no_post_optimize_2', action='store_true', default=False,
                        help='禁用链路滑动后补优化（默认启用）')
    parser.add_argument('--output', type=str, default=None,
                        help='保存结果 JSON 路径')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args()

    # 自动查找 checkpoint
    if args.checkpoint is None:
        ckpt_dir = os.path.join('checkpoints', args.scale)
        if not os.path.isdir(ckpt_dir):
            # 尝试自动匹配
            candidates = _glob(f'checkpoints/*/best_model.pth')
            if candidates:
                ckpt_dir = os.path.dirname(candidates[0])
            else:
                raise FileNotFoundError(f'未找到 checkpoint，请用 --checkpoint 指定')
        args.checkpoint = os.path.join(ckpt_dir, 'best_model.pth')

    # 加载数据
    data_dir = os.path.join('data', 'wtcdl', f'ratio_{args.ratio}', args.scale, args.subset)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f'数据目录不存在: {data_dir}')

    if args.single:
        files = [args.single]
    else:
        files = sorted(f for f in os.listdir(data_dir) if f.endswith('.pt'))

    data_list = []
    for fname in files:
        fp = os.path.join(data_dir, fname)
        data = torch.load(fp, weights_only=False)
        data['_ratio'] = args.ratio
        data['_scale'] = args.scale
        data['_file'] = fname
        data_list.append(data)

    # 推理
    engine = InferenceEngine(
        args.checkpoint, pop_size=args.pop_size, max_steps=args.max_steps, seed=args.seed,
        post_optimize_fraction=args.post_optimize_fraction,
        post_optimize=not args.no_post_optimize,
        post_optimize_2=not args.no_post_optimize_2,
    )
    results, summary = engine.run_batch(data_list, verbose=not args.quiet)

    # 输出
    if args.output:
        with open(args.output, 'w') as f:
            json.dump({'results': results, 'summary': summary}, f, indent=2)
        print(f'Results saved to {args.output}')

    return results, summary


if __name__ == '__main__':
    main()
