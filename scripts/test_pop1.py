"""测试 pop_size=1 vs pop_size=4 推理对比（m10_n50）。"""
import sys, os, torch, numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from model.policy import WTCDLSchedulerNet
from model.agent import PPOAgent
from env.environment import MaxWTCDLMemeticEnv


def load_data(scale, ratio, subset='test'):
    data_dir = os.path.join('data', 'wtcdl', f'ratio_{ratio}', scale, subset)
    files = sorted(f for f in os.listdir(data_dir) if f.endswith('.pt'))
    data_list = []
    for fname in files:
        data = torch.load(os.path.join(data_dir, fname), weights_only=False)
        data['_ratio'] = ratio
        data['_scale'] = scale
        data['_file'] = fname
        data_list.append(data)
    return data_list


def main():
    scale, ratio = 'm10_n50', '1_5'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    data_list = load_data(scale, ratio)

    ckpt_path = os.path.join('checkpoints', scale, 'best_model.pth')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    hp = ckpt.get('hyperparameters') or ckpt.get('hyperparams') or {}

    policy_net = WTCDLSchedulerNet(d_in=5, heads=4).to(device)
    policy_net.load_state_dict(ckpt.get('model_state_dict') or ckpt.get('policy_state_dict'))
    policy_net.eval()

    # --- Pop4: 1确定 + 3噪声（默认）---
    agent4 = PPOAgent(policy_net, device=device, pop_size=4,
                       max_steps=hp.get('max_steps', 12),
                       post_optimize=True, post_optimize_2=True)

    print('=' * 60)
    print('Pop4（1确定 + 3噪声，默认）')
    print('=' * 60)
    w4 = []
    for idx, data in enumerate(data_list):
        with torch.no_grad():
            r = agent4.run_episode(data, training=False)
        w4.append(r['elite_weight'])
        print(f'  [{idx+1}/10] {data["_file"]}: {w4[-1]:.1f}')
    print(f'  均值: {np.mean(w4):.1f}\n')

    # --- Pop1: 1确定（pop_size=1，GreedyCov 确定性初始化）---
    agent1 = PPOAgent(policy_net, device=device, pop_size=1,
                       max_steps=hp.get('max_steps', 12),
                       post_optimize=True, post_optimize_2=True)

    print('=' * 60)
    print('Pop1（仅 1×确定 GreedyCov）')
    print('=' * 60)
    w1 = []
    for idx, data in enumerate(data_list):
        with torch.no_grad():
            r = agent1.run_episode(data, training=False)
        w1.append(r['elite_weight'])
        diff = w1[-1] - w4[idx]
        print(f'  [{idx+1}/10] {data["_file"]}: {w1[-1]:.1f} ({diff:+.1f})')
    print(f'  均值: {np.mean(w1):.1f} (Δ={np.mean(w1) - np.mean(w4):+.1f})\n')

    # 汇总
    print('=' * 60)
    print('结果汇总')
    print('=' * 60)
    print(f'{"实例":<14} {"Pop4":<10} {"Pop1":<10} {"差值":<10}')
    for i in range(10):
        print(f'{data_list[i]["_file"]:<14} {w4[i]:<10.1f} {w1[i]:<10.1f} {w1[i] - w4[i]:+.1f}')
    print(f'{"均值":<14} {np.mean(w4):<10.1f} {np.mean(w1):<10.1f} {np.mean(w1) - np.mean(w4):+.1f}')


if __name__ == '__main__':
    main()
