"""测试后补仅作用于已移动传感器 — m30_n300/inst_006（对比缓存旧值）。"""
import sys, os, torch, time

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from model.policy import WTCDLSchedulerNet
from model.agent import PPOAgent


def main():
    data_path = os.path.join('data', 'wtcdl', 'ratio_1_10', 'm30_n300', 'test', 'inst_006.pt')
    data = torch.load(data_path, weights_only=False)
    data['_ratio'] = '1_10'
    data['_scale'] = 'm30_n300'
    data['_file'] = 'inst_006.pt'
    total = data['target_weights'].sum().item()
    m = int(data['m'])
    print(f'm30_n300/inst_006: m={m}, n={int(data["n"])}, '
          f'r={data["r"]}, b={data["b"]}, B={data["B"]}, total_weight={total:.0f}')
    print(f'  缓存旧值（后补作用于全体传感器50%）: RL=779.6, GreedyCov=773.8')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path = os.path.join('checkpoints', 'm10_n50', 'best_model.pth')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    hp = ckpt.get('hyperparameters') or ckpt.get('hyperparams') or {}

    policy_net = WTCDLSchedulerNet(d_in=5, heads=4).to(device)
    policy_net.load_state_dict(ckpt.get('model_state_dict') or ckpt.get('policy_state_dict'))
    policy_net.eval()

    # 新逻辑：后补仅作用于已移动传感器
    agent = PPOAgent(policy_net, device=device, pop_size=4, max_steps=20,
                      post_optimize=True, post_optimize_2=True,
                      post_optimize_fraction=0.5)

    t0 = time.time()
    with torch.no_grad():
        result = agent.run_episode(data, training=False)
    elapsed = time.time() - t0

    weight = result['elite_weight']
    n_cov = result['num_covered']

    # 统计已移动传感器数
    elite_D = result['elite_solution'].cpu()
    sensor_orig = data['sensor_pos']
    moved = sum(1 for i in range(elite_D.shape[0])
                if torch.norm(elite_D[i] - sensor_orig[i]).item() >= 1e-8)

    print(f'\n新逻辑结果: weight={weight:.1f}, covered={n_cov}/{total:.0f} '
          f'(cov={weight/total*100:.1f}%), moved_sensors={moved}/{m}, 耗时={elapsed:.1f}s')
    print(f'对比缓存旧值: Δ={weight - 779.6:+.1f}')


if __name__ == '__main__':
    main()
