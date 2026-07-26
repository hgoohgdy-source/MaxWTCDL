"""快速训练测试：验证默认配置的速度和数值。不保存模型，仅终端输出。"""
import sys, os, torch, random, time, numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from model.policy import WTCDLSchedulerNet
from model.agent import PPOAgent


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_wtcdl_data(ratio, scale, subset='train'):
    dir_path = os.path.join('data', 'wtcdl', f'ratio_{ratio}', scale, subset)
    files = sorted(f for f in os.listdir(dir_path) if f.endswith('.pt'))
    data_list = []
    for fname in files:
        data = torch.load(os.path.join(dir_path, fname), weights_only=False)
        data['_ratio'] = ratio
        data['_scale'] = scale
        data['_file'] = fname
        data_list.append(data)
    return data_list


def main():
    ratio = '1_5'
    scale = 'm10_n50'
    test_epochs = 5

    set_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    train_set = load_wtcdl_data(ratio, scale, 'train')
    val_set = load_wtcdl_data(ratio, scale, 'test')
    print(f"训练集: {len(train_set)} | 验证集: {len(val_set)}")

    # 默认配置（与 train.py 默认值一致）
    pop_size = 4
    batch_size = 4
    max_steps = 12
    post_optimize = False
    post_optimize_2 = False

    policy_net = WTCDLSchedulerNet(
        d_in=5, hidden_dim=128, num_gnn_layers=3, dropout=0.0,
        num_destroy_ops=4, num_repair_ops=2, heads=4,
    ).to(device)

    agent = PPOAgent(
        policy_net, lr=3e-4, weight_decay=1e-5, clip_grad_norm=0.5,
        device=device, gamma=0.99, gae_lambda=0.95, clip_epsilon=0.2,
        critic_loss_coef=0.5, entropy_coef=0.01,
        batch_size=batch_size, ppo_epochs=2, pop_size=pop_size,
        max_steps=max_steps, T_alpha=0.95, T_min=0.01,
        env_debug=False, post_optimize=post_optimize,
        post_optimize_2=post_optimize_2,
    )

    print(f"\n{'='*60}")
    print(f"快速训练测试 | {test_epochs} epochs")
    print(f"max_steps={max_steps} | post_optimize={post_optimize} | post_optimize_2={post_optimize_2}")
    print(f"{'='*60}\n")

    for epoch in range(test_epochs):
        t0 = time.time()

        agent.policy_net.train()
        avg_loss, avg_elite_weight = agent.train_epoch(train_set)

        agent.policy_net.eval()
        with torch.no_grad():
            val_weight, val_coverage = agent.evaluate(val_set)

        elapsed = time.time() - t0
        print(f'Ep {epoch+1:2d}/{test_epochs} | '
              f'Loss: {avg_loss:.4f} | '
              f'Train W: {avg_elite_weight:.1f} | '
              f'Val W: {val_weight:.1f} ({val_coverage*100:.1f}%) | '
              f'{elapsed:.1f}s', flush=True)

    print(f'\n测试完成。平均 epoch 时间: 正常范围 ~160-180s（无后补）')
    print(f'若后补开启，预期 ~3700-3800s/epoch')


if __name__ == '__main__':
    main()
