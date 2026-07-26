import sys, os, torch, random, time, numpy as np, json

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


def load_wtcdl_data(ratios, scales, subset='train'):
    """加载 WTCDL 数据集。"""
    data_list = []
    for ratio in ratios:
        for scale in scales:
            dir_path = os.path.join('data', 'wtcdl', f'ratio_{ratio}', scale, subset)
            if not os.path.isdir(dir_path):
                print(f'  SKIP: {dir_path} 目录不存在')
                continue
            files = sorted(f for f in os.listdir(dir_path) if f.endswith('.pt'))
            for fname in files:
                data = torch.load(os.path.join(dir_path, fname), weights_only=False)
                data['_ratio'] = ratio
                data['_scale'] = scale
                data['_file'] = fname
                data_list.append(data)
    return data_list


def main():
    import argparse
    parser = argparse.ArgumentParser(description='V10_GNN-WTCDL Training')
    parser.add_argument('--ratios', type=str, default='1_5',
                        help='逗号分隔的 ratio 列表')
    parser.add_argument('--scales', type=str, default='m10_n50',
                        help='逗号分隔的 scale 列表')
    parser.add_argument('--epochs', type=int, default=80)
    parser.add_argument('--pop_size', type=int, default=4)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--max_steps', type=int, default=12,
                        help='ALNS 最大迭代步数（默认 12）')
    parser.add_argument('--post_optimize', action='store_true',
                        help='启用传感器旋转后补优化（与推理侧一致）')
    parser.add_argument('--post_optimize_2', action='store_true',
                        help='启用链路滑动后补优化（与推理侧一致）')
    parser.add_argument('--save_suffix', type=str, default='',
                        help='checkpoint 目录后缀，用于区分不同训练配置')
    parser.add_argument('--device', type=str, default=None)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--env_debug', action='store_true',
                        help='启用环境奖惩函数详细日志')
    args = parser.parse_args()

    set_seed(args.seed)

    device = torch.device(args.device) if args.device else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}", flush=True)

    ratios = [r.strip() for r in args.ratios.split(',')]
    scales = [s.strip() for s in args.scales.split(',')]

    print(f'加载 WTCDL 训练数据 (ratios={ratios}, scales={scales})...')
    train_set = load_wtcdl_data(ratios, scales, subset='train')
    if not train_set:
        print('ERROR: 未找到训练数据！')
        return

    print(f'加载 WTCDL 验证数据...')
    val_set = load_wtcdl_data(ratios, scales, subset='test')
    if not val_set:
        print('ERROR: 未找到验证数据！')
        return

    print(f'训练集: {len(train_set)} 个实例')
    print(f'验证集: {len(val_set)} 个实例')

    sample = train_set[0]
    print(f'样本: m={sample["m"]}, n={sample["n"]}, r={sample["r"]}, b={sample["b"]}, B={sample["B"]}')

    # ---- 训练超参数 ----
    cfg = {
        'd_in': 5, 'hidden_dim': 128, 'num_gnn_layers': 3, 'dropout': 0.0,
        'heads': 4,
        'num_destroy_ops': 4, 'num_repair_ops': 2,
        'lr': 3e-4, 'weight_decay': 1e-5, 'clip_grad_norm': 0.5,
        'gamma': 0.99, 'gae_lambda': 0.95, 'clip_epsilon': 0.2,
        'critic_loss_coef': 0.5, 'entropy_coef': 0.01,
        'batch_size': args.batch_size, 'ppo_epochs': 2, 'pop_size': args.pop_size,
        'max_steps': args.max_steps, 'T_alpha': 0.95, 'T_min': 0.01,
        'ratio': ratios[0], 'scale': scales[0],
        'post_optimize': args.post_optimize,
        'post_optimize_2': args.post_optimize_2,
    }

    # 初始化 GNN-WTCDL 策略网络
    policy_net = WTCDLSchedulerNet(
        d_in=cfg['d_in'], hidden_dim=cfg['hidden_dim'],
        num_gnn_layers=cfg['num_gnn_layers'], dropout=cfg['dropout'],
        num_destroy_ops=cfg['num_destroy_ops'], num_repair_ops=cfg['num_repair_ops'],
        heads=cfg['heads'],
    ).to(device)

    total_params = sum(p.numel() for p in policy_net.parameters())
    print(f'策略网络参数量: {total_params:,}')

    # 初始化 agent
    agent = PPOAgent(
        policy_net, lr=cfg['lr'], weight_decay=cfg['weight_decay'],
        clip_grad_norm=cfg['clip_grad_norm'], device=device,
        gamma=cfg['gamma'], gae_lambda=cfg['gae_lambda'],
        clip_epsilon=cfg['clip_epsilon'],
        critic_loss_coef=cfg['critic_loss_coef'],
        entropy_coef=cfg['entropy_coef'],
        batch_size=cfg['batch_size'], ppo_epochs=cfg['ppo_epochs'],
        pop_size=cfg['pop_size'],
        max_steps=cfg['max_steps'],
        T_alpha=cfg['T_alpha'], T_min=cfg['T_min'],
        env_debug=args.env_debug,
        post_optimize=cfg['post_optimize'],
        post_optimize_2=cfg['post_optimize_2'],
    )

    # ---- Checkpoint 隔离 ----
    scale_tag = scales[0] if len(scales) == 1 else '_'.join(scales)
    if args.save_suffix:
        scale_tag = scale_tag + '_' + args.save_suffix
    save_dir = os.path.join('checkpoints', scale_tag)
    os.makedirs(save_dir, exist_ok=True)

    best_val_weight = 0.0
    best_inference = None
    history = {
        'arch': 'gnn-wtcdl',
        'version': 'V10_GNN-WTCDL',
        'ratios': ratios,
        'scales': scales,
        'start_time': time.strftime('%Y-%m-%d %H:%M:%S'),
        'hyperparameters': {
            'pop_size': cfg['pop_size'],
            'batch_size': cfg['batch_size'],
            'ppo_epochs': cfg['ppo_epochs'],
            'max_steps': cfg['max_steps'],
            'T_alpha': cfg['T_alpha'],
            'T_min': cfg['T_min'],
            'd_in': cfg['d_in'],
            'hidden_dim': cfg['hidden_dim'],
            'num_gnn_layers': cfg['num_gnn_layers'],
            'heads': cfg['heads'],
            'lr': cfg['lr'],
            'weight_decay': cfg['weight_decay'],
            'clip_grad_norm': cfg['clip_grad_norm'],
            'gamma': cfg['gamma'],
            'gae_lambda': cfg['gae_lambda'],
            'clip_epsilon': cfg['clip_epsilon'],
            'entropy_coef': cfg['entropy_coef'],
            'critic_loss_coef': cfg['critic_loss_coef'],
            'total_params': total_params,
            'train_size': len(train_set),
            'val_size': len(val_set),
            'ratio': cfg['ratio'],
            'scale': cfg['scale'],
            'post_optimize': cfg['post_optimize'],
            'post_optimize_2': cfg['post_optimize_2'],
        },
        'epochs_list': [],
    }

    print(f"\n{'='*60}")
    print(f'GNN-WTCDL 训练配置: pop_size={cfg["pop_size"]}, batch_size={cfg["batch_size"]}')
    print(f'GATv2Conv: heads={cfg["heads"]}, edge_dim=1')
    print(f'Checkpoint: {save_dir}/')
    print(f'{len(train_set)} 训练实例 | {len(val_set)} 验证实例 | {args.epochs} epochs')
    print(f"{'='*60}\n")

    for epoch in range(args.epochs):
        t0 = time.time()

        agent.policy_net.train()
        avg_loss, avg_elite_weight = agent.train_epoch(train_set)

        agent.policy_net.eval()
        with torch.no_grad():
            val_weight, val_coverage, per_instance = agent.evaluate_detailed(val_set)

        for pi, d in zip(per_instance, val_set):
            pi['_file'] = d.get('_file', '')
            pi['_scale'] = d.get('_scale', '')
            pi['_ratio'] = d.get('_ratio', '')
            pi['method'] = 'RL'

        elapsed = time.time() - t0

        if val_weight > best_val_weight:
            best_val_weight = val_weight
            best_inference = {
                'epoch': epoch,
                'val_weight': val_weight,
                'val_coverage': val_coverage,
                'per_instance': per_instance,
            }
            torch.save({
                'epoch': epoch,
                'arch': 'gnn-wtcdl',
                'model_type': 'gnn-wtcdl',
                'model_state_dict': policy_net.state_dict(),
                'optimizer_state_dict': agent.optimizer.state_dict(),
                'val_weight': val_weight,
                'val_coverage': val_coverage,
                'hyperparameters': history['hyperparameters'],
            }, os.path.join(save_dir, 'best_model.pth'))
            print(f'  => 最佳模型已保存到 {save_dir}/best_model.pth')

        epoch_record = {
            'epoch': epoch + 1,
            'train_loss': float(avg_loss),
            'train_elite_weight': float(avg_elite_weight),
            'val_weight': float(val_weight),
            'val_coverage': float(val_coverage),
            'time_s': round(float(elapsed), 1),
        }
        history['epochs_list'].append(epoch_record)

        print(f'Ep {epoch+1:3d}/{args.epochs} | '
              f'Loss: {avg_loss:.4f} | '
              f'Train W: {avg_elite_weight:.1f} | '
              f'Val W: {val_weight:.1f} ({val_coverage*100:.1f}%) | '
              f'Best: {best_val_weight:.1f} | '
              f'{elapsed:.1f}s', flush=True)

        torch.save({
            'epoch': epoch,
            'arch': 'gnn-wtcdl',
            'model_type': 'gnn-wtcdl',
            'model_state_dict': policy_net.state_dict(),
            'optimizer_state_dict': agent.optimizer.state_dict(),
            'val_weight': val_weight,
            'val_coverage': val_coverage,
        }, os.path.join(save_dir, 'latest_model.pth'))

        history['best_val_weight'] = float(best_val_weight)
        history['end_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
        log_path = os.path.join(save_dir, 'training_log.json')
        with open(log_path, 'w') as f:
            json.dump(history, f, indent=2)

    history['best_val_weight'] = float(best_val_weight)
    history['end_time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    log_path = os.path.join(save_dir, 'training_log.json')
    with open(log_path, 'w') as f:
        json.dump(history, f, indent=2)

    if best_inference is not None:
        inference_path = os.path.join(save_dir, 'val_inference.json')
        with open(inference_path, 'w') as f:
            json.dump(best_inference, f, indent=2)

    print(f'\n训练完成! 最佳验证权重: {best_val_weight:.1f} (epoch {best_inference["epoch"]+1 if best_inference else "?"})')
    print(f'训练日志已保存到 {log_path}')
    if best_inference:
        print(f'推理结果已保存到 {inference_path}')


if __name__ == '__main__':
    main()
