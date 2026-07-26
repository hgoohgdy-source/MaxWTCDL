"""
可视化训练日志 — 损失曲线 + 推理侧覆盖增益对比
输出: data/wtcdl/visualization/training/training_loss.png
      data/wtcdl/visualization/training/coverage_gain.png
"""
import json, os, sys, numpy as np, matplotlib, argparse
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import font_manager
from collections import defaultdict

# ---- 学术论文级全局样式 ----
plt.rcParams.update({
    'font.size': 10,
    'axes.titlesize': 11,
    'axes.labelsize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'figure.dpi': 150,
    'savefig.dpi': 200,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.05,
    'lines.linewidth': 1.2,
    'lines.markersize': 3.5,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'grid.alpha': 0.25,
    'grid.linewidth': 0.5,
})

# 学术配色 (Tableau 10 muted)
C = {
    'blue':      '#4C72B0',
    'red':       '#C44E52',
    'green':     '#55A868',
    'purple':    '#8172B2',
    'orange':    '#DD8452',
    'gray':      '#7F7F7F',
    'dark':      '#2C3E50',
}

# 中文字体
_CN_FONTS = [f.name for f in font_manager.fontManager.ttflist
             if any(k in f.name.lower() for k in ('simhei', 'microsoft yahei',
                                                    'simsun', 'noto sans cjk'))]
if _CN_FONTS:
    plt.rcParams['font.family'] = _CN_FONTS[0]
    plt.rcParams['axes.unicode_minus'] = False

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
os.chdir(_PROJECT_ROOT)


def load_training_log(checkpoint_dir):
    """加载 training_log.json"""
    log_path = os.path.join('checkpoints', checkpoint_dir, 'training_log.json')
    if not os.path.exists(log_path):
        log_path = os.path.join('checkpoints', checkpoint_dir, 'train_log.json')
    if not os.path.exists(log_path):
        raise FileNotFoundError(f'训练日志未找到: {log_path}')
    with open(log_path, 'r') as f:
        return json.load(f)


def load_rl_cache():
    path = os.path.join('data', 'wtcdl', 'rl_inference_cache.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f'RL 推理缓存未找到: {path}')
    with open(path, 'r') as f:
        raw = json.load(f)
    if 'results' in raw:
        return raw['results']
    return raw


def load_baseline_cache():
    path = os.path.join('data', 'wtcdl', 'baseline_cache.json')
    if not os.path.exists(path):
        raise FileNotFoundError(f'baseline 缓存未找到: {path}')
    with open(path, 'r') as f:
        return json.load(f)


def _make_title(log_data, scale):
    hyper = log_data.get('hyperparameters', {})
    return (f'{log_data.get("arch", "N/A")}  |  {scale}  |  '
            f'steps={hyper.get("max_steps","?")}  pop={hyper.get("pop_size","?")}  '
            f'lr={hyper.get("lr","?")}  GNN={hyper.get("hidden_dim","?")}d\xd7{hyper.get("num_gnn_layers","?")}  '
            f'params={hyper.get("total_params","?"):,}')


def _setup_xaxis(ax, epochs):
    ax.set_xlim(epochs[0], epochs[-1])
    step = max(1, len(epochs) // 10)
    ax.set_xticks(epochs[::step])
    ax.xaxis.set_major_formatter(ticker.FormatStrFormatter('%d'))


def plot_loss_curve(log_data, scale, out_dir):
    """图1: 训练损失曲线（独立图）"""
    epochs_list = log_data['epochs_list']
    epochs = np.array([e['epoch'] for e in epochs_list])
    train_loss = np.array([e['train_loss'] for e in epochs_list])

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(epochs, train_loss, color=C['red'], marker='o', label='Training Loss')
    ax.fill_between(epochs, train_loss, alpha=0.06, color=C['red'])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Training Loss')
    ax.grid(True, axis='y')
    ax.legend(loc='upper right', frameon=True, fancybox=False,
              edgecolor='#cccccc', framealpha=0.8)
    ax.set_title(_make_title(log_data, scale), fontsize=9, fontweight='normal',
                 color='#555555', pad=8)
    _setup_xaxis(ax, epochs)

    out_path = os.path.join(out_dir, 'training_loss.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f'[损失曲线] -> {out_path}')
    plt.close(fig)


def plot_val_metrics(log_data, scale, out_dir):
    """图2: 验证指标（独立图，纵轴不从 0 开始以展示波动）"""
    epochs_list = log_data['epochs_list']
    epochs = np.array([e['epoch'] for e in epochs_list])
    val_weight = np.array([e['val_weight'] for e in epochs_list])
    val_coverage = np.array([e['val_coverage'] * 100 for e in epochs_list])

    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.plot(epochs, val_weight, color=C['blue'], marker='s', label='Val. Covered Weight')
    ax.fill_between(epochs, val_weight, alpha=0.05, color=C['blue'])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Covered Weight')
    ax.grid(True, axis='y')

    # 纵轴不从 0 开始：留 5% margin 放大波动
    w_min, w_max = val_weight.min(), val_weight.max()
    w_margin = (w_max - w_min) * 0.15
    ax.set_ylim(w_min - w_margin, w_max + w_margin)

    # 右轴: 覆盖率
    ax2 = ax.twinx()
    ax2.plot(epochs, val_coverage, color=C['green'], marker='D', linestyle='--',
             markersize=3, alpha=0.85, label='Val. Coverage (%)')
    ax2.set_ylabel('Coverage (%)', color=C['green'])
    ax2.tick_params(axis='y', colors=C['green'])
    ax2.spines['right'].set_visible(True)
    ax2.spines['right'].set_color(C['green'])
    ax2.spines['right'].set_alpha(0.6)

    # 右轴也同样不从 0 开始
    c_min, c_max = val_coverage.min(), val_coverage.max()
    c_margin = (c_max - c_min) * 0.3
    ax2.set_ylim(c_min - c_margin, c_max + c_margin)

    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc='upper right',
              frameon=True, fancybox=False, edgecolor='#cccccc', framealpha=0.8)

    ax.set_title(_make_title(log_data, scale), fontsize=9, fontweight='normal',
                 color='#555555', pad=8)
    _setup_xaxis(ax, epochs)

    out_path = os.path.join(out_dir, 'validation_metrics.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f'[验证指标] -> {out_path}')
    plt.close(fig)


def plot_coverage_gain(rl_results, baseline_cache, scale, out_dir):
    """图2: RL vs GreedyCov 覆盖增益（学术风格左右面板）"""
    rl_by_file = {}
    for r in rl_results:
        if r.get('scale') == scale:
            rl_by_file[r['file']] = r

    greedy_by_file = {}
    for key, v in baseline_cache.items():
        if f'GreedyCov|{scale}|' in key:
            greedy_by_file[v['file']] = v

    common_files = sorted(set(rl_by_file.keys()) & set(greedy_by_file.keys()))
    if not common_files:
        print(f'[覆盖增益] 警告: scale={scale} 下没有匹配的 RL 和 GreedyCov 结果')
        return

    inst_labels = [f.replace('.pt', '').replace('inst_', '') for f in common_files]
    rl_weights = np.array([rl_by_file[f]['weight'] for f in common_files])
    greedy_weights = np.array([greedy_by_file[f]['weight'] for f in common_files])
    gains = rl_weights - greedy_weights

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    x = np.arange(len(common_files))
    width = 0.36

    # ---- (a) Weight Comparison ----
    bars1 = ax1.bar(x - width / 2, greedy_weights, width, label='GreedyCov',
                    color=C['gray'], edgecolor='white', linewidth=0.4)
    bars2 = ax1.bar(x + width / 2, rl_weights, width, label='RL (Ours)',
                    color=C['blue'], edgecolor='white', linewidth=0.4)

    for bar, val in zip(bars2, rl_weights):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                 f'{val:.1f}', ha='center', va='bottom', fontsize=5.5, color=C['blue'])

    ax1.set_xlabel('Instance')
    ax1.set_ylabel('Covered Weight')
    ax1.set_xticks(x)
    ax1.set_xticklabels(inst_labels)
    ax1.grid(True, axis='y')
    ax1.legend(loc='lower right', frameon=True, fancybox=False,
               edgecolor='#cccccc', framealpha=0.8)

    # ---- (b) Coverage Gain Delta ----
    pos_mask = gains >= 0
    neg_mask = gains < 0
    if np.any(pos_mask):
        ax2.bar(x[pos_mask], gains[pos_mask], width * 1.2, color=C['green'],
                edgecolor='white', linewidth=0.4, label=f'RL ≥ GreedyCov ({pos_mask.sum()})')
    if np.any(neg_mask):
        ax2.bar(x[neg_mask], gains[neg_mask], width * 1.2, color=C['red'],
                edgecolor='white', linewidth=0.4, label=f'RL < GreedyCov ({neg_mask.sum()})')

    ax2.axhline(y=0, color=C['dark'], linewidth=0.6)

    for i, g in enumerate(gains):
        y_off = 0.18 if g >= 0 else -0.35
        va = 'bottom' if g >= 0 else 'top'
        ax2.text(x[i], g + y_off, f'{g:+.1f}', ha='center', va=va,
                 fontsize=5.5, color=C['dark'] if g >= 0 else C['red'])

    avg_gain = np.mean(gains)
    ax2.axhline(y=avg_gain, color=C['orange'], linewidth=0.8, linestyle='--', alpha=0.8,
                label=f'Avg = {avg_gain:+.1f}')
    ax2.set_xlabel('Instance')
    ax2.set_ylabel('Coverage Gain  (RL − GreedyCov)')
    ax2.set_xticks(x)
    ax2.set_xticklabels(inst_labels)
    ax2.grid(True, axis='y')
    ax2.legend(loc='lower right', frameon=True, fancybox=False,
               edgecolor='#cccccc', framealpha=0.8)

    # 子图标签
    for ax, label in [(ax1, '(a)'), (ax2, '(b)')]:
        ax.text(0.02, 0.94, label, transform=ax.transAxes,
                fontsize=10, fontweight='bold', va='top')

    fig.suptitle(f'Inference Coverage — {scale}', fontsize=11, fontweight='bold',
                 color='#333333', y=1.02)

    out_path = os.path.join(out_dir, 'coverage_gain.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    print(f'[覆盖增益] -> {out_path}')
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description='可视化训练日志损失和推理覆盖增益')
    parser.add_argument('--checkpoint', type=str, default='m10_n50',
                        help='checkpoint 目录名 (默认: m10_n50)')
    parser.add_argument('--scale', type=str, default='m10_n50',
                        help='数据规模 (默认: m10_n50)')
    parser.add_argument('--output', type=str, default=None,
                        help='输出目录 (默认: data/wtcdl/visualization/training/)')
    args = parser.parse_args()

    out_dir = args.output or os.path.join('data', 'wtcdl', 'visualization', 'training')
    os.makedirs(out_dir, exist_ok=True)

    # 加载训练日志（损失+验证共用）
    log_data = None
    try:
        log_data = load_training_log(args.checkpoint)
    except FileNotFoundError as e:
        print(f'[跳过] 训练日志: {e}')

    # 图1: 训练损失
    if log_data:
        plot_loss_curve(log_data, args.scale, out_dir)

    # 图2: 验证指标（独立图，纵轴放大波动）
    if log_data:
        plot_val_metrics(log_data, args.scale, out_dir)

    # 图3: 覆盖增益
    try:
        rl_results = load_rl_cache()
        baseline_cache = load_baseline_cache()
        plot_coverage_gain(rl_results, baseline_cache, args.scale, out_dir)
    except FileNotFoundError as e:
        print(f'[跳过] 覆盖增益: {e}')


if __name__ == '__main__':
    main()
