"""
论文级可视化 — 全部历史结果用学术风格重新渲染（纯缓存，不推理）
输出: data/wtcdl/visualization/paper/

覆盖的 scale:
  m10_n50 (1_5)    m20_n100 (1_5)    m30_n150 (1_5)
  m10_n100 (1_10)  m20_n200 (1_10)   m30_n300 (1_10)

每个 scale 输出:
  ├── inst_XXX_comparison.png   # 实例级 6 面板对比
  └── summary_bar.png           # 方法间汇总柱状图
"""
import sys, os, json, torch, numpy as np, matplotlib, argparse
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib import font_manager
from collections import defaultdict

# ---- 学术论文级全局样式 (与 visualize_training.py 一致) ----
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
    'pink':      '#CC78BC',
    'brown':     '#8C564B',
    'cyan':      '#17BECF',
}

# 方法配色映射
METHOD_COLORS = {
    'Greedy':              C['gray'],
    'GreedyCov':           C['purple'],
    'CP-SAT':              C['red'],
    'CP-SAT-Subarea':      C['orange'],
    'RL':                  C['blue'],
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

# scale → (ratio, rl_cache_path) 映射
SCALE_CONFIG = {
    'm10_n50':  ('1_5',  'data/wtcdl/rl_inference_cache.json'),
    'm10_n100': ('1_10', 'data/wtcdl/cross_scale_m10_n100_rl.json'),
    'm20_n100': ('1_5',  'data/wtcdl/cross_scale_m20_n100_rl.json'),
    'm20_n200': ('1_10', 'data/wtcdl/cross_scale_m20_n200_rl.json'),
    'm30_n150': ('1_5',  'data/wtcdl/cross_scale_m30_n150_rl.json'),
    'm30_n300': ('1_10', 'data/wtcdl/cross_scale_m30_n300_rl.json'),
}


# ======================== 数据加载 ========================

def load_test_data(ratio, scale):
    """加载指定比例/规模下的所有 test 实例。"""
    dir_path = os.path.join('data', 'wtcdl', f'ratio_{ratio}', scale, 'test')
    files = sorted(f for f in os.listdir(dir_path) if f.endswith('.pt'))
    data_list = []
    for fname in files:
        data = torch.load(os.path.join(dir_path, fname), weights_only=False)
        data['_ratio'] = ratio
        data['_scale'] = scale
        data['_file'] = fname
        data_list.append(data)
    return data_list


def load_baseline_cache():
    path = os.path.join('data', 'wtcdl', 'baseline_cache.json')
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}


def load_rl_cache(path, scale):
    """加载 RL 推理缓存（兼容扁平和 results 嵌套格式）。"""
    if not os.path.exists(path):
        print(f'  [警告] RL 缓存不存在: {path}')
        return {}
    with open(path, 'r') as f:
        raw = json.load(f)

    rl_map = {}
    if 'results' in raw:
        for r in raw['results']:
            key = f"{r.get('scale', scale)}|{r['file']}"
            rl_map[key] = r
    else:
        rl_map = raw
    return rl_map


def find_result(cache, method, scale, filename):
    return cache.get(f'{method}|{scale}|{filename}')


# ======================== 辅助 ========================

def compute_covered(data, positions):
    target_pos = data['target_pos']
    r = float(data['r'])
    covered = set()
    for j in range(int(data['n'])):
        for i in range(int(data['m'])):
            if torch.norm(positions[i] - target_pos[j]).item() <= r:
                covered.add(j)
                break
    return covered


# ======================== 绘图: 实例对比 ========================

def plot_one_panel(ax, data, method_name, result, color):
    """在单个子图上绘制传感器初始→最终位置及目标覆盖状态（学术风格）。"""
    sensor_pos = data['sensor_pos'].numpy()
    target_pos = data['target_pos'].numpy()
    target_weights = data['target_weights'].numpy()
    m = int(data['m'])

    if result and result.get('sensor_positions'):
        final_pos = np.array(result['sensor_positions'])
        covered = compute_covered(data, torch.from_numpy(final_pos).float())
    else:
        final_pos = sensor_pos.copy()
        covered = set()

    covered_weight = sum(target_weights[j] for j in covered)
    total_weight = target_weights.sum()

    norm_weights = target_weights / max(target_weights.max(), 1)
    sizes = 20 + 80 * norm_weights

    # 未被覆盖的目标 — 浅灰空心
    uncovered = set(range(len(target_pos))) - covered
    if uncovered:
        ax.scatter(target_pos[list(uncovered), 0], target_pos[list(uncovered), 1],
                   s=sizes[list(uncovered)], facecolors='none',
                   edgecolors='#cccccc', linewidths=0.3, alpha=0.5, zorder=2)

    # 被覆盖的目标 — 颜色映射
    if covered:
        ax.scatter(target_pos[list(covered), 0], target_pos[list(covered), 1],
                   s=sizes[list(covered)], c=norm_weights[list(covered)],
                   cmap='RdYlGn', edgecolors='#555555', linewidths=0.3,
                   vmin=0, vmax=1, zorder=3)

    # 传感器初始位置 — 灰色方块
    ax.scatter(sensor_pos[:, 0], sensor_pos[:, 1], color=C['gray'], marker='s',
               s=70, edgecolors='white', linewidths=0.5, zorder=4, alpha=0.7)

    # 传感器最终位置 — 方法配色圆点
    ax.scatter(final_pos[:, 0], final_pos[:, 1], color=color, marker='o',
               s=70, edgecolors='white', linewidths=0.5, zorder=5)

    # 箭头：初始 → 最终
    for i in range(m):
        if np.linalg.norm(final_pos[i] - sensor_pos[i]) > 0.5:
            ax.annotate('', xy=final_pos[i], xytext=sensor_pos[i],
                        arrowprops=dict(arrowstyle='->', color=color,
                                        lw=1.0, alpha=0.5), zorder=6)

    ax.set_title(f'{method_name}\n'
                 f'Covered: {len(covered)}/{len(target_pos)}  '
                 f'Weight: {covered_weight:.1f}/{total_weight:.0f} '
                 f'({covered_weight/total_weight*100:.1f}%)',
                 fontsize=7, fontweight='normal', color='#333333')
    ax.set_aspect('equal')
    ax.set_xlabel('X', fontsize=7)
    ax.set_ylabel('Y', fontsize=7)
    ax.tick_params(labelsize=6)


def plot_initial_panel(ax, data):
    """绘制初始状态面板（学术风格）。"""
    sensor_pos = data['sensor_pos'].numpy()
    target_pos = data['target_pos'].numpy()
    target_weights = data['target_weights'].numpy()
    m = int(data['m'])
    n = int(data['n'])
    total_weight = target_weights.sum()

    norm_weights = target_weights / max(target_weights.max(), 1)
    sizes = 20 + 80 * norm_weights

    ax.scatter(target_pos[:, 0], target_pos[:, 1], s=sizes,
               c=norm_weights, cmap='RdYlGn', edgecolors='#555555',
               linewidths=0.3, vmin=0, vmax=1, zorder=2)
    ax.scatter(sensor_pos[:, 0], sensor_pos[:, 1], color=C['gray'], marker='s',
               s=70, edgecolors='white', linewidths=0.5, zorder=4, alpha=0.7)
    ax.set_title(f'Initial State\n{m} sensors, {n} targets  (total weight={total_weight:.0f})',
                 fontsize=7, fontweight='normal', color='#333333')
    ax.set_aspect('equal')
    ax.set_xlabel('X', fontsize=7)
    ax.set_ylabel('Y', fontsize=7)
    ax.tick_params(labelsize=6)


def plot_instance_comparison(data, results, scale, fname, out_dir):
    """为一个实例生成六面板对比图（学术风格）。"""
    instance_name = fname.replace('.pt', '')
    m = int(data['m'])
    n = int(data['n'])

    fig, axes = plt.subplots(3, 2, figsize=(10, 14))
    fig.suptitle(f'{scale}  /  {instance_name}  (m={m}, n={n})',
                 fontsize=10, fontweight='bold', color='#222222', y=1.01)

    # 面板 1：初始状态
    plot_initial_panel(axes[0, 0], data)

    # 面板 2-6：五种方法
    methods_info = [
        ('Greedy',                results.get('Greedy'),          METHOD_COLORS['Greedy'],         (0, 1)),
        ('GreedyCov',             results.get('GreedyCov'),       METHOD_COLORS['GreedyCov'],      (1, 0)),
        ('CP-SAT',                results.get('CP-SAT'),          METHOD_COLORS['CP-SAT'],         (1, 1)),
        ('CP-SAT Subarea (SOTA)', results.get('CP-SAT-Subarea'),  METHOD_COLORS['CP-SAT-Subarea'], (2, 0)),
        ('RL (Ours)',             results.get('RL'),              METHOD_COLORS['RL'],             (2, 1)),
    ]
    for method_label, result, color, (r_idx, c_idx) in methods_info:
        plot_one_panel(axes[r_idx, c_idx], data, method_label, result, color)

    plt.subplots_adjust(hspace=0.45, wspace=0.3, top=0.94)
    out_path = os.path.join(out_dir, f'{instance_name}_comparison.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return out_path


# ======================== 绘图: 汇总柱状图 ========================

def plot_summary_bar(all_results, scale, out_dir):
    """绘制 10 实例方法间权重对比柱状图（学术风格）。"""
    instances = sorted(set(r['instance'] for r in all_results))
    inst_labels = [inst.replace('inst_', '') for inst in instances]

    by_inst_method = defaultdict(dict)
    for r in all_results:
        by_inst_method[r['instance']][r['method']] = r['weight']

    fig, ax = plt.subplots(figsize=(12, 5))

    methods = ['Greedy', 'GreedyCov', 'CP-SAT', 'CP-SAT-Subarea', 'RL']
    x = np.arange(len(instances))
    width = 0.15

    for i, method in enumerate(methods):
        values = [by_inst_method[inst].get(method, 0) for inst in instances]
        bars = ax.bar(x + i * width, values, width, label=method,
                      color=METHOD_COLORS[method], edgecolor='white', linewidth=0.3)
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                        f'{val:.1f}', ha='center', va='bottom', fontsize=5.5,
                        color=METHOD_COLORS[method])

    ax.set_xlabel('Instance')
    ax.set_ylabel('Covered Weight')
    ax.set_title(f'{scale} — Method Comparison', fontsize=11, fontweight='bold',
                 color='#333333', pad=36)
    ax.set_xticks(x + width * 2)
    ax.set_xticklabels(inst_labels)
    ax.grid(True, axis='y')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), frameon=True,
              fancybox=False, edgecolor='#cccccc', framealpha=0.8, ncol=5, fontsize=7.5)

    out_path = os.path.join(out_dir, 'summary_bar.png')
    fig.savefig(out_path, dpi=200, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    return out_path


# ======================== 主流程 ========================

def process_scale(scale, baseline_cache, out_root):
    """处理一个 scale 的全部可视化（纯缓存，不推理）。"""
    ratio, rl_cache_path = SCALE_CONFIG[scale]
    out_dir = os.path.join(out_root, scale)
    os.makedirs(out_dir, exist_ok=True)

    print(f'\n{"="*50}')
    print(f'  {scale}  (ratio={ratio})')
    print(f'{"="*50}')

    # 加载数据
    data_list = load_test_data(ratio, scale)
    print(f'  数据: {len(data_list)} 个实例')

    # 加载 RL 缓存
    rl_cache = load_rl_cache(rl_cache_path, scale)
    print(f'  RL 缓存: {len(rl_cache)} 条')

    all_summary = []

    for idx, data in enumerate(data_list):
        fname = data['_file']
        instance_name = fname.replace('.pt', '')

        # 组装五种方法结果
        results = {}
        for method in ['Greedy', 'GreedyCov', 'CP-SAT', 'CP-SAT-Subarea']:
            r = find_result(baseline_cache, method, scale, fname)
            if r:
                results[method] = r
                all_summary.append({
                    'instance': instance_name, 'method': method, 'weight': r['weight']})

        # RL 结果
        rl_key = f"{scale}|{fname}"
        rl_raw = rl_cache.get(rl_key)
        if rl_raw:
            results['RL'] = {
                'sensor_positions': rl_raw['sensor_positions'],
                'weight': rl_raw['weight'],
                'num_covered': rl_raw['num_covered'],
            }
            all_summary.append({
                'instance': instance_name, 'method': 'RL', 'weight': rl_raw['weight']})

        # 终端摘要
        weights_str = ' | '.join(
            f"{m}={results[m]['weight']:.1f}" for m in
            ['Greedy', 'GreedyCov', 'CP-SAT', 'CP-SAT-Subarea', 'RL'] if m in results)
        print(f'  [{idx+1}/{len(data_list)}] {fname}: {weights_str}')

        # 生成对比图
        out_path = plot_instance_comparison(data, results, scale, fname, out_dir)
        if idx == 0:
            print(f'  实例图 -> {out_dir}/inst_XXX_comparison.png')

    # 汇总柱状图
    sum_path = plot_summary_bar(all_summary, scale, out_dir)
    print(f'  汇总图 -> {sum_path}')

    return len(data_list)


def main():
    parser = argparse.ArgumentParser(description='论文级可视化 — 全部 scale 重新渲染')
    parser.add_argument('--scales', type=str, nargs='+', default=None,
                        help='指定 scale (默认全部): m10_n50 m10_n100 m20_n100 ...')
    parser.add_argument('--output', type=str, default=None,
                        help='输出根目录 (默认: data/wtcdl/visualization/paper/)')
    args = parser.parse_args()

    scales = args.scales or list(SCALE_CONFIG.keys())
    out_root = args.output or os.path.join('data', 'wtcdl', 'visualization', 'paper')
    os.makedirs(out_root, exist_ok=True)

    print('论文级可视化 — 纯缓存模式（不推理）')
    print(f'输出目录: {out_root}')
    print(f'处理 scale: {", ".join(scales)}')

    # 加载 baseline 缓存（所有方法共用）
    baseline_cache = load_baseline_cache()
    print(f'\nBaseline 缓存: {len(baseline_cache)} 条')

    total = 0
    for scale in scales:
        if scale not in SCALE_CONFIG:
            print(f'\n[跳过] 未知 scale: {scale}')
            continue
        total += process_scale(scale, baseline_cache, out_root)

    print(f'\n{"="*50}')
    print(f'完成! 共处理 {total} 个实例，输出目录: {out_root}')
    for scale in scales:
        if scale in SCALE_CONFIG:
            print(f'  {out_root}/{scale}/')
    print(f'{"="*50}')


if __name__ == '__main__':
    main()
