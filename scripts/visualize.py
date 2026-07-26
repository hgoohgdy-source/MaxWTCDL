"""
WTCDL 完整可视化 — m10_n50 每实例三方法对比 + 汇总图

输出结构：
    data/wtcdl/visualization/m10_n50/
    ├── inst_000/
    │   └── inst_000_comparison.png    # 四面板：初始状态 + Greedy + CP-SAT + RL
    ├── inst_001/
    │   └── ...
    └── summary_bar.png                # 10 实例权重对比柱状图
"""
import sys, os, json, torch, numpy as np, matplotlib, argparse
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from collections import defaultdict

# 中文字体配置
_CN_FONTS = [f.name for f in font_manager.fontManager.ttflist
             if any(k in f.name.lower() for k in ('simhei', 'microsoft yahei',
                                                    'simsun', 'noto sans cjk'))]
if _CN_FONTS:
    plt.rcParams['font.family'] = _CN_FONTS[0]
    plt.rcParams['axes.unicode_minus'] = False

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from env.operators import _compute_coverage
from model.inference import InferenceEngine


# ======================== 数据与缓存 ========================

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


def load_cache():
    path = os.path.join('data', 'wtcdl', 'baseline_cache.json')
    if os.path.exists(path):
        with open(path, 'r') as f:
            return json.load(f)
    return {}


def find_result(cache, method, scale, filename):
    return cache.get(f'{method}|{scale}|{filename}')


# ======================== 辅助函数 ========================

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


# ======================== 绘图 ========================

def plot_one_panel(ax, data, method_name, result, color, show_covered=True):
    """在单个子图上绘制传感器初始→最终位置及目标覆盖状态。"""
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

    # 未被覆盖的目标 — 灰色空心
    uncovered = set(range(len(target_pos))) - covered
    if uncovered:
        ax.scatter(target_pos[list(uncovered), 0], target_pos[list(uncovered), 1],
                   s=sizes[list(uncovered)], c='lightgray', edgecolors='gray',
                   linewidths=0.5, alpha=0.4, zorder=2)

    # 被覆盖的目标 — 彩色实心
    if covered:
        ax.scatter(target_pos[list(covered), 0], target_pos[list(covered), 1],
                   s=sizes[list(covered)], c=norm_weights[list(covered)],
                   cmap='RdYlGn', edgecolors='black', linewidths=0.5,
                   vmin=0, vmax=1, zorder=3)

    # 传感器初始位置 — 灰色方块
    ax.scatter(sensor_pos[:, 0], sensor_pos[:, 1], c='gray', marker='s',
               s=80, edgecolors='black', linewidths=0.8, zorder=4)

    # 传感器最终位置 — 彩色圆
    ax.scatter(final_pos[:, 0], final_pos[:, 1], c=color, marker='o',
               s=80, edgecolors='black', linewidths=1.0, zorder=5)

    # 箭头：初始 → 最终
    for i in range(m):
        if np.linalg.norm(final_pos[i] - sensor_pos[i]) > 0.5:
            ax.annotate('', xy=final_pos[i], xytext=sensor_pos[i],
                        arrowprops=dict(arrowstyle='->', color=color,
                                        lw=1.5, alpha=0.7), zorder=6)

    # 传感器编号
    for i in range(m):
        ax.text(sensor_pos[i, 0] + 8, sensor_pos[i, 1] + 8, f'S{i}',
                fontsize=5, color='gray', zorder=7)

    ax.set_title(f'{method_name}\n'
                 f'Covered: {len(covered)}/{len(target_pos)} | '
                 f'Weight: {covered_weight:.1f}/{total_weight:.0f} '
                 f'({covered_weight/total_weight*100:.1f}%)',
                 fontsize=8)
    ax.set_aspect('equal')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')


def plot_initial_panel(ax, data):
    """绘制初始状态面板。"""
    sensor_pos = data['sensor_pos'].numpy()
    target_pos = data['target_pos'].numpy()
    target_weights = data['target_weights'].numpy()
    m = int(data['m'])
    n = int(data['n'])
    total_weight = target_weights.sum()

    norm_weights = target_weights / max(target_weights.max(), 1)
    sizes = 20 + 80 * norm_weights

    ax.scatter(target_pos[:, 0], target_pos[:, 1], s=sizes,
               c=norm_weights, cmap='RdYlGn', edgecolors='black',
               linewidths=0.5, vmin=0, vmax=1, zorder=2)
    ax.scatter(sensor_pos[:, 0], sensor_pos[:, 1], c='gray', marker='s',
               s=80, edgecolors='black', linewidths=0.8, zorder=4)
    for i in range(m):
        ax.text(sensor_pos[i, 0] + 8, sensor_pos[i, 1] + 8, f'S{i}',
                fontsize=5, color='gray')
    ax.set_title(f'Initial State\n'
                 f'{m} sensors, {n} targets (total weight: {total_weight:.0f})',
                 fontsize=8)
    ax.set_aspect('equal')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')


def plot_instance_comparison(data, results, scale, filename):
    """为一个实例生成六面板对比图并保存到独立文件夹。"""
    instance_name = filename.replace('.pt', '')
    out_dir = os.path.join('data', 'wtcdl', 'visualization', scale, instance_name)
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(3, 2, figsize=(14, 20))
    fig.suptitle(f'WTCDL Method Comparison — {scale} / {filename}',
                 fontsize=13, fontweight='bold')

    # 面板 1：初始状态
    plot_initial_panel(axes[0, 0], data)

    # 面板 2-6：五种方法
    methods_info = [
        ('Greedy',                results.get('Greedy'),          '#3498db', (0, 1)),
        ('GreedyCov',             results.get('GreedyCov'),       '#9b59b6', (1, 0)),
        ('CP-SAT (Candidate)',    results.get('CP-SAT'),          '#e74c3c', (1, 1)),
        ('CP-SAT Subarea (SOTA)', results.get('CP-SAT-Subarea'),  '#f39c12', (2, 0)),
        ('RL (Continuous)',       results.get('RL'),              '#2ecc71', (2, 1)),
    ]
    for method_label, result, color, (r_idx, c_idx) in methods_info:
        plot_one_panel(axes[r_idx, c_idx], data, method_label, result, color)

    plt.tight_layout()
    out_path = os.path.join(out_dir, f'{instance_name}_comparison.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'    -> {out_path}')
    plt.close(fig)


def plot_summary_bar(all_results, scale, ratio):
    """绘制 10 实例权重对比柱状图。"""
    out_dir = os.path.join('data', 'wtcdl', 'visualization', scale)
    os.makedirs(out_dir, exist_ok=True)

    instances = sorted(set(r['instance'] for r in all_results))
    inst_labels = [inst.replace('inst_', '') for inst in instances]

    by_inst_method = defaultdict(dict)
    for r in all_results:
        by_inst_method[r['instance']][r['method']] = r['weight']

    fig, ax = plt.subplots(figsize=(14, 6))

    methods = ['Greedy', 'GreedyCov', 'CP-SAT', 'CP-SAT-Subarea', 'RL']
    colors = {'Greedy': '#3498db', 'GreedyCov': '#9b59b6', 'CP-SAT': '#e74c3c',
              'CP-SAT-Subarea': '#f39c12', 'RL': '#2ecc71'}
    x = np.arange(len(instances))
    width = 0.15

    for i, method in enumerate(methods):
        values = [by_inst_method[inst].get(method, 0) for inst in instances]
        bars = ax.bar(x + i * width, values, width, label=method,
                      color=colors[method], edgecolor='black', linewidth=0.5)
        # 在柱子上方标注数值
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1,
                        f'{val:.1f}', ha='center', va='bottom', fontsize=6)

    ax.set_xlabel('Instance', fontsize=11)
    ax.set_ylabel('Covered Weight', fontsize=11)
    ax.set_title(f'WTCDL Method Comparison — {scale} / ratio={ratio}',
                 fontsize=13, fontweight='bold')
    ax.set_xticks(x + width)
    ax.set_xticklabels(inst_labels)
    ax.legend(fontsize=10)
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    out_path = os.path.join(out_dir, 'summary_bar.png')
    fig.savefig(out_path, dpi=150, bbox_inches='tight')
    print(f'\nSummary bar chart -> {out_path}')
    plt.close(fig)


# ======================== 主函数 ========================

RL_CACHE_PATH = os.path.join('data', 'wtcdl', 'rl_inference_cache.json')

def main():
    parser = argparse.ArgumentParser(description='WTCDL Visualization')
    parser.add_argument('--scale', type=str, default='m10_n50', help='Dataset scale')
    parser.add_argument('--ratio', type=str, default='1_5', help='Dataset ratio')
    parser.add_argument('--rl_cache', type=str, default=None,
                        help='RL inference cache path (default: rl_inference_cache.json)')
    parser.add_argument('--no_rl', action='store_true', help='Skip RL inference')
    args = parser.parse_args()

    ratio = args.ratio
    scale = args.scale
    rl_cache_path = args.rl_cache or os.path.join('data', 'wtcdl', 'rl_inference_cache.json')

    print('=' * 60)
    print(f'WTCDL 完整可视化 — {scale} / ratio={ratio}')
    print('=' * 60)

    # 1. 加载数据
    data_list = load_test_data(ratio, scale)
    print(f'\n加载 {len(data_list)} 个测试实例')

    # 2. 加载缓存（Greedy + CP-SAT）
    cache = load_cache()
    print(f'缓存中有 {len(cache)} 条历史结果')

    # 3. RL 推理（带缓存）
    rl_cache = {}
    if os.path.exists(rl_cache_path):
        with open(rl_cache_path, 'r') as f:
            rl_cache_raw = json.load(f)
        # 兼容两种格式: 扁平 {'scale|file': {...}} 或跨规模 {'results': [...], 'summary': {...}}
        if 'results' in rl_cache_raw:
            for r in rl_cache_raw['results']:
                key = f"{r.get('scale', scale)}|{r['file']}"
                rl_cache[key] = r
        else:
            rl_cache = rl_cache_raw
        print(f'RL 推理缓存中有 {len(rl_cache)} 条记录')

    # 构建缓存 key: scale|filename
    rl_needed = []
    rl_map = {}
    if not args.no_rl:
        for data in data_list:
            key = f"{scale}|{data['_file']}"
            if key in rl_cache:
                rl_map[data['_file']] = rl_cache[key]
            else:
                rl_needed.append(data)

        if rl_needed:
            print(f'\n--- RL 推理（{len(rl_needed)} 个未缓存实例） ---')
            engine = InferenceEngine(
                'checkpoints/m10_n50/best_model.pth',
                max_steps=20, seed=42, post_optimize_fraction=0.5,
                post_optimize_2=True)
            rl_results_list, _ = engine.run_batch(rl_needed, verbose=True)
            for r in rl_results_list:
                key = f"{scale}|{r['file']}"
                rl_cache[key] = r
                rl_map[r['file']] = r
            # 保存缓存
            with open(rl_cache_path, 'w') as f:
                json.dump(rl_cache, f, ensure_ascii=False, indent=2)
            print(f'RL 推理缓存已保存 -> {rl_cache_path}')
        else:
            print('所有实例已有 RL 缓存，跳过推理')
    else:
        print('跳过 RL 推理（--no_rl）')
        # 用 cross_scale cache 补充 RL 数据
        if rl_cache:
            # m20_n100 cross-scale cache has 'results' key
            if 'results' in rl_cache:
                for r in rl_cache['results']:
                    rl_map[r['file']] = r
            else:
                for key, v in rl_cache.items():
                    if key.startswith(scale) and isinstance(v, dict) and 'weight' in v:
                        fname = key.split('|', 1)[1] if '|' in key else key
                        rl_map[fname] = v

    # 4. 每实例可视化
    print(f'\n--- 生成 {len(data_list)} 个实例对比图 ---')
    all_summary = []  # for bar chart

    for idx, data in enumerate(data_list):
        fname = data['_file']
        instance_name = fname.replace('.pt', '')

        # 组装五种方法的结果
        greedy = find_result(cache, 'Greedy', scale, fname)
        greedycov = find_result(cache, 'GreedyCov', scale, fname)
        cpsat = find_result(cache, 'CP-SAT', scale, fname)
        cpsat_sub = find_result(cache, 'CP-SAT-Subarea', scale, fname)
        rl_raw = rl_map.get(fname)

        # 转换为统一格式
        results = {}
        for label, r in [('Greedy', greedy), ('GreedyCov', greedycov),
                         ('CP-SAT', cpsat), ('CP-SAT-Subarea', cpsat_sub)]:
            if r:
                results[label] = r
                all_summary.append({
                    'instance': instance_name, 'method': label, 'weight': r['weight']})
        if rl_raw:
            results['RL'] = {
                'sensor_positions': rl_raw['sensor_positions'],
                'weight': rl_raw['weight'],
                'num_covered': rl_raw['num_covered'],
            }
            all_summary.append({
                'instance': instance_name, 'method': 'RL', 'weight': rl_raw['weight']})

        print(f'[{idx+1}/{len(data_list)}] {fname}: '
              f'Greedy={greedy["weight"]:.1f} | '
              f'GreedyCov={greedycov["weight"]:.1f} | '
              f'CP-SAT={cpsat["weight"]:.1f} | '
              f'Subarea={cpsat_sub["weight"]:.1f} | '
              f'RL={rl_raw["weight"]:.1f}')

        plot_instance_comparison(data, results, scale, fname)

    # 5. 汇总柱状图
    print(f'\n--- 生成汇总柱状图 ---')
    plot_summary_bar(all_summary, scale, ratio)

    # 6. 打印最终汇总
    print('\n' + '=' * 60)
    print('可视化完成！输出目录：')
    out_root = os.path.join('data', 'wtcdl', 'visualization', scale)
    for i in range(10):
        print(f'  {out_root}/inst_{i:03d}/inst_{i:03d}_comparison.png')
    print(f'  {out_root}/summary_bar.png')
    print('=' * 60)


if __name__ == '__main__':
    main()
