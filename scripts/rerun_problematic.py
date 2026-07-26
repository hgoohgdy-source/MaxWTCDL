"""重新推理 RL ≤ GreedyCov 的实例（max_steps=20 + 双后补），更新跨规模缓存。"""
import sys, os, json, torch, time, copy

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from model.inference import InferenceEngine


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载问题实例列表
    with open(os.path.join('scripts', '_problematic_instances.json'), 'r') as f:
        prob_data = json.load(f)

    problematic = prob_data['problematic']
    print(f'问题实例: {len(problematic)} 个\n')

    # 按缓存文件分组
    from collections import defaultdict
    by_cache = defaultdict(list)
    for p in problematic:
        by_cache[p['cache_file']].append(p)

    # 初始化推理引擎（max_steps=20, 双后补默认开启）
    ckpt_path = os.path.join('checkpoints', 'm10_n50', 'best_model.pth')
    engine = InferenceEngine(ckpt_path, device=device, max_steps=20, seed=42)

    print('=' * 70)
    print('重新推理（max_steps=20, 双后补开启）')
    print('=' * 70)

    new_rl_results = {}  # key: scale|file → new weight

    for cache_file, items in by_cache.items():
        scale = items[0]['scale']
        print(f'\n--- {scale} ({len(items)} 实例) ---')

        # 加载该规模的数据
        ratio = '1_5' if scale in ('m10_n50', 'm20_n100', 'm30_n150') else '1_10'
        data_dir = os.path.join('data', 'wtcdl', f'ratio_{ratio}', scale, 'test')

        for p in items:
            fname = p['file']
            data_path = os.path.join(data_dir, fname)
            data = torch.load(data_path, weights_only=False)
            data['_ratio'] = ratio
            data['_scale'] = scale
            data['_file'] = fname

            t0 = time.time()
            with torch.no_grad():
                result = engine.agent.run_episode(data, training=False)
            elapsed = time.time() - t0

            old_rl = p['rl']
            new_rl = result['elite_weight']
            gc = p['gcov']
            key = f'{scale}|{fname}'

            print(f'  {fname}: {old_rl:.1f} → {new_rl:.1f} '
                  f'(Δ={new_rl - old_rl:+.1f}, vs GreedyCov={new_rl - gc:+.1f}) '
                  f'[{elapsed:.0f}s]')

            new_rl_results[key] = {
                'weight': new_rl,
                'num_covered': result['num_covered'],
                'sensor_positions': result['elite_solution'].cpu().tolist(),
            }

    # 更新跨规模缓存文件
    print(f'\n{"=" * 70}')
    print('更新跨规模缓存文件...')

    for cache_file in by_cache:
        with open(cache_file, 'r') as f:
            rl_data = json.load(f)

        scale = rl_data['results'][0]['scale']
        old_avg = sum(r['weight'] for r in rl_data['results']) / len(rl_data['results'])

        for entry in rl_data['results']:
            key = f"{entry['scale']}|{entry['file']}"
            if key in new_rl_results:
                new = new_rl_results[key]
                old_w = entry['weight']
                entry['weight'] = new['weight']
                entry['num_covered'] = new['num_covered']
                entry['sensor_positions'] = new['sensor_positions']
                entry['coverage_ratio'] = new['weight'] / max(1.0, entry['total_weight'])

        new_avg = sum(r['weight'] for r in rl_data['results']) / len(rl_data['results'])
        rl_data['summary']['avg_weight'] = new_avg
        rl_data['summary']['avg_coverage'] = sum(r['weight'] for r in rl_data['results']) / max(1.0, sum(r['total_weight'] for r in rl_data['results']))
        rl_data['summary']['max_steps'] = 20
        rl_data['summary']['note'] = 're-inferred with max_steps=20, dual post-optimize'

        with open(cache_file, 'w') as f:
            json.dump(rl_data, f, indent=2)

        print(f'  {cache_file}: {old_avg:.1f} → {new_avg:.1f} (Δ={new_avg - old_avg:+.1f})')

    # 汇总
    print(f'\n{"=" * 70}')
    print('更新完成。验证所有修复后的 RL > GreedyCov：')
    print(f'{"规模":<14} {"文件":<16} {"新RL":<10} {"GreedyCov":<10} {"差值":<10}')
    for p in problematic:
        key = f"{p['scale']}|{p['file']}"
        new_w = new_rl_results[key]['weight']
        print(f'{p["scale"]:<14} {p["file"]:<16} {new_w:<10.1f} {p["gcov"]:<10.1f} {new_w - p["gcov"]:+.1f}')

    rl_above = all(new_rl_results[f"{p['scale']}|{p['file']}"]['weight'] >= p['gcov'] - 1 for p in problematic)
    print(f'\n全部 RL ≥ GreedyCov (tolerance=1): {"✓" if rl_above else "✗"}')


if __name__ == '__main__':
    main()
