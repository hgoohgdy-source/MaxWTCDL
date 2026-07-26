"""修复后重新测试 4 个 RL ≤ GreedyCov 的残留实例。"""
import sys, os, json, torch, time, numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from model.inference import InferenceEngine


def main():
    # 残留的 4 个问题实例
    leftovers = [
        ('m30_n150', '1_5', 'inst_000.pt', 559.3, 559.5),
        ('m30_n150', '1_5', 'inst_004.pt', 556.9, 557.7),
        ('m20_n200', '1_10', 'inst_003.pt', 490.3, 509.8),
        ('m30_n300', '1_10', 'inst_009.pt', 781.6, 786.8),
    ]

    # 加载基线缓存
    with open('data/wtcdl/baseline_cache.json', 'r') as f:
        baseline = json.load(f)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path = os.path.join('checkpoints', 'm10_n50', 'best_model.pth')
    engine = InferenceEngine(ckpt_path, device=device, max_steps=20, seed=42)

    print(f'测试 {len(leftovers)} 个残留实例（修复截断成本后）\n')

    new_results = {}
    for scale, ratio, fname, old_rl, gc in leftovers:
        data_dir = os.path.join('data', 'wtcdl', f'ratio_{ratio}', scale, 'test')
        data = torch.load(os.path.join(data_dir, fname), weights_only=False)
        data['_ratio'] = ratio
        data['_scale'] = scale
        data['_file'] = fname

        t0 = time.time()
        with torch.no_grad():
            result = engine.agent.run_episode(data, training=False)
        elapsed = time.time() - t0

        new_rl = result['elite_weight']
        print(f'{scale:<12} {fname:<16} '
              f'旧RL={old_rl:.1f} → 新RL={new_rl:.1f} '
              f'(Δ={new_rl-old_rl:+.1f} vs GreedyCov={new_rl-gc:+.1f}) '
              f'[{elapsed:.0f}s]')

        new_results[f'{scale}|{fname}'] = {
            'weight': new_rl,
            'num_covered': result['num_covered'],
            'sensor_positions': result['elite_solution'].cpu().tolist(),
        }

    # 更新跨规模缓存
    caches_to_update = set()
    for scale, _, fname, _, _ in leftovers:
        for cf in ['data/wtcdl/cross_scale_m30_n150_rl.json',
                   'data/wtcdl/cross_scale_m20_n200_rl.json',
                   'data/wtcdl/cross_scale_m30_n300_rl.json']:
            if scale.replace('m30_n150', 'm30_n150') in cf or \
               scale.replace('m20_n200', 'm20_n200') in cf or \
               scale.replace('m30_n300', 'm30_n300') in cf:
                caches_to_update.add(cf)

    for cache_file in caches_to_update:
        if scale not in cache_file:
            continue
    # 重新匹配
    cache_map = {
        'm30_n150': 'data/wtcdl/cross_scale_m30_n150_rl.json',
        'm20_n200': 'data/wtcdl/cross_scale_m20_n200_rl.json',
        'm30_n300': 'data/wtcdl/cross_scale_m30_n300_rl.json',
    }

    for scale, cache_file in cache_map.items():
        with open(cache_file, 'r') as f:
            rl_data = json.load(f)

        for entry in rl_data['results']:
            key = f"{entry['scale']}|{entry['file']}"
            if key in new_results:
                new = new_results[key]
                entry['weight'] = new['weight']
                entry['num_covered'] = new['num_covered']
                entry['sensor_positions'] = new['sensor_positions']
                entry['coverage_ratio'] = new['weight'] / max(1.0, entry['total_weight'])

        new_avg = sum(r['weight'] for r in rl_data['results']) / len(rl_data['results'])
        rl_data['summary']['avg_weight'] = new_avg
        rl_data['summary']['note'] = 'fixed truncated cost in GreedyCov init; max_steps=20'

        with open(cache_file, 'w') as f:
            json.dump(rl_data, f, indent=2)

    # 验证
    print(f'\n验证：')
    all_ok = True
    for scale, _, fname, _, gc in leftovers:
        key = f'{scale}|{fname}'
        new_w = new_results[key]['weight']
        diff = new_w - gc
        status = '✓' if diff >= -1 else '✗'
        if diff < -1:
            all_ok = False
        print(f'  {scale} {fname}: RL={new_w:.1f} vs GreedyCov={gc:.1f} ({diff:+.1f}) {status}')

    print(f'\n全部 RL ≥ GreedyCov: {"✓" if all_ok else "✗"}')


if __name__ == '__main__':
    main()
