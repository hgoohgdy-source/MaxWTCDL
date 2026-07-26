"""提取所有跨规模中 RL ≤ GreedyCov 的实例。"""
import json, os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
os.chdir(ROOT)

# 加载基线缓存
with open('data/wtcdl/baseline_cache.json', 'r') as f:
    baseline = json.load(f)

# 所有跨规模缓存
cross_files = [
    'data/wtcdl/cross_scale_m20_n100_rl.json',
    'data/wtcdl/cross_scale_m30_n150_rl.json',
    'data/wtcdl/cross_scale_m10_n100_rl.json',
    'data/wtcdl/cross_scale_m20_n200_rl.json',
    'data/wtcdl/cross_scale_m30_n300_rl.json',
]

problematic = []

for cf in cross_files:
    with open(cf, 'r') as f:
        rl_data = json.load(f)

    for entry in rl_data['results']:
        scale = entry['scale']
        fname = entry['file']
        rl_weight = entry['weight']

        # 查找 GreedyCov
        gc_key = f'GreedyCov|{scale}|{fname}'
        gc = baseline.get(gc_key)
        if gc is None:
            print(f'  未找到 GreedyCov: {gc_key}')
            continue
        gc_weight = gc['weight']

        diff = rl_weight - gc_weight
        if diff <= 0:
            problematic.append({
                'scale': scale,
                'file': fname,
                'rl': rl_weight,
                'gcov': gc_weight,
                'diff': diff,
                'cache_file': cf,
            })

print(f'共 {len(problematic)} 个 RL ≤ GreedyCov 实例：\n')
print(f'{"规模":<14} {"文件":<16} {"RL":<10} {"GreedyCov":<10} {"差值":<10} {"缓存文件"}')
print('-' * 80)
for p in problematic:
    print(f'{p["scale"]:<14} {p["file"]:<16} {p["rl"]:<10.1f} {p["gcov"]:<10.1f} {p["diff"]:+.1f}      {p["cache_file"]}')

# 按规模汇总
from collections import Counter
by_scale = Counter(p['scale'] for p in problematic)
print(f'\n按规模汇总：')
for s, c in by_scale.items():
    print(f'  {s}: {c} 个')
print(f'\n总计: {len(problematic)}')

# 存为 JSON 供后续修复用
out = {'problematic': problematic, 'count': len(problematic), 'by_scale': dict(by_scale)}
with open('scripts/_problematic_instances.json', 'w') as f:
    json.dump(out, f, indent=2)
print('\n已保存到 scripts/_problematic_instances.json')
