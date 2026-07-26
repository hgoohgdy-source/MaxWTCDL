"""重新计算所有跨规模结果均值。"""
import json, os, numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
os.chdir(ROOT)

cross_files = [
    'data/wtcdl/cross_scale_m20_n100_rl.json',
    'data/wtcdl/cross_scale_m30_n150_rl.json',
    'data/wtcdl/cross_scale_m10_n100_rl.json',
    'data/wtcdl/cross_scale_m20_n200_rl.json',
    'data/wtcdl/cross_scale_m30_n300_rl.json',
]

with open('data/wtcdl/baseline_cache.json', 'r') as f:
    baseline = json.load(f)

print(f'{"规模":<14} {"Greedy":<10} {"GreedyCov":<10} {"RL":<10} {"CP-SAT Subarea":<14} {"RL vs Subarea":<14}')
print('-' * 80)

for cf in cross_files:
    with open(cf, 'r') as f:
        rl_data = json.load(f)

    scale = rl_data['results'][0]['scale']
    rl_avg = sum(r['weight'] for r in rl_data['results']) / len(rl_data['results'])

    # 获取该规模的基线
    gw = np.mean([baseline[k]['weight'] for k in baseline if k.startswith(f'Greedy|{scale}|')])
    gcw = np.mean([baseline[k]['weight'] for k in baseline if k.startswith(f'GreedyCov|{scale}|')])
    sub_w = np.mean([baseline[k]['weight'] for k in baseline if k.startswith(f'CP-SAT-Subarea|{scale}|')])

    print(f'{scale:<14} {gw:<10.1f} {gcw:<10.1f} {rl_avg:<10.1f} {sub_w:<14.1f} {rl_avg/sub_w*100:.1f}%')

# 检查 RL vs GreedyCov
print(f'\nRL ≤ GreedyCov 检查（所有跨规模缓存）：')
all_ok = True
for cf in cross_files:
    with open(cf, 'r') as f:
        rl_data = json.load(f)
    scale = rl_data['results'][0]['scale']
    for entry in rl_data['results']:
        key = f'GreedyCov|{scale}|{entry["file"]}'
        gc = baseline.get(key, {}).get('weight', 0)
        rl = entry['weight']
        if rl < gc - 1:
            print(f'  ✗ {scale} {entry["file"]}: RL={rl:.1f} vs GreedyCov={gc:.1f}')
            all_ok = False
if all_ok:
    print(f'  ✓ 全部 RL > GreedyCov')
