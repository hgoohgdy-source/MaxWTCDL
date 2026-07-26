"""Compare cross-scale RL results vs GreedyCov baseline to find RL ≤ GreedyCov instances."""
import json, os

PROJECT_ROOT = r'E:\PythonProject\TestProject'

# Load baseline cache
with open(os.path.join(PROJECT_ROOT, 'data/wtcdl/baseline_cache.json')) as f:
    baseline = json.load(f)

# Load cross-scale RL results
cross_scales = {
    'm20_n100': 'cross_scale_m20_n100_rl.json',
    'm30_n150': 'cross_scale_m30_n150_rl.json',
    'm10_n100': 'cross_scale_m10_n100_rl.json',
    'm20_n200': 'cross_scale_m20_n200_rl.json',
    'm30_n300': 'cross_scale_m30_n300_rl.json',
}

for scale, fname in cross_scales.items():
    with open(os.path.join(PROJECT_ROOT, 'data/wtcdl', fname)) as f:
        rl_data = json.load(f)
    
    print(f'\n{"="*60}')
    print(f'Scale: {scale}')
    print(f'{"="*60}')
    anomalies = []
    
    for r in rl_data['results']:
        fname_inst = r['file']
        rl_w = r['weight']
        
        # Find GreedyCov from baseline (keyed as "GreedyCov|scale|file")
        key = f'GreedyCov|{scale}|{fname_inst}'
        if key in baseline:
            gcov_w = baseline[key]['weight']
        else:
            gcov_w = None
        
        if gcov_w is not None:
            diff = rl_w - gcov_w
            flag = ' *** PROBLEM ***' if diff <= 0 else ''
            print(f'  {fname_inst}: RL={rl_w:.1f}, GredyCov={gcov_w:.1f}, Diff={diff:+.1f}{flag}')
            if diff <= 0:
                anomalies.append((fname_inst, rl_w, gcov_w, diff))
        else:
            print(f'  {fname_inst}: RL={rl_w:.1f}, GredyCov=NOT FOUND')
    
    if anomalies:
        print(f'\n  [ANOMALIES] {len(anomalies)} instances RL <= GreedyCov:')
        for a in anomalies:
            print(f'    {a[0]}: RL={a[1]:.1f} vs GreedyCov={a[2]:.1f} ({a[3]:+.1f})')
    else:
        print('\n  [OK] All instances RL > GreedyCov')

print('\n\nDone.')
