"""跨规模迁移测试：m10_n50 模型 → m20_n100 数据，含双后补"""
import sys, os, torch, json
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from model.inference import InferenceEngine

scale = 'm20_n100'
ratio = '1_5'
dir_path = os.path.join('data', 'wtcdl', f'ratio_{ratio}', scale, 'test')
files = sorted(f for f in os.listdir(dir_path) if f.endswith('.pt'))[:5]

data_list = []
for f in files:
    d = torch.load(os.path.join(dir_path, f), weights_only=False)
    d['_scale'] = scale
    d['_ratio'] = ratio
    d['_file'] = f
    data_list.append(d)

engine = InferenceEngine(
    'checkpoints/m10_n50/best_model.pth',
    max_steps=12, seed=42,
    post_optimize_fraction=0.5, post_optimize_2=True)
results, summary = engine.run_batch(data_list, verbose=True)

print()
print('=' * 60)
print('Cross-scale RL Results (m10_n50 model -> m20_n100 data):')
for r in results:
    print(f'  {r["file"]}: weight={r["weight"]:.1f}, covered={r["num_covered"]}')
print(f'  Avg: {summary["avg_weight"]:.1f}, Coverage: {summary["avg_coverage"]:.1f}%')

# Save results
out = {
    'results': [{k: v for k, v in r.items() if k != 'sensor_positions'} for r in results],
    'summary': summary,
}
with open(os.path.join('data', 'wtcdl', 'cross_scale_m20_n100_rl.json'), 'w') as f:
    json.dump(out, f, ensure_ascii=False)
print(f'Saved to data/wtcdl/cross_scale_m20_n100_rl.json')
