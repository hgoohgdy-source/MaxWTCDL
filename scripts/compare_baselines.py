"""对比 m20_n100 跨规模 RL vs Greedy vs CP-SAT 基线"""
import json

cache = json.load(open('data/wtcdl/baseline_cache.json'))

# RL cross-scale results (from previous tests)
rl_12 = {0: 260.3, 1: 213.7, 2: 235.3, 3: 199.3, 4: 197.5,
         5: 232.2, 6: 253.7, 7: 237.5, 8: 197.9, 9: 217.1}
rl_20 = {0: 260.3, 1: 213.6, 2: 228.4, 3: 204.5, 4: 203.8,
         5: 255.6, 6: 257.8, 7: 249.3, 8: 199.8, 9: 210.9}

# Gather per-instance data from cache
g_weights = []
c_weights = []
for i in range(10):
    g = cache[f'Greedy|m20_n100|inst_{i:03d}.pt']['weight']
    c = cache[f'CP-SAT|m20_n100|inst_{i:03d}.pt']['weight']
    g_weights.append(g)
    c_weights.append(c)

rep = cache['Greedy|m20_n100|inst_000.pt']
total_w = rep['total_weight']
print(f'Total target weight: {total_w:.1f}')

print()
print('=' * 95)
print(f'{"实例":>10} {"Greedy":>10} {"CP-SAT":>10} {"RL-12步":>10} {"RL-20步":>10} {"RL12vsCPSAT":>12} {"RL20vsCPSAT":>12}')
print('-' * 95)
for i in range(10):
    g = g_weights[i]; c = c_weights[i]
    r12 = rl_12[i]; r20 = rl_20[i]
    print(f'inst_{i:03d}  {g:>10.1f} {c:>10.1f} {r12:>10.1f} {r20:>10.1f} {r12/c*100:>11.1f}% {r20/c*100:>11.1f}%')

g_avg = sum(g_weights)/10
c_avg = sum(c_weights)/10
r12_avg = sum(rl_12.values())/10
r20_avg = sum(rl_20.values())/10
print('-' * 95)
print(f'{"平均":>10} {g_avg:>10.1f} {c_avg:>10.1f} {r12_avg:>10.1f} {r20_avg:>10.1f} {r12_avg/c_avg*100:>11.1f}% {r20_avg/c_avg*100:>11.1f}%')

print()
print(f'Greedy 覆盖 {g_avg/total_w*100:.1f}% (vs CP-SAT {g_avg/c_avg*100:.1f}%)')
print(f'CP-SAT 覆盖 {c_avg/total_w*100:.1f}%')
print(f'RL-12步 覆盖 {r12_avg/total_w*100:.1f}% (vs CP-SAT {r12_avg/c_avg*100:.1f}%)')
print(f'RL-20步 覆盖 {r20_avg/total_w*100:.1f}% (vs CP-SAT {r20_avg/c_avg*100:.1f}%)')

# Also show m10_n50 comparison for reference
print()
print('=' * 80)
print(f'm10_n50 参考（同规模训练模型）:')
print('=' * 80)
gc_10 = 0; cc_10 = 0; rc_10 = 0; cnt = 0
for i in range(10):
    key_g = f'Greedy|m10_n50|inst_{i:03d}.pt'
    key_c = f'CP-SAT|m10_n50|inst_{i:03d}.pt'
    key_r = f'RL|m10_n50|inst_{i:03d}.pt'
    if key_g in cache and key_c in cache and key_r in cache:
        gc_10 += cache[key_g]['weight']
        cc_10 += cache[key_c]['weight']
        rc_10 += cache[key_r]['weight']
        cnt += 1
if cnt > 0:
    gc_10 /= cnt; cc_10 /= cnt; rc_10 /= cnt
    tw_10 = cache['Greedy|m10_n50|inst_000.pt']['total_weight']
    print(f'  Greedy:     {gc_10:.1f} ({gc_10/tw_10*100:.1f}%)')
    print(f'  CP-SAT:     {cc_10:.1f} ({cc_10/tw_10*100:.1f}%)')
    print(f'  RL (同规模): {rc_10:.1f} ({rc_10/tw_10*100:.1f}%) vs CP-SAT = {rc_10/cc_10*100:.1f}%')

print()
print('=' * 80)
print(f'跨规模迁移效率:')
print(f'  m10_n50 RL vs CP-SAT:     {rc_10/cc_10*100:.1f}% (同规模训练)')
print(f'  m20_n100 RL-12 vs CP-SAT:  {r12_avg/c_avg*100:.1f}% (跨规模迁移)')
print(f'  m20_n100 RL-20 vs CP-SAT:  {r20_avg/c_avg*100:.1f}% (跨规模迁移+步数)')
print(f'  迁移效率损失:              {(rc_10/cc_10 - r12_avg/c_avg)*100:.1f} 百分点')
