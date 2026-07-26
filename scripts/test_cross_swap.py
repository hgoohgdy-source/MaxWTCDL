"""测试：后补结束后，交叉轨迹传感器目标调换 — m30_n300/inst_006。

实现逻辑：
1. 运行标准推理（max_steps=20，双后补）
2. 对最终解，检测所有传感器移动轨迹（原始→最终位置）之间的交叉
3. 对交叉的传感器对，尝试调换最终位置，如果覆盖权重提升则应用
4. 贪婪迭代直至无改进

纯测试脚本，不修改架构文件。
"""
import sys, os, torch, math, time

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from model.policy import WTCDLSchedulerNet
from model.agent import PPOAgent

# 直接引用 env 中的 _compute_coverage，不复制代码
from env.operators import _compute_coverage


def _segments_intersect(a1, a2, b1, b2):
    """检测线段 a1→a2 与 b1→b2 是否相交（不包括端点接触）。

    Args:
        a1, a2, b1, b2: torch.Tensor [2] 或可转为 (x,y) 的序列

    Returns:
        bool: True 若严格相交
    """
    def _orientation(p, q, r):
        val = (q[1] - p[1]) * (r[0] - q[0]) - (q[0] - p[0]) * (r[1] - q[1])
        if abs(val) < 1e-9:
            return 0
        return 1 if val > 0 else 2

    o1 = _orientation(a1, a2, b1)
    o2 = _orientation(a1, a2, b2)
    o3 = _orientation(b1, b2, a1)
    o4 = _orientation(b1, b2, a2)

    return o1 != o2 and o3 != o4


def trajectory_cross_swap(data, D):
    """轨迹交叉目标调换：检测交叉轨迹，尝试交换传感器终点。

    贪心迭代：反复寻找交叉对并尝试交换，一旦找到改进就应用并重新开始。
    """
    sensor_pos = data['sensor_pos']
    target_pos = data['target_pos']
    target_weights = data['target_weights']
    r = data['r']
    b = data['b']
    m = D.shape[0]

    D_cur = D.clone()

    # 计算每个传感器的移动向量
    move_vecs = D_cur - sensor_pos  # [m, 2]

    iteration = 0
    max_iterations = 20

    while iteration < max_iterations:
        iteration += 1

        # 找到所有轨迹交叉的对
        crossed_pairs = []
        for i in range(m):
            vi = move_vecs[i]
            di = torch.norm(vi).item()
            if di < 1e-8:
                continue
            for j in range(i + 1, m):
                vj = move_vecs[j]
                dj = torch.norm(vj).item()
                if dj < 1e-8:
                    continue
                # 检测从 origin[i]→D[i] 与 origin[j]→D[j] 是否交叉
                if _segments_intersect(sensor_pos[i], D_cur[i],
                                        sensor_pos[j], D_cur[j]):
                    crossed_pairs.append((i, j))

        if not crossed_pairs:
            break

        # 计算当前覆盖权重
        cur_covered = _compute_coverage(data, D_cur)
        cur_weight = sum(target_weights[k].item() for k in cur_covered)

        best_pair = None
        best_weight = cur_weight

        for i, j in crossed_pairs:
            D_trial = D_cur.clone()

            # 交换终点位置
            D_trial[i], D_trial[j] = D_cur[j].clone(), D_cur[i].clone()

            # 检查单个传感器 b 约束（交换后每段移动不能超 b）
            dist_i = torch.norm(D_trial[i] - sensor_pos[i]).item()
            dist_j = torch.norm(D_trial[j] - sensor_pos[j]).item()
            if dist_i > b + 1e-6 or dist_j > b + 1e-6:
                continue

            # B 约束已隐含满足（交换不改变总距离，每段距离不变），
            # 但 b 约束需要检查每个传感器的移动距离
            # 实际上交换后 sensor i 的移动量 = ||D_j - origin_i||，可能超 b

            new_covered = _compute_coverage(data, D_trial)
            new_weight = sum(target_weights[k].item() for k in new_covered)

            if new_weight > best_weight:
                best_weight = new_weight
                best_pair = (i, j)

        if best_pair is not None and best_weight > cur_weight:
            i, j = best_pair
            old_i_pos = D_cur[i].clone()
            D_cur[i], D_cur[j] = D_cur[j].clone(), old_i_pos
            # 更新该对的移动向量
            move_vecs[i] = D_cur[i] - sensor_pos[i]
            move_vecs[j] = D_cur[j] - sensor_pos[j]
            gain = best_weight - cur_weight
            # 继续迭代
        else:
            break  # 无改进

    return D_cur, iteration


def main():
    data_path = os.path.join('data', 'wtcdl', 'ratio_1_10', 'm30_n300', 'test', 'inst_006.pt')
    data = torch.load(data_path, weights_only=False)
    data['_ratio'] = '1_10'
    data['_scale'] = 'm30_n300'
    data['_file'] = 'inst_006.pt'

    total = data['target_weights'].sum().item()
    m = int(data['m'])
    n = int(data['n'])
    print(f'm30_n300/inst_006: m={m}, n={n}, r={data["r"]}, b={data["b"]}, '
          f'B={data["B"]}, total_weight={total:.0f}')
    print(f'  缓存旧值: RL=779.6, GreedyCov=773.8')

    # Step 1: 标准推理
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_path = os.path.join('checkpoints', 'm10_n50', 'best_model.pth')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    policy_net = WTCDLSchedulerNet(d_in=5, heads=4).to(device)
    policy_net.load_state_dict(ckpt.get('model_state_dict') or ckpt.get('policy_state_dict'))
    policy_net.eval()

    agent = PPOAgent(policy_net, device=device, pop_size=4, max_steps=20,
                      post_optimize=True, post_optimize_2=True,
                      post_optimize_fraction=0.5)

    t0 = time.time()
    with torch.no_grad():
        result = agent.run_episode(data, training=False)
    t1 = time.time()
    pre_weight = result['elite_weight']
    D_final = result['elite_solution'].cpu().clone()

    # 统计交叉对数量
    sensor_pos = data['sensor_pos']
    m = D_final.shape[0]
    n_cross = 0
    cross_list = []
    for i in range(m):
        vi = D_final[i] - sensor_pos[i]
        if torch.norm(vi).item() < 1e-8:
            continue
        for j in range(i + 1, m):
            vj = D_final[j] - sensor_pos[j]
            if torch.norm(vj).item() < 1e-8:
                continue
            if _segments_intersect(sensor_pos[i], D_final[i],
                                    sensor_pos[j], D_final[j]):
                n_cross += 1
                cross_list.append((i, j))

    print(f'\n推理完成: weight={pre_weight:.1f}, 耗时={t1-t0:.1f}s')
    print(f'轨迹交叉对: {n_cross} 对 {cross_list[:10]}{"..." if len(cross_list) > 10 else ""}')

    # Step 2: 轨迹交叉调换
    t2 = time.time()
    D_swapped, n_iter = trajectory_cross_swap(data, D_final)
    t3 = time.time()

    post_covered = _compute_coverage(data, D_swapped)
    post_weight = sum(data['target_weights'][k].item() for k in post_covered)

    moved = sum(1 for i in range(m) if torch.norm(D_swapped[i] - sensor_pos[i]).item() >= 1e-8)

    print(f'\n轨迹交叉调换: iterations={n_iter}, 耗时={t3-t2:.1f}s')
    print(f'调换后: weight={post_weight:.1f}, moved={moved}/{m}')
    print(f'  Δ vs 推理前 = {post_weight - pre_weight:+.1f}')
    print(f'  Δ vs 缓存 = {post_weight - 779.6:+.1f}')


if __name__ == '__main__':
    main()
