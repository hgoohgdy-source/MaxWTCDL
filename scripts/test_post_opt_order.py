"""测试后补算子排序方向：贡献从高→低 vs 低→高（默认）。

直接修改 operators.py 中 rotate/slide 的排序逻辑，
不修改任何持久化代码。
"""
import sys, os, math, torch, time, copy, random, numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from env.operators import (
    _compute_coverage, _enforce_constraints,
    rotate_sensor_optimize as _rotate_original,
    slide_sensor_optimize as _slide_original,
)


# ======================== 逆转版本：贡献从高到低 ========================

def rotate_sensor_optimize_desc(data, D, num_angles=36, top_fraction=0.5):
    """旋转后补 — 从私有贡献**高到低**排序（逆转默认方向）。"""
    sensor_pos = data['sensor_pos']
    target_pos = data['target_pos']
    target_weights = data['target_weights']
    r = data['r']
    m = data['m']
    n = data['n']

    def _calc_private_contrib(D_cur):
        sensor_targets = []
        for i in range(m):
            dists = torch.norm(D_cur[i].unsqueeze(0) - target_pos, dim=1)
            covered = set(j for j in range(n) if dists[j] <= r)
            sensor_targets.append(covered)
        private = []
        for i in range(m):
            others_covered = set()
            for j in range(m):
                if j != i:
                    others_covered |= sensor_targets[j]
            exclusive = sensor_targets[i] - others_covered
            contrib = sum(target_weights[t].item() for t in exclusive)
            private.append(contrib)
        return private

    private_contrib = _calc_private_contrib(D)
    num_to_rotate = max(1, int(m * top_fraction))
    # ★ 唯一改动：降序排列，选贡献最高的先处理
    sorted_indices = sorted(range(m), key=lambda i: private_contrib[i], reverse=True)
    rotate_indices = sorted_indices[:num_to_rotate]

    D_new = D.clone()

    for idx in rotate_indices:
        move_vec = D_new[idx] - sensor_pos[idx]
        move_dist = torch.norm(move_vec).item()
        if move_dist < 1e-8:
            continue

        covered = _compute_coverage(data, D_new)
        current_weight = sum(target_weights[k].item() for k in covered)

        best_pos = D_new[idx].clone()
        best_weight = current_weight

        D_trial = D_new.clone()
        angles = torch.linspace(0, 2 * math.pi, num_angles + 1)[:num_angles]
        for angle in angles:
            angle_val = angle.item()
            dx = move_dist * math.cos(angle_val)
            dy = move_dist * math.sin(angle_val)
            candidate_pos = sensor_pos[idx] + torch.tensor([dx, dy], dtype=torch.float32)
            candidate_pos[0] = max(0.0, min(1000.0, candidate_pos[0].item()))
            candidate_pos[1] = max(0.0, min(1000.0, candidate_pos[1].item()))

            D_trial[idx] = candidate_pos
            new_covered = _compute_coverage(data, D_trial)
            new_weight = sum(target_weights[k].item() for k in new_covered)

            if new_weight > best_weight:
                best_weight = new_weight
                best_pos = candidate_pos.clone()

        D_new[idx] = best_pos
        D_new = _enforce_constraints(data, D_new)

    return D_new


def slide_sensor_optimize_desc(data, D, num_steps=20, top_fraction=0.5):
    """滑动后补 — 从私有贡献**高到低**排序（逆转默认方向）。"""
    sensor_pos = data['sensor_pos']
    target_pos = data['target_pos']
    target_weights = data['target_weights']
    r = data['r']
    m = data['m']
    b = data['b']

    def _calc_private_contrib(D_cur):
        sensor_targets = []
        for i in range(m):
            dists = torch.norm(D_cur[i].unsqueeze(0) - target_pos, dim=1)
            covered = set(j for j in range(len(target_pos)) if dists[j] <= r)
            sensor_targets.append(covered)
        private = []
        for i in range(m):
            others_covered = set()
            for j in range(m):
                if j != i:
                    others_covered |= sensor_targets[j]
            exclusive = sensor_targets[i] - others_covered
            contrib = sum(target_weights[t].item() for t in exclusive)
            private.append(contrib)
        return private

    private_contrib = _calc_private_contrib(D)
    num_to_check = max(1, int(m * top_fraction))
    # ★ 唯一改动：降序排列，选贡献最高的先处理
    sorted_indices = sorted(range(m), key=lambda i: private_contrib[i], reverse=True)
    slide_indices = sorted_indices[:num_to_check]

    D_new = D.clone()

    for idx in slide_indices:
        move_vec = D_new[idx] - sensor_pos[idx]
        move_dist = torch.norm(move_vec).item()
        if move_dist < 1e-8:
            continue

        covered = _compute_coverage(data, D_new)
        current_weight = sum(target_weights[k].item() for k in covered)

        direction = move_vec / move_dist
        best_pos = D_new[idx].clone()
        best_weight = current_weight

        D_trial = D_new.clone()

        for step in range(-num_steps, num_steps + 1):
            frac = step / num_steps
            delta = frac * b
            candidate_pos = D_new[idx] + direction * delta
            candidate_pos[0] = max(0.0, min(1000.0, candidate_pos[0].item()))
            candidate_pos[1] = max(0.0, min(1000.0, candidate_pos[1].item()))

            if torch.norm(candidate_pos - sensor_pos[idx]).item() > b + 1e-6:
                continue

            D_trial[idx] = candidate_pos
            new_covered = _compute_coverage(data, D_trial)
            new_weight = sum(target_weights[k].item() for k in new_covered)

            if new_weight > best_weight:
                best_weight = new_weight
                best_pos = candidate_pos.clone()

        D_new[idx] = best_pos
        D_new = _enforce_constraints(data, D_new)

    return D_new


# ======================== 测试主程序 ========================

def main():
    from env.environment import MaxWTCDLMemeticEnv
    from model.policy import WTCDLSchedulerNet
    from model.agent import PPOAgent

    scale = 'm10_n50'
    ratio = '1_5'
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 加载数据
    data_dir = os.path.join('data', 'wtcdl', f'ratio_{ratio}', scale, 'test')
    files = sorted(f for f in os.listdir(data_dir) if f.endswith('.pt'))
    data_list = []
    for fname in files:
        data = torch.load(os.path.join(data_dir, fname), weights_only=False)
        data['_ratio'] = ratio
        data['_scale'] = scale
        data['_file'] = fname
        data_list.append(data)

    # 加载模型
    ckpt_path = os.path.join('checkpoints', scale, 'best_model.pth')
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    policy_net = WTCDLSchedulerNet(d_in=5, heads=4).to(device)
    policy_net.load_state_dict(ckpt.get('model_state_dict') or ckpt.get('policy_state_dict'))
    policy_net.eval()

    hp = ckpt.get('hyperparameters') or ckpt.get('hyperparams') or {}

    agent = PPOAgent(
        policy_net, device=device,
        pop_size=hp.get('pop_size', 4),
        max_steps=hp.get('max_steps', 12),
        post_optimize=True, post_optimize_2=True,
    )

    # ============ 基线：默认排序（低→高）============
    print('=' * 70)
    print('基线：默认排序（贡献低→高，50% 传感器）')
    print('=' * 70)

    baseline_weights = []
    for idx, data in enumerate(data_list):
        with torch.no_grad():
            result = agent.run_episode(data, training=False)
        w = result['elite_weight']
        baseline_weights.append(w)
        print(f'  [{idx+1}/{len(data_list)}] {data["_file"]}: weight={w:.1f}')
    baseline_avg = np.mean(baseline_weights)
    print(f'  均值: {baseline_avg:.1f}\n')

    # ============ 实验：逆转排序（高→低）============
    print('=' * 70)
    print('实验：逆转排序（贡献高→低，50% 传感器）')
    print('=' * 70)

    # Monkey-patch 环境的后补算子
    import env.environment as env_module
    env_module.rotate_sensor_optimize = rotate_sensor_optimize_desc
    env_module.slide_sensor_optimize = slide_sensor_optimize_desc

    # 同时 patch agent 引用的算子
    import env.operators as op_module
    _orig_rotate = op_module.rotate_sensor_optimize
    _orig_slide = op_module.slide_sensor_optimize
    op_module.rotate_sensor_optimize = rotate_sensor_optimize_desc
    op_module.slide_sensor_optimize = slide_sensor_optimize_desc

    # Re-import agent to get fresh environment references (agent imports from env)
    # Actually, environment uses `from env.operators import rotate_sensor_optimize, slide_sensor_optimize`
    # and agent creates env per-episode. So we need to patch env.environment too.
    # Wait, env.environment imports them at module level. Let's re-patch.
    env_module.rotate_sensor_optimize = rotate_sensor_optimize_desc
    env_module.slide_sensor_optimize = slide_sensor_optimize_desc

    # Force MaxWTCDLMemeticEnv to use patched versions by re-importing in environment
    # Actually, environment.py uses `from env.operators import ...`, so patching operators should work.
    # But the module-level import is cached. Let's verify by creating a fresh env.

    exp_weights = []
    for idx, data in enumerate(data_list):
        with torch.no_grad():
            result = agent.run_episode(data, training=False)
        w = result['elite_weight']
        exp_weights.append(w)
        diff = w - baseline_weights[idx]
        sym = '+' if diff > 0 else ''
        print(f'  [{idx+1}/{len(data_list)}] {data["_file"]}: weight={w:.1f} ({sym}{diff:.1f} vs 基线)')
    exp_avg = np.mean(exp_weights)
    print(f'  均值: {exp_avg:.1f} (Δ={exp_avg - baseline_avg:+.1f})\n')

    # ============ 汇总 ============
    print('=' * 70)
    print('结果汇总')
    print('=' * 70)
    print(f'{"实例":<12} {"基线(低→高)":<16} {"实验(高→低)":<16} {"差值":<10}')
    for i in range(len(data_list)):
        diff = exp_weights[i] - baseline_weights[i]
        print(f'{data_list[i]["_file"]:<12} {baseline_weights[i]:<16.1f} {exp_weights[i]:<16.1f} {diff:+.1f}')
    print(f'{"均值":<12} {baseline_avg:<16.1f} {exp_avg:<16.1f} {exp_avg - baseline_avg:+.1f}')

    # 恢复
    op_module.rotate_sensor_optimize = _orig_rotate
    op_module.slide_sensor_optimize = _orig_slide
    env_module.rotate_sensor_optimize = _orig_rotate
    env_module.slide_sensor_optimize = _orig_slide


if __name__ == '__main__':
    main()
