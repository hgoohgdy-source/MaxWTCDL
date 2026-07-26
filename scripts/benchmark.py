"""
WTCDL 综合基准测试脚本
=======================
1. RL 模型推理（per-instance，含传感器位置）
2. Greedy 基线
3. CP-SAT 精确求解器基线
4. 结果缓存（避免重复计算）
5. 解验证防护栏
"""

import sys, os, time, json, hashlib, argparse
from collections import defaultdict
import torch
import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, _PROJECT_ROOT)
os.chdir(_PROJECT_ROOT)

from env.operators import _compute_coverage, _enforce_constraints
from model.inference import InferenceEngine
from scripts.greedy_wtcdl import greedy_wtcdl


# ======================== 数据加载 ========================

def _deep_copy_data(data):
    """深拷贝数据字典，避免不同方法间共享引用导致互相干扰。"""
    import copy
    d = {}
    for k, v in data.items():
        if isinstance(v, torch.Tensor):
            d[k] = v.clone()
        elif isinstance(v, (int, float, str)):
            d[k] = v
        else:
            d[k] = copy.deepcopy(v)
    return d


def load_test_data(ratios, scales):
    """加载所有 test 子目录中的 WTCDL 实例。"""
    data_list = []
    for ratio in ratios:
        for scale in scales:
            dir_path = os.path.join('data', 'wtcdl', f'ratio_{ratio}', scale, 'test')
            if not os.path.isdir(dir_path):
                dir_path = os.path.join('data', 'wtcdl', f'ratio_{ratio}', scale)
            if not os.path.isdir(dir_path):
                continue
            files = sorted(f for f in os.listdir(dir_path) if f.endswith('.pt'))
            for fname in files:
                data = torch.load(os.path.join(dir_path, fname), weights_only=False)
                data['_ratio'] = ratio
                data['_scale'] = scale
                data['_file'] = fname
                data_list.append(data)
    return data_list


# ======================== RL 推理 ========================

def run_rl_inference(checkpoint_path, data_list, pop_size=None, max_steps=None, device=None):
    """使用 InferenceEngine 运行 RL 推理，与训练时 evaluate() 完全一致。

    返回 per-instance 结果列表（含传感器位置）。
    """
    engine = InferenceEngine(checkpoint_path, device=device,
                                      pop_size=pop_size, max_steps=max_steps)
    results, _ = engine.run_batch(data_list, verbose=True)
    return results


# ======================== Greedy 基线 ========================

def run_greedy_baseline(data_list):
    """Greedy 基线（per-instance）。"""
    results = []
    for data in data_list:
        data = _deep_copy_data(data)  # 深拷贝避免副作用
        D, weight = greedy_wtcdl(data)
        covered = _compute_coverage(data, D)
        results.append({
            'method': 'Greedy',
            'ratio': data['_ratio'],
            'scale': data['_scale'],
            'file': data['_file'],
            'weight': weight,
            'num_covered': len(covered),
            'total_weight': data['target_weights'].sum().item(),
            'sensor_positions': D.tolist(),
        })
    return results


# ======================== 候选位置生成（CP-SAT & GreedyCov 共享） ========================

def _generate_candidates(sensor_pos, target_pos, r, b, m, n, scale=10.0):
    """
    为每个传感器生成候选位置：
    - 初始位置（cost=0）
    - 沿每个目标方向的最优位置（刚好覆盖）
    - 细化采样（按规模自适应步长）
    
    返回: [(sensor_id, move_cost_int, covered_mask, cand_pos_xy), ...]
    """
    all_candidates = []

    if m * n > 1000:
        fracs = np.arange(0.05, 1.0, 0.05)   # 大规模：5% 步长
    else:
        fracs = np.arange(0.01, 1.0, 0.01)   # 小规模：1% 步长

    for i in range(m):
        si = sensor_pos[i]
        # 候选0：留在初始位置
        covered0 = np.zeros(n, dtype=bool)
        for j in range(n):
            if np.linalg.norm(si - target_pos[j]) <= r + 1e-6:
                covered0[j] = True
        all_candidates.append((i, 0, covered0, si.copy()))

        for j in range(n):
            tj = target_pos[j]
            vec = tj - si
            dist = np.linalg.norm(vec)
            if not (dist <= b + r and dist > 1e-8):
                continue
            if dist <= r:
                cand_pos = si.copy()
                move = 0.0
            else:
                move_dist = min(b, dist - r)
                direction = vec / dist
                cand_pos = si + direction * move_dist
                move = move_dist

            covered = np.zeros(n, dtype=bool)
            for k in range(n):
                if np.linalg.norm(cand_pos - target_pos[k]) <= r + 1e-6:
                    covered[k] = True
            all_candidates.append((i, int(move * scale), covered, cand_pos.copy()))

            # 细化采样
            if dist > r + 1e-8:
                max_move = min(b, dist - r)
                direction = vec / dist
                for frac in fracs:
                    move_dist = max_move * frac
                    cand_pos = si + direction * move_dist
                    covered = np.zeros(n, dtype=bool)
                    for k in range(n):
                        if np.linalg.norm(cand_pos - target_pos[k]) <= r + 1e-6:
                            covered[k] = True
                    all_candidates.append((i, int(move_dist * scale), covered, cand_pos.copy()))

    return all_candidates


# ======================== GreedyCov：传感器中心边际增益贪心 ========================

def solve_wtcdl_greedycov(data, verbose=True):
    """
    GreedyCov (Liang et al., 2021): 传感器中心 + 边际增益贪心。
    
    标准(1-1/e)近似算法：
    1. 生成候选位置（与 CP-SAT 相同）
    2. 迭代选择边际权重增益最大的传感器-位置对
    3. 受全局预算 B 约束
    
    返回: (total_weight, num_covered, sensor_positions)
    """
    sensor_pos = data['sensor_pos'].numpy() if isinstance(data['sensor_pos'], torch.Tensor) else np.array(data['sensor_pos'])
    target_pos = data['target_pos'].numpy() if isinstance(data['target_pos'], torch.Tensor) else np.array(data['target_pos'])
    target_weights = data['target_weights'].numpy() if isinstance(data['target_weights'], torch.Tensor) else np.array(data['target_weights'])
    r = float(data['r'])
    b = float(data['b'])
    B = float(data['B'])
    m = int(data['m'])
    n = int(data['n'])
    scale = 10.0

    all_candidates = _generate_candidates(sensor_pos, target_pos, r, b, m, n, scale)

    # 按传感器分组候选
    sensor_cands = [[] for _ in range(m)]
    for c_idx, (sensor_id, move_cost_int, covered_mask, cand_pos) in enumerate(all_candidates):
        sensor_cands[sensor_id].append(c_idx)

    if verbose:
        print(f'    [GreedyCov] 生成了 {len(all_candidates)} 个候选位置（m={m}, n={n}）')

    # 用 Python int 位掩码存储覆盖关系（n <= 300，安全）
    def mask_to_int(bool_mask):
        result = 0
        for j in range(n):
            if bool_mask[j]:
                result |= (1 << j)
        return result

    def int_weight(mask_int):
        """位掩码对应的权重和"""
        w = 0.0
        for j in range(n):
            if mask_int & (1 << j):
                w += target_weights[j]
        return w

    # 初始位置掩码
    init_masks = [mask_to_int(all_candidates[sensor_cands[i][0]][2]) for i in range(m)]
    # 候选掩码
    cand_masks = [[mask_to_int(all_candidates[c_idx][2]) for c_idx in sensor_cands[i]] for i in range(m)]
    # 候选位置和代价
    cand_positions = [[all_candidates[c_idx][3] for c_idx in sensor_cands[i]] for i in range(m)]
    cand_costs = [[np.linalg.norm(all_candidates[c_idx][3] - sensor_pos[i])
                   for c_idx in sensor_cands[i]] for i in range(m)]

    # 初始化
    D = sensor_pos.copy()
    assigned_sensors = set()  # 已分配传感器
    assigned_masks = {}       # sensor_id -> 选中的候选掩码
    unassigned = set(range(m))
    remaining_budget = B

    def compute_total_mask():
        """从已分配候选 + 未分配初始位置 计算当前总覆盖"""
        total = 0
        for i in unassigned:
            total |= init_masks[i]
        for msk in assigned_masks.values():
            total |= msk
        return total

    iteration = 0
    while True:
        current_mask = compute_total_mask()
        current_weight = int_weight(current_mask)

        best_sensor = -1
        best_cand_local_idx = -1
        best_gain = 0.0
        best_new_mask = 0

        for i in list(unassigned):
            for local_idx in range(len(sensor_cands[i])):
                cost = cand_costs[i][local_idx]
                if cost > remaining_budget + 1e-6:
                    continue

                cand_mask = cand_masks[i][local_idx]

                # 计算把传感器 i 从初始位置换到候选后的总覆盖
                # 移除 i 的初始贡献，加入候选贡献
                new_mask = 0
                for j in unassigned:
                    if j != i:
                        new_mask |= init_masks[j]
                for sid, msk in assigned_masks.items():
                    new_mask |= msk
                new_mask |= cand_mask

                gain = int_weight(new_mask) - current_weight
                if gain > best_gain:
                    best_gain = gain
                    best_sensor = i
                    best_cand_local_idx = local_idx
                    best_new_mask = new_mask

        if best_gain <= 0 or best_sensor < 0:
            break

        # 移动传感器
        D[best_sensor] = cand_positions[best_sensor][best_cand_local_idx]
        cost = cand_costs[best_sensor][best_cand_local_idx]
        assigned_sensors.add(best_sensor)
        assigned_masks[best_sensor] = cand_masks[best_sensor][best_cand_local_idx]
        unassigned.discard(best_sensor)
        remaining_budget -= cost
        iteration += 1

    final_mask = compute_total_mask()
    total_weight = int_weight(final_mask)
    num_covered = bin(final_mask).count('1')

    if verbose:
        print(f'    [GreedyCov] 迭代 {iteration} 次, '
              f'覆盖权重={total_weight:.1f}, 覆盖目标={num_covered}/{n}, '
              f'剩余预算={remaining_budget:.1f}')

    return total_weight, num_covered, D


# ======================== CP-SAT 精确求解器 ========================

def solve_wtcdl_cpsat(data, time_limit=30):
    """
    使用 OR-Tools CP-SAT 求解 WTCDL。

    方法：候选位置枚举 + 集合覆盖。
    对每个传感器生成候选位置（初始位置 + 各目标方向上的 b 约束最优位置），
    然后 CP-SAT 选择每个传感器的位置以最大化覆盖权重。

    注：候选位置是离散采样，因此给出的是近似最优解。
    """
    from ortools.sat.python import cp_model

    sensor_pos = data['sensor_pos'].numpy() if isinstance(data['sensor_pos'], torch.Tensor) else np.array(data['sensor_pos'])
    target_pos = data['target_pos'].numpy() if isinstance(data['target_pos'], torch.Tensor) else np.array(data['target_pos'])
    target_weights = data['target_weights'].numpy() if isinstance(data['target_weights'], torch.Tensor) else np.array(data['target_weights'])
    r = float(data['r'])
    b = float(data['b'])
    B = float(data['B'])
    m = int(data['m'])
    n = int(data['n'])

    # 离散化精度（0.1）
    SCALE = 10.0

    # ---------- 步骤1：为每个传感器生成候选位置 ----------
    all_candidates = _generate_candidates(sensor_pos, target_pos, r, b, m, n, SCALE)

    print(f'    [CP-SAT] 生成了 {len(all_candidates)} 个候选位置（m={m}, n={n}）')

    # ---------- 步骤2：构建 CP-SAT 模型 ----------
    model = cp_model.CpModel()

    # 变量：select[c] = 1 表示选择候选 c
    selects = []
    for _ in all_candidates:
        selects.append(model.NewBoolVar(''))

    # 约束1：每个传感器最多选择1个候选位置
    sensor_candidates = defaultdict(list)
    for c_idx, (sensor_id, move_cost, covered_mask, _cand_pos) in enumerate(all_candidates):
        sensor_candidates[sensor_id].append(c_idx)

    for sensor_id in range(m):
        model.Add(sum(selects[c] for c in sensor_candidates[sensor_id]) <= 1)

    # 约束2：总移动预算 ≤ B
    total_move = sum(selects[c] * all_candidates[c][1] for c in range(len(all_candidates)))
    model.Add(total_move <= int(B * SCALE))

    # 约束3 和 目标函数：目标覆盖
    z_vars = []
    for j in range(n):
        z = model.NewBoolVar(f'z_{j}')
        covering_candidates = [c for c, (_, _, cov, _) in enumerate(all_candidates) if cov[j]]
        if covering_candidates:
            model.Add(z <= sum(selects[c] for c in covering_candidates))
        z_vars.append(z)

    # 目标函数：最大化覆盖权重
    objective_terms = []
    for j in range(n):
        w = int(target_weights[j])
        objective_terms.append(z_vars[j] * w)
    model.Maximize(sum(objective_terms))

    # ---------- 步骤3：求解 ----------
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.log_search_progress = False
    solver.parameters.num_workers = 4

    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        # 解码解：直接使用候选位置的真实坐标
        D = sensor_pos.copy()
        for c_idx in range(len(all_candidates)):
            if solver.Value(selects[c_idx]) == 1:
                sensor_id, move_cost, covered_mask, cand_pos = all_candidates[c_idx]
                D[sensor_id] = cand_pos

        # 施加约束
        data_tensor = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
                       for k, v in data.items()
                       if k not in ('_ratio', '_scale', '_file')}
        for k in data_tensor:
            if isinstance(data_tensor[k], np.ndarray):
                data_tensor[k] = torch.from_numpy(data_tensor[k])
        data_tensor['r'] = float(r)
        data_tensor['b'] = float(b)
        data_tensor['B'] = float(B)

        D_tensor = torch.from_numpy(D).float()
        D_tensor = _enforce_constraints(data_tensor, D_tensor)
        covered = _compute_coverage(data_tensor, D_tensor)
        weight = sum(data['target_weights'][k].item() for k in covered)

        return {
            'status': 'OPTIMAL' if status == cp_model.OPTIMAL else 'FEASIBLE',
            'weight': weight,
            'num_covered': len(covered),
            'sensor_positions': D_tensor.tolist(),
            'solve_time': solver.WallTime(),
        }
    else:
        return {
            'status': 'INFEASIBLE',
            'weight': 0.0,
            'num_covered': 0,
            'sensor_positions': None,
            'solve_time': solver.WallTime(),
        }


# ======================== CP-SAT Subarea（Liang et al. 标准方法） ========================

def _circle_intersections(c1, c2, r):
    """计算两个半径为 r 的圆的所有交点。"""
    import numpy as np
    d_vec = c2 - c1
    d = np.linalg.norm(d_vec)
    if d < 1e-9 or d > 2 * r + 1e-6 or d < 1e-9:
        return []
    if d > 2 * r - 1e-6:
        # 单交点
        mid = c1 + r * d_vec / d
        return [mid]
    # 双交点
    a = (r * r - r * r + d * d) / (2 * d)  # = d/2 since r1=r2=r
    h_sq = r * r - a * a
    if h_sq < 0:
        h_sq = 0.0
    h = np.sqrt(h_sq)
    mid = c1 + a * d_vec / d
    perp = np.array([-d_vec[1], d_vec[0]]) * h / d
    return [mid + perp, mid - perp]


def solve_wtcdl_cpsat_subarea(data, time_limit=30):
    """
    CP-SAT 子区域离散化（Liang et al., 2021, Sensors 标准方法）。

    与候选位置枚举不同，本方法：
    1. 计算所有目标覆盖圆（半径 r）的交点 → 子区域角点
    2. 以各目标位置自身代表单目标子区域
    3. 去除覆盖模式重复的子区域
    4. CP-SAT 为每个传感器分配子区域以最大化覆盖权重

    这对应业内 SOTA 级别的精确解法。
    """
    from ortools.sat.python import cp_model

    sensor_pos = data['sensor_pos'].numpy() if isinstance(data['sensor_pos'], torch.Tensor) else np.array(data['sensor_pos'])
    target_pos = data['target_pos'].numpy() if isinstance(data['target_pos'], torch.Tensor) else np.array(data['target_pos'])
    target_weights = data['target_weights'].numpy() if isinstance(data['target_weights'], torch.Tensor) else np.array(data['target_weights'])
    r = float(data['r'])
    b = float(data['b'])
    B = float(data['B'])
    m = int(data['m'])
    n = int(data['n'])

    # 离散化精度
    SCALE = 10.0
    EPS = 1e-6

    # ---------- 步骤1：生成子区域候选位置 ----------
    candidate_points = []  # [(x, y), ...]
    candidate_masks = []   # [int (bitmask of covered targets), ...]

    def mask_at(p):
        mask = 0
        for j in range(n):
            if np.linalg.norm(p - target_pos[j]) <= r + EPS:
                mask |= (1 << j)
        return mask

    # 1a. 目标覆盖圆交点（两两相交）
    for i in range(n):
        for j in range(i + 1, n):
            pts = _circle_intersections(target_pos[i], target_pos[j], r)
            for pt in pts:
                candidate_points.append(pt)
                candidate_masks.append(mask_at(pt))

    # 1b. 各目标位置自身（代表传感器恰好在该目标上的子区域）
    for i in range(n):
        candidate_points.append(target_pos[i].copy())
        candidate_masks.append(1 << i)

    # 1c. 去重（相同覆盖模式只保留一个）
    seen = {}
    unique_points = []
    unique_masks = []
    for pt, msk in zip(candidate_points, candidate_masks):
        if msk not in seen:
            seen[msk] = True
            unique_points.append(pt)
            unique_masks.append(msk)

    K = len(unique_points)
    print(f'    [CP-SAT-Subarea] 子区域候选={K}（原始={len(candidate_points)}, m={m}, n={n}）')

    # ---------- 步骤2：计算每个传感器到每个子区域的移动代价和覆盖增广 ----------
    # 子区域 mask 是"传感器位于该位置时覆盖哪些目标"
    subarea_masks = unique_masks
    subarea_positions = np.array(unique_points)

    # 对每个传感器 i，初始位置覆盖的掩码
    init_masks = []
    for i in range(m):
        init_masks.append(mask_at(sensor_pos[i]))

    # ---------- 步骤3：CP-SAT 建模 ----------
    model = cp_model.CpModel()

    # 变量1：x[i][k] ∈ {0,1} — 传感器 i 移动到子区域 k
    x = {}
    feasible_ik = []  # [(i, k, cost_int), ...]
    for i in range(m):
        dists = np.linalg.norm(subarea_positions - sensor_pos[i], axis=1)
        for k in range(K):
            if dists[k] <= b + EPS:
                cost_int = int(round(dists[k] * SCALE))
                x[(i, k)] = model.NewBoolVar(f'x_{i}_{k}')
                feasible_ik.append((i, k, cost_int))

    # 约束1：每个传感器最多选择一个子区域
    for i in range(m):
        vars_i = [x[(i, k)] for (i2, k, _) in feasible_ik if i2 == i]
        # 允许不移动（不选择任何候选，保留初始位置）
        # 无需显式约束

    # 约束2：每个传感器最多选择1个（对于有候选的传感器）
    for i in range(m):
        vars_i = [x[(i2, k)] for (i2, k, _) in feasible_ik if i2 == i]
        if vars_i:
            model.Add(sum(vars_i) <= 1)

    # 约束3：总预算
    total_cost = sum(x[(i, k)] * cost for (i, k, cost) in feasible_ik)
    model.Add(total_cost <= int(B * SCALE))

    # 约束4 和 目标：目标覆盖
    z_vars = []
    for j in range(n):
        z = model.NewBoolVar(f'z_{j}')
        # 收集所有覆盖目标 j 的传感器-子区域对 + 初始覆盖
        covering_vars = []
        for (i, k, _) in feasible_ik:
            if subarea_masks[k] & (1 << j):
                covering_vars.append(x[(i, k)])
        # 初始覆盖：传感器 i 不移动且初始位置覆盖目标 j
        for i in range(m):
            if init_masks[i] & (1 << j):
                # 传感器 i 没有选择任何候选 → 保留初始位置
                vars_i = [x[(i2, k)] for (i2, k, _) in feasible_ik if i2 == i]
                if vars_i:
                    covering_vars.append(1 - sum(vars_i))
                else:
                    z_vars_direct = model.NewBoolVar(f'init_cover_{j}')
                    model.Add(z_vars_direct == 1)  # 始终覆盖（因为没有可移动的）
                    covering_vars.append(z_vars_direct)

        if covering_vars:
            model.Add(z <= sum(covering_vars))
        z_vars.append(z)

    # 目标函数：最大化覆盖权重
    objective_terms = []
    for j in range(n):
        w = int(target_weights[j])
        objective_terms.append(z_vars[j] * w)
    model.Maximize(sum(objective_terms))

    # ---------- 步骤4：求解 ----------
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.log_search_progress = False
    solver.parameters.num_workers = 4

    status = solver.Solve(model)

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        # 解码解
        D = sensor_pos.copy()
        for (i, k, _) in feasible_ik:
            if solver.Value(x[(i, k)]) == 1:
                D[i] = subarea_positions[k]

        data_tensor = {k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
                       for k, v in data.items()
                       if k not in ('_ratio', '_scale', '_file')}
        for k in data_tensor:
            if isinstance(data_tensor[k], np.ndarray):
                data_tensor[k] = torch.from_numpy(data_tensor[k])
        data_tensor['r'] = float(r)
        data_tensor['b'] = float(b)
        data_tensor['B'] = float(B)

        D_tensor = torch.from_numpy(D).float()
        D_tensor = _enforce_constraints(data_tensor, D_tensor)
        covered = _compute_coverage(data_tensor, D_tensor)
        weight = sum(data['target_weights'][k].item() for k in covered)

        return {
            'status': 'OPTIMAL' if status == cp_model.OPTIMAL else 'FEASIBLE',
            'weight': weight,
            'num_covered': len(covered),
            'sensor_positions': D_tensor.tolist(),
            'solve_time': solver.WallTime(),
        }
    else:
        return {
            'status': 'INFEASIBLE',
            'weight': 0.0,
            'num_covered': 0,
            'sensor_positions': None,
            'solve_time': solver.WallTime(),
        }


def run_cpsat_subarea_baseline(data_list, time_limit=30):
    """CP-SAT 子区域基线（Liang et al. 标准方法）。"""
    results = []
    for idx, data in enumerate(data_list):
        data = _deep_copy_data(data)
        print(f'    [CP-SAT-Subarea] {idx+1}/{len(data_list)}: {data["_file"]}...', end=' ', flush=True)
        t0 = time.time()
        sol = solve_wtcdl_cpsat_subarea(data, time_limit=time_limit)
        elapsed = time.time() - t0
        print(f'weight={sol["weight"]:.1f}, status={sol["status"]}, time={sol["solve_time"]:.1f}s')

        results.append({
            'method': 'CP-SAT-Subarea',
            'ratio': data['_ratio'],
            'scale': data['_scale'],
            'file': data['_file'],
            'weight': sol['weight'],
            'num_covered': sol['num_covered'],
            'total_weight': data['target_weights'].sum().item(),
            'sensor_positions': sol['sensor_positions'],
            'cpsat_status': sol['status'],
            'cpsat_solve_time': sol['solve_time'],
        })
    return results


def run_greedycov_baseline(data_list):
    """GreedyCov 基线（per-instance）。"""
    results = []
    for idx, data in enumerate(data_list):
        data = _deep_copy_data(data)
        print(f'    [GreedyCov] {idx+1}/{len(data_list)}: {data["_file"]}...', end=' ', flush=True)
        t0 = time.time()
        total_weight, num_covered, D = solve_wtcdl_greedycov(data)
        elapsed = time.time() - t0
        print(f'weight={total_weight:.1f}, covered={num_covered}, time={elapsed:.1f}s')
        results.append({
            'method': 'GreedyCov',
            'scale': data['_scale'],
            'file': data['_file'],
            'weight': float(total_weight),
            'num_covered': int(num_covered),
            'total_weight': float(data['target_weights'].sum().item()),
            'sensor_positions': D.tolist() if hasattr(D, 'tolist') else [[float(x) for x in row] for row in D],
            'greedycov_time': elapsed,
        })
    return results


def run_cpsat_baseline(data_list, time_limit=30):
    """CP-SAT 基线（per-instance）。"""
    results = []
    for idx, data in enumerate(data_list):
        data = _deep_copy_data(data)  # 深拷贝避免副作用
        print(f'    [CP-SAT] {idx+1}/{len(data_list)}: {data["_file"]}...', end=' ', flush=True)
        t0 = time.time()
        sol = solve_wtcdl_cpsat(data, time_limit=time_limit)
        elapsed = time.time() - t0
        print(f'weight={sol["weight"]:.1f}, status={sol["status"]}, time={sol["solve_time"]:.1f}s')

        results.append({
            'method': 'CP-SAT',
            'ratio': data['_ratio'],
            'scale': data['_scale'],
            'file': data['_file'],
            'weight': sol['weight'],
            'num_covered': sol['num_covered'],
            'total_weight': data['target_weights'].sum().item(),
            'sensor_positions': sol['sensor_positions'],
            'cpsat_status': sol['status'],
            'cpsat_solve_time': sol['solve_time'],
        })
    return results


# ======================== 缓存管理 ========================

def get_cache_path():
    return os.path.join('data', 'wtcdl', 'baseline_cache.json')


def load_cache():
    """加载缓存，自动验证完整性。"""
    path = get_cache_path()
    if os.path.exists(path):
        with open(path, 'r') as f:
            data = json.load(f)
        # 校验完整性
        stored_checksum = data.pop('_checksum', None)
        if stored_checksum is not None:
            computed = hashlib.sha256(
                json.dumps({k: v for k, v in sorted(data.items())}, sort_keys=True).encode()
            ).hexdigest()
            if computed != stored_checksum:
                print('[Cache] WARNING: 缓存校验和失败，缓存可能已损坏。使用 --force 重建。')
                data['_checksum'] = stored_checksum
        return data
    return {}


def save_cache(cache):
    """保存缓存，附带 SHA256 校验和。"""
    path = get_cache_path()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # 分离并计算校验和
    data_to_hash = {k: v for k, v in sorted(cache.items()) if k != '_checksum'}
    checksum = hashlib.sha256(
        json.dumps(data_to_hash, sort_keys=True).encode()
    ).hexdigest()
    cache['_checksum'] = checksum
    with open(path, 'w') as f:
        json.dump(cache, f, indent=2, sort_keys=True)


def lookup_cache(cache, method, scale, filename):
    """在缓存中查找已有结果。"""
    key = f'{method}|{scale}|{filename}'
    return cache.get(key)


def update_cache(cache, results):
    """更新缓存。"""
    for r in results:
        key = f'{r["method"]}|{r["scale"]}|{r["file"]}'
        cache[key] = r
    save_cache(cache)


# ======================== 解验证防护栏 ========================

def validate_solution(data, result):
    """
    验证解的合法性：
    1. 传感器位置维度正确 [m, 2]
    2. 每个传感器移动距离 ≤ b
    3. 总移动距离 ≤ B
    4. 覆盖权重与声明的权重一致
    返回：错误列表（空列表表示合法）
    """
    errors = []
    method = result.get('method', 'unknown')
    file = result.get('file', 'unknown')

    sensor_pos = data['sensor_pos']
    target_pos = data['target_pos']
    target_weights = data['target_weights']
    r = float(data['r'])
    b = float(data['b'])
    B = float(data['B'])
    m = int(data['m'])

    positions = result.get('sensor_positions')
    if positions is None:
        errors.append(f'[{method}] {file}: sensor_positions 为 None')
        return errors

    D = torch.tensor(positions, dtype=torch.float32)

    # 检查1：维度
    if D.shape != (m, 2):
        errors.append(f'[{method}] {file}: 传感器位置维度错误：期望 ({m}, 2)，实际 {tuple(D.shape)}')

    # 检查2：每个传感器移动 ≤ b
    moves = torch.norm(D - sensor_pos, dim=1)
    for i in range(m):
        if moves[i].item() > b + 1e-4:
            errors.append(f'[{method}] {file}: 传感器{i} 移动 {moves[i].item():.2f} > b={b}')

    # 检查3：总移动 ≤ B
    total_move = moves.sum().item()
    if total_move > B + 1e-2:
        errors.append(f'[{method}] {file}: 总移动 {total_move:.2f} > B={B}')

    # 检查4：覆盖权重一致性
    covered = set()
    for j in range(int(data['n'])):
        for i in range(m):
            if torch.norm(D[i] - target_pos[j]).item() <= r:
                covered.add(j)
                break
    actual_weight = sum(target_weights[k].item() for k in covered)
    claimed_weight = result.get('weight', 0)
    if abs(actual_weight - claimed_weight) > 1e-2:
        errors.append(f'[{method}] {file}: 声明权重 {claimed_weight:.1f} ≠ 实际权重 {actual_weight:.1f}')

    return errors


def validate_all(per_instance_results, data_map):
    """验证所有解的合法性。"""
    all_errors = []
    for result in per_instance_results:
        key = (result['scale'], result['file'])
        orig_data = data_map.get(key)
        if orig_data is None:
            all_errors.append(f'[{result["method"]}] {result["file"]}: 找不到对应数据')
            continue
        data = _deep_copy_data(orig_data)  # 深拷贝，确保不受外部修改影响
        errors = validate_solution(data, result)
        all_errors.extend(errors)

    return all_errors


# ======================== 汇总报告 ========================

def print_summary(all_results):
    """打印按规模汇总的对比表。"""
    # 按规模分组
    by_scale = defaultdict(lambda: defaultdict(list))
    for r in all_results:
        by_scale[r['scale']][r['method']].append(r)

    print(f'\n{"="*120}')
    print(f'{"规模":<15} {"指标":<10} {"Greedy":<10} {"GreedyCov":<10} {"CP-SAT":<10} {"Subarea":<10} {"RL":<10} {"RLvsSubarea":<12}')
    print(f'{"-"*120}')

    for scale in sorted(by_scale.keys()):
        methods = by_scale[scale]
        gw = np.mean([r['weight'] for r in methods.get('Greedy', [])]) if methods.get('Greedy') else 0
        gcw = np.mean([r['weight'] for r in methods.get('GreedyCov', [])]) if methods.get('GreedyCov') else 0
        cw = np.mean([r['weight'] for r in methods.get('CP-SAT', [])]) if methods.get('CP-SAT') else 0
        sw = np.mean([r['weight'] for r in methods.get('CP-SAT-Subarea', [])]) if methods.get('CP-SAT-Subarea') else 0
        rw = np.mean([r['weight'] for r in methods.get('RL', [])]) if methods.get('RL') else 0
        # 从任意有结果的方法取 total_weight
        tw = 1.0
        for m_name in ['Greedy', 'GreedyCov', 'CP-SAT', 'CP-SAT-Subarea', 'RL']:
            candidates = methods.get(m_name, [])
            if candidates and 'total_weight' in candidates[0]:
                tw = np.mean([r['total_weight'] for r in candidates])
                break

        rs = f'{rw/sw*100:.1f}%' if sw > 0 else 'N/A'
        rg = f'{rw/gw*100:.1f}%' if gw > 0 else 'N/A'

        print(f'{scale:<15} {"权重":<10} {gw:<10.1f} {gcw:<10.1f} {cw:<10.1f} {sw:<10.1f} {rw:<10.1f} {rs:<12}')
        print(f'{scale:<15} {"覆盖率%":<10} {gw/tw*100:<10.1f} {gcw/tw*100:<10.1f} {cw/tw*100:<10.1f} {sw/tw*100:<10.1f} {rw/tw*100:<10.1f}')

        # CP-SAT-Subarea 时间
        cpsat_sub_times = [r.get('cpsat_solve_time', 0) for r in methods.get('CP-SAT-Subarea', [])]
        if cpsat_sub_times:
            print(f'{scale:<15} {"Subarea耗时":<10} {"":32} {np.mean(cpsat_sub_times):<10.1f}s')

    print(f'{"="*90}')


# ======================== 主函数 ========================

def main():
    parser = argparse.ArgumentParser(description='WTCDL 基准测试与验证')
    parser.add_argument('--ratios', type=str, default='1_5,1_10')
    parser.add_argument('--scales', type=str, default='m10_n50,m20_n100,m30_n150,m10_n100,m20_n200,m30_n300')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/m10_n50/best_model.pth')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--cpsat_time_limit', type=int, default=30, help='CP-SAT 每个实例的时间上限（秒）')
    parser.add_argument('--rl_max_steps', type=int, default=20, help='RL 推理的 ALNS 最大步数')
    parser.add_argument('--max_instances', type=int, default=0, help='最多测试实例数（0=全部）')
    parser.add_argument('--skip_rl', action='store_true', help='跳过 RL 推理')
    parser.add_argument('--skip_greedy', action='store_true', help='跳过 Greedy 基线')
    parser.add_argument('--skip_greedy_cov', action='store_true', help='跳过 GreedyCov 基线')
    parser.add_argument('--skip_cpsat', action='store_true', help='跳过 CP-SAT 基线')
    parser.add_argument('--skip_cpsat_subarea', action='store_true', help='跳过 CP-SAT Subarea 基线')
    parser.add_argument('--force', action='store_true', help='强制重新计算（忽略缓存）')
    parser.add_argument('--output', type=str, default='')
    args = parser.parse_args()

    ratios = [r.strip() for r in args.ratios.split(',')]
    scales = [s.strip() for s in args.scales.split(',')]
    device = torch.device(args.device)

    # ---------- 加载数据 ----------
    print('=' * 60)
    print('WTCDL 基准测试与验证')
    print('=' * 60)
    print(f'Ratios: {ratios}')
    print(f'Scales: {scales}')
    print(f'Device: {device}')

    print('\n加载测试数据...')
    test_data = load_test_data(ratios, scales)
    if args.max_instances > 0:
        test_data = test_data[:args.max_instances]
    print(f'已加载 {len(test_data)} 个测试实例')

    data_map = {(d['_scale'], d['_file']): d for d in test_data}

    # ---------- 加载缓存 ----------
    cache = load_cache() if not args.force else {}
    n_cached = len([k for k in cache if k != '_checksum'])
    print(f'缓存中有 {n_cached} 条历史结果')
    if not args.force and n_cached > 0:
        print('[Cache] 缓存不可修改，使用 --force 强制重建')

    all_results = []

    # ---------- 1. RL 推理 ----------
    # 优先从训练时保存的 val_inference.json 加载
    inference_json = os.path.join(os.path.dirname(args.checkpoint), 'val_inference.json')
    if not args.skip_rl and not args.force and os.path.exists(inference_json):
        print(f'\n--- RL 推理（从训练推理缓存加载） ---')
        with open(inference_json, 'r') as f:
            inf_data = json.load(f)
        rl_results = [{
            'method': 'RL',
            'scale': pi['_scale'],
            'ratio': pi['_ratio'],
            'file': pi['_file'],
            'weight': pi['elite_weight'],
            'num_covered': pi['num_covered'],
            'total_weight': pi['total_weight'],
            'sensor_positions': pi['sensor_positions'],
            'source': 'training_inference',
        } for pi in inf_data['per_instance']]
        update_cache(cache, rl_results)
        all_results.extend(rl_results)
        print(f'  从训练推理缓存加载 {len(rl_results)} 个结果 '
              f'(epoch {inf_data["epoch"]+1}, val_W={inf_data["val_weight"]:.1f})')
    elif not args.skip_rl and os.path.exists(args.checkpoint):
        print(f'\n--- RL 推理 ---')
        # 检查缓存
        rl_cached = []
        rl_todo = []
        for d in test_data:
            cached = lookup_cache(cache, 'RL', d['_scale'], d['_file'])
            if cached and not args.force:
                rl_cached.append(cached)
            else:
                rl_todo.append(d)

        if rl_cached:
            print(f'  从缓存加载 {len(rl_cached)} 个结果')
            all_results.extend(rl_cached)

        if rl_todo:
            print(f'  运行推理 {len(rl_todo)} 个实例...')
            t0 = time.time()
            rl_results = run_rl_inference(args.checkpoint, rl_todo,
                                           pop_size=None, max_steps=args.rl_max_steps, device=device)
            print(f'  推理完成，耗时 {time.time()-t0:.1f}s')
            update_cache(cache, rl_results)
            all_results.extend(rl_results)
    elif not args.skip_rl:
        print(f'\n警告：检查点 {args.checkpoint} 不存在，跳过 RL 推理')

    # ---------- 2. Greedy 基线 ----------
    if not args.skip_greedy:
        print(f'\n--- Greedy 基线 ---')
        greedy_cached = []
        greedy_todo = []
        for d in test_data:
            cached = lookup_cache(cache, 'Greedy', d['_scale'], d['_file'])
            if cached and not args.force:
                greedy_cached.append(cached)
            else:
                greedy_todo.append(d)

        if greedy_cached:
            print(f'  从缓存加载 {len(greedy_cached)} 个结果')
            all_results.extend(greedy_cached)

        if greedy_todo:
            print(f'  运行 Greedy {len(greedy_todo)} 个实例...')
            t0 = time.time()
            greedy_results = run_greedy_baseline(greedy_todo)
            print(f'  完成，耗时 {time.time()-t0:.1f}s')
            update_cache(cache, greedy_results)
            all_results.extend(greedy_results)

    # ---------- 3. CP-SAT 基线 ----------
    if not args.skip_cpsat:
        print(f'\n--- CP-SAT 精确求解器基线 ---')
        cpsat_cached = []
        cpsat_todo = []
        for d in test_data:
            cached = lookup_cache(cache, 'CP-SAT', d['_scale'], d['_file'])
            if cached and not args.force:
                cpsat_cached.append(cached)
            else:
                cpsat_todo.append(d)

        if cpsat_cached:
            print(f'  从缓存加载 {len(cpsat_cached)} 个结果')
            all_results.extend(cpsat_cached)

        if cpsat_todo:
            print(f'  运行 CP-SAT {len(cpsat_todo)} 个实例（每个最多 {args.cpsat_time_limit}s）...')
            t0 = time.time()
            cpsat_results = run_cpsat_baseline(cpsat_todo, time_limit=args.cpsat_time_limit)
            print(f'  完成，总耗时 {time.time()-t0:.1f}s')
            update_cache(cache, cpsat_results)
            all_results.extend(cpsat_results)

    # ---------- 4. GreedyCov 基线 ----------
    if not args.skip_greedy_cov:
        print(f'\n--- GreedyCov 基线（传感器中心边际增益贪心） ---')
        gc_cached = []
        gc_todo = []
        for d in test_data:
            cached = lookup_cache(cache, 'GreedyCov', d['_scale'], d['_file'])
            if cached and not args.force:
                gc_cached.append(cached)
            else:
                gc_todo.append(d)

        if gc_cached:
            print(f'  从缓存加载 {len(gc_cached)} 个结果')
            all_results.extend(gc_cached)

        if gc_todo:
            print(f'  运行 GreedyCov {len(gc_todo)} 个实例...')
            t0 = time.time()
            gc_results = run_greedycov_baseline(gc_todo)
            print(f'  完成，耗时 {time.time()-t0:.1f}s')
            update_cache(cache, gc_results)
            all_results.extend(gc_results)

    # ---------- 5. CP-SAT Subarea 基线（Liang et al. 标准方法） ----------
    if not args.skip_cpsat_subarea:
        print(f'\n--- CP-SAT Subarea 基线（子区域离散化，Liang et al. SOTA） ---')
        sub_cached = []
        sub_todo = []
        for d in test_data:
            cached = lookup_cache(cache, 'CP-SAT-Subarea', d['_scale'], d['_file'])
            if cached and not args.force:
                sub_cached.append(cached)
            else:
                sub_todo.append(d)

        if sub_cached:
            print(f'  从缓存加载 {len(sub_cached)} 个结果')
            all_results.extend(sub_cached)

        if sub_todo:
            print(f'  运行 CP-SAT-Subarea {len(sub_todo)} 个实例（每个最多 {args.cpsat_time_limit}s）...')
            t0 = time.time()
            sub_results = run_cpsat_subarea_baseline(sub_todo, time_limit=args.cpsat_time_limit)
            print(f'  完成，总耗时 {time.time()-t0:.1f}s')
            update_cache(cache, sub_results)
            all_results.extend(sub_results)

    # ---------- 6. 解验证防护栏 ----------
    print(f'\n{"="*60}')
    print('解验证防护栏')
    print('=' * 60)
    errors = validate_all(all_results, data_map)
    if errors:
        print(f'发现 {len(errors)} 个错误:')
        for e in errors:
            print(f'  ! {e}')
    else:
        print(f'所有 {len(all_results)} 个解均通过合法性验证！')

    # ---------- 5. 汇总报告 ----------
    print_summary(all_results)

    # ---------- 6. 保存结果 ----------
    if args.output:
        os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump({
                'summary': {
                    'num_instances': len(test_data),
                    'num_results': len(all_results),
                    'num_errors': len(errors),
                },
                'per_instance': all_results,
            }, f, indent=2, default=str)
        print(f'\n详细结果已保存至 {args.output}')

    # 返回错误数作为退出码
    return len(errors)


if __name__ == '__main__':
    exit(main())
