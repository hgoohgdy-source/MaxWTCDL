import torch
import random


def greedy_wtcdl(data):
    """WTCDL 贪心基线：按目标权重从高到低，用最近的可用传感器依次覆盖目标。

    Args:
        data: dict，包含 sensor_pos [m,2], target_pos [n,2], target_weights [n],
              r=50.0, b=250.0, B=2000.0, m, n

    Returns:
        (final_positions, total_weight_covered)
    """
    sensor_pos = data['sensor_pos']          # [m, 2]
    target_pos = data['target_pos']          # [n, 2]
    target_weights = data['target_weights']  # [n]
    r = float(data['r'])
    b = float(data['b'])
    B = float(data['B'])
    m = int(data['m'])
    n = int(data['n'])

    D = sensor_pos.clone()
    used = [False] * m

    # 按目标权重从大到小排序
    order = list(range(n))
    order.sort(key=lambda k: target_weights[k].item(), reverse=True)

    total_move = 0.0
    for k in order:
        # 寻找最近的、未使用的、能合法到达该目标的传感器
        best_s = -1
        best_dist = float('inf')
        for i in range(m):
            if used[i]:
                continue
            d = torch.norm(sensor_pos[i] - target_pos[k]).item()
            # 传感器最多可移动 b；有效覆盖距离 = b + r
            if d <= b + r:
                if d < best_dist:
                    best_dist = d
                    best_s = i

        if best_s < 0:
            continue  # 没有可用传感器能覆盖该目标

        # 计算需要的移动距离
        target_xy = target_pos[k]
        sensor_xy = sensor_pos[best_s]
        direction = target_xy - sensor_xy
        dist_to_target = torch.norm(direction).item()

        # 在目标方向上，将传感器放在距目标 r 处
        if dist_to_target > r:
            move_dir = direction / dist_to_target
            move_dist = dist_to_target - r
            if move_dist <= b:  # 每个传感器的 b 约束
                new_pos = target_xy - move_dir * r
                actual_move = torch.norm(new_pos - sensor_pos[best_s]).item()
                if total_move + actual_move <= B:  # 总预算 B 约束
                    D[best_s] = new_pos
                    total_move += actual_move
                    used[best_s] = True
        else:
            # 已在覆盖范围内，无需移动
            used[best_s] = True

    # 计算覆盖的总权重
    covered_set = set()
    for k in range(n):
        target_xy = target_pos[k]
        for i in range(m):
            if torch.norm(D[i] - target_xy).item() <= r:
                covered_set.add(k)
                break

    total_weight = sum(target_weights[k].item() for k in covered_set)
    return D, total_weight


def alns_wtcdl(data, max_iterations=500, seed=42):
    """WTCDL ALNS 基线：自适应大邻域搜索。

    从贪心解出发，通过自适应选择破坏/修复算子迭代改进，
    使用模拟退火式接受准则，并跟踪全局最优解。

    Args:
        data: dict，WTCDL 实例数据
        max_iterations: 最大迭代次数
        seed: 随机种子

    Returns:
        (best_positions, best_weight)
    """
    rng = random.Random(seed)

    # 延迟导入 WTCDL 算子，避免循环引用
    from env.operators import (
        DESTROY_OPS, REPAIR_OPS, NUM_DESTROY_OPS, NUM_REPAIR_OPS,
        _compute_coverage, _enforce_constraints
    )

    # 从贪心解出发
    current_solution, current_weight = greedy_wtcdl(data)
    best_solution = current_solution.clone()
    best_weight = current_weight

    num_destroy = NUM_DESTROY_OPS
    num_repair = NUM_REPAIR_OPS

    # 自适应权重初始化
    destroy_weights = [1.0] * num_destroy
    repair_weights = [1.0] * num_repair
    destroy_scores = [0.0] * num_destroy
    repair_scores = [0.0] * num_repair
    destroy_counts = [0] * num_destroy
    repair_counts = [0] * num_repair

    segment_size = 25

    for iteration in range(max_iterations):
        # 基于权重概率选择破坏/修复算子
        d_idx = rng.choices(range(num_destroy), weights=destroy_weights, k=1)[0]
        r_idx = rng.choices(range(num_repair), weights=repair_weights, k=1)[0]

        # 应用破坏算子（crossover_blend 需要额外传入精英解）
        op_d = DESTROY_OPS[d_idx]
        if op_d.__name__ == 'crossover_blend':
            destroyed = op_d(data, current_solution, best_solution)
        else:
            destroyed = op_d(data, current_solution)

        # 应用修复算子，并施加约束
        op_r = REPAIR_OPS[r_idx]
        new_solution = op_r(data, destroyed)
        new_solution = _enforce_constraints(data, new_solution)

        # 评估新解
        covered = _compute_coverage(data, new_solution)
        new_weight = sum(data['target_weights'][k].item() for k in covered)

        # 评分与接受准则
        score = 0
        if new_weight > best_weight:
            # 发现新的全局最优
            score = 10
            best_solution = new_solution.clone()
            best_weight = new_weight
            current_solution = new_solution.clone()
            current_weight = new_weight
        elif new_weight > current_weight:
            # 改进当前解
            score = 5
            current_solution = new_solution.clone()
            current_weight = new_weight
        elif new_weight == current_weight:
            # 等质量解，以一定概率接受（增加多样性）
            score = 2
            if rng.random() < 0.3:
                current_solution = new_solution.clone()
        else:
            # 劣解，以小概率接受（模拟退火式探索）
            if rng.random() < 0.1:
                current_solution = new_solution.clone()
                current_weight = new_weight

        # 累计算子得分
        destroy_scores[d_idx] += score
        destroy_counts[d_idx] += 1
        repair_scores[r_idx] += score
        repair_counts[r_idx] += 1

        # 每 segment_size 轮更新一次算子权重
        if (iteration + 1) % segment_size == 0:
            for i in range(num_destroy):
                if destroy_counts[i] > 0:
                    destroy_weights[i] = max(0.1, destroy_scores[i] / destroy_counts[i])
                destroy_scores[i] = 0.0
                destroy_counts[i] = 0
            for i in range(num_repair):
                if repair_counts[i] > 0:
                    repair_weights[i] = max(0.1, repair_scores[i] / repair_counts[i])
                repair_scores[i] = 0.0
                repair_counts[i] = 0

    return best_solution, best_weight
