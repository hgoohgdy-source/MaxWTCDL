import random
import math
import torch

# ==================== 辅助函数 ====================

def _compute_coverage(data, D):
    """计算 D 覆盖的目标索引集合。
    目标 j 被传感器 i 覆盖，当且仅当 ||D[i] - target_pos[j]|| <= r。
    """
    sensor_pos = data['sensor_pos']
    target_pos = data['target_pos']
    r = data['r']
    covered = set()
    m = D.shape[0]
    n = target_pos.shape[0]
    for i in range(m):
        # 计算传感器 i 到所有目标的欧氏距离
        dists = torch.norm(D[i].unsqueeze(0) - target_pos, dim=1)  # [n]
        for j in range(n):
            if dists[j] <= r:
                covered.add(j)
    return covered


def _compute_total_move(data, D):
    """计算所有传感器从初始位置移动的总欧氏距离。"""
    sensor_pos = data['sensor_pos']
    moves = torch.norm(D - sensor_pos, dim=1)  # [m]
    return moves.sum().item()


def _enforce_b_constraint(data, D):
    """强制每个传感器的移动距离不超过 b。
    若某传感器移动距离 > b，将其沿初始位置方向拉回，使距离恰好等于 b。
    """
    sensor_pos = data['sensor_pos']
    b = data['b']
    result = D.clone()
    for i in range(D.shape[0]):
        vec = result[i] - sensor_pos[i]
        dist = torch.norm(vec).item()
        if dist > b and dist > 1e-8:
            # 沿原方向收缩到距离 b
            result[i] = sensor_pos[i] + vec / dist * b
    return result


def _enforce_B_constraint(data, D):
    """强制总移动距离不超过 B。
    若总移动 > B，按比例缩放所有非零移动向量。
    """
    sensor_pos = data['sensor_pos']
    B = data['B']
    total_move = _compute_total_move(data, D)
    if total_move > B and total_move > 1e-8:
        scale = B / total_move
        # 对每个传感器，将其移动向量按比例缩放
        moves = D - sensor_pos
        D = sensor_pos + moves * scale
    return D


def _enforce_constraints(data, D):
    """依次施加 b 约束和 B 约束。"""
    D = _enforce_b_constraint(data, D)
    D = _enforce_B_constraint(data, D)
    return D


# ==================== 破坏算子 ====================

def random_displace(data, D):
    """随机位移破坏算子。
    随机选取 k = max(1, m//5) 个传感器，对其位置施加随机偏移 Δ ∈ [-b/4, b/4]。
    随后施加 b 约束和 B 约束。
    """
    m = data['m']
    b = data['b']
    k = max(1, m // 5)
    # 随机选取 k 个传感器
    indices = random.sample(range(m), k)
    D_new = D.clone()
    for i in indices:
        # 随机位移 Δ ∈ [-b/4, b/4]
        dx = random.uniform(-b / 4, b / 4)
        dy = random.uniform(-b / 4, b / 4)
        D_new[i, 0] += dx
        D_new[i, 1] += dy
        # 钳位到 [0, 1000]
        D_new[i, 0] = max(0.0, min(1000.0, D_new[i, 0].item()))
        D_new[i, 1] = max(0.0, min(1000.0, D_new[i, 1].item()))
    # 施加 b 和 B 约束
    D_new = _enforce_constraints(data, D_new)
    return D_new


def worst_sensor_drop(data, D):
    """最差传感器丢弃破坏算子。
    计算每个传感器的"私有贡献"（仅被该传感器覆盖的目标权重之和），
    选取私有贡献最小的 k 个传感器，将其移回初始位置。
    """
    sensor_pos = data['sensor_pos']
    target_pos = data['target_pos']
    target_weights = data['target_weights']
    r = data['r']
    m = data['m']
    n = data['n']
    k = max(1, m // 5)

    # 计算每个传感器覆盖的目标集合
    sensor_targets = []
    for i in range(m):
        dists = torch.norm(D[i].unsqueeze(0) - target_pos, dim=1)
        covered = set(j for j in range(n) if dists[j] <= r)
        sensor_targets.append(covered)

    # 计算每个传感器的私有贡献
    # 私有贡献 = 仅被该传感器覆盖的目标权重之和
    private_contrib = []
    for i in range(m):
        # 其他所有传感器覆盖的并集
        others_covered = set()
        for j in range(m):
            if j != i:
                others_covered |= sensor_targets[j]
        # 仅被传感器 i 覆盖的目标
        exclusive = sensor_targets[i] - others_covered
        contrib = sum(target_weights[t].item() for t in exclusive)
        private_contrib.append(contrib)

    # 选取私有贡献最小的 k 个传感器
    sorted_indices = sorted(range(m), key=lambda i: private_contrib[i])
    worst_indices = sorted_indices[:k]

    # 将这 k 个传感器移回初始位置
    D_new = D.clone()
    for i in worst_indices:
        D_new[i] = sensor_pos[i].clone()

    D_new = _enforce_constraints(data, D_new)
    return D_new


def crossover_blend(data, D, elite_D):
    """交叉混合破坏算子。
    以随机权重 λ ∈ [0.3, 0.7] 对当前解和精英解进行线性插值：
    new_pos[i] = λ * D[i] + (1-λ) * elite_D[i]。
    """
    m = data['m']
    lam = random.uniform(0.3, 0.7)
    D_new = lam * D + (1 - lam) * elite_D
    D_new = _enforce_constraints(data, D_new)
    return D_new


def cluster_perturb(data, D):
    """聚类扰动破坏算子。
    将传感器按初始 x 坐标简单分桶（避免 sklearn 开销），随机选一个桶，
    对其中的传感器施加高斯噪声（σ = b/8）。
    """
    sensor_pos = data['sensor_pos']
    m = data['m']
    b = data['b']

    D_new = D.clone()

    # 按 x 坐标简单分桶（比 KMeans 快 100x，效果相近）
    n_clusters = min(3, m)
    sorted_indices = torch.argsort(sensor_pos[:, 0])
    cluster_size = m // n_clusters
    clusters = []
    for c in range(n_clusters):
        start = c * cluster_size
        end = m if c == n_clusters - 1 else (c + 1) * cluster_size
        clusters.append(sorted_indices[start:end].tolist())

    # 随机选一个簇
    chosen_indices = random.choice(clusters)

    # 对选中簇施加高斯噪声
    sigma = b / 8
    for i in chosen_indices:
        noise_x = random.gauss(0, sigma)
        noise_y = random.gauss(0, sigma)
        D_new[i, 0] = float(D_new[i, 0]) + noise_x
        D_new[i, 1] = float(D_new[i, 1]) + noise_y

    # 批量钳位到 [0, 1000]
    D_new[:, 0] = torch.clamp(D_new[:, 0], 0.0, 1000.0)
    D_new[:, 1] = torch.clamp(D_new[:, 1], 0.0, 1000.0)

    D_new = _enforce_constraints(data, D_new)
    return D_new


# ==================== 修复算子 ====================

def greedy_weighted_repair(data, D_partial):
    """贪心加权修复算子。
    以随机顺序遍历传感器，对每个传感器找到在其 b 约束内、能覆盖最多未覆盖目标权重的
    合法位置，将其移动过去。若总移动超出 B，按边际效益（覆盖权重 / 移动距离）排序，
    撤销效益最低的传感器移动直到满足 B 约束。
    """
    sensor_pos = data['sensor_pos']
    target_pos = data['target_pos']
    target_weights = data['target_weights']
    r = data['r']
    b = data['b']
    m = data['m']
    n = data['n']

    D = D_partial.clone()
    covered = _compute_coverage(data, D)

    # 记录每个传感器的移动距离（用于后续 B 约束回退）
    move_distances = {}

    # 随机顺序遍历传感器，避免偏差
    order = list(range(m))
    random.shuffle(order)

    for i in order:
        # 当前未覆盖的目标索引和掩码
        uncovered = set(range(n)) - covered
        uncovered_list = list(uncovered)
        if not uncovered_list:
            continue
        uncovered_mask = torch.zeros(n, dtype=torch.bool)
        uncovered_mask[uncovered_list] = True

        best_pos = None
        best_weight = -1.0

        # 搜索传感器 i 在 b 约束内的最佳位置
        # 策略：考虑每个未覆盖的目标作为候选方向
        for j in uncovered_list:
            # 传感器初始位置到目标 j 的方向
            vec_to_target = target_pos[j] - sensor_pos[i]
            dist_to_target = torch.norm(vec_to_target).item()

            if dist_to_target < 1e-8:
                candidate_pos = target_pos[j].clone()
            else:
                direction = vec_to_target / dist_to_target
                if dist_to_target <= b:
                    candidate_pos = target_pos[j].clone()
                else:
                    candidate_pos = sensor_pos[i] + direction * b

            # 向量化计算：该候选位置覆盖的未覆盖目标权重
            candidate_dists = torch.norm(candidate_pos - target_pos, dim=1)  # [n]
            weight_covered = target_weights[(candidate_dists <= r) & uncovered_mask].sum().item()

            if weight_covered > best_weight:
                best_weight = weight_covered
                best_pos = candidate_pos.clone()

        # 如果找到了能覆盖新目标的位置，移动传感器
        if best_pos is not None and best_weight > 0:
            move_dist = torch.norm(best_pos - D[i]).item()
            D[i] = best_pos
            move_distances[i] = move_dist
            # 更新覆盖集合
            covered = _compute_coverage(data, D)

    # 检查并处理 B 约束：若总移动超 B，按边际效益撤销移动
    D = _enforce_b_constraint(data, D)
    total_move = _compute_total_move(data, D)
    B = data['B']

    if total_move > B and move_distances:
        # 计算每个已移动传感器的边际效益
        # 需要重新计算覆盖情况来判断效益
        # 简化：计算每个传感器覆盖的未覆盖目标权重 / 移动距离
        benefits = []
        for i, move_dist in move_distances.items():
            if move_dist > 1e-8:
                # 计算仅被传感器 i 覆盖的目标权重
                sensor_targets_w_total = _compute_sensor_weight(data, D, i)
                benefits.append((i, sensor_targets_w_total / move_dist))
            else:
                benefits.append((i, 0.0))

        # 按边际效益升序排列（最差的在前）
        benefits.sort(key=lambda x: x[1])

        # 依次撤销效益最低的传感器移动，直到总移动 ≤ B
        for idx, _ in benefits:
            if _compute_total_move(data, D) <= B:
                break
            D[idx] = sensor_pos[idx].clone()  # 移回初始位置

    D = _enforce_B_constraint(data, D)
    return D


def _compute_sensor_weight(data, D, sensor_idx):
    """计算传感器 sensor_idx 覆盖的目标总权重。"""
    target_pos = data['target_pos']
    target_weights = data['target_weights']
    r = data['r']
    n = data['n']
    dists = torch.norm(D[sensor_idx].unsqueeze(0) - target_pos, dim=1)
    total = 0.0
    for j in range(n):
        if dists[j] <= r:
            total += target_weights[j].item()
    return total


def hub_target_repair(data, D_partial):
    """枢纽目标修复算子。
    识别权重前 3 的"枢纽"目标，对每个枢纽找到能以合法方式覆盖它的最近传感器，
    将该传感器移动到能覆盖该枢纽的最近位置（距离枢纽 r 处）。
    剩余传感器使用 greedy_weighted_repair 逻辑。
    """
    sensor_pos = data['sensor_pos']
    target_pos = data['target_pos']
    target_weights = data['target_weights']
    r = data['r']
    b = data['b']
    m = data['m']
    n = data['n']

    D = D_partial.clone()

    # 识别权重前 3 的枢纽目标
    sorted_targets = sorted(range(n), key=lambda j: target_weights[j].item(), reverse=True)
    hubs = sorted_targets[:3]

    # 记录已分配给枢纽的传感器索引
    assigned_sensors = set()

    for hub in hubs:
        hub_pos = target_pos[hub]

        # 找到能合法覆盖该枢纽的最近传感器
        best_sensor = None
        best_dist = float('inf')

        for i in range(m):
            if i in assigned_sensors:
                continue
            # 传感器初始位置到枢纽的距离
            dist_to_hub = torch.norm(sensor_pos[i] - hub_pos).item()
            # 传感器能否在 b 约束内到达距枢纽 r 内的位置
            # 需要：dist(sensor_pos[i], hub_pos) - r <= b
            reachable = (dist_to_hub - r) <= b
            if reachable and dist_to_hub < best_dist:
                best_dist = dist_to_hub
                best_sensor = i

        if best_sensor is not None:
            assigned_sensors.add(best_sensor)
            # 将传感器移动到能覆盖枢纽的最近位置（距枢纽 r 处）
            vec = hub_pos - sensor_pos[best_sensor]
            dist = torch.norm(vec).item()
            if dist <= r:
                # 传感器已在枢纽 r 范围内，不动
                pass
            else:
                # 沿枢纽方向移动，停在距枢纽 r 处
                direction = vec / dist
                target_dist = dist - r
                # 确保不超过 b 约束
                actual_move = min(target_dist, b)
                D[best_sensor] = sensor_pos[best_sensor] + direction * actual_move

    # 对未被分配的剩余传感器，运行 greedy_weighted_repair 逻辑
    # 构建一个只含剩余传感器的部分解
    D_remaining = greedy_weighted_repair(data, D)

    D_remaining = _enforce_constraints(data, D_remaining)
    return D_remaining


# ==================== 推理侧后补算子 ====================

def rotate_sensor_optimize(data, D, num_angles=36, top_fraction=0.5):
    """传感器旋转优化后补算子（仅推理侧使用）。

    按私有贡献升序排列所有传感器，取贡献最低的 top_fraction 比例（默认 50%），
    依次对每个传感器保持当前移动距离不变，沿圆周搜索最佳方位角，
    一旦找到改进即应用，然后继续处理下一个传感器。

    Args:
        data:         WTCDL 问题字典
        D:            当前合法传感器位置 [m, 2]
        num_angles:   圆周采样角度数（默认 36，即每 10° 采样一次）
        top_fraction: 旋转传感器比例，范围 (0, 1]，默认 0.5 即后 50%

    Returns:
        优化后的传感器位置 [m, 2]
    """
    sensor_pos = data['sensor_pos']
    target_pos = data['target_pos']
    target_weights = data['target_weights']
    r = data['r']
    m = data['m']
    n = data['n']

    # --- 1. 计算每个传感器的私有贡献 ---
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

    # --- 2. 按私有贡献升序排列，取贡献最低的 top_fraction 比例（仅已移动传感器）---
    private_contrib = _calc_private_contrib(D)
    # 过滤：仅保留已移动的传感器索引
    moved_indices = [i for i in range(m) if torch.norm(D[i] - sensor_pos[i]).item() >= 1e-8]
    if not moved_indices:
        return D  # 所有传感器均未移动，无需旋转优化
    num_to_rotate = max(1, int(len(moved_indices) * top_fraction))
    # 在已移动传感器中按私有贡献升序排列
    sorted_moved = sorted(moved_indices, key=lambda i: private_contrib[i])
    rotate_indices = sorted_moved[:num_to_rotate]

    D_new = D.clone()

    # --- 3. 依次对每个传感器旋转优化 ---
    for idx in rotate_indices:
        move_vec = D_new[idx] - sensor_pos[idx]
        move_dist = torch.norm(move_vec).item()

        if move_dist < 1e-8:
            continue  # 该传感器未移动，跳过

        # 当前总覆盖权重作为基准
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

            # 钳位到 [0, 1000] 平面边界
            candidate_pos[0] = max(0.0, min(1000.0, candidate_pos[0].item()))
            candidate_pos[1] = max(0.0, min(1000.0, candidate_pos[1].item()))

            D_trial[idx] = candidate_pos
            new_covered = _compute_coverage(data, D_trial)
            new_weight = sum(target_weights[k].item() for k in new_covered)

            if new_weight > best_weight:
                best_weight = new_weight
                best_pos = candidate_pos.clone()

        # --- 若有改进，立即应用 ---
        D_new[idx] = best_pos
        D_new = _enforce_constraints(data, D_new)

    return D_new


def slide_sensor_optimize(data, D, num_steps=20, top_fraction=0.5):
    """传感器链路滑动优化后补算子（仅推理侧使用，在旋转优化之后执行）。

    按私有贡献升序排列所有传感器，取贡献最低的 top_fraction 比例，
    依次对每个传感器沿其初始位置→当前位置的链路方向滑动，
    在链路上搜索使全局权重最大化的位置，一旦找到改进即应用。

    Args:
        data:        WTCDL 问题字典
        D:           当前合法传感器位置 [m, 2]
        num_steps:   链路上采样点数（默认 20）
        top_fraction: 滑动传感器比例，范围 (0, 1]，默认 0.5

    Returns:
        优化后的传感器位置 [m, 2]
    """
    sensor_pos = data['sensor_pos']
    target_pos = data['target_pos']
    target_weights = data['target_weights']
    r = data['r']
    m = data['m']
    b = data['b']

    # --- 1. 计算每个传感器的私有贡献 ---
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

    # --- 2. 按私有贡献升序排列，取贡献最低的 top_fraction 比例（仅已移动传感器）---
    private_contrib = _calc_private_contrib(D)
    # 过滤：仅保留已移动的传感器索引
    moved_indices = [i for i in range(m) if torch.norm(D[i] - sensor_pos[i]).item() >= 1e-8]
    if not moved_indices:
        return D  # 所有传感器均未移动，无需滑动优化
    num_to_check = max(1, int(len(moved_indices) * top_fraction))
    # 在已移动传感器中按私有贡献升序排列
    sorted_moved = sorted(moved_indices, key=lambda i: private_contrib[i])
    slide_indices = sorted_moved[:num_to_check]

    D_new = D.clone()

    # --- 3. 对选中传感器依次进行链路滑动搜索 ---
    for idx in slide_indices:
        move_vec = D_new[idx] - sensor_pos[idx]
        move_dist = torch.norm(move_vec).item()

        if move_dist < 1e-8:
            continue  # 传感器未移动，跳过

        # 基准：当前全局覆盖权重
        covered = _compute_coverage(data, D_new)
        current_weight = sum(target_weights[k].item() for k in covered)

        # 链路方向单位向量
        direction = move_vec / move_dist
        best_pos = D_new[idx].clone()
        best_weight = current_weight

        D_trial = D_new.clone()

        # 在链路上从当前位置沿方向采样（前进和后退方向都搜索）
        for step in range(-num_steps, num_steps + 1):
            frac = step / num_steps
            delta = frac * b  # 相对于当前位置的偏移量
            candidate_pos = D_new[idx] + direction * delta

            # 钳位到 [0, 1000] 平面边界
            candidate_pos[0] = max(0.0, min(1000.0, candidate_pos[0].item()))
            candidate_pos[1] = max(0.0, min(1000.0, candidate_pos[1].item()))

            # 检查单个传感器移动量是否超限
            if torch.norm(candidate_pos - sensor_pos[idx]).item() > b + 1e-6:
                continue

            D_trial[idx] = candidate_pos
            new_covered = _compute_coverage(data, D_trial)
            new_weight = sum(target_weights[k].item() for k in new_covered)

            if new_weight > best_weight:
                best_weight = new_weight
                best_pos = candidate_pos.clone()

        # --- 若有改进，立即应用 ---
        D_new[idx] = best_pos
        D_new = _enforce_constraints(data, D_new)

    return D_new


# ==================== 算子列表 ====================

DESTROY_OPS = [random_displace, worst_sensor_drop, crossover_blend, cluster_perturb]
REPAIR_OPS = [greedy_weighted_repair, hub_target_repair]
NUM_DESTROY_OPS = 4
NUM_REPAIR_OPS = 2
