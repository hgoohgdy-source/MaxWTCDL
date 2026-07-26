import random
import math
import torch

from env.operators import (
    DESTROY_OPS, REPAIR_OPS,
    _compute_coverage, _compute_total_move,
    _enforce_constraints, rotate_sensor_optimize, slide_sensor_optimize,
)


class MaxWTCDLMemeticEnv:
    """WTCDL 最大加权覆盖问题的 Memetic 种群环境。
    
    在 ALNS 框架下维护一个大小为 B 的候选解种群，通过 SA 接受准则
    迭代应用破坏/修复算子，最大化目标加权覆盖。
    """
    
    def __init__(self, data, batch_size=32, max_steps=15, T_alpha=0.95, T_min=0.01,
                 debug=False, post_optimize=False, post_optimize_fraction=0.5,
                 post_optimize_2=False):
        """
        data: dict，从 .pt 文件加载，包含 sensor_pos, target_pos, target_weights, r, b, B, m, n
        batch_size: 种群大小 B
        max_steps: ALNS 最大迭代轮数
        T_alpha: SA 降温速率
        T_min: SA 最低温度
        debug: 是否启用逐步奖惩函数详细日志
        post_optimize: 是否在每步破坏-修复后启用传感器旋转后补优化（仅推理侧使用）
        post_optimize_fraction: 后补旋转的传感器比例，默认 0.5（贡献最低的 50%）
        post_optimize_2: 是否在旋转后补之后启用链路滑动后补优化（仅推理侧使用）
        """
        # 存储所有数据字段
        self.data = data
        self.sensor_pos = data['sensor_pos']          # [m, 2]
        self.target_pos = data['target_pos']          # [n, 2]
        self.target_weights = data['target_weights']  # [n]
        self.r = float(data['r'])
        self.b = float(data['b'])
        self.B = float(data['B'])
        self.m = int(data['m'])
        self.n = int(data['n'])
        self.total_weight = self.target_weights.sum().item()

        self.batch_size = batch_size
        self.max_steps = max_steps
        self.T_alpha = T_alpha
        self.T_min = T_min
        self.post_optimize = post_optimize
        self.post_optimize_fraction = post_optimize_fraction
        self.post_optimize_2 = post_optimize_2

        self.num_actions_d = len(DESTROY_OPS)
        self.num_actions_r = len(REPAIR_OPS)

        # 种群状态
        self.D_pop = None      # List of [m, 2] tensors
        self.D_elite = None    # 精英解 [m, 2]
        self.T = None          # SA 温度

        # 调试日志
        self.debug = debug
        self.debug_logs = []   # list of step -> list of per-individual log dicts
        self.step_count = None
        self.done = None

    # ======================== GreedyCov 初始化 ========================

    def _generate_candidates_np(self, sensor_pos_np, target_pos_np, r, b, m, n, scale=10.0):
        """生成候选位置（numpy 版本，与 benchmark 一致）。"""
        import numpy as np
        all_candidates = []

        if m * n > 1000:
            fracs = np.arange(0.05, 1.0, 0.05)
        else:
            fracs = np.arange(0.01, 1.0, 0.01)

        for i in range(m):
            si = sensor_pos_np[i]
            covered0 = np.zeros(n, dtype=bool)
            for j in range(n):
                if np.linalg.norm(si - target_pos_np[j]) <= r + 1e-6:
                    covered0[j] = True
            all_candidates.append((i, 0, covered0, si.copy()))

            for j in range(n):
                tj = target_pos_np[j]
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
                    if np.linalg.norm(cand_pos - target_pos_np[k]) <= r + 1e-6:
                        covered[k] = True
                all_candidates.append((i, int(move * scale), covered, cand_pos.copy()))

                if dist > r + 1e-8:
                    max_move = min(b, dist - r)
                    direction = vec / dist
                    for frac in fracs:
                        move_dist = max_move * frac
                        cand_pos = si + direction * move_dist
                        covered = np.zeros(n, dtype=bool)
                        for k in range(n):
                            if np.linalg.norm(cand_pos - target_pos_np[k]) <= r + 1e-6:
                                covered[k] = True
                        all_candidates.append((i, int(move_dist * scale), covered, cand_pos.copy()))

        return all_candidates

    def _greedycov_init_base(self, sensor_pos_np, target_pos_np, target_weights_np,
                              r, b, B, m, n, add_noise=False):
        """GreedyCov 初始化（传感器中心 + 边际增益贪心），支持可选噪声。"""
        import numpy as np
        scale = 10.0

        all_candidates = self._generate_candidates_np(sensor_pos_np, target_pos_np, r, b, m, n, scale)

        sensor_cands = [[] for _ in range(m)]
        for c_idx, (sensor_id, _, _, _) in enumerate(all_candidates):
            sensor_cands[sensor_id].append(c_idx)

        def mask_to_int(bool_mask):
            result = 0
            for j in range(n):
                if bool_mask[j]:
                    result |= (1 << j)
            return result

        def int_weight(mask_int):
            w = 0.0
            for j in range(n):
                if mask_int & (1 << j):
                    w += float(target_weights_np[j])
            return w

        init_masks = [mask_to_int(all_candidates[sensor_cands[i][0]][2]) for i in range(m)]
        cand_masks = [[mask_to_int(all_candidates[c_idx][2]) for c_idx in sensor_cands[i]] for i in range(m)]
        cand_positions = [[all_candidates[c_idx][3] for c_idx in sensor_cands[i]] for i in range(m)]
        cand_costs = [[np.linalg.norm(all_candidates[c_idx][3] - sensor_pos_np[i])
                       for c_idx in sensor_cands[i]] for i in range(m)]

        D = sensor_pos_np.copy()
        assigned_masks = {}
        unassigned = set(range(m))
        remaining_budget = B

        def compute_total_mask():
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

            # 收集所有可行的 (sensor, local_idx, gain)
            gains = []
            for i in list(unassigned):
                for local_idx in range(len(sensor_cands[i])):
                    cost = cand_costs[i][local_idx]
                    if cost > remaining_budget + 1e-6:
                        continue
                    cand_mask = cand_masks[i][local_idx]
                    new_mask = 0
                    for j in unassigned:
                        if j != i:
                            new_mask |= init_masks[j]
                    for sid, msk in assigned_masks.items():
                        new_mask |= msk
                    new_mask |= cand_mask
                    gain = int_weight(new_mask) - current_weight
                    if gain > 0:
                        gains.append((gain, i, local_idx))

            if not gains:
                break

            if add_noise and len(gains) > 1:
                # 噪声机制：按增益降序，从前3中随机选
                gains.sort(key=lambda x: x[0], reverse=True)
                top_k = min(3, len(gains))
                chosen = random.choice(gains[:top_k])
                _, best_sensor, best_local_idx = chosen
            else:
                # 确定性：选最优
                best_sensor = max(gains, key=lambda x: x[0])
                _, best_sensor, best_local_idx = best_sensor

            D[best_sensor] = cand_positions[best_sensor][best_local_idx]
            cost = cand_costs[best_sensor][best_local_idx]
            assigned_masks[best_sensor] = cand_masks[best_sensor][best_local_idx]
            unassigned.discard(best_sensor)
            remaining_budget -= cost
            iteration += 1

        return D

    def _greedycov_init_wtcdl(self):
        """GreedyCov 确定性初始化。"""
        import numpy as np
        sensor_pos_np = self.sensor_pos.numpy()
        target_pos_np = self.target_pos.numpy()
        target_weights_np = self.target_weights.numpy()
        D_np = self._greedycov_init_base(
            sensor_pos_np.copy(), target_pos_np, target_weights_np,
            self.r, self.b, self.B, self.m, self.n, add_noise=False)
        D = torch.from_numpy(D_np).float().to(self.sensor_pos.device)
        D = _enforce_constraints(self._get_dict(), D)
        return D

    def _greedycov_init_wtcdl_with_noise(self):
        """GreedyCov 带噪声初始化（从前3边际增益中随机选）。"""
        import numpy as np
        sensor_pos_np = self.sensor_pos.numpy()
        target_pos_np = self.target_pos.numpy()
        target_weights_np = self.target_weights.numpy()
        D_np = self._greedycov_init_base(
            sensor_pos_np.copy(), target_pos_np, target_weights_np,
            self.r, self.b, self.B, self.m, self.n, add_noise=True)
        D = torch.from_numpy(D_np).float().to(self.sensor_pos.device)
        D = _enforce_constraints(self._get_dict(), D)
        return D

    # ======================== 原有贪心初始化 ========================

    def _greedy_init_wtcdl(self):
        """贪心初始化：按目标权重降序，为每个目标分配最近的未使用传感器。"""
        D = self.sensor_pos.clone()
        covered = set()
        used_sensors = [False] * self.m

        # 目标按权重降序排列
        target_order = list(range(self.n))
        target_order.sort(key=lambda k: self.target_weights[k].item(), reverse=True)

        for target_idx in target_order:
            if target_idx in covered:
                continue

            # 找最近的、未被分配的、且在 b 约束内可达的传感器
            best_sensor = -1
            best_dist = float('inf')
            target_xy = self.target_pos[target_idx]

            for i in range(self.m):
                if used_sensors[i]:
                    continue
                dist = torch.norm(self.sensor_pos[i] - target_xy).item()
                if dist <= self.b + self.r:
                    if dist < best_dist:
                        best_dist = dist
                        best_sensor = i

            if best_sensor >= 0:
                target_xy = self.target_pos[target_idx]
                sensor_xy = self.sensor_pos[best_sensor]
                direction = target_xy - sensor_xy
                dist = torch.norm(direction).item()
                if dist > self.r:
                    # 移动到距目标 r 的位置（刚好覆盖）
                    move_dir = direction / dist
                    D[best_sensor] = target_xy - move_dir * self.r
                # 若 dist <= r，传感器已在覆盖范围内，保持原位

                used_sensors[best_sensor] = True
                covered = _compute_coverage(self._get_dict(), D)

        # 施加约束
        D = _enforce_constraints(self._get_dict(), D)
        return D

    def _greedy_init_wtcdl_with_noise(self):
        """带噪声的贪心初始化：随机跳过部分目标 + 候选池随机选择，增加种群多样性。"""
        D = self.sensor_pos.clone()
        covered = set()
        used_sensors = [False] * self.m

        target_order = list(range(self.n))
        target_order.sort(key=lambda k: self.target_weights[k].item(), reverse=True)

        for target_idx in target_order:
            if target_idx in covered:
                continue

            # 以 0.3 概率随机跳过该目标，打破贪心确定性
            if random.random() < 0.3:
                continue

            candidates = []
            target_xy = self.target_pos[target_idx]

            for i in range(self.m):
                if used_sensors[i]:
                    continue
                dist = torch.norm(self.sensor_pos[i] - target_xy).item()
                if dist <= self.b + self.r:
                    candidates.append((dist, i))

            if candidates:
                # 从距离前 3 的候选中随机选择，引入多样性
                candidates.sort(key=lambda x: x[0])
                top_k = min(3, len(candidates))
                chosen = random.choice(candidates[:top_k])
                best_sensor = chosen[1]

                target_xy = self.target_pos[target_idx]
                sensor_xy = self.sensor_pos[best_sensor]
                direction = target_xy - sensor_xy
                dist = torch.norm(direction).item()
                if dist > self.r:
                    move_dir = direction / dist
                    D[best_sensor] = target_xy - move_dir * self.r

                used_sensors[best_sensor] = True
                covered = _compute_coverage(self._get_dict(), D)

        # 处理剩余的未使用传感器：移向最近的未覆盖目标
        for i in range(self.m):
            if not used_sensors[i]:
                if covered == set(range(self.n)):
                    break  # 所有目标已覆盖
                uncovered = [k for k in range(self.n) if k not in covered]
                if uncovered:
                    nearest = min(uncovered,
                                  key=lambda k: torch.norm(self.sensor_pos[i] - self.target_pos[k]).item())
                    target_xy = self.target_pos[nearest]
                    direction = target_xy - self.sensor_pos[i]
                    dist = torch.norm(direction).item()
                    move_dist = min(self.b, max(0, dist - self.r))
                    if move_dist > 0:
                        move_dir = direction / dist
                        D[i] = self.sensor_pos[i] + move_dir * move_dist
                    covered = _compute_coverage(self._get_dict(), D)

        D = _enforce_constraints(self._get_dict(), D)
        return D

    def _get_dict(self):
        """返回字典格式的数据，供算子使用。"""
        return {
            'sensor_pos': self.sensor_pos, 'target_pos': self.target_pos,
            'target_weights': self.target_weights, 'r': self.r,
            'b': self.b, 'B': self.B, 'm': self.m, 'n': self.n
        }

    def _compute_weight_covered(self, D):
        """计算传感器位置 D 所覆盖的目标总权重。"""
        covered = _compute_coverage(self._get_dict(), D)
        return sum(self.target_weights[k].item() for k in covered)

    def _same_solution(self, D1, D2):
        """判断两个解是否覆盖完全相同的一组目标。"""
        cov1 = _compute_coverage(self._get_dict(), D1)
        cov2 = _compute_coverage(self._get_dict(), D2)
        return cov1 == cov2

    def reset(self):
        """初始化种群并返回初始状态。
        
        种群 = [GreedyCov(确定), GreedyCov(噪声1), GreedyCov(噪声2), GreedyCov(噪声3)]
        """
        if self.batch_size == 1:
            self.D_pop = [self._greedycov_init_wtcdl()]
        else:
            self.D_pop = [self._greedycov_init_wtcdl()]
            for _ in range(self.batch_size - 1):
                self.D_pop.append(self._greedycov_init_wtcdl_with_noise())

        # 精英解 = 当前种群中覆盖权重最高的解
        best_idx = max(range(self.batch_size),
                       key=lambda i: self._compute_weight_covered(self.D_pop[i]))
        self.D_elite = self.D_pop[best_idx].clone()
        self.D_best_ever = self.D_elite.clone()

        elite_weight = self._compute_weight_covered(self.D_elite)
        self.T = elite_weight / 10.0  # 初始温度与精英权重成正比
        self.step_count = 0
        self.done = False
        self.debug_logs = []

        return self._get_batch_state()

    def step(self, batch_action_d, batch_action_r):
        """执行一轮 ALNS 迭代：对种群中每个个体应用破坏-修复算子，使用 SA 接受准则。"""
        rewards = []
        elite_weight_before = self._compute_weight_covered(self.D_elite)

        # 调试日志：本步的 per-individual 记录
        step_logs = [] if self.debug else None

        for i in range(self.batch_size):
            op_d = DESTROY_OPS[batch_action_d[i]]
            op_r = REPAIR_OPS[batch_action_r[i]]

            data_dict = self._get_dict()

            # 破坏阶段
            if op_d.__name__ == 'crossover_blend':
                D_partial = op_d(data_dict, self.D_pop[i], self.D_elite)
            else:
                D_partial = op_d(data_dict, self.D_pop[i])

            # 修复阶段
            D_cand = op_r(data_dict, D_partial)

            # 施加 b 和 B 约束
            D_cand = _enforce_constraints(data_dict, D_cand)

            prev_weight = self._compute_weight_covered(self.D_pop[i])
            new_weight = self._compute_weight_covered(D_cand)
            delta_W = new_weight - prev_weight

            # SA 接受准则
            accepted = False
            accept_log = ''
            if delta_W > 0:
                accepted = True
                accept_log = '直接接受(ΔW>0)'
            elif self.T > 1e-12 and delta_W < 0:
                prob = math.exp(delta_W / self.T)
                if random.random() < prob:
                    accepted = True
                    accept_log = f'SA接受(ΔW<0, prob={prob:.4f})'
                else:
                    accept_log = f'SA拒绝(ΔW<0, prob={prob:.4f})'
            else:
                accept_log = 'ΔW=0, 拒绝'

            if accepted:
                self.D_pop[i] = D_cand

                # 基础归一化增量（放大 10 倍）
                norm_delta = (delta_W / max(1.0, self.total_weight)) * 10.0

                if delta_W > 0:
                    reward = norm_delta
                    elite_component = 0.0
                    elite_flag = False
                    if new_weight > elite_weight_before:
                        elite_gain = (new_weight - elite_weight_before) / max(1.0, self.total_weight)
                        elite_component = (elite_gain * 50.0) + 1.0
                        reward += elite_component
                        elite_flag = True

                    if self.debug:
                        step_logs.append({
                            'idx': i, 'op_d': op_d.__name__, 'op_r': op_r.__name__,
                            'prev_W': round(prev_weight, 2), 'new_W': round(new_weight, 2),
                            'delta_W': round(delta_W, 2), 'T': round(self.T, 4),
                            'accept': accept_log, 'case': '改进',
                            'norm_delta': round(norm_delta, 4),
                            'elite_flag': elite_flag,
                            'elite_comp': round(elite_component, 4) if elite_flag else 0,
                            'reward': round(reward, 4),
                        })
                else:
                    reward = norm_delta + 0.1

                    if self.debug:
                        step_logs.append({
                            'idx': i, 'op_d': op_d.__name__, 'op_r': op_r.__name__,
                            'prev_W': round(prev_weight, 2), 'new_W': round(new_weight, 2),
                            'delta_W': round(delta_W, 2), 'T': round(self.T, 4),
                            'accept': accept_log, 'case': 'SA退化探索',
                            'norm_delta': round(norm_delta, 4),
                            'elite_flag': False, 'elite_comp': 0,
                            'reward': round(reward, 4),
                        })
            else:
                reward = -0.5

                if self.debug:
                    step_logs.append({
                        'idx': i, 'op_d': op_d.__name__, 'op_r': op_r.__name__,
                        'prev_W': round(prev_weight, 2), 'new_W': round(new_weight, 2),
                        'delta_W': round(delta_W, 2), 'T': round(self.T, 4),
                        'accept': accept_log, 'case': '被拒绝',
                        'norm_delta': 0, 'elite_flag': False, 'elite_comp': 0,
                        'reward': -0.5,
                    })

            rewards.append(float(reward))

        if self.debug:
            self.debug_logs.append(step_logs)

        # 更新精英解
        best_idx = max(range(self.batch_size),
                       key=lambda i: self._compute_weight_covered(self.D_pop[i]))
        self.D_elite = self.D_pop[best_idx].clone()

        # 保留最佳历史解：SA 与后补算子可能降级，确保 best_ever 不丢失
        elite_w = self._compute_weight_covered(self.D_elite)
        best_w = self._compute_weight_covered(self.D_best_ever)
        if elite_w > best_w:
            self.D_best_ever = self.D_elite.clone()

        # 推理侧后补优化：对种群每个个体执行传感器旋转优化
        if self.post_optimize:
            self._post_optimize_population()

        # 降温
        self.T *= self.T_alpha
        self.step_count += 1
        self.done = (self.step_count >= self.max_steps) or (self.T < self.T_min)

        rewards_tensor = torch.tensor(rewards, dtype=torch.float32)
        info = {
            'elite_weight': self._compute_weight_covered(self.D_elite),
            'T': self.T,
        }

        return self._get_batch_state(), rewards_tensor, self.done, info

    def _post_optimize_population(self):
        """推理侧后补优化：对种群每个个体先执行传感器旋转优化，
        再执行链路滑动优化（若启用）。
        """
        data_dict = self._get_dict()
        for i in range(self.batch_size):
            self.D_pop[i] = rotate_sensor_optimize(
                data_dict, self.D_pop[i],
                top_fraction=self.post_optimize_fraction)
            if self.post_optimize_2:
                self.D_pop[i] = slide_sensor_optimize(
                    data_dict, self.D_pop[i],
                    top_fraction=self.post_optimize_fraction)

        # 更新精英解
        best_idx = max(range(self.batch_size),
                       key=lambda i: self._compute_weight_covered(self.D_pop[i]))
        self.D_elite = self.D_pop[best_idx].clone()

        # 后补算子可能降级，保留最佳历史解
        elite_w = self._compute_weight_covered(self.D_elite)
        if elite_w > self._compute_weight_covered(self.D_best_ever):
            self.D_best_ever = self.D_elite.clone()

    def print_debug_log(self):
        """打印所有步骤的奖励计算详细日志。"""
        if not self.debug_logs:
            print('[debug] 无日志（debug=False 或未运行 step）')
            return

        print(f'\n{"="*110}')
        print(f'  奖惩函数调试日志 (total_weight={self.total_weight:.1f})')
        print(f'{"="*110}')

        for step_idx, step_logs in enumerate(self.debug_logs):
            print(f'\n--- Step {step_idx+1} (T={self.T / (self.T_alpha ** (len(self.debug_logs)-step_idx)):.2f})'
                  f' {"-"*80}')
            for log in step_logs:
                case = log['case']
                marker = {
                    '改进': '+',
                    'SA退化探索': '~',
                    '被拒绝': 'X',
                }.get(case, '?')

                print(f'  [{marker}] idx={log["idx"]:2d}  '
                      f'op=({log["op_d"]:20s},{log["op_r"]:22s})  '
                      f'W: {log["prev_W"]:7.1f} -> {log["new_W"]:7.1f}  '
                      f'ΔW={log["delta_W"]:7.1f}  '
                      f'norm={log["norm_delta"]:7.4f}  '
                      f'reward={log["reward"]:8.4f}  '
                      f'[{log["accept"]}]', end='')
                if log['elite_flag']:
                    print(f'  *** ELITE BREAKTHROUGH (elite_comp={log["elite_comp"]:.4f}) ***')
                else:
                    print()

            # 统计本步
            counts = {'改进': 0, 'SA退化探索': 0, '被拒绝': 0}
            total_r = 0.0
            for log in step_logs:
                counts[log['case']] += 1
                total_r += log['reward']
            elite_flags = sum(1 for l in step_logs if l['elite_flag'])
            print(f'  {"─"*100}')
            print(f'  Step 汇总: 改进={counts["改进"]}, '
                  f'SA退化探索={counts["SA退化探索"]}, '
                  f'被拒绝={counts["被拒绝"]}, '
                  f'精英突破={elite_flags}, '
                  f'奖励均值={total_r/len(step_logs):.4f}, '
                  f'奖励总和={total_r:.4f}')
        print(f'\n{"="*110}\n')

    def get_debug_log(self):
        """返回原始调试日志列表。"""
        return self.debug_logs

    def _get_batch_state(self):
        """将种群状态编码为 tensor，供策略网络使用。"""
        # cover: [B, n] — 每个目标是否被覆盖
        cover = torch.zeros(self.batch_size, self.n, dtype=torch.float32)
        weight_ratios = torch.zeros(self.batch_size, dtype=torch.float32)

        # sensor_pos_batch: [B, m, 2] — 种群中每个个体的实时传感器坐标
        sensor_pos_batch = torch.zeros(self.batch_size, self.m, 2, dtype=torch.float32)

        data_dict = self._get_dict()
        for i in range(self.batch_size):
            covered = _compute_coverage(data_dict, self.D_pop[i])
            for k in covered:
                cover[i, k] = 1.0
            weight_ratios[i] = self._compute_weight_covered(self.D_pop[i]) / max(1.0, self.total_weight)

            # 导出当前个体的真实物理坐标
            sensor_pos_batch[i] = self.D_pop[i].clone()

        return {
            'cover': cover,
            'weight_ratio': weight_ratios,
            'elite_weight': self._compute_weight_covered(self.D_elite),
            'sensor_pos_batch': sensor_pos_batch,
        }

    def get_state(self):
        return self._get_batch_state()

    def is_done(self):
        return self.done
