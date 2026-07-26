# GNN-WTCDL Agent — 动态物理场流转 (Dynamic Physical Field Flow)
#
# 关键改变: _build_batched_graph 不再使用静态 data_dict['sensor_pos']，
# 而是接收 env 每步暴露的 sensor_pos_batch [B, m, 2]（实时传感器坐标），
# 用于计算动态节点特征和高斯 RBF 边特征，贯穿 PPO 采样 + 回放全链路。

import random
import torch
import torch.nn.functional as F
from env.environment import MaxWTCDLMemeticEnv  # ALNS environment

# ---- Sanity check 状态 ----
_edge_attr_stats_printed = False


class PPOAgent:
    """WTCDL 算子调度的 PPO-CLIP 智能体（GNN-WTCDL 架构 + 动态物理场）。

    与旧版区别: 图构建使用 env 每步暴露的实时传感器坐标，
    GATv2Conv 的 edge_attr 在每个 ALNS step 后随 D_pop 更新而动态变化。
    """

    def __init__(self, policy_net, lr=3e-4, weight_decay=1e-5, clip_grad_norm=0.5,
                 device='cpu', gamma=0.99, gae_lambda=0.95, clip_epsilon=0.2,
                 critic_loss_coef=0.5, entropy_coef=0.01, batch_size=8, ppo_epochs=2,
                 pop_size=32, max_steps=12, T_alpha=0.95, T_min=0.01,
                 env_debug=False, post_optimize_fraction=0.5,
                 post_optimize=False, post_optimize_2=False):
        self.policy_net = policy_net
        self.optimizer = torch.optim.Adam(policy_net.parameters(), lr=lr, weight_decay=weight_decay)
        self.clip_grad_norm = clip_grad_norm
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.critic_loss_coef = critic_loss_coef
        self.entropy_coef = entropy_coef
        self.batch_size = batch_size
        self.ppo_epochs = ppo_epochs
        self.pop_size = pop_size
        self.max_steps = max_steps
        self.T_alpha = T_alpha
        self.T_min = T_min
        self.env_debug = env_debug
        self.post_optimize_fraction = post_optimize_fraction
        self.post_optimize = post_optimize
        self.post_optimize_2 = post_optimize_2

    def _build_batched_graph(self, data_dict, cover_batch, sensor_pos_batch):
        """为 B 个个体构建带实时覆盖状态和动态边特征的批量二部图。

        Args:
            data_dict:      WTCDL 问题字典（m, n, r, target_pos, target_weights）
            cover_batch:    [B, n] 每个个体的目标覆盖状态
            sensor_pos_batch: [B, m, 2] 每个个体的**实时**传感器坐标

        返回:
            x_batched:              [B*(m+n), 5]   (pos_x, pos_y, is_target, weight_norm, cover_state)
            edge_index_batched:     [2, B*m*n]
            edge_attr_batched:      [B*m*n, 1]    动态高斯 RBF 距离
            batch_vec:              [B*(m+n)]
        """
        global _edge_attr_stats_printed
        m = data_dict['m']
        n = data_dict['n']
        r = float(data_dict['r'])
        B = cover_batch.size(0)
        num_nodes_per_graph = m + n

        # 目标坐标和权重是静态的
        target_pos = data_dict['target_pos'].to(self.device)         # [n, 2]
        target_weights = data_dict['target_weights'].to(self.device) # [n]

        x_list = []
        edge_attr_list = []
        edge_list = []

        # 1. 基础拓扑连接：构建双向边 (Bidirectional)
        # 传感器→目标 + 目标→传感器，打通信息闭环
        src = torch.arange(m, device=self.device).repeat_interleave(n)
        dst = torch.arange(m, m + n, device=self.device).repeat(m)
        edge_index_single = torch.cat([
            torch.stack([src, dst], dim=0),
            torch.stack([dst, src], dim=0),  # 目标到传感器的反向信息流
        ], dim=1)  # [2, 2*m*n]

        # 目标 z-score 标准化（全局常量，只算一次）
        target_mean = target_pos.mean(dim=0)
        target_std = target_pos.std(dim=0) + 1e-5

        for i in range(B):
            # [关键改变] 提取当前个体 i 的动态传感器坐标
            current_sensor_pos = sensor_pos_batch[i].to(self.device)  # [m, 2]

            # -- 1. 动态构建节点特征 (5 维)，z-score 归一化坐标 --
            # 传感器节点: [pos_x, pos_y, is_target=0, weight=0, cover_state=0]
            safe_sensor_pos = (current_sensor_pos - current_sensor_pos.mean(dim=0)) / (current_sensor_pos.std(dim=0) + 1e-5)
            sensor_features = torch.cat([
                safe_sensor_pos,                               # z-score 归一化动态坐标
                torch.zeros(m, 2, device=self.device),         # [is_target=0, weight=0]
                torch.zeros(m, 1, device=self.device),         # cover_state (占位)
            ], dim=-1)  # [m, 5]

            # 目标节点: [pos_x, pos_y, is_target=1, weight/10, cover_state]
            safe_target_pos = (target_pos - target_mean) / target_std
            target_features = torch.cat([
                safe_target_pos,                               # z-score 归一化静态坐标
                torch.ones(n, 1, device=self.device),          # is_target=1
                (target_weights / 10.0).unsqueeze(-1),         # weight_norm
                cover_batch[i].unsqueeze(-1)                   # 动态 cover 状态
            ], dim=-1)  # [n, 5]

            x_list.append(torch.cat([sensor_features, target_features], dim=0))

            # -- 2. 动态构建高斯边特征（适配双向边）--
            sensor_coords = current_sensor_pos[src]            # [m*n, 2]
            target_coords = target_pos[dst - m]                # [m*n, 2]
            dist = torch.norm(sensor_coords - target_coords, dim=1)
            edge_attr = torch.exp(-(dist ** 2) / (2.0 * (r ** 2))).unsqueeze(-1)  # [m*n, 1]
            # 复制一份给反向边: [2*m*n, 1]
            edge_attr_bidir = torch.cat([edge_attr, edge_attr], dim=0)
            edge_attr_list.append(edge_attr_bidir)

            # -- 3. 边索引偏移 --
            edge_list.append(edge_index_single + i * num_nodes_per_graph)

        # ---- Sanity Check: 首次构建时打印 edge_attr 统计 ----
        if not _edge_attr_stats_printed:
            ea = edge_attr_list[0]  # 取第一个个体的
            print(f'\n[GNN-WTCDL Sanity Check] Dynamic edge_attr stats: '
                  f'mean={ea.mean().item():.4f}, std={ea.std().item():.4f}, '
                  f'min={ea.min().item():.6f}, max={ea.max().item():.4f}, '
                  f'r={r}')
            _edge_attr_stats_printed = True

        x_batched = torch.cat(x_list, dim=0)
        edge_index_batched = torch.cat(edge_list, dim=1)
        edge_attr_batched = torch.cat(edge_attr_list, dim=0)
        batch_vec = torch.arange(B, device=self.device).repeat_interleave(num_nodes_per_graph)

        return x_batched, edge_index_batched, edge_attr_batched, batch_vec

    def _build_batched_graph_from_states(self, data_dict, cover_states, sensor_pos_states, device=None):
        """从存储的覆盖状态和传感器坐标轨迹重放构建批量图（用于 ppo_update 回放）。

        Args:
            data_dict:          WTCDL 问题字典
            cover_states:       list of [n] tensors, 长度 T
            sensor_pos_states:  list of [m, 2] tensors, 长度 T

        返回:
            x_batched, edge_index_batched, edge_attr_batched, batch_vec
        """
        if device is None:
            device = self.device
        m = data_dict['m']
        n = data_dict['n']
        r = float(data_dict['r'])
        T = len(cover_states)
        assert T == len(sensor_pos_states), f"cover_states({T}) != sensor_pos_states({len(sensor_pos_states)})"
        num_nodes_per_graph = m + n

        target_pos = data_dict['target_pos'].to(device)         # [n, 2]
        target_weights = data_dict['target_weights'].to(device) # [n]

        x_list = []
        edge_attr_list = []
        edge_list = []

        src = torch.arange(m, device=device).repeat_interleave(n)
        dst = torch.arange(m, m + n, device=device).repeat(m)
        edge_index_single = torch.cat([
            torch.stack([src, dst], dim=0),
            torch.stack([dst, src], dim=0),  # 目标到传感器的反向信息流
        ], dim=1)  # [2, 2*m*n]

        # 目标 z-score 标准化
        target_mean = target_pos.mean(dim=0)
        target_std = target_pos.std(dim=0) + 1e-5

        for t in range(T):
            current_sensor_pos = sensor_pos_states[t].to(device)  # [m, 2]
            cover_t = cover_states[t].to(device)                   # [n]

            safe_sensor_pos = (current_sensor_pos - current_sensor_pos.mean(dim=0)) / (current_sensor_pos.std(dim=0) + 1e-5)
            sensor_features = torch.cat([
                safe_sensor_pos,
                torch.zeros(m, 2, device=device),
                torch.zeros(m, 1, device=device),
            ], dim=-1)

            safe_target_pos = (target_pos - target_mean) / target_std
            target_features = torch.cat([
                safe_target_pos,
                torch.ones(n, 1, device=device),
                (target_weights / 10.0).unsqueeze(-1),
                cover_t.unsqueeze(-1),
            ], dim=-1)

            x_list.append(torch.cat([sensor_features, target_features], dim=0))

            sensor_coords = current_sensor_pos[src]
            target_coords = target_pos[dst - m]
            dist = torch.norm(sensor_coords - target_coords, dim=1)
            edge_attr = torch.exp(-(dist ** 2) / (2.0 * (r ** 2))).unsqueeze(-1)
            edge_attr_bidir = torch.cat([edge_attr, edge_attr], dim=0)  # [2*m*n, 1]
            edge_attr_list.append(edge_attr_bidir)

            edge_list.append(edge_index_single + t * num_nodes_per_graph)

        x_batched = torch.cat(x_list, dim=0)       # [T*(m+n), 5]
        edge_index_batched = torch.cat(edge_list, dim=1)  # [2, T*m*n]
        edge_attr_batched = torch.cat(edge_attr_list, dim=0)  # [T*m*n, 1]
        batch_vec = torch.arange(T, device=device).repeat_interleave(num_nodes_per_graph)

        return x_batched, edge_index_batched, edge_attr_batched, batch_vec

    def run_episode(self, data_dict, training=True):
        """在单个问题实例上运行一次种群 ALNS 回合。"""
        env = MaxWTCDLMemeticEnv(data_dict, batch_size=self.pop_size,
                                  max_steps=self.max_steps,
                                  T_alpha=self.T_alpha, T_min=self.T_min,
                                  debug=self.env_debug,
                                  post_optimize=self.post_optimize,
                                  post_optimize_fraction=self.post_optimize_fraction,
                                  post_optimize_2=self.post_optimize_2)
        state = env.reset()
        B = self.pop_size

        if training:
            trajectories = [{
                'log_probs_d': [], 'log_probs_r': [], 'values': [], 'rewards': [],
                'entropies_d': [], 'entropies_r': [], 'actions_d': [], 'actions_r': [],
                'cover_states': [],
                'sensor_pos_states': [],  # [核心新增] 实时传感器坐标轨迹
                'data_dict': data_dict,
                'elite_weight': None,
            } for _ in range(B)]

        while not env.is_done():
            cover_batch = state['cover'].to(self.device)
            sensor_pos_batch = state['sensor_pos_batch'].to(self.device)  # 提取实时坐标

            x_batched, edge_index_batched, edge_attr_batched, batch_vec = self._build_batched_graph(
                data_dict, cover_batch, sensor_pos_batch
            )

            prob_d, prob_r, values = self.policy_net(
                x_batched, edge_index_batched, edge_attr_batched, batch_vec
            )

            if training:
                dist_d = torch.distributions.Categorical(prob_d)
                dist_r = torch.distributions.Categorical(prob_r)
                action_d = dist_d.sample()
                action_r = dist_r.sample()
                log_prob_d = dist_d.log_prob(action_d)
                log_prob_r = dist_r.log_prob(action_r)
                entropy_d = dist_d.entropy()
                entropy_r = dist_r.entropy()

                for i in range(B):
                    trajectories[i]['cover_states'].append(cover_batch[i].clone())
                    trajectories[i]['sensor_pos_states'].append(sensor_pos_batch[i].clone())  # 实时落盘
                    trajectories[i]['log_probs_d'].append(log_prob_d[i].detach())
                    trajectories[i]['log_probs_r'].append(log_prob_r[i].detach())
                    trajectories[i]['values'].append(values[i].squeeze().detach())
                    trajectories[i]['entropies_d'].append(entropy_d[i].detach())
                    trajectories[i]['entropies_r'].append(entropy_r[i].detach())
                    trajectories[i]['actions_d'].append(action_d[i].item())
                    trajectories[i]['actions_r'].append(action_r[i].item())
            else:
                action_d = prob_d.argmax(dim=-1)
                action_r = prob_r.argmax(dim=-1)

            actions_d_list = action_d.tolist()
            actions_r_list = action_r.tolist()
            state, rewards, done, info = env.step(actions_d_list, actions_r_list)

            if training:
                for i in range(B):
                    trajectories[i]['rewards'].append(rewards[i].item())

        if training:
            for i in range(B):
                trajectories[i]['elite_weight'] = info['elite_weight']
            return trajectories
        else:
            from env.operators import _compute_coverage
            best_weight = env._compute_weight_covered(env.D_best_ever)
            covered = _compute_coverage(env._get_dict(), env.D_best_ever)
            return {
                'elite_weight': best_weight,
                'elite_solution': env.D_best_ever.clone(),
                'num_covered': len(covered),
            }

    def _compute_gae(self, rewards, values, gamma, gae_lambda):
        """广义优势估计（GAE）。"""
        values_with_bootstrap = values + [0.0]
        advantages = []
        gae = 0.0
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + gamma * values_with_bootstrap[t + 1] - values_with_bootstrap[t]
            gae = delta + gamma * gae_lambda * gae
            advantages.insert(0, gae)
        advantages = torch.tensor(advantages, dtype=torch.float32)
        returns = advantages + torch.tensor(values, dtype=torch.float32)
        return advantages, returns

    def ppo_update(self, batch_trajectories):
        """PPO-CLIP 更新（动态物理场回放）。"""
        all_log_probs_d = []
        all_log_probs_r = []
        all_entropies_d = []
        all_entropies_r = []
        all_advantages = []
        all_returns = []

        for traj in batch_trajectories:
            log_probs_d = traj['log_probs_d']
            log_probs_r = traj['log_probs_r']
            values = [v.item() for v in traj['values']]
            rewards = traj['rewards']
            entropies_d = traj['entropies_d']
            entropies_r = traj['entropies_r']

            advantages, returns = self._compute_gae(rewards, values, self.gamma, self.gae_lambda)

            all_log_probs_d.extend(log_probs_d)
            all_log_probs_r.extend(log_probs_r)
            all_entropies_d.extend(entropies_d)
            all_entropies_r.extend(entropies_r)
            all_advantages.append(advantages)
            all_returns.append(returns)

        all_log_probs_d = torch.stack(all_log_probs_d).to(self.device)
        all_log_probs_r = torch.stack(all_log_probs_r).to(self.device)
        all_advantages = torch.cat(all_advantages).to(self.device)
        all_returns = torch.cat(all_returns).to(self.device)
        all_entropies_d = torch.stack(all_entropies_d).to(self.device)
        all_entropies_r = torch.stack(all_entropies_r).to(self.device)

        if all_advantages.numel() > 1:
            all_advantages = (all_advantages - all_advantages.mean()) / (all_advantages.std() + 1e-8)

        old_log_probs = all_log_probs_d + all_log_probs_r

        total_loss_val = 0.0
        for _ in range(self.ppo_epochs):
            new_log_probs_d_all = []
            new_log_probs_r_all = []
            new_values_all = []

            for traj in batch_trajectories:
                data_dict = traj['data_dict']
                cover_states = traj['cover_states']
                sensor_pos_states = traj['sensor_pos_states']  # 取出坐标轨迹

                # 调用新签名的方法复原物理场
                x_batched, edge_index_batched, edge_attr_batched, batch_vec = \
                    self._build_batched_graph_from_states(data_dict, cover_states, sensor_pos_states)

                prob_d, prob_r, value = self.policy_net(
                    x_batched, edge_index_batched, edge_attr_batched, batch_vec
                )

                a_d = torch.tensor(traj['actions_d'], dtype=torch.long, device=self.device)
                a_r = torch.tensor(traj['actions_r'], dtype=torch.long, device=self.device)

                dist_d = torch.distributions.Categorical(prob_d)
                dist_r = torch.distributions.Categorical(prob_r)

                new_log_probs_d_all.append(dist_d.log_prob(a_d))
                new_log_probs_r_all.append(dist_r.log_prob(a_r))
                new_values_all.append(value.squeeze(-1))

            new_log_probs_d = torch.cat(new_log_probs_d_all)
            new_log_probs_r = torch.cat(new_log_probs_r_all)
            new_values = torch.cat(new_values_all)
            new_log_probs = new_log_probs_d + new_log_probs_r

            ratio = torch.exp(new_log_probs - old_log_probs)
            surr1 = ratio * all_advantages
            surr2 = torch.clamp(ratio, 1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon) * all_advantages
            actor_loss = -torch.min(surr1, surr2).mean()

            critic_loss = 0.5 * F.mse_loss(new_values, all_returns)
            entropy = (all_entropies_d + all_entropies_r).mean()
            total_loss = actor_loss + self.critic_loss_coef * critic_loss - self.entropy_coef * entropy

            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), self.clip_grad_norm)
            self.optimizer.step()
            total_loss_val += total_loss.item()

        return total_loss_val / self.ppo_epochs

    def train_epoch(self, data_list):
        """在问题实例列表上训练一个 epoch。"""
        data_list = list(data_list)
        random.shuffle(data_list)
        all_trajectories = []
        total_elite_weight = 0

        for idx, data_dict in enumerate(data_list):
            trajs = self.run_episode(data_dict, training=True)
            all_trajectories.extend(trajs)
            total_elite_weight += trajs[0]['elite_weight']
            if (idx + 1) % 2 == 0 or idx == 0:
                print(f'  [{idx+1}/{len(data_list)}]', flush=True, end=' ')

        print(flush=True)

        avg_elite_weight = total_elite_weight / len(data_list)

        total_loss = 0.0
        num_batches = 0
        num_graphs = len(data_list)
        for i in range(0, num_graphs, self.batch_size):
            batch_graphs = min(self.batch_size, num_graphs - i)
            start = i * self.pop_size
            end = start + batch_graphs * self.pop_size
            batch = all_trajectories[start:end]
            loss = self.ppo_update(batch)
            total_loss += loss
            num_batches += 1

        avg_loss = total_loss / max(num_batches, 1)
        return avg_loss, avg_elite_weight

    def evaluate(self, data_list):
        """评估（贪心解码）。"""
        total_elite_weight = 0
        total_max_weight = 0
        for data_dict in data_list:
            result = self.run_episode(data_dict, training=False)
            total_elite_weight += result['elite_weight']
            total_max_weight += data_dict['target_weights'].sum().item()

        avg_elite_weight = total_elite_weight / len(data_list)
        avg_coverage_ratio = total_elite_weight / max(1.0, total_max_weight)
        return avg_elite_weight, avg_coverage_ratio

    def evaluate_detailed(self, data_list):
        """评估并返回 per-instance 详细结果。"""
        total_elite_weight = 0
        total_max_weight = 0
        per_instance = []

        for data_dict in data_list:
            result = self.run_episode(data_dict, training=False)
            total_elite_weight += result['elite_weight']
            total_max_weight += data_dict['target_weights'].sum().item()
            per_instance.append({
                'elite_weight': result['elite_weight'],
                'num_covered': result['num_covered'],
                'total_weight': data_dict['target_weights'].sum().item(),
                'sensor_positions': result['elite_solution'].cpu().tolist(),
            })

        avg_elite_weight = total_elite_weight / len(data_list)
        avg_coverage_ratio = total_elite_weight / max(1.0, total_max_weight)
        return avg_elite_weight, avg_coverage_ratio, per_instance
