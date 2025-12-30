import gym
from gym import spaces
import numpy as np
from dataclasses import dataclass
from typing import List


# ======================================================
# DATA DEFINITIONS
# ======================================================

@dataclass
class Node:
    name: str
    capacity_cpu: float
    base_latency: float
    type_id: int  # 0=S, 1=M, 2=L, 3=XL


@dataclass
class Task:
    required_cpu: float
    duration: int
    deadline: int
    task_type: int
    arrival_time: int


# ======================================================
# ENVIRONMENT
# ======================================================

class ResourceEnv(gym.Env):
    metadata = {"render.modes": ["human"]}

    def __init__(
        self,
        max_queue_size=20,
        max_steps=1000,
        task_arrival_prob=0.9,
        seed=None,
    ):
        super().__init__()

        self.rng = np.random.default_rng(seed)
        self.max_queue_size = max_queue_size
        self.max_steps = max_steps
        self.task_arrival_prob = task_arrival_prob

        # ======================================================
        # BASE NODE TEMPLATES (for autoscaling)
        # ======================================================
        self.node_templates = [
            Node("SmallNode", 4, 1.0, 0),
            Node("MediumNode", 10, 2.0, 1),
            Node("LargeNode", 20, 4.0, 2),
            Node("XLNode", 32, 8.0, 3),
        ]

        # Initial cluster (static at first)
        self.nodes: List[Node] = [t for t in self.node_templates]

        self.running_tasks = [[] for _ in range(len(self.nodes))]
        self.task_queue: List[Task] = []
        self.current_step = 0

        # ======================================================
        # METRICS
        # ======================================================
        self.total_arrived = 0
        self.total_completed = 0
        self.total_dropped = 0
        self.total_deadline_violations = 0
        self.total_latency = 0.0
        self.util_samples = []
        self.scale_events = 0

        # ======================================================
        # STATE SPACES
        # ======================================================
        self.node_feat_dim = 3
        self.task_feat_dim = 5
        self.max_nodes = 12  # cluster cap to avoid infinite growth

        obs_dim = (
            self.max_nodes * self.node_feat_dim
            + self.max_queue_size * self.task_feat_dim
            + 2  # time + num_nodes
        )

        self.observation_space = spaces.Box(
            low=0, high=1, shape=(obs_dim,), dtype=np.float32
        )

        # ACTIONS:
        # 0–3 assign tasks to nodes
        # 4 drop
        # 5 wait
        # 6–9 add nodes (S,M,L,XL)
        # 10–13 remove nodes (S,M,L,XL)
        self.action_space = spaces.Discrete(14)

        # normalizers
        self.max_capacity_cpu = max(t.capacity_cpu for t in self.node_templates)
        self.max_task_duration = 30
        self.max_task_deadline = 60
        self.max_possible_latency = 60

    # ======================================================
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)

        self.nodes = [t for t in self.node_templates]  # reset cluster
        self.running_tasks = [[] for _ in range(len(self.nodes))]
        self.task_queue = []
        self.current_step = 0
        self.scale_events = 0

        self.total_arrived = 0
        self.total_completed = 0
        self.total_dropped = 0
        self.total_deadline_violations = 0
        self.total_latency = 0.0
        self.util_samples = []

        for _ in range(3):
            self._maybe_generate_task(force=True)

        return self._get_obs(), {}

    # ======================================================
    def step(self, action):
        reward = 0.0
        
        # ======================================================
        # SCHEDULING ACTIONS (0–5)
        # ======================================================
        if action < 6:
            reward += self._handle_scheduling(action)

        # ======================================================
        # AUTOSCALING: ADD NODE (6–9)
        # ======================================================
        elif 6 <= action <= 9:
            reward += self._handle_scale_up(action - 6)

        # ======================================================
        # AUTOSCALING: REMOVE NODE (10–13)
        # ======================================================
        else:
            reward += self._handle_scale_down(action - 10)

        # ======================================================
        # TIME PROGRESSION
        # ======================================================
        self._advance_time()

        # ======================================================
        # TERMINATION
        # ======================================================
        terminated = self.current_step >= self.max_steps
        info = self._compute_metrics(terminated)

        return self._get_obs(), reward, terminated, False, info

    # ------------------------------------------------------
    def _handle_scheduling(self, action):
        reward = 0
        if not self.task_queue:
            return -0.02  
        
        task = self.task_queue[0]

        # Assign
        if action < 4:
            if action >= len(self.nodes):
                return -1.0 
            
            node = self.nodes[action]
            used_cpu = sum(t["task"].required_cpu for t in self.running_tasks[action])
            free_cpu = node.capacity_cpu - used_cpu

            if free_cpu < task.required_cpu:
                self.total_dropped += 1
                return -2.0

            # success
            self.task_queue.pop(0)
            self.running_tasks[action].append(
                {"task": task, "remaining": task.duration}
            )

            # rewards
            reward += 1.0
            reward += (1 - task.required_cpu / node.capacity_cpu)

            # latency handling
            finish = self.current_step + task.duration
            latency = finish - task.arrival_time
            violation = latency > task.deadline

            self.total_completed += 1
            self.total_latency += latency

            if violation:
                self.total_deadline_violations += 1
                reward -= 3.0
            else:
                reward += 3.0

        # Drop
        elif action == 4:
            self.task_queue.pop(0)
            self.total_dropped += 1
            reward -= 1.5

        # Wait
        else:
            reward -= 0.01

        return reward

    # ------------------------------------------------------
    def _handle_scale_up(self, node_type):
        if len(self.nodes) >= self.max_nodes:
            return -2.0  # penalty: cluster limit

        new_node = self.node_templates[node_type]
        self.nodes.append(new_node)
        self.running_tasks.append([])
        self.scale_events += 1

        return -0.5  # small cost

    # ------------------------------------------------------
    def _handle_scale_down(self, node_type):
        for i, node in enumerate(self.nodes):
            if node.type_id == node_type and len(self.running_tasks[i]) == 0:
                # remove node
                self.nodes.pop(i)
                self.running_tasks.pop(i)
                self.scale_events += 1
                return +0.5  # reward removing idle nodes

        return -1.0  # couldn't remove

    # ------------------------------------------------------
    def _advance_time(self):
        self.current_step += 1

        for i in range(len(self.nodes)):
            new_list = []
            for t in self.running_tasks[i]:
                t["remaining"] -= 1
                if t["remaining"] > 0:
                    new_list.append(t)
            self.running_tasks[i] = new_list

        self._maybe_generate_task()

        # compute utilization
        if len(self.nodes) > 0:
            util = np.mean([
                sum(t["task"].required_cpu for t in self.running_tasks[i]) / self.nodes[i].capacity_cpu
                for i in range(len(self.nodes))
            ])
            self.util_samples.append(util)

    # ======================================================
    def _maybe_generate_task(self, force=False):
        if not force and self.rng.random() > self.task_arrival_prob:
            return

        if len(self.task_queue) >= self.max_queue_size:
            return

        required_cpu = float(self.rng.uniform(1.0, 6.0))
        duration = int(self.rng.integers(5, self.max_task_duration))
        deadline = duration + int(self.rng.integers(8, 25))
        task_type = int(self.rng.integers(0, 2))

        self.total_arrived += 1
        self.task_queue.append(
            Task(required_cpu, duration, deadline, task_type, self.current_step)
        )

    # ======================================================
    def _get_obs(self):
        obs = []

        # ---------------- Nodes ----------------
        for i in range(self.max_nodes):
            if i < len(self.nodes):
                node = self.nodes[i]
                used = sum(t["task"].required_cpu for t in self.running_tasks[i])
                free = max(node.capacity_cpu - used, 0)

                obs.extend([
                    free / self.max_capacity_cpu,
                    min(len(self.running_tasks[i]) / 10, 1.0),
                    node.type_id / 3
                ])
            else:
                obs.extend([0, 0, 0])

        # ---------------- Queue ----------------
        for i in range(self.max_queue_size):
            if i < len(self.task_queue):
                t = self.task_queue[i]
                obs.extend([
                    t.required_cpu / self.max_capacity_cpu,
                    t.duration / self.max_task_duration,
                    t.deadline / self.max_task_deadline,
                    1 if t.task_type == 0 else 0,
                    1 if t.task_type == 1 else 0,
                ])
            else:
                obs.extend([0] * 5)

        # time + number of nodes
        obs.append(self.current_step / self.max_steps)
        obs.append(len(self.nodes) / self.max_nodes)

        return np.array(obs, dtype=np.float32)

    # ======================================================
    def _compute_metrics(self, terminated):
        if self.total_completed == 0:
            lat = 0
            viol = 0
        else:
            lat = (self.total_latency / self.total_completed) / self.max_possible_latency
            viol = self.total_deadline_violations / self.total_completed

        drop = self.total_dropped / self.total_arrived if self.total_arrived else 0
        util = float(np.mean(self.util_samples)) if self.util_samples else 0

        return {
            "normalized_latency": lat,
            "deadline_violation_rate": viol,
            "cpu_utilization": util,
            "drop_rate": drop,
            "completed_tasks": self.total_completed,
            "arrived_tasks": self.total_arrived,
            "dropped_tasks": self.total_dropped,
            "nodes": len(self.nodes),
            "scale_events": self.scale_events,
            "step": self.current_step,
            "episode_end": terminated,
        }

    # ======================================================
    def render(self, mode="human"):
        print(f"\n--- Step {self.current_step} ---")
        for idx, node in enumerate(self.nodes):
            used = sum(t["task"].required_cpu for t in self.running_tasks[idx])
            print(f"{node.name}: used {used:.2f}/{node.capacity_cpu}")
        print(f"Queue: {len(self.task_queue)} | Nodes: {len(self.nodes)}")
