# -*- coding: utf-8 -*-
"""
开发者: NBT
开发时间: 2026-11-30
文件名: rolling_policy.py
功能说明: 学习滚动窗口算子、候选排序、补能和非紧急重规划
版本号：2.0
"""

from pathlib import Path

import torch
from torch import nn

DESTROY = ("random", "cost", "related", "critical_uav", "shared_charger")
REPAIR = ("regret", "lookahead_regret", "greedy", "priority")
STAGES = {"operator": 2, "insertion": 3, "site": 4, "charge": 4, "replan": 5}
FEATURES = 12


class RollingPolicy:
    """各决策用同一个小网络批量给候选评分，每个决策类型独立学习。"""

    def __init__(self, seed: int, checkpoint: str = "", *, stage: int = 5, training: bool = False,
                 device: str | torch.device = "cpu"):
        self.device = torch.device(device)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.models = nn.ModuleDict({
                name: nn.Sequential(nn.Linear(FEATURES, 24), nn.Tanh(), nn.Linear(24, 1))
                for name in STAGES
            }).to(self.device)
        self.optimizer = torch.optim.Adam(self.models.parameters(), lr=.002)
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        self.stage = stage
        self.training = training
        self.trained = set()
        self.samples = []
        self.counts = dict.fromkeys(STAGES, 0)
        self.baseline = {}
        self.updates = dict.fromkeys(STAGES, 0)
        if checkpoint:
            data = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.models.load_state_dict(data["models"])
            self.trained.update(data["trained"])

    def enabled(self, name: str) -> bool:
        return STAGES[name] <= self.stage and (name in self.trained or
                                               self.training and STAGES[name] == self.stage)

    def order(self, name: str, rows: list[tuple[float, ...]], count: int = 1) -> list[int]:
        """部署按分数取前几项，训练阶段从同一分布无放回采样。"""
        values = torch.tensor([(*row, *(0.0 for _ in range(FEATURES - len(row)))) for row in rows],
                              dtype=torch.float32, device=self.device)
        with torch.no_grad():
            scores = self.models[name](values).flatten()
            size = min(count, len(rows))
            if self.training and STAGES[name] == self.stage and len(rows) > 1:
                noise = torch.rand(len(rows), device=self.device, generator=self.generator).clamp_(1e-6, 1-1e-6)
                indices = (scores - (-noise.log()).log()).topk(size).indices
                self.samples.append((name, values, indices))
            else:
                indices = scores.topk(size).indices
        self.counts[name] += 1
        return indices.tolist()

    def update(self, start: int, reward: float, *, exclude: tuple[str, ...] = ()) -> int:
        """对同一窗口的已选择候选使用实际代价改善量更新。"""
        if not self.training:
            return 0
        samples = [item for item in self.samples[start:] if item[0] not in exclude]
        self.samples[start:] = [item for item in self.samples[start:] if item[0] in exclude]
        if not samples:
            return 0
        terms, rates = [], {}
        for name, values, indices in samples:
            if name not in rates:
                old = self.baseline.get(name, 0.0)
                self.baseline[name] = .95 * old + .05 * reward
                rates[name] = max(-4.0, min(4.0, reward - old))
            logits = self.models[name](values).flatten()
            positions = torch.arange(len(logits), device=self.device)
            for index in indices.unbind():
                distribution = torch.distributions.Categorical(logits=logits)
                terms.append(-rates[name] * distribution.log_prob(index) - .02 * distribution.entropy())
                logits = logits.masked_fill(positions == index, -torch.inf)
            self.trained.add(name)
            self.updates[name] += 1
        self.optimizer.zero_grad()
        torch.stack(terms).mean().backward()
        nn.utils.clip_grad_norm_(self.models.parameters(), 1.0)
        self.optimizer.step()
        return len(samples)

    def save(self, path: Path) -> None:
        temporary = path.with_suffix(".tmp")
        torch.save({"models": self.models.state_dict(), "trained": sorted(self.trained)}, temporary)
        temporary.replace(path)
