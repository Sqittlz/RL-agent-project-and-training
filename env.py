"Typical gymnasium wrapper. Each step is one decision for one idle machine."
import gymnasium as gym
import numpy as np
from plant import Plant, SHIFT, BUFFER, K

class PlantEnv(gym.Env):
    def __init__(self, breakdowns=True):
        self.breakdowns = breakdowns
        self.action_space = gym.spaces.Discrete(K + 2)
        self.observation_space = gym.spaces.Box(-5, 5, (6 * 4 + 6 + 3 + K * 4 + 2,), np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        s = seed if seed is not None else int(self.np_random.integers(10_000, 10**9))
        self.plant = Plant(s, self.breakdowns)
        self.total = 0.0
        self.total += self._advance()
        return self._obs(), {}

    def _advance(self):
        """Run the clock until a machine needs a decision."""
        reward, p = 0.0, self.plant
        self.machine = p.needs_decision()
        while self.machine is None and p.t < SHIFT:
            reward += p.tick()
            self.machine = p.needs_decision()
        return reward

    def _obs(self):
        p, m, o = self.plant, self.machine, []
        for x in p.machines:
            o += [x.state == "idle", x.state == "run", x.state in ("down", "repair", "pm"), x.wear]
        o += [x is m for x in p.machines]
        o += [len(q) / BUFFER for q in p.queues]
        q = p.queues[m.stage] if m else []
        for i in range(K):
            if i < len(q):
                j = q[i]
                o += [1, (j.due - p.t) / 100, j.rush, m.setup not in (None, j.product)]
            else:
                o += [0, 0, 0, 0]
        o += [p.tech_free(), p.t / SHIFT]
        return np.clip(np.array(o, np.float32), -5, 5)

    def action_masks(self):
        if self.machine is None:
            return np.array([True] + [False] * (K + 1))
        return np.array(self.plant.valid_actions(self.machine))

    def step(self, action):
        if self.machine:
            self.plant.act(self.machine, int(action))
        reward = self._advance()
        self.total += reward
        done = self.plant.t >= SHIFT
        info = {"reward": self.total, **self.plant.kpis()} if done else {}
        return self._obs(), reward, done, False, info
