"Train PPO, then score it on the same unseen seeds as the baselines."
import argparse
from sb3_contrib import MaskablePPO
from env import PlantEnv
from baselines import report

ap = argparse.ArgumentParser()
ap.add_argument("--steps", type=int, default=1_000_000)
ap.add_argument("--no-breakdowns", action="store_true")
args = ap.parse_args()

env = PlantEnv(breakdowns=not args.no_breakdowns)
model = MaskablePPO("MlpPolicy", env, gamma=0.999, n_steps=4096, batch_size=256, verbose=1, seed=0)
model.learn(args.steps)
model.save("plant_ppo")

results = []
for seed in range(1000, 1050):
    obs, _ = env.reset(seed=seed)
    done = False
    while not done:
        action, _ = model.predict(obs, action_masks=env.action_masks(), deterministic=True)
        obs, _, done, _, info = env.step(action)
    results.append(info)
report("RL agent", results)
