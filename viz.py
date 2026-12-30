"""Live plant view + the agent's action probabilities.
python viz.py            
python viz.py --rule     (no model: shortest-time rule)
python viz.py --save demo.gif
"""
import argparse
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Rectangle
from env import PlantEnv
from plant import STAGES, SHIFT, K
from baselines import choose, RULES

ap = argparse.ArgumentParser()
ap.add_argument("--rule", action="store_true")
ap.add_argument("--seed", type=int, default=1000)
ap.add_argument("--save")
ap.add_argument("--frames", type=int, default=300, help="decisions to record with --save")
args = ap.parse_args()

if not args.rule:
    import torch
    from sb3_contrib import MaskablePPO
    model = MaskablePPO.load("plant_ppo", device="cpu")

env = PlantEnv()
obs, _ = env.reset(seed=args.seed)
done = False
names = ["wait"] + [f"job {i+1}" for i in range(K)] + ["maintain"]
colors = {"idle": "lightgray", "run": "mediumseagreen", "down": "crimson",
          "repair": "orange", "pm": "royalblue"}
fig, (floor, bars) = plt.subplots(1, 2, figsize=(12, 5), width_ratios=[2, 1])

def policy():
    """Return (action, probabilities) for the current decision."""
    mask = env.action_masks()
    if args.rule:
        a = choose(env.plant, env.machine, RULES["Shortest time"], 0.6)
        return a, [float(i == a) for i in range(K + 2)]
    with torch.no_grad():
        o, _ = model.policy.obs_to_tensor(obs)
        probs = model.policy.get_distribution(o, action_masks=mask).distribution.probs[0].numpy()
    return int(probs.argmax()), probs

def draw(_):
    global obs, done
    floor.clear(); bars.clear()
    p, m = env.plant, env.machine
    floor.set(xlim=(0, 12), ylim=(0, 6))
    floor.axis("off")
    for s, stage in enumerate(STAGES):
        x = 2.5 + 4 * s
        floor.text(x + 0.75, 5.5, stage.upper(), ha="center", weight="bold")
        for i, j in enumerate(p.queues[s][:16]):       # queued jobs, red = rush
            floor.add_patch(Rectangle((x - 0.5 - 0.45 * (i % 4), 3.6 - 0.5 * (i // 4)), 0.35, 0.35,
                                      color="red" if j.rush else f"C{j.product + 4}"))
        floor.text(x - 1, 4.3, f"queue {len(p.queues[s])}", ha="center", fontsize=8)
    for k, mc in enumerate(p.machines):
        x, y = 2.5 + 4 * mc.stage, 3.0 if k % 2 == 0 else 1.0
        floor.add_patch(Rectangle((x, y), 1.5, 1.3, color=colors[mc.state],
                                  ec="black", lw=4 if mc is m else 0))
        left = f" {mc.left}m" if mc.state in ("run", "repair", "pm") else ""
        floor.text(x + 0.75, y + 0.65, f"{mc.name}\n{mc.state}{left}\nwear {mc.wear:.0%}",
                   ha="center", va="center", fontsize=8)
    k = p.kpis()
    floor.set_title(f"minute {p.t}/{SHIFT}   shipped {k['shipped']}   on time {k['on_time_%']:.0f}%   "
                    f"scrap {k['scrap']}   reward {env.total:.1f}")
    floor.text(6, 0.3, "gray idle | green run | red down | orange repair | blue PM | thick border = deciding",
               ha="center", fontsize=8)
    if done or m is None:
        bars.axis("off"); bars.set_title("Shift complete")
        return
    action, probs = policy()
    labels = names[:]
    for i, j in enumerate(p.queues[m.stage][:K]):
        labels[i + 1] = f"job {i+1}: type {j.product}, due {j.due - p.t}m" + (" RUSH" if j.rush else "")
    bars.barh(labels, probs, color=["crimson" if i == action else "gray" for i in range(K + 2)])
    bars.invert_yaxis()
    bars.set(xlim=(0, 1), title=f"Decision for {m.name}", xlabel="probability")
    fig.tight_layout()
    obs, _, done, _, _ = env.step(action)

def frames():
    n = 0
    while not done and (not args.save or n < args.frames):
        n += 1
        yield n
    yield n + 1                                         # final screen

anim = FuncAnimation(fig, draw, frames=frames, interval=300, repeat=False,
                     init_func=lambda: None, save_count=args.frames + 1, cache_frame_data=False)
if args.save:
    anim.save(args.save, writer=PillowWriter(fps=4))
else:
    plt.show()
