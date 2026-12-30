"Simple dispatching rules the RL agent has to beat"
from plant import Plant, SHIFT, K, PROC_TIME, CHANGEOVER

RULES = {
    "FIFO": lambda m, j: j.arrived,
    "Earliest due date": lambda m, j: j.due,
    # all jobs take equal time per stage, so shortest time means avoiding changeovers
    "Shortest time": lambda m, j: (PROC_TIME[m.stage] + CHANGEOVER * (m.setup not in (None, j.product)), j.arrived),
}

def choose(plant, m, key, pm_at):
    if pm_at is not None and m.wear >= pm_at and plant.tech_free():
        return K + 1
    q = plant.queues[m.stage][:K]
    return 1 + min(range(len(q)), key=lambda i: key(m, q[i]))

def run(key, pm_at, seed):
    p, total = Plant(seed), 0.0
    while p.t < SHIFT:
        while (m := p.needs_decision()):
            p.act(m, choose(p, m, key, pm_at))
        total += p.tick()
    return {"reward": total, **p.kpis()}

def report(name, results):
    avg = {k: sum(r[k] for r in results) / len(results) for k in results[0]}
    print(f"{name:32}" + "  ".join(f"{k}={v:7.1f}" for k, v in avg.items()))

if __name__ == "__main__":
    for name, key in RULES.items():
        for label, pm_at in (("run to failure", None), ("PM at 60% wear", 0.6)):
            report(f"{name}, {label}", [run(key, pm_at, s) for s in range(1000, 1050)])
