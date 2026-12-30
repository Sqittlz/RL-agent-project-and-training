# RL-agent-project-and-training
Just some projects using Reinforcement Learning to understand capabilities.
An RL Agent that acts as a maintenance tech while also dispatching product. Uses PPO to determine what decision will have the best estimated reward. 
All the code is referenced in the py files and check requirements for imported modules.
Planning to add to it in the future using a more realistic approach as a maintenance tech would work on many more machines.

# Outline:
- Problem: decide which job each machine runs next and when to maintain it.
- Simulator (plant.py): 3 stages, 6 machines, buffers, changeovers, wear, breakdowns, scrap, rush orders, one tech.
- Baselines (baselines.py): FIFO, earliest due date, shortest time, each with and without preventive maintenance.
- RL (env.py, train.py): Maskable PPO with invalid actions blocked. Such as using a broken machine to produce material.
- Evaluation: 50 unseen shifts, same seeds for every method; repeat training with several seeds.
