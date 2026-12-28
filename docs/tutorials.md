# Tutorials

Five end-to-end recipes showcasing MANE's core capabilities on Apple Silicon.

---

## 1. Evolving a Custom `mlx.nn.Module` with CMA-ES

Use `mane.Policy` to flatten any `mlx.nn.Module` and evaluate an entire population in parallel via `mx.vmap`:

```python
import mlx.core as mx
import mlx.nn as nn
import mane

net = nn.Sequential(nn.Linear(4, 16), nn.Tanh(), nn.Linear(16, 2))
policy = mane.Policy(net)

cma = mane.CMAES(num_dims=policy.num_params, popsize=32, sigma=0.3, seed=42)
env = mane.CartPole(max_steps=500)
rng = mx.random.key(0)

for gen in range(40):
    rng, key = mx.random.split(rng)
    pop = cma.ask()
    fit = env.evaluate_policy(policy, pop, key, num_episodes=4)
    cma.tell(pop, fit)
    mx.eval(cma.state)

print("Champion fitness:", float(mx.max(fit).item()))
```

---

## 2. Adaptive ES-HyperNEAT on the Metal Dynamic T-Maze

Evolve a single CPPN that jointly discovers hidden neuron geometry via adaptive quadtree decomposition **and** spatially targeted neuromodulated ABCD Hebbian plasticity (Risi & Stanley, 2012):

```python
import mane

in_coords = [(-0.75, -0.9), (-0.25, -0.9), (0.25, -0.9), (0.75, -0.9)]
out_coords = [(-0.5, 0.9), (0.5, 0.9)]

algo = mane.AdaptiveESHyperNEAT(in_coords, out_coords, popsize=48, max_hidden_nodes=18, seed=0)
for gen in range(40):
    stats = algo.step_tmaze(num_lifetimes=6, num_trials=10, switch_trial=5)

print(
    f"Best fitness={stats['best_fitness']:.3f} | "
    f"Post-switch acc={stats['best_switch_acc']:.3f} | "
    f"Hidden nodes={int(stats['best_hidden'])}"
)
```

---

## 3. Quality-Diversity Illumination with MAP-Elites & CMA-MEGA

Illuminate a 2D behavioral archive on a continuous benchmark using Grid `MAPElites` (or gradient-accelerated `CMAMEGA`):

```python
import mlx.core as mx
import mane

me = mane.MAPElites(
    num_dims=10,
    descriptor_dim=2,
    grid_shape=(20, 20),
    bd_min=(-1.0, -1.0),
    bd_max=(1.0, 1.0),
    batch_size=64,
    seed=0,
)

for gen in range(100):
    pop = me.ask()
    # Example: sphere fitness + first two coordinates as behavioral descriptors
    fitness = -mx.sum(pop * pop, axis=-1)
    bds = mx.tanh(pop[:, :2])
    me.tell(pop, bds, fitness)

print(f"Filled niches: {me.state.num_filled}/400 | QD-Score: {me.state.qd_score:.1f}")
```

---

## 4. Zero-Gradient Evolutionary Model Merging (TIES & Data-Flow Space)

Combine two disjoint MLX specialist networks (`spec_a` trained on Domain A, `spec_b` trained on Domain B) with **zero gradient updates** using Akiba et al. (2024) Parameter-Space (`TIES`) or Data-Flow Space (`DFS`) merging:

```python
import mane

# Parameter-Space TIES-Merging via CMA-ES
merger = mane.EvolutionaryModelMerge(
    base_model,
    [spec_a, spec_b],
    model_factory,
    method="ties",  # also supports "task_arithmetic", "slerp", "dare_ties"
    popsize=24,
    sigma=0.55,
    seed=7,
)
for _ in range(24):
    rec = merger.step(eval_combined_accuracy)
merged_ps = merger.build_model()

# Data-Flow Space (DFS) Layer-Stacking (zero weight averaging in hidden blocks)
dfs = mane.DataFlowModelMerge([spec_a, spec_b], base_model=base_model, max_steps=6, popsize=32, seed=13)
for _ in range(24):
    rec_dfs = dfs.step(eval_combined_accuracy)
merged_dfs = dfs.build_model()
```

---

## 5. Latent Variable Evolution (MarioGAN-Style Level Illumination)

Train an MLX platformer generator, then illuminate a 10×10 archive of playable levels verified by MANE's C++20 jump-physics A\* evaluator:

```python
import mane

lve = mane.LatentVariableEvolution(height=10, width=20, latent_dim=12, seed=21)
lve.train_generator(num_levels=540, epochs=55)

champ = lve.evolve_cmaes(target_jumps=6, gens=30, popsize=36)
archive = lve.illuminate_map_elites(grid_shape=(10, 10), gens=45, batch_size=64)

print(f"CMA-ES Champion playable={champ['best_eval'].playable}, coins={champ['best_eval'].coins_collected}")
print(f"MAP-Elites illuminated: {archive['snapshots'][-1]['filled']}/100 niches")
```
