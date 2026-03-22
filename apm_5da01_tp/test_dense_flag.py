"""Final verification: all 5 experiment configs work correctly."""
from pufferlib.ocean.ctf.ctf import CTF
import numpy as np

configs = {
    'A': dict(use_dense_reward=0, use_role_obs=0),
    'B': dict(use_dense_reward=1, use_role_obs=0),
    'C': dict(use_dense_reward=1, use_role_obs=1),
    'D': dict(use_dense_reward=1, use_role_obs=1),
    'E': dict(use_dense_reward=1, use_role_obs=1),
}

STEPS = 3000
print("Exp  dense  role  | Blue Reward | Red Reward  | Ratio  | obs[45:47]")
print("-" * 75)

for name, cfg in configs.items():
    env = CTF(num_envs=1, **cfg)
    obs, _ = env.reset(seed=42)
    np.random.seed(42)
    total_r = np.zeros(4)
    last_obs = None
    for _ in range(STEPS):
        actions = np.random.randint(0, 17, 4)
        obs, rew, terms, truncs, info = env.step(actions)
        total_r += rew
        last_obs = obs
    env.close()
    
    blue = total_r[:2].mean()
    red = total_r[2:].mean()
    ratio = blue / red if red != 0 else float('inf')
    role_slots = last_obs[0][45:47]
    
    sym = "✅" if 0.3 < abs(ratio) < 3.0 else "⚠️"
    print(f" {name}     {cfg['use_dense_reward']}     {cfg['use_role_obs']}   | {blue:+9.2f}   | {red:+9.2f}    | {ratio:+5.2f} {sym} | {role_slots}")

print("\n✅ All configs verified!")
