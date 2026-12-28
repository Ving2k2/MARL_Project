# Multi-agent reinforcement learning in a capture-the-flag game

Individual course project for *Foundations of Multi-Agent Systems Verification* (M1 Data and AI, Institut Polytechnique de Paris, March 2026).

Two teams of two simulated boats play capture the flag. Both teams are trained with recurrent PPO using [PufferLib](https://puffer.ai/). The environment is a simplified C version of the 2v2 [Pyquaticus](https://github.com/mit-ll-trusted-autonomy/pyquaticus) game.

## Questions

1. How does a dense reward change training compared with a sparse one?
2. Does giving agents information about their role change what they learn?
3. Does sharing the reward within a team help?

## Experiments

Eight configurations, 50 million steps each.

| # | Reward | Role observation | Policy class | `use_mappo` flag |
|---|---|---|---|---|
| 1 | Sparse | no | `Policy` | false |
| 2 | Sparse | no | `Policy` | true |
| 3 | Dense | no | `Policy` | false |
| 4 | Dense | no | `Policy` | true |
| 5 | Dense | yes | `Policy` | false |
| 6 | Dense | yes | `RolePolicy` | false |
| 7 | Dense | yes | `Policy` | true |
| 8 | Dense | yes | `RolePolicy` | true |

The `RolePolicy` architecture is defined in `apm_5da01_tp/pufferlib/ocean/ctf/ctf_policy.py`. Training curves are in [compare_experiments_v2.ipynb](./apm_5da01_tp/compare_experiments_v2.ipynb).

## Limitations

- **The `use_mappo` flag is not MAPPO.** There is no centralized critic. The flag averages rewards within a team, but only after the advantages have been computed, so it does not change the loss. Configurations that differ only by this flag (1 and 2, 3 and 4, 5 and 7, 6 and 8) should be read as repeated runs of the same algorithm.
- **One run per configuration.** The gap between configurations 1 and 2 shows that the score can vary a lot between runs. The differences reported in the notebook are therefore exploratory. Several seeds per configuration would be needed to draw conclusions.
- **The two teams are not balanced.** The blue team scores far more often than the red team in every configuration.

The notebook was written before these checks, so its comments on MAPPO and its percentage gains should be read with these limits in mind.

## Next steps

- Compute advantages from the shared reward, and add a critic that sees the state of the whole team.
- Repeat each configuration over several seeds.
- Balance the starting positions of the two teams.
