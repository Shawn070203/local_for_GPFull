from ax import optimize

from rapport_domains.noisy_teleporter import create_mdp 
from rapport_algorithms.markov.uct import UCTPW
from para_conti_algorithms.src.root_parallel import RP

from ax.service.managed_loop import optimize

def object_function(p):
    mdp=create_mdp(noisy=False, goal_radius=5, minimum_actions_per_state=0)
    obj_dict = {
        "name": "my_uct",
        "rollout": mdp.widen_action_space,
        "reward": mdp.get_reward,
        "max": True,
        "goal_val": 9000,
        # "goal_val": p["goal_val"],
        "dead_end_val": -5000
        # "dead_end_val": p["dead_end_val"]
    }
    rp=RP((0, 0), (100, 100), seed=12, algorithm=3, jobs=2, num_runs=4, radius=30, gamma=p["gamma"])
    steps = rp.run()
    return steps

# generation_strategy = GenerationStrategy(
#     steps=[
#         GenerationStep(model=Models.SOBOL, num_trials=20),  # 先采样 20 轮
#         GenerationStep(model=Models.BOTORCH_MODULAR, num_trials=-1)  # 然后无限制使用贝叶斯优化
#     ]
# )

best_parameters, best_values, experiment, model = optimize(
        parameters=[
          # {
          #   "name": "B",
          #   "type": "range",
          #   "bounds": [0.2, 4.5],
          # },
          # {
          #   "name": "alpha",
          #   "type": "range",
          #   "bounds": [0.1, 0.7],
          # },
          # {
          #   "name": "uct_weight",
          #   "type": "range",
          #   "bounds": [10.0, 20.0],
          # },
          # {
          #   "name": "goal_val",
          #   "type": "range",
          #   "bounds": [1.0, 1000.0],
          # },
          # {
          #   "name": "dead_end_val",
          #   "type": "range",
          #   "bounds": [-1000.0, -1.0],
          # },
          {
            "name": "gamma",
            "type": "range",
            "bounds": [0.1, 5.0],
          },
        ],
        # Booth function
        evaluation_function=object_function,
        minimize=True,
        total_trials=64,

    )

print(best_parameters)




