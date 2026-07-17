from rapport_algorithms.markov.uct import UCTPW
from para_conti_algorithms.src.leaf_parallelization_algorithm import RPPWUCT
# from rapport_domains.noisy_teleporter import create_mdp 
from para_conti_algorithms.lunar_lander.lunar_lander import create_mdp

import numpy as np
import pandas as pd
import os
from datetime import datetime

timestamp = datetime.now().strftime("%Y%m%d_%H%M")
output_dir = "/root/rapport-master/para_conti_algorithms/results/compare_results"  # Replace with your target folder path.
os.makedirs(output_dir, exist_ok=True) 
output_file = "cumulative_results.csv"
rng = np.random.default_rng(seed=42)  
seed_list = [23]
# seed_list = rng.integers(1, 100, size=10).tolist()
results = []
mdps = []
obj_dicts = []


for seed in seed_list:
    trials = [100, 200, 500, 1000, 2000]
    for trial_num in trials:
        print(f"///////////////////NOW is seed {seed}, trial_num {trial_num}////////////////////")
        for i in range(5):
            # mdp=create_mdp(noisy=False, goal_radius=5, minimum_actions_per_state=0, seed=seed)
            mdp=create_mdp(noisy=False, seed=seed)
            obj_dict = {
                "name": "my_uct",
                "rollout": mdp.widen_action_space,
                "reward": mdp.get_reward,
                "max": True,
                "goal_val": 100,
                "dead_end_val":-100
            }
            obj_dicts.append(obj_dict)
            mdps.append(mdp)
        # uctpw
        # uctpw=UCTPW(obj_dicts[0], mdps[0].goal_proposition, mdps[0].deadend_proposition, mdps[0], black_box_sampler= mdps[0].sample_successor, B=1.1, C=1, alpha=0.15, beta=1, uct_weight=50, rng=np.random.default_rng(20))
        uctpw=UCTPW(obj_dict, mdp.goal_proposition, mdp.deadend_proposition, mdp, black_box_sampler= mdp.sample_successor, B=2, C=1, alpha=0.12, beta=1, debug=False, rng=np.random.default_rng(1), uct_weight=120, uct_max_trial_length=200)
        print(f"-------Currently running UCTPW...")
        policy, num_trials, tree_depth, all_trials, final_success_rate = uctpw.run(100000,trials=trial_num)
        print(f"This run finished, success rate is: {final_success_rate}\n")
        result = {
            "algorithm": "uctpw",  
            "num_trials": num_trials,
            "seed": seed,
            "success_rate": final_success_rate
        }
        results.append(result)

        # vote_8
        vote_8=RPPWUCT(obj_dicts[1], mdps[1].goal_proposition, mdps[1].deadend_proposition, mdps[1], black_box_sampler= mdps[1].sample_successor, B=1.9, C=1, alpha=0.1, beta=1, jobs=4, num_runs=8, uct_weight=290, vote=True, rng=np.random.default_rng(20))
        print(f"-------Currently running simi-Vote with 8 threads...")
        policy, num_trials, tree_depth, all_trials, final_success_rate = vote_8.run(100000,trials=trial_num)
        print(f"This run finished, success rate is: {final_success_rate}\n")
        result = {
            "algorithm": "Similarity_Vote_8threads",  
            "num_trials": num_trials,
            "seed": seed,
            "success_rate": final_success_rate
        }
        results.append(result)

        # # vote_16
        # vote_16=RPPWUCT(obj_dicts[2], mdps[2].goal_proposition, mdps[2].deadend_proposition, mdps[2], black_box_sampler= mdps[2].sample_successor, B=1.9, C=1, alpha=0.1, beta=1, jobs=8, num_runs=16, uct_weight=290, vote=True, rng=np.random.default_rng(20))
        # print(f"-------Currently running simi-Vote with 16 threads...")
        # policy, num_trials, tree_depth, all_trials, final_success_rate = vote_16.run(100000,trials=trial_num)
        # print(f"This run finished, success rate is: {final_success_rate}\n")
        # result = {
        #     "algorithm": "Similarity_Vote_16threads", 
        #     "num_trials": num_trials,
        #     "seed": seed,
        #     "success_rate": final_success_rate
        # }
        # results.append(result)

        # # merge_8
        # merge_8=RPPWUCT(obj_dicts[3], mdps[3].goal_proposition, mdps[3].deadend_proposition, mdps[3], black_box_sampler= mdps[3].sample_successor, B=1.9, C=1, alpha=0.1, beta=1, jobs=4, num_runs=8, uct_weight=290, vote=False, rng=np.random.default_rng(20))
        # print(f"-------Currently running simi-Merge with 8 threads...")
        # policy, num_trials, tree_depth, all_trials, final_success_rate = merge_8.run(100000,trials=trial_num)
        # print(f"This run finished, success rate is: {final_success_rate}\n")
        # result = {
        #     "algorithm": "Similarity_Merge_8threads", 
        #     "num_trials": num_trials,
        #     "seed": seed,
        #     "success_rate": final_success_rate
        # }
        # results.append(result)

        # # merge_16
        # merge_16=RPPWUCT(obj_dicts[4], mdps[4].goal_proposition, mdps[4].deadend_proposition, mdps[4], black_box_sampler= mdps[4].sample_successor, B=1.9, C=1, alpha=0.1, beta=1, jobs=8, num_runs=16, uct_weight=290, vote=False, rng=np.random.default_rng(20))
        # print(f"-------Currently running simi-Merge with 16 threads...")
        # policy, num_trials, tree_depth, all_trials, final_success_rate = merge_16.run(100000,trials=trial_num)
        # print(f"This run finished, success rate is: {final_success_rate}\n")
        # result = {
        #     "algorithm": "Similarity_Merge_16threads", 
        #     "num_trials": num_trials,
        #     "seed": seed,
        #     "success_rate": final_success_rate
        # }
        # results.append(result)
        # print("\n")

# df = pd.DataFrame(results)

# # Append the CSV without overwriting existing data.
# df.to_csv(output_file, mode='a', index=False, header=not pd.io.common.file_exists(output_file))

# print(f"Results saved to {output_file}")
