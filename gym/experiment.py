import gym
import d4rl
import numpy as np
import torch
import wandb

import argparse
import pickle
import random
import sys
import copy
import torch.nn as nn
import time
from datetime import datetime
import os
import math
import pandas as pd
from sklearn.cluster import KMeans
from scipy.stats import f, t, levene
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing

from decision_transformer.evaluation.evaluate_episodes import evaluate_episode, evaluate_episode_rtg
from decision_transformer.models.decision_transformer import DecisionTransformer
from decision_transformer.models.mlp_bc import MLPBCModel
from decision_transformer.training.act_trainer import ActTrainer
from decision_transformer.training.seq_trainer import SequenceTrainer


################# 수정한 class 만 모아놓았음 ##########################################
from decision_transformer.models.decision_transformer import DecisionTransformer_client_side
from decision_transformer.models.decision_transformer import DecisionTransformer_server_side
from decision_transformer.training.sfl_trainer import sfl_Trainer
from decision_transformer.evaluation.evaluate_episodes_sfl import evaluate_episode_sfl
######################################################################################

def discount_cumsum(x, gamma):
    discount_cumsum = np.zeros_like(x)
    discount_cumsum[-1] = x[-1]
    for t in reversed(range(x.shape[0]-1)):
        discount_cumsum[t] = x[t] + gamma * discount_cumsum[t+1]
    return discount_cumsum

def prRed(skk): print("\033[91m {}\033[00m" .format(skk)) 
def prGreen(skk): print("\033[92m {}\033[00m" .format(skk))

def create_log_directory():
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)  
    return log_dir

def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED']=str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def pairwise_t_tests(stats):
    k = len(stats)
    comparisons = []
    for i in range(k):
        for j in range(i + 1, k):
            N1, mean1, var1 = stats[i]
            N2, mean2, var2 = stats[j]
            pooled_std = np.sqrt(var1 / N1 + var2 / N2)
            t_stat = (mean1 - mean2) / pooled_std
            df = ((var1 / N1 + var2 / N2) ** 2) / ((var1**2 / (N1**2 * (N1 - 1))) + (var2**2 / (N2**2 * (N2 - 1))))
            p_value = 2 * (1 - t.cdf(abs(t_stat), df))
            comparisons.append(((i, j), t_stat, df, p_value))
    return comparisons

def find_groups(t_tests, alpha=0.05):
    groups = {i: {i} for i in range(int(np.ceil(np.sqrt(2*len(t_tests)))))}
    for (i, j), t_stat, df, p in t_tests:
        if p >= alpha:  # If p-value is large, consider i and j to be in the same group
            groups[i].update(groups[j])
            groups[j] = groups[i]
    
    # Merge groups with the same sets
    unique_groups = []
    seen = set()
    for group in groups.values():
        frozen_group = frozenset(group)
        if frozen_group not in seen:
            seen.add(frozen_group)
            unique_groups.append(list(frozen_group))
    return unique_groups

def ascs_old(stats, alpha=0.05, TR_max=None):

    K = len(stats)
    empirical_means = [stat[1] for stat in stats]

    if TR_max is None:
        TR_max = max([s[3] for s in stats])
        
    groups = {i: {i} for i in range(K)}

    for i in range(K):
        for j in range(i + 1, K):
            N1, _, _, _ = stats[i]
            N2, _, _, _ = stats[j]

            epsilon_ij = TR_max * np.sqrt(2 * (1/N1 + 1/N2) * np.log(2*K*(K-1)/alpha))
            print(epsilon_ij)

            if abs(empirical_means[i] - empirical_means[j]) < epsilon_ij:
                groups[i].update(groups[j])
                groups[j] = groups[i]

    unique_groups = []
    seen = set()
    for group in groups.values():
        frozen_group = frozenset(group)
        if frozen_group not in seen:
            seen.add(frozen_group)
            unique_groups.append(list(frozen_group))

    return unique_groups

def adaptive_statistical_client_selection(stats, alpha=0.05, TR_max=None):
    K = len(stats)
    empirical_means = [stat[1] for stat in stats]

    if TR_max is None:
        TR_max = max([s[3] for s in stats])

    groups = []  # 초기에는 그룹이 없음

    for i in range(K):
        assigned = False
        for group in groups:
            # 그룹 내 모든 멤버들과 비교해서 epsilon 조건 만족하는지 확인
            all_within_epsilon = True
            for j in group:
                N1, _, _, _ = stats[i]
                N2, _, _, _ = stats[j]
                epsilon_ij = TR_max * np.sqrt(2 * (1/N1 + 1/N2) * np.log(2*K*(K-1)/alpha))
                if abs(empirical_means[i] - empirical_means[j]) >= epsilon_ij:
                    all_within_epsilon = False
                    break  # 하나라도 안 맞으면 탈락

            if all_within_epsilon:
                group.append(i)  # 기존 그룹에 추가
                assigned = True
                break  # 하나의 그룹에만 추가하고 끝

        if not assigned:
            groups.append([i])  # 새 그룹 생성

    return groups

def experiment(
        exp_prefix,
        variant,
):
    device = variant.get('device', 'cuda')
    log_to_wandb = variant.get('log_to_wandb', False)

    seed = variant.get('seed')
    #random.seed(seed)
    #np.random.seed(seed)
    #torch.manual_seed(seed)
    #if device == 'cuda':
    #    torch.cuda.manual_seed_all(seed)    

    env_name, dataset = variant['env'], variant['dataset']
    model_type = variant['model_type']
    
    # Auto-set model_type to sfl for federated learning algorithms
    fed_type = variant['fed_type']
    if fed_type in ['SCAFFOLD', 'FedProx', 'FedAvg', 'KMFed', 'ASCS', 'FedStdWeighted', 'FedVarWeighted', 'FedSNRWeighted', 'GreedyFed', 'GreedyFed_2']:
        if model_type != 'sfl':
            print(f"Warning: Fed type '{fed_type}' requires model_type='sfl'. Auto-changing from '{model_type}' to 'sfl'")
            model_type = 'sfl'
            variant['model_type'] = 'sfl'
    
    group_name = f'{exp_prefix}-{env_name}-{dataset}'
    exp_prefix = f'{group_name}-{random.randint(int(1e5), int(1e6) - 1)}'

    num_users, frac = variant['num_users'], variant['frac']
    fed_type = variant['fed_type']
    contem_ratio = variant['contem_ratio']
    contem_client_num = variant['contem_client_num']
    dataset_count = variant['dataset_count']
    mix_users = variant['mix_users']
    mix_dataset = variant['mix_dataset']
    #tt_alpha = variant['tt_alpha']
    cs_alpha = variant['cs_alpha']






    if env_name == 'hopper':
        env = gym.make('Hopper-v3')
        max_ep_len = 1000
        env_targets = [3600]#, 1800]  # evaluation conditioning targets
        scale = 1000.  # normalization for rewards/returns
        REF_MIN_SCORE = -20.272305
    elif env_name == 'halfcheetah':
        env = gym.make('HalfCheetah-v3')
        max_ep_len = 1000
        env_targets = [12000]#, 6000]
        scale = 1000.
        REF_MIN_SCORE = -280.178953
    elif env_name == 'walker2d':
        env = gym.make('Walker2d-v3')
        max_ep_len = 1000
        env_targets = [5000]#, 2500]
        scale = 1000.
        REF_MIN_SCORE = 1.629008
    elif env_name == 'reacher2d':
        from decision_transformer.envs.reacher_2d import Reacher2dEnv
        env = Reacher2dEnv()
        max_ep_len = 100
        env_targets = [76]#, 40]
        scale = 10.
    elif env_name == "kitchen":
        env = gym.make("kitchen-complete-v0")
        max_ep_len = 1000
        env_targets = [5, 4]#, 3, 2, 1]
        scale = 1.0
        REF_MIN_SCORE = 0
    elif env_name == 'pen':
        gym_name = f'{env_name}-{dataset}-v1'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [12000, 6000]
        scale = 1000.
    elif env_name == 'antmaze':
        gym_name = f'{env_name}-{dataset}-v0'
        env = gym.make(gym_name)
        max_ep_len = 1000
        env_targets = [1., 0.9]#, 0.8, 0.7, 0.6, 0.5, 0.3]
        scale = 1.
    else:
        raise NotImplementedError

    env.seed(variant['seed'])
    set_seed(variant['seed'])


    log_dir = create_log_directory()
    file_names = {}
    for env_target in env_targets:
        current_time = datetime.now().strftime("%y%m%d%H%M")
        env_target_str = str(env_target).replace(".", "p")
        contem_ratio_str = str(contem_ratio).replace(".", "p")
        mix_users_str = str(mix_users).replace(".", "p")
        if max(int(frac * num_users), 1) == 1 :
            print("Lower Bound")
            file_name = os.path.join(
                log_dir, f"{current_time}_{env_name}_{dataset}_{model_type}_{dataset_count}traj_LB_{seed}_{env_target_str}.txt"
            )
        elif contem_ratio is not None :
            file_name = os.path.join(
                log_dir, f"{current_time}_{env_name}_{dataset}_{model_type}_{dataset_count}traj_{contem_client_num}client_contem{contem_ratio_str}_{fed_type}_{seed}_{env_target_str}.txt"
            )
        elif dataset == 'mix' :
            if env_name == 'kitchen' :
                file_name = os.path.join(
                    log_dir, f"{current_time}_{env_name}_partial_mix_{model_type}_{fed_type}_{dataset_count}traj_{seed}_{env_target_str}.txt"
                )
            else:
                file_name = os.path.join(
                    log_dir, f"{current_time}_{env_name}_mix_expert_{mix_users_str}usersof_{mix_dataset}_{model_type}_{fed_type}_{dataset_count}traj_{seed}_{env_target_str}.txt"
                )
        else :
            file_name = os.path.join(
                log_dir, f"{current_time}_{env_name}_{dataset}_{model_type}_{fed_type}_{dataset_count}traj_{num_users}users_{seed}_{env_target_str}.txt"
            )
        file_names[env_target] = file_name
        with open(file_name, "w") as f:
            f.write("")



    if model_type == 'bc':
        env_targets = env_targets[:1]  # since BC ignores target, no need for different evaluations

    state_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]

    # load dataset
    if env_name in ["walker2d", "hopper", "halfcheetah", "reacher2d"]:
        if dataset == "mix" :
            dataset_path = f'data/{env_name}-expert-v2.pkl'
            dataset_path2 = f'data/{env_name}-{mix_dataset}-v2.pkl'
        elif dataset == 'mix_half' :
            dataset_path = f'data/{env_name}-expert-v2.pkl'
            dataset_path2 = f'data/{env_name}-medium-v2.pkl'
        else :
            dataset_path = f'data/{env_name}-{dataset}-v2.pkl'
            dataset_path2 = f'data/{env_name}-random-v2.pkl'
    elif env_name == "kitchen":
        if dataset == 'mix':
            dataset_path = f"data/{env_name}-partial-v0.pkl"
        else :
            dataset_path = f"data/{env_name}-{dataset}-v0.pkl"
    elif env_name == "pen":
        dataset_path = f"data/{env_name}-{dataset}-v1.pkl"
    elif env_name == "antmaze":
        dataset_path = f"data/{env_name}-{dataset}-v0.pkl"

    with open(dataset_path, 'rb') as f:
        trajectories = pickle.load(f)
    ori_traj_count = len(trajectories)

    if dataset_count is not None and dataset != 'mix_half':
        trajectories = random.sample(trajectories, dataset_count)
    
        traj_sample_info = [
            f'total trajectories : {ori_traj_count}',
            f'dataset count : {dataset_count}',
        ]
        line_max_length = max(len(line) for line in traj_sample_info)
        border = '*' * (line_max_length + 6)
        print(border)
        for line in traj_sample_info:
            print(f"** {line.ljust(line_max_length)} **")
        print(border)

    if model_type == 'sfl' and dataset == 'mix' and env_name == 'kitchen':
        # Trajectories를 Return 기준으로 정렬
        sorted_trajectories = sorted(trajectories, key=lambda traj: sum(traj['rewards']))
    
        # Trajectories를 사용자 그룹으로 분할
        user_trajectories = np.array_split(sorted_trajectories, num_users)
        user_trajectories = [list(group) for group in user_trajectories]

        # 초기 사용자별 정보 출력
        for i, user_traj in enumerate(user_trajectories):
            returns = [sum(traj['rewards']) for traj in user_traj]
            print(f"User {i}: {len(user_traj)} trajectories, Min Return: {min(returns)}, Max Return: {max(returns)}")

        if mix_users is not None:
            mix_users = int(mix_users)
        
            # mix_users 개수만큼 사용자 Trajectory 선택 후 섞기
            selected_users = user_trajectories[:mix_users]
            mixed_trajectories = [traj for user in selected_users for traj in user]
            random.shuffle(mixed_trajectories)
        
            # 다시 사용자 그룹으로 나누기
            new_mixed_users = np.array_split(mixed_trajectories, mix_users)
            new_mixed_users = [list(group) for group in new_mixed_users]
            user_trajectories[:mix_users] = new_mixed_users

            # 남은 Trajectories도 랜덤 섞기
            remaining_users = user_trajectories[mix_users:]
            remaining_trajectories = [traj for user in remaining_users for traj in user]
            random.shuffle(remaining_trajectories)
        
            # 다시 사용자 그룹으로 나누기
            new_remaining_users = np.array_split(remaining_trajectories, len(remaining_users))
            new_remaining_users = [list(group) for group in new_remaining_users]
            user_trajectories[mix_users:] = new_remaining_users

            # 최종 사용자별 정보 출력
            for i, user_traj in enumerate(user_trajectories):
                returns = [sum(traj['rewards']) for traj in user_traj]
                print(f"User {i}: {len(user_traj)} trajectories, Min Return: {min(returns)}, Max Return: {max(returns)}")



    # Initialize user_trajectories for all cases that need it
    if model_type == 'sfl' or dataset in ['mix', 'mix_half'] or contem_ratio is not None:
        random.shuffle(trajectories)
        user_trajectories = np.array_split(trajectories, num_users)
        user_trajectories = [list(group) for group in user_trajectories]

    if model_type == 'dt' and dataset == 'mix':
        with open(dataset_path2, 'rb') as f2:
            mix_trajs = pickle.load(f2)
        mix_ratio = mix_users / num_users
        num_mix_trajs = int(len(trajectories) * mix_ratio)

        trajectories = random.sample(trajectories, len(trajectories) - num_mix_trajs)
        mix_trajs_sampled = random.sample(mix_trajs, num_mix_trajs)

        trajectories.extend(mix_trajs_sampled)
        print(f"Mixed {num_mix_trajs} trajectories from {mix_dataset} into expert dataset")

    elif dataset == 'mix_half' :
        with open(dataset_path2, 'rb') as f2:
            mix_trajs = pickle.load(f2)
        mix_trajs_len = int(dataset_count * 0.5)
        mix_trajs = random.sample(mix_trajs, mix_trajs_len)
        trajectories = random.sample(trajectories, mix_trajs_len)
        trajectories = (
            mix_trajs + trajectories
        )     
        user_trajectories = np.array_split(trajectories, num_users)
        user_trajectories = [list(group) for group in user_trajectories]
        #print('hohohohohohohoho')
        #print(len(user_trajectories[1]))

    elif dataset == 'mix' and env_name != 'kitchen': 
        with open(dataset_path2, 'rb') as f2:
            mix_trajs = pickle.load(f2)
        traj_per_user = len(trajectories) / num_users 

        # Ensure user_trajectories is initialized if not already done
        if 'user_trajectories' not in locals():
            user_trajectories = np.array_split(trajectories, num_users)
            user_trajectories = [list(group) for group in user_trajectories]

        if mix_users % 1 == 0 :
            mix_users = int(mix_users)
            tot_mix_traj_len = int(traj_per_user * mix_users)
            mix_trajs = random.sample(mix_trajs, tot_mix_traj_len)
            user_mix_trajs = np.array_split(mix_trajs, mix_users)
            user_mix_trajs = [list(group) for group in user_mix_trajs]
            for i in range(mix_users) : 
                print(f"Replacing User {i}: expert{i} -> {mix_dataset}{i}")
                user_trajectories[i] = user_mix_trajs[i]
        else :
            num_replace = int(mix_users)
            tot_mix_traj_len = traj_per_user * (num_replace + 1)
            mix_trajs = random.sample(mix_trajs, tot_mix_traj_len)

            user_mix_trajs = np.array_split(mix_trajs, num_replace + 1)
            user_mix_trajs = [list(group) for group in user_mix_trajs]

            mix_ratio = mix_users - num_replace
            for i in range(num_replace):
                print(f"Replacing User {i}: expert[{i}] with {mix_dataset}[{i}]")
                user_trajectories[i] = user_mix_trajs[i]

            print(f"Mixing User {num_replace}: expert{num_replace} with {mix_dataset}{num_replace}")
            mix_len = int(len(user_mix_trajs[num_replace]) * mix_ratio)
            user_trajectories[num_replace] = (
                user_mix_trajs[num_replace][:mix_len] + user_trajectories[num_replace][mix_len:]
            )

    if contem_ratio is not None :
        contem_traj_num = math.floor(contem_ratio * len(trajectories) / num_users)


        with open(dataset_path2, 'rb') as f:
            low_trajectories = pickle.load(f)
        sorted_trajectories = sorted(low_trajectories, key=lambda traj: sum(traj['rewards']))
        num_botton_traj = contem_traj_num * contem_client_num
        bottom_trajectories = sorted_trajectories[:num_botton_traj]
        #for idx, traj in enumerate(bottom_trajectories):
        #    print(f"Trajectory {idx + 1}: Sum of rewards = {sum(traj['rewards'])}")
        #tmp_return = [sum(tmp_traj['rewards']) for tmp_traj in bottom_trajectories]
        #returns_df = pd.DataFrame({'Returns': tmp_return})
        #csv_file_path = 'bottom_returns_tmp.csv'
        #returns_df.to_csv(csv_file_path, index=False)
        #print(f"bottom returns of saved to {csv_file_path}")




        random.shuffle(bottom_trajectories)
        user_low_trajectories = np.array_split(bottom_trajectories, contem_client_num)
        user_low_trajectories = [list(group) for group in user_low_trajectories]

        selected_clients = random.sample(range(num_users), int(contem_client_num))
        for i, client_id in enumerate(selected_clients):
            user_trajectories[client_id] = (
                user_low_trajectories[i][:contem_traj_num] +  # Replace with low trajectories
                user_trajectories[client_id][contem_traj_num:]        # Keep the remaining original trajectories
            )
            #tmp_return = [sum(tmp_traj['rewards']) for tmp_traj in user_trajectories[client_id]]
            #returns_df = pd.DataFrame({'Returns': tmp_return})
            #csv_file_path = 'sorted_returns_tmp.csv'
            #returns_df.to_csv(csv_file_path, index=False)
            #print(f"Sorted returns of {client_id} saved to {csv_file_path}")

        contem_info = [
            f'total trajectories : {len(trajectories)}',
            f'number of clients : {num_users}',
            f'contemination ratio : {contem_ratio}',
            f'conteminatied trajectories per client : {contem_traj_num}',
            f'number of conteminated client : {contem_client_num}',
            f'contaminated clients : {", ".join(map(str, selected_clients))}',
        ]
        line_max_length = max(len(line) for line in contem_info)
        border = '*' * (line_max_length + 6)
        print(border)
        for line in contem_info:
            print(f"** {line.ljust(line_max_length)} **")
        print(border)


    



    user_rewards_total = []
    user_rewards_std, user_rewards_mean, user_rewards_min = [], [], []
    user_returns = []

    for user_trajectory in user_trajectories:
        trajectory_sums = []
        for traj in user_trajectory:
            total_reward = traj['rewards'].sum() - REF_MIN_SCORE
            trajectory_sums.append(total_reward)
        user_rewards_std.append(np.std(trajectory_sums))
        user_rewards_mean.append(np.mean(trajectory_sums))
        user_rewards_min.append(np.min(trajectory_sums))
        user_returns.append(trajectory_sums)

    print(f'std : {user_rewards_std}')
    print(f'mean : {user_rewards_mean}')
    print(f'min : {user_rewards_min}')

    if fed_type == 'KMFed' :
        reward_features = np.array(list(zip(user_rewards_mean, user_rewards_min)))
        num_clusters = variant['num_clusters']
        kmeans = KMeans(n_clusters=num_clusters, random_state=0, n_init=10)
        cluster_labels = kmeans.fit_predict(reward_features)

        cluster_means = {}
        for cluster in range(num_clusters):
            cluster_means[cluster] = np.mean([user_rewards_mean[i] for i in range(len(user_rewards_mean)) if cluster_labels[i] == cluster])
        
        best_cluster = max(cluster_means, key=cluster_means.get)
        print(f"Selected Best Cluster: {best_cluster}")    

        selected_users = [i for i in range(len(cluster_labels)) if cluster_labels[i] == best_cluster]
        print(f"Selected Users for Training: {selected_users}")

    if fed_type == 'ASCS' :
        #stats = [(len(user_return), np.mean(user_return), np.var(user_return, ddof=1)) for user_return in user_returns]
        #t_tests = pairwise_t_tests(stats)
        #for (i, j), t_stat, df, p in t_tests:
        #    print(f"t-test between group {i} and {j}: t-stat={t_stat:.4f}, df={df:.4f}, p-value={p:.4f}")
        #groupings = find_groups(t_tests, tt_alpha)

        stats = [(len(user_return), np.mean(user_return), np.var(user_return, ddof=1), np.max(user_return)) for user_return in user_returns]
        groupings = adaptive_statistical_client_selection(stats, alpha=cs_alpha)
        print("Identified Groups:")
        group_means = {}
        for group in groupings:
            print(group)
            group_mean = np.mean([np.mean(user_returns[i]) for i in group])
            group_means[tuple(group)] = group_mean

        best_group = max(group_means, key=group_means.get)
        print("\nBest Group (Highest Average Return):", best_group)
        print("Average Return of Best Group:", group_means[best_group])
        selected_users = list(best_group)
        print(f"Selected Users for Training: {selected_users}")

        ## ablation ##
        if variant.get('ablation', False):
            alpha_str = str(cs_alpha).replace('.', 'p')
            save_path = os.path.join("./abl_logs/", f"{env_name}_{dataset}_{mix_users}_{mix_dataset}_{alpha_str}.txt")
            selected_users_str = ','.join(map(str, selected_users))
            with open(save_path, 'a') as f:
                f.write(selected_users_str + '\n')
            prRed(f"Selected users saved to {save_path}")
            prRed("Experiment terminated after saving selected users (ablation mode).")
            return

    # save all path information into separate lists
    mode = variant.get('mode', 'normal')
    states, traj_lens, returns = [], [], []
    for path in trajectories:
        if mode == 'delayed':  # delayed: all rewards moved to end of trajectory
            path['rewards'][-1] = path['rewards'].sum()
            path['rewards'][:-1] = 0.
        states.append(path['observations'])
        traj_lens.append(len(path['observations']))
        returns.append(path['rewards'].sum())
    traj_lens, returns = np.array(traj_lens), np.array(returns)

    # used for input normalization
    states = np.concatenate(states, axis=0)
    state_mean, state_std = np.mean(states, axis=0), np.std(states, axis=0) + 1e-6

    num_timesteps = sum(traj_lens)

    print('=' * 50)
    print(f'Starting new experiment: {env_name} {dataset}')
    print(f'seed:{seed}, fed type:{fed_type}')
    print(f'{len(traj_lens)} trajectories, {num_timesteps} timesteps found')
    print(f'Average return: {np.mean(returns):.2f}, std: {np.std(returns):.2f}')
    print(f'Max return: {np.max(returns):.2f}, min: {np.min(returns):.2f}')
    print('=' * 50)

    K = variant['K']
    batch_size = variant['batch_size']
    num_eval_episodes = variant['num_eval_episodes']
    pct_traj = variant.get('pct_traj', 1.)

    # only train on top pct_traj trajectories (for %BC experiment)
    num_timesteps = max(int(pct_traj*num_timesteps), 1)
    sorted_inds = np.argsort(returns)  # lowest to highest
    num_trajectories = 1
    timesteps = traj_lens[sorted_inds[-1]]
    ind = len(trajectories) - 2
    while ind >= 0 and timesteps + traj_lens[sorted_inds[ind]] <= num_timesteps:
        timesteps += traj_lens[sorted_inds[ind]]
        num_trajectories += 1
        ind -= 1
    sorted_inds = sorted_inds[-num_trajectories:]

    # used to reweight sampling so we sample according to timesteps instead of trajectories
    p_sample = traj_lens[sorted_inds] / sum(traj_lens[sorted_inds])

    #######################################################
    ######### 전체 dataset 쓰는 get_batch ##################
    #######################################################


    def get_batch(batch_size=batch_size, max_len=K):
        batch_inds = np.random.choice(
            np.arange(num_trajectories),
            size=batch_size,
            replace=True,
            p=p_sample,  # reweights so we sample according to timesteps
        )
        #print("batch_inds :", batch_inds)

        s, a, r, d, rtg, timesteps, mask = [], [], [], [], [], [], []
        
        for i in range(batch_size):
            traj = trajectories[int(sorted_inds[batch_inds[i]])]
            si = random.randint(0, traj['rewards'].shape[0] - 1)
            #print("si :", si)

            # get sequences from dataset
            s.append(traj['observations'][si:si + max_len].reshape(1, -1, state_dim))
            a.append(traj['actions'][si:si + max_len].reshape(1, -1, act_dim))
            r.append(traj['rewards'][si:si + max_len].reshape(1, -1, 1))
            if 'terminals' in traj:
                d.append(traj['terminals'][si:si + max_len].reshape(1, -1))
            else:
                d.append(traj['dones'][si:si + max_len].reshape(1, -1))
            timesteps.append(np.arange(si, si + s[-1].shape[1]).reshape(1, -1))
            timesteps[-1][timesteps[-1] >= max_ep_len] = max_ep_len-1  # padding cutoff
            rtg.append(discount_cumsum(traj['rewards'][si:], gamma=1.)[:s[-1].shape[1] + 1].reshape(1, -1, 1))
            if rtg[-1].shape[1] <= s[-1].shape[1]:
                rtg[-1] = np.concatenate([rtg[-1], np.zeros((1, 1, 1))], axis=1)

            # padding and state + reward normalization
            tlen = s[-1].shape[1]
            s[-1] = np.concatenate([np.zeros((1, max_len - tlen, state_dim)), s[-1]], axis=1)
            s[-1] = (s[-1] - state_mean) / state_std
            a[-1] = np.concatenate([np.ones((1, max_len - tlen, act_dim)) * -10., a[-1]], axis=1)
            r[-1] = np.concatenate([np.zeros((1, max_len - tlen, 1)), r[-1]], axis=1)
            d[-1] = np.concatenate([np.ones((1, max_len - tlen)) * 2, d[-1]], axis=1)
            rtg[-1] = np.concatenate([np.zeros((1, max_len - tlen, 1)), rtg[-1]], axis=1) / scale
            timesteps[-1] = np.concatenate([np.zeros((1, max_len - tlen)), timesteps[-1]], axis=1)
            mask.append(np.concatenate([np.zeros((1, max_len - tlen)), np.ones((1, tlen))], axis=1))

        s = torch.from_numpy(np.concatenate(s, axis=0)).to(dtype=torch.float32, device=device)
        a = torch.from_numpy(np.concatenate(a, axis=0)).to(dtype=torch.float32, device=device)
        r = torch.from_numpy(np.concatenate(r, axis=0)).to(dtype=torch.float32, device=device)
        d = torch.from_numpy(np.concatenate(d, axis=0)).to(dtype=torch.long, device=device)
        rtg = torch.from_numpy(np.concatenate(rtg, axis=0)).to(dtype=torch.float32, device=device)
        timesteps = torch.from_numpy(np.concatenate(timesteps, axis=0)).to(dtype=torch.long, device=device)
        mask = torch.from_numpy(np.concatenate(mask, axis=0)).to(device=device)

        return s, a, r, d, rtg, timesteps, mask
    
    ###########################################################################
    ################## split 해서 쓰는 get_batch ###############################
    ###########offline pretraining 에서 offline dataset 랜덤하게 불러오는 함수 ##
    ###########################################################################


    def get_batch_sfl(user_id, batch_size=batch_size, max_len=K, device=device):
        user_trajectory = user_trajectories[user_id]  # 각 user가 자신의 데이터에만 접근
        np.random.shuffle(user_trajectory)
        user_traj_lens = np.array([len(t['observations']) for t in user_trajectory])
        #sorted_inds = np.argsort([t['rewards'].sum() for t in user_trajectory])  # 각 user 데이터에서만 정렬
        p_sample = user_traj_lens / user_traj_lens.sum()  # user 데이터에 기반한 샘플 확률
        #p_sample += np.random.uniform(0, 0.01, size=p_sample.shape)
        #p_sample = p_sample / p_sample.sum()

        batch_inds = np.random.choice(
            np.arange(len(user_trajectory)),
            size=batch_size,
            replace=True,
            p=p_sample,
        )
        #print("batch_inds :", batch_inds)
        #print(f'{user_id}th trajectory : {len(user_trajectory)}')
        #print(user_traj_lens)

        s, a, r, d, rtg, timesteps, mask = [], [], [], [], [], [], []
        for i in range(batch_size):
            traj = user_trajectory[batch_inds[i]]
            si = random.randint(0, traj['rewards'].shape[0] - 1)
            #print("si :", si)
            # get sequences from dataset
            s.append(traj['observations'][si:si + max_len].reshape(1, -1, state_dim))
            a.append(traj['actions'][si:si + max_len].reshape(1, -1, act_dim))
            r.append(traj['rewards'][si:si + max_len].reshape(1, -1, 1))
            if 'terminals' in traj:
                d.append(traj['terminals'][si:si + max_len].reshape(1, -1))
            else:
                d.append(traj['dones'][si:si + max_len].reshape(1, -1))
            timesteps.append(np.arange(si, si + s[-1].shape[1]).reshape(1, -1))
            timesteps[-1][timesteps[-1] >= max_ep_len] = max_ep_len-1  # padding cutoff
            rtg.append(discount_cumsum(traj['rewards'][si:], gamma=1.)[:s[-1].shape[1] + 1].reshape(1, -1, 1))
            if rtg[-1].shape[1] <= s[-1].shape[1]:
                rtg[-1] = np.concatenate([rtg[-1], np.zeros((1, 1, 1))], axis=1)
            # Padding 및 정규화
            tlen = s[-1].shape[1]
            s[-1] = np.concatenate([np.zeros((1, max_len - tlen, state_dim)), s[-1]], axis=1)
            s[-1] = (s[-1] - state_mean) / state_std
            a[-1] = np.concatenate([np.ones((1, max_len - tlen, act_dim)) * -10., a[-1]], axis=1)
            r[-1] = np.concatenate([np.zeros((1, max_len - tlen, 1)), r[-1]], axis=1)
            d[-1] = np.concatenate([np.ones((1, max_len - tlen)) * 2, d[-1]], axis=1)
            rtg[-1] = np.concatenate([np.zeros((1, max_len - tlen, 1)), rtg[-1]], axis=1) / scale
            timesteps[-1] = np.concatenate([np.zeros((1, max_len - tlen)), timesteps[-1]], axis=1)
            mask.append(np.concatenate([np.zeros((1, max_len - tlen)), np.ones((1, tlen))], axis=1))

        s = torch.from_numpy(np.concatenate(s, axis=0)).to(dtype=torch.float32, device=device)
        a = torch.from_numpy(np.concatenate(a, axis=0)).to(dtype=torch.float32, device=device)
        r = torch.from_numpy(np.concatenate(r, axis=0)).to(dtype=torch.float32, device=device)
        d = torch.from_numpy(np.concatenate(d, axis=0)).to(dtype=torch.long, device=device)
        rtg = torch.from_numpy(np.concatenate(rtg, axis=0)).to(dtype=torch.float32, device=device)
        timesteps = torch.from_numpy(np.concatenate(timesteps, axis=0)).to(dtype=torch.long, device=device)
        mask = torch.from_numpy(np.concatenate(mask, axis=0)).to(device=device)

        return s, a, r, d, rtg, timesteps, mask


    ##########################################################
    ############## eval 함수 #################################
    ###### evlauation/ evaluate_episode* 에 정의 #############
    #########################################################


    def eval_episodes(target_rew, seed):
        if model_type == 'sfl' :
            def fn(server_model, client_model) :
                returns, lengths = [], []
                for _ in range(num_eval_episodes):
                    with torch.no_grad():
                        ret, length = evaluate_episode_sfl(
                                env,
                                state_dim,
                                act_dim,
                                server_model,
                                client_model,
                                max_ep_len=max_ep_len,
                                scale=scale,
                                target_return=target_rew/scale,
                                mode=mode,
                                state_mean=state_mean,
                                state_std=state_std,
                                device=device,
                                seed=seed,
                        )
                    returns.append(ret)
                    lengths.append(length)
                return {
                    f'target_{target_rew}_return_mean': np.mean(returns),
                    f'target_{target_rew}_return_std': np.std(returns),
                    f'target_{target_rew}_length_mean': np.mean(lengths),
                    f'target_{target_rew}_length_std': np.std(lengths),
                }
        else :
            def fn(model):
                returns, lengths = [], []
                for _ in range(num_eval_episodes):
                    with torch.no_grad():
                        if model_type == 'dt':
                            ret, length = evaluate_episode_rtg(
                                env,
                                state_dim,
                                act_dim,
                                model,
                                max_ep_len=max_ep_len,
                                scale=scale,
                                target_return=target_rew/scale,
                                mode=mode,
                                state_mean=state_mean,
                                state_std=state_std,
                                device=device,
                                seed=seed,
                            )                       
                        else:
                            ret, length = evaluate_episode(
                                env,
                                state_dim,
                                act_dim,
                                model,
                                max_ep_len=max_ep_len,
                                target_return=target_rew/scale,
                                mode=mode,
                                state_mean=state_mean,
                                state_std=state_std,
                                device=device,
                                seed=seed,
                            )
                    returns.append(ret)
                    lengths.append(length)
                return {
                    f'target_{target_rew}_return_mean': np.mean(returns),
                    f'target_{target_rew}_return_std': np.std(returns),
                    f'target_{target_rew}_length_mean': np.mean(lengths),
                    f'target_{target_rew}_length_std': np.std(lengths),
                }
        return fn

    ##############################################################
    ############  Model 생성 ######################################
    ############ model 은 models/decision_transformer.py 에 #######
    ###############################################################

    if model_type == 'dt':
        model = DecisionTransformer(
            state_dim=state_dim,
            act_dim=act_dim,
            max_length=K,
            max_ep_len=max_ep_len,
            hidden_size=variant['embed_dim'],
            n_layer=variant['n_layer'],
            n_head=variant['n_head'],
            n_inner=4*variant['embed_dim'],
            activation_function=variant['activation_function'],
            n_positions=1024,
            resid_pdrop=variant['dropout'],
            attn_pdrop=variant['dropout'],
        )
    elif model_type == 'bc':
        model = MLPBCModel(
            state_dim=state_dim,
            act_dim=act_dim,
            max_length=K,
            hidden_size=variant['embed_dim'],
            n_layer=variant['n_layer'],
        )
    elif model_type == 'sfl' :
        net_glob_client = DecisionTransformer_client_side(
            state_dim=state_dim,
            act_dim=act_dim,
            max_length=K,
            max_ep_len=max_ep_len,
            hidden_size=variant['embed_dim'],
        )
        net_glob_server = DecisionTransformer_server_side(
            state_dim=state_dim,
            act_dim=act_dim,
            hidden_size=variant['embed_dim'],
            n_layer=variant['n_layer'],
            n_head=variant['n_head'],
            n_inner=4*variant['embed_dim'],
            activation_function=variant['activation_function'],
            n_positions=1024,
            resid_pdrop=variant['dropout'],
            attn_pdrop=variant['dropout'],
        )

    else:
        raise NotImplementedError

    if model_type == 'sfl' :
        net_glob_client.to(device)
        net_glob_server.to(device)
    else :
        model = model.to(device=device)
    
    # Initialize SCAFFOLD control variates if needed
    if model_type == 'sfl' and fed_type == 'SCAFFOLD':
        scaffold_c_global_client = {name: torch.zeros_like(param) for name, param in net_glob_client.named_parameters()}
        scaffold_c_global_server = {name: torch.zeros_like(param) for name, param in net_glob_server.named_parameters()}
        scaffold_c_clients = [
            {name: torch.zeros_like(param) for name, param in net_glob_client.named_parameters()}
            for _ in range(num_users)
        ]
        scaffold_c_servers = [
            {name: torch.zeros_like(param) for name, param in net_glob_server.named_parameters()}
            for _ in range(num_users)
        ]


    def FedAvg(w):
        if len(w) == 0:
            print("Warning: No successful clients for FedAvg, skipping aggregation")
            return None
        w_avg = copy.deepcopy(w[0])
        for k in w_avg.keys():
            for i in range(1, len(w)):
                w_avg[k] += w[i][k]
            w_avg[k] = torch.div(w_avg[k], len(w))
        return w_avg

    def FedStdWeighted(w, rtg_std):
        epsilon = 1e-7
        weights = torch.tensor([1 / (std + epsilon) for std in rtg_std])
        
        weights = weights / weights.sum()
        print(weights)
        
        w_std = copy.deepcopy(w[0])
        for k in w_std.keys():
            w_std[k] = sum(weights[i] * w[i][k] for i in range(len(w)))

        return w_std

    def FedVarWeighted(w, rtg_std):
        epsilon = 1e-7
        weights = torch.tensor([1 / (std**2 + epsilon) for std in rtg_std])
        
        weights = weights / weights.sum()
        print(weights)
        
        w_var = copy.deepcopy(w[0])
        for k in w_var.keys():
            w_var[k] = sum(weights[i] * w[i][k] for i in range(len(w)))

        return w_var

    def FedSNRWeighted(w, rtg_std, rtg_mean):
        epsilon = 1e-7
        weights = torch.tensor([mean / (std + epsilon) for mean, std in zip(rtg_mean, rtg_std)])
        #weights = [mean / (std + epsilon) for mean, std in zip(rtg_mean, rtg_std)]
        #weights = torch.tensor(weights)
       
        weights = weights / weights.sum()
        print(weights)
    
        w_snr = copy.deepcopy(w[0])
        for k in w_snr.keys():
            w_snr[k] = sum(weights[i] * w[i][k] for i in range(len(w)))

        return w_snr

    def GreedyFed(w, rtg_mean):
        weights = torch.tensor(rtg_mean, dtype=torch.float32)
       
        weights = weights / weights.sum()
        print(weights)
    
        w_rtg = copy.deepcopy(w[0])
        for k in w_rtg.keys():
            w_rtg[k] = sum(weights[i] * w[i][k] for i in range(len(w)))

        return w_rtg

    def GreedyFed_2(w, rtg_mean, current_iter, max_iter):
        epsilon_start = 1.0  # 초기에는 uniform weight
        epsilon_end = 0.0    # 마지막에는 reward 기반 weight
        epsilon_decay = epsilon_start * (1 - current_iter / max_iter)
    
        # 초기에는 uniform weight, 이후 점차 reward 기반 가중치로 변경
        if current_iter == 0:
            weights = torch.ones(len(rtg_mean)) / len(rtg_mean)
        else:
            uniform_weights = torch.ones(len(rtg_mean)) / len(rtg_mean)
            mean_based_weights = torch.tensor(rtg_mean, dtype=torch.float32)
            mean_based_weights = mean_based_weights / mean_based_weights.sum()
        
            # 선형 감소 적용: epsilon_decay가 0이 되면 mean 기반으로만 적용됨
            weights = epsilon_decay * uniform_weights + (1 - epsilon_decay) * mean_based_weights
    
        print(f"Iteration {current_iter}/{max_iter} - GreedyFed weights: {weights.numpy()}")

        w_rtg = copy.deepcopy(w[0])
        for k in w_rtg.keys():
            w_rtg[k] = sum(weights[i] * w[i][k] for i in range(len(w)))

        return w_rtg

    def FedProx(w_locals, w_global, mu=0.01):
        """
        FedProx aggregation with proximal term
        mu: proximal term coefficient
        """
        w_avg = copy.deepcopy(w_locals[0])
        for k in w_avg.keys():
            for i in range(1, len(w_locals)):
                w_avg[k] += w_locals[i][k]
            w_avg[k] = torch.div(w_avg[k], len(w_locals))
        return w_avg

    def SCAFFOLD_aggregate(w_locals, c_locals, c_global, num_clients):
        """
        SCAFFOLD aggregation with control variates
        """
        if not w_locals:
            print("Warning: No successful clients for SCAFFOLD aggregation")
            return None, c_global
        # FedAvg
        w_avg = copy.deepcopy(w_locals[0])
        for k in w_avg.keys():
            for i in range(1, len(w_locals)):
                w_avg[k] += w_locals[i][k]
            w_avg[k] = torch.div(w_avg[k], len(w_locals))
        # c_global <- mean(c_i)
        c_global_new = {k: torch.zeros_like(v) for k, v in c_global.items()}
        if c_locals:
            for c_i in c_locals:
                for k in c_global_new.keys():
                    if k in c_i:
                        c_global_new[k] += c_i[k]
            for k in c_global_new.keys():
                c_global_new[k] /= max(len(c_locals), 1)
        return w_avg, c_global_new

    def train_client_parallel(args):
        """
        Parallel client training function
        """
        try:
            (idx, net_glob_client, net_glob_server, user_trajectories, variant, 
             warmup_steps, batch_size, get_batch_sfl, fed_type, global_client_state, 
             global_server_state, scaffold_c_clients, scaffold_c_servers, 
             scaffold_c_global_client, scaffold_c_global_server, device) = args
            
            # Set device for this process/thread
            if device == 'cuda' and torch.cuda.is_available():
                # Multi GPU support: distribute clients across available GPUs
                gpu_count = torch.cuda.device_count()
                if gpu_count > 1:
                    # Assign GPU based on client index for load balancing
                    gpu_id = int(idx) % gpu_count  # Ensure gpu_id is integer
                    torch.cuda.set_device(gpu_id)
                    device = torch.device(f'cuda:{gpu_id}')
                    print(f"Client {idx} assigned to GPU {gpu_id}")
                else:
                    # Single GPU case
                    torch.cuda.set_device(0)
                    device = torch.device('cuda:0')
                # Clear cache to avoid memory conflicts in parallel processing
                torch.cuda.empty_cache()
            elif device == 'cuda':
                device = torch.device('cuda')
            else:
                device = torch.device('cpu')
            
            print(f"Starting training for client {idx}")
        except Exception as e:
            print(f"Error in client {idx} initialization: {e}")
            return None
        
        np.random.shuffle(user_trajectories[idx])
        
        # Create server model copy and move to correct device
        net_model_server = copy.deepcopy(net_glob_server)
        net_model_server = net_model_server.to(device)
        
        s_optimizer = torch.optim.AdamW(
            net_model_server.parameters(),
            lr=variant['s_learning_rate'],
            weight_decay=variant['s_weight_decay'],
        )
        s_scheduler = torch.optim.lr_scheduler.LambdaLR(
            s_optimizer,
            lambda steps: min((steps+1)/warmup_steps, 1)
        )
        # Create client model copy and move to correct device
        client_model = copy.deepcopy(net_glob_client)
        client_model = client_model.to(device)
        c_optimizer = torch.optim.AdamW(
            client_model.parameters(),
            lr=variant['c_learning_rate'],
            weight_decay=variant['c_weight_decay'],
        )
        c_scheduler = torch.optim.lr_scheduler.LambdaLR(
            c_optimizer,
            lambda steps: min((steps+1)/warmup_steps, 1)
        )     
        
        # Prepare parameters for FedProx and SCAFFOLD
        trainer_args = {
            'idx': idx,
            'server_model': net_model_server,
            'client_model': client_model,
            's_optimizer': s_optimizer,
            'c_optimizer': c_optimizer,
            'batch_size': batch_size,
            'get_batch': get_batch_sfl,
            's_scheduler': s_scheduler,
            'c_scheduler': c_scheduler,
            'loss_fn': lambda s_hat, a_hat, r_hat, s, a, r: torch.mean((a_hat - a)**2),
            'fed_type': fed_type,
        }
        
        if fed_type == 'FedProx':
            # Move global states to correct device for FedProx
            global_client_state_device = {k: v.to(device) for k, v in global_client_state.items()}
            global_server_state_device = {k: v.to(device) for k, v in global_server_state.items()}
            
            trainer_args['global_client_state'] = global_client_state_device
            trainer_args['global_server_state'] = global_server_state_device
            trainer_args['mu'] = variant.get('mu', 0.01)
        elif fed_type == 'SCAFFOLD':
            # Move SCAFFOLD control variates to correct device
            scaffold_c_client_device = None
            scaffold_c_server_device = None
            scaffold_c_global_client_device = None
            scaffold_c_global_server_device = None
            
            if scaffold_c_clients and idx < len(scaffold_c_clients):
                scaffold_c_client_device = {k: v.to(device) for k, v in scaffold_c_clients[idx].items()}
            if scaffold_c_servers and idx < len(scaffold_c_servers):
                scaffold_c_server_device = {k: v.to(device) for k, v in scaffold_c_servers[idx].items()}
            if scaffold_c_global_client:
                scaffold_c_global_client_device = {k: v.to(device) for k, v in scaffold_c_global_client.items()}
            if scaffold_c_global_server:
                scaffold_c_global_server_device = {k: v.to(device) for k, v in scaffold_c_global_server.items()}
            
            # Move global states to correct device
            global_client_state_device = {k: v.to(device) for k, v in global_client_state.items()}
            global_server_state_device = {k: v.to(device) for k, v in global_server_state.items()}
            
            trainer_args['scaffold_c_client'] = scaffold_c_client_device
            trainer_args['scaffold_c_server'] = scaffold_c_server_device
            trainer_args['scaffold_c_global_client'] = scaffold_c_global_client_device
            trainer_args['scaffold_c_global_server'] = scaffold_c_global_server_device
            trainer_args['global_client_state'] = global_client_state_device
            trainer_args['global_server_state'] = global_server_state_device
        
        local = sfl_Trainer(**trainer_args)
        
        try:
            if fed_type == 'SCAFFOLD':
                outputs, w_server, w_client, rtg_std, rtg_mean, c_client_new, c_server_new = local.train_iteration(num_steps=variant['num_steps_per_iter'], iter_num=0, print_logs=False)
                print(f"Client {idx} training completed successfully")
                
                # Move results back to CPU for aggregation
                w_server_cpu = {k: v.cpu() for k, v in w_server.items()}
                w_client_cpu = {k: v.cpu() for k, v in w_client.items()}
                c_client_new_cpu = {k: v.cpu() for k, v in c_client_new.items()}
                c_server_new_cpu = {k: v.cpu() for k, v in c_server_new.items()}
                
                return idx, w_server_cpu, w_client_cpu, rtg_std, rtg_mean, c_client_new_cpu, c_server_new_cpu
            else:
                outputs, w_server, w_client, rtg_std, rtg_mean = local.train_iteration(num_steps=variant['num_steps_per_iter'], iter_num=0, print_logs=False)
                print(f"Client {idx} training completed successfully")
                
                # Move results back to CPU for aggregation
                w_server_cpu = {k: v.cpu() for k, v in w_server.items()}
                w_client_cpu = {k: v.cpu() for k, v in w_client.items()}
                
                return idx, w_server_cpu, w_client_cpu, rtg_std, rtg_mean
        except Exception as e:
            print(f"Error in client {idx} training: {e}")
            return None

    w_glob_server = net_glob_server.state_dict()
    w_locals_server = []


    # 각 클라이언트용 서버모델은 순차 학습 경로에서 매 라운드/매 클라마다 deepcopy로 생성
    net_server = copy.deepcopy(net_glob_server).to(device)

    ##############################################################################
    ##################### optimizer 및 schedular #################################
    #############################################################################

    ######## sfl 은 user 갯수만큼 만들어야 돼서 for 문 안에 넣어 놓음 ##############

    warmup_steps = variant['warmup_steps']
    if model_type == 'sfl':
        pass
    else :
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=variant['learning_rate'],
            weight_decay=variant['weight_decay'],
        )
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda steps: min((steps+1)/warmup_steps, 1)
        )

    ###################################################################################
    ################### Trainer, training/*trainer 에 정의 ############################
    ##################################################################################

    ######## sfl 은 user 갯수만큼 만들어야 돼서 for 문 안에 넣어 놓음 ##############


    if model_type == 'dt':
        trainer = SequenceTrainer(
            model=model,
            optimizer=optimizer,
            batch_size=batch_size,
            get_batch=get_batch,
            scheduler=scheduler,
            loss_fn=lambda s_hat, a_hat, r_hat, s, a, r: torch.mean((a_hat - a)**2),
            eval_fns=[eval_episodes(tar, seed) for tar in env_targets],
        )
    elif model_type == 'bc':
        trainer = ActTrainer(
            model=model,
            optimizer=optimizer,
            batch_size=batch_size,
            get_batch=get_batch,
            scheduler=scheduler,
            loss_fn=lambda s_hat, a_hat, r_hat, s, a, r: torch.mean((a_hat - a)**2),
            eval_fns=[eval_episodes(tar,seed) for tar in env_targets],
        )

    if log_to_wandb:
        wandb.init(
            name=exp_prefix,
            group=group_name,
            project='decision-transformer',
            config=variant
        )
        # wandb.watch(model)  # wandb has some bug

    ###########################################################################
    ############## sfl 일때만 for 써서 fed. learning ###########################
    ###########################################################################
    for iter in range(variant['max_iters']):
        if model_type == 'sfl' :
            # Snapshot global weights for this round (used by FedProx/SCAFFOLD)
            global_client_state = copy.deepcopy(net_glob_client.state_dict())
            global_server_state = copy.deepcopy(net_glob_server.state_dict())
            if fed_type == 'KMFed' or fed_type == 'ASCS':
                idxs_users = selected_users
            else :
                m = max(int(frac * num_users), 1)
                idxs_users = np.random.choice(range(num_users), m, replace = False)
            w_locals_client = []
            w_locals_server = []
            std_locals = []
            mean_locals = []

            # Choose parallel processing method
            use_parallel = variant.get('use_parallel', True)
            parallel_method = variant.get('parallel_method', 'thread')  # 'thread' or 'process'
            max_workers = variant.get('max_workers')
            if max_workers is None:
                max_workers = min(len(idxs_users), multiprocessing.cpu_count())

            if use_parallel and len(idxs_users) > 1:
                # GPU 사용 시 정보 출력
                if device == 'cuda':
                    gpu_count = torch.cuda.device_count()
                    print(f"Detected {gpu_count} GPU(s)")
                    
                    if gpu_count == 1:
                        if parallel_method == 'process':
                            print("Warning: ProcessPoolExecutor with single GPU may cause memory conflicts.")
                            print("Consider using ThreadPoolExecutor for better GPU memory management.")
                        print(f"GPU 0 Memory before training: {torch.cuda.memory_allocated(0)/1024**2:.1f}MB / {torch.cuda.memory_reserved(0)/1024**2:.1f}MB")
                    else:
                        print(f"Multi-GPU setup: Clients will be distributed across {gpu_count} GPUs")
                        print("Both ThreadPoolExecutor and ProcessPoolExecutor work well with multi-GPU")
                        for i in range(gpu_count):
                            print(f"GPU {i} Memory before training: {torch.cuda.memory_allocated(i)/1024**2:.1f}MB / {torch.cuda.memory_reserved(i)/1024**2:.1f}MB")
                
                print(f"Using parallel training with {parallel_method} method, max_workers: {max_workers}")
                
                # Prepare arguments for parallel processing
                parallel_args = []
                for idx in idxs_users:
                    # Set scaffold variables to None if not using SCAFFOLD
                    scaffold_c_clients_arg = scaffold_c_clients if fed_type == 'SCAFFOLD' else None
                    scaffold_c_servers_arg = scaffold_c_servers if fed_type == 'SCAFFOLD' else None
                    scaffold_c_global_client_arg = scaffold_c_global_client if fed_type == 'SCAFFOLD' else None
                    scaffold_c_global_server_arg = scaffold_c_global_server if fed_type == 'SCAFFOLD' else None
                    
                    args = (idx, net_glob_client, net_glob_server, user_trajectories, variant, 
                           warmup_steps, batch_size, get_batch_sfl, fed_type, global_client_state, 
                           global_server_state, scaffold_c_clients_arg, scaffold_c_servers_arg, 
                           scaffold_c_global_client_arg, scaffold_c_global_server_arg, device)
                    parallel_args.append(args)
                
                # Execute parallel training
                if parallel_method == 'process':
                    # Single GPU에서만 worker 수 제한
                    if device == 'cuda' and torch.cuda.device_count() == 1:
                        original_max_workers = max_workers
                        max_workers = min(max_workers, 2)  # Single GPU 사용시 최대 2개 프로세스
                        if original_max_workers != max_workers:
                            print(f"Limited max_workers to {max_workers} for single GPU stability with ProcessPoolExecutor")
                    with ProcessPoolExecutor(max_workers=max_workers) as executor:
                        results = list(executor.map(train_client_parallel, parallel_args))
                else:  # thread
                    with ThreadPoolExecutor(max_workers=max_workers) as executor:
                        results = list(executor.map(train_client_parallel, parallel_args))
                
                # Process results
                successful_results = [r for r in results if r is not None]
                if len(successful_results) != len(results):
                    print(f"Warning: {len(results) - len(successful_results)} clients failed during training")
                
                for result in successful_results:
                    if fed_type == 'SCAFFOLD':
                        idx, w_server, w_client, rtg_std, rtg_mean, c_client_new, c_server_new = result
                        # Store updated control variates
                        scaffold_c_clients[idx] = c_client_new
                        scaffold_c_servers[idx] = c_server_new
                    else:
                        idx, w_server, w_client, rtg_std, rtg_mean = result
                    
                    w_locals_server.append(w_server)
                    w_locals_client.append(w_client)
                    std_locals.append(rtg_std)
                    mean_locals.append(rtg_mean)
                    
                print(f"Parallel training completed for {len(successful_results)} clients")
                
                # GPU 메모리 정리
                if device == 'cuda':
                    gpu_count = torch.cuda.device_count()
                    for i in range(gpu_count):
                        torch.cuda.empty_cache()
                    
                    if gpu_count == 1:
                        print(f"GPU 0 Memory after training: {torch.cuda.memory_allocated(0)/1024**2:.1f}MB / {torch.cuda.memory_reserved(0)/1024**2:.1f}MB")
                    else:
                        print("GPU Memory after training:")
                        for i in range(gpu_count):
                            print(f"  GPU {i}: {torch.cuda.memory_allocated(i)/1024**2:.1f}MB / {torch.cuda.memory_reserved(i)/1024**2:.1f}MB")
                
            else:
                # Sequential training (original method)
                print("Using sequential training")
                for idx in idxs_users :
                    np.random.shuffle(user_trajectories[idx])
                    # 클라이언트별 독립 서버 모델 복사본
                    local_server = copy.deepcopy(net_glob_server).to(device)
                    s_optimizer = torch.optim.AdamW(
                        local_server.parameters(),
                        lr=variant['s_learning_rate'],
                        weight_decay=variant['s_weight_decay'],
                    )
                    s_scheduler = torch.optim.lr_scheduler.LambdaLR(
                        s_optimizer,
                        lambda steps: min((steps+1)/warmup_steps, 1)
                    )
                    client_model = copy.deepcopy(net_glob_client).to(device)
                    c_optimizer = torch.optim.AdamW(
                        client_model.parameters(),
                        lr=variant['c_learning_rate'],
                        weight_decay=variant['c_weight_decay'],
                    )
                    c_scheduler = torch.optim.lr_scheduler.LambdaLR(
                        c_optimizer,
                        lambda steps: min((steps+1)/warmup_steps, 1)
                    )     
                    
                    # Prepare parameters for FedProx and SCAFFOLD
                    trainer_args = {
                        'idx': idx,
                        'server_model': local_server,
                        'client_model': client_model,
                        's_optimizer': s_optimizer,
                        'c_optimizer': c_optimizer,
                        'batch_size': batch_size,
                        'get_batch': get_batch_sfl,
                        's_scheduler': s_scheduler,
                        'c_scheduler': c_scheduler,
                        'loss_fn': lambda s_hat, a_hat, r_hat, s, a, r: torch.mean((a_hat - a)**2),
                        'fed_type': fed_type,
                    }
                    
                    if fed_type == 'FedProx':
                        trainer_args['global_client_state'] = global_client_state
                        trainer_args['global_server_state'] = global_server_state
                        trainer_args['mu'] = variant.get('mu', 0.01)
                    elif fed_type == 'SCAFFOLD':
                        trainer_args['scaffold_c_client'] = scaffold_c_clients[idx]
                        trainer_args['scaffold_c_server'] = scaffold_c_servers[idx]
                        trainer_args['scaffold_c_global_client'] = scaffold_c_global_client
                        trainer_args['scaffold_c_global_server'] = scaffold_c_global_server
                        trainer_args['global_client_state'] = global_client_state
                        trainer_args['global_server_state'] = global_server_state
                    
                    local = sfl_Trainer(**trainer_args)
                    
                    if fed_type == 'SCAFFOLD':
                        outputs, w_server, w_client, rtg_std, rtg_mean, c_client_new, c_server_new = local.train_iteration(num_steps=variant['num_steps_per_iter'], iter_num=iter+1, print_logs=True)
                        # Store updated control variates
                        scaffold_c_clients[idx] = c_client_new
                        scaffold_c_servers[idx] = c_server_new
                    else:
                        outputs, w_server, w_client, rtg_std, rtg_mean = local.train_iteration(num_steps=variant['num_steps_per_iter'], iter_num=iter+1, print_logs=True)
                    w_locals_server.append(w_server)
                    w_locals_client.append(w_client)
                    std_locals.append(rtg_std)
                    mean_locals.append(rtg_mean)
            # 이번 라운드 통계 사용 (음수/0 방지)
            mean_locals = [float(m - REF_MIN_SCORE) for m in mean_locals]
            std_locals  = [max(float(s), 1e-8) for s in std_locals]
            print("mean_locals (shifted):", mean_locals)
            

            if fed_type == 'FedStdWeighted' :
                print(f'fed type : FedStdWeighted')
                w_glob_server = FedStdWeighted(w_locals_server, std_locals)
                w_glob_client = FedStdWeighted(w_locals_client, std_locals)
            elif fed_type == 'FedVarWeighted' :
                print(f'fed type : FedVarWeighted')
                w_glob_server = FedVarWeighted(w_locals_server, std_locals)
                w_glob_client = FedVarWeighted(w_locals_client, std_locals)
            elif fed_type == 'FedSNRWeighted' :
                print(f'fed type : FedSNRWeighted')
                w_glob_server = FedSNRWeighted(w_locals_server, std_locals, mean_locals)
                w_glob_client = FedSNRWeighted(w_locals_client, std_locals, mean_locals)
            elif fed_type == 'GreedyFed' :
                print(f'fed type : GreedyFed')
                w_glob_server = GreedyFed(w_locals_server, mean_locals)
                w_glob_client = GreedyFed(w_locals_client, mean_locals)
            elif fed_type == 'GreedyFed_2' :
                print(f'fed type : GreedyFed_2')
                w_glob_server = GreedyFed_2(w_locals_server, mean_locals, iter, variant['max_iters'])
                w_glob_client = GreedyFed_2(w_locals_client, mean_locals, iter, variant['max_iters'])
            elif fed_type == 'KMFed' :
                print(f'fed type : KMFed')
                w_glob_server = FedAvg(w_locals_server)
                w_glob_client = FedAvg(w_locals_client)
            elif fed_type == 'FedProx' :
                print(f'fed type : FedProx')
                w_glob_server = FedProx(w_locals_server, global_server_state, mu=variant.get('mu', 0.01))
                w_glob_client = FedProx(w_locals_client, global_client_state, mu=variant.get('mu', 0.01))
            elif fed_type == 'SCAFFOLD' :
                print(f'fed type : SCAFFOLD')
                if len(w_locals_server) == 0 or len(w_locals_client) == 0:
                    print("Warning: No successful clients, skipping this iteration")
                    continue
                # Collect control variates from selected clients
                c_locals_client = [scaffold_c_clients[idx] for idx in idxs_users if idx < len(scaffold_c_clients)]
                c_locals_server = [scaffold_c_servers[idx] for idx in idxs_users if idx < len(scaffold_c_servers)]
                
                # Move global control variates to CPU for aggregation
                scaffold_c_global_server_cpu = {k: v.cpu() for k, v in scaffold_c_global_server.items()}
                scaffold_c_global_client_cpu = {k: v.cpu() for k, v in scaffold_c_global_client.items()}
                
                w_glob_server, scaffold_c_global_server_cpu = SCAFFOLD_aggregate(w_locals_server, c_locals_server, scaffold_c_global_server_cpu, num_users)
                w_glob_client, scaffold_c_global_client_cpu = SCAFFOLD_aggregate(w_locals_client, c_locals_client, scaffold_c_global_client_cpu, num_users)
                if w_glob_server is None or w_glob_client is None:
                    print("Skipping weight update due to empty local results.")
                    continue
                
                # Move updated global control variates back to main device
                scaffold_c_global_server = {k: v.to(device) for k, v in scaffold_c_global_server_cpu.items()}
                scaffold_c_global_client = {k: v.to(device) for k, v in scaffold_c_global_client_cpu.items()}
            else :
                print(f'fed type : FedAvg')
                w_glob_server = FedAvg(w_locals_server)
                w_glob_client = FedAvg(w_locals_client)                                  
            net_glob_server.load_state_dict(w_glob_server)
            net_glob_client.load_state_dict(w_glob_client)
            # 다음 라운드에서 다시 deepcopy하므로 별도 리스트 유지 불필요

            eval_start = time.time()
            net_glob_server.eval()
            net_glob_client.eval()
            eval_fns = [eval_episodes(tar,seed) for tar in env_targets]
            for eval_fn, env_target in zip(eval_fns, env_targets):
                eval_outputs = eval_fn(net_glob_server, net_glob_client)
                for k, v in eval_outputs.items():
                    print(f'evaluation/{k}: {v}')
                    if k == f'target_{env_target}_return_mean':
                        file_name = file_names[env_target]
                        with open(file_name, "a") as f:
                            f.write(f"{v} ")
            eval_time = time.time() - eval_start
            print(f'evalutation/time {eval_time}')


        else :
            outputs = trainer.train_iteration(num_steps=variant['num_steps_per_iter'], iter_num=iter+1, print_logs=True)
        if log_to_wandb:
            wandb.log(outputs)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--env', type=str, default='hopper')
    parser.add_argument('--dataset', type=str, default='medium')  # medium, medium-replay, medium-expert, expert
    parser.add_argument('--mode', type=str, default='normal')  # normal for standard setting, delayed for sparse
    parser.add_argument('--K', type=int, default=20)
    parser.add_argument('--pct_traj', type=float, default=1.)
    parser.add_argument('--batch_size', type=int, default=64)
    parser.add_argument('--model_type', type=str, default='dt')  # dt for decision transformer, bc for behavior cloning
    parser.add_argument('--embed_dim', type=int, default=128)
    parser.add_argument('--n_layer', type=int, default=3)
    parser.add_argument('--n_head', type=int, default=1)
    parser.add_argument('--activation_function', type=str, default='relu')
    parser.add_argument('--dropout', type=float, default=0.1)
    parser.add_argument('--learning_rate', '-lr', type=float, default=1e-4)
    parser.add_argument('--weight_decay', '-wd', type=float, default=1e-4)
    parser.add_argument('--s_learning_rate', '-s_lr', type=float, default=1e-4)
    parser.add_argument('--s_weight_decay', '-s_wd', type=float, default=1e-4)
    parser.add_argument('--c_learning_rate', '-c_lr', type=float, default=1e-4)
    parser.add_argument('--c_weight_decay', '-c_wd', type=float, default=1e-4)
    parser.add_argument('--warmup_steps', type=int, default=10000)
    parser.add_argument('--num_eval_episodes', type=int, default=100)
    parser.add_argument('--max_iters', type=int, default=10)
    parser.add_argument('--num_steps_per_iter', type=int, default=10000)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--log_to_wandb', '-w', type=bool, default=False)
    parser.add_argument('--seed', type=int, default=123, help='Random seed')
    parser.add_argument('--num_users', type=int, default=5)
    parser.add_argument('--frac', type=float, default=1)
    parser.add_argument('--fed_type', type=str, default='FedAvg')
    parser.add_argument('--contem_ratio', type=float, default=None)
    parser.add_argument('--contem_client_num', type=int, default=None)
    parser.add_argument('--dataset_count', type=int, default=None)
    parser.add_argument('--mix_dataset', type=str, default='medium')
    parser.add_argument('--mix_users', type=float, default=None)
    parser.add_argument('--num_clusters', type=int, default=2)
    #parser.add_argument('--tt_alpha', type=float, default=0.05)
    parser.add_argument('--cs_alpha', type=float, default=0.05)
    parser.add_argument('--ablation', type=bool, default=False)
    parser.add_argument('--mu', type=float, default=0.01, help='FedProx proximal term coefficient')
    parser.add_argument('--use_parallel', type=bool, default=True, help='Use parallel training for clients')
    parser.add_argument('--parallel_method', type=str, default='thread', choices=['thread', 'process'], help='Parallel processing method')
    parser.add_argument('--max_workers', type=int, default=None, help='Maximum number of parallel workers (default: min(num_clients, cpu_count))')


    

    args = parser.parse_args()

    if (args.contem_ratio is None) != (args.contem_client_num is None):
        sys.exit("Error: `contem_ratio` and `contem_client_num` must either both be None or both have values.")
    #if (args.dataset == "mix") and (args.mix_users is None):
    #    sys.exit("Error: `mix` must have `mix_users`")
    if (args.mix_users is not None) and (args.mix_users > args.num_users):
        sys.exit("Error: `mix_users` lesser than num_users.")

     
    experiment('gym-experiment', variant=vars(args))
