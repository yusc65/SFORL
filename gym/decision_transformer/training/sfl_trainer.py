import numpy as np
import torch

import time
import copy 

class sfl_Trainer:
    def __init__(self, idx, server_model, client_model, s_optimizer, c_optimizer, batch_size, get_batch, loss_fn, s_scheduler=None, c_scheduler=None, fed_type='FedAvg', global_client_state=None, global_server_state=None, mu=0.01, scaffold_c_client=None, scaffold_c_server=None, scaffold_c_global_client=None, scaffold_c_global_server=None):
        self.idx = idx
        self.server_model = server_model
        self.client_model = client_model  # 클라이언트 모델 (임베딩까지 처리)
        self.s_optimizer = s_optimizer
        self.c_optimizer = c_optimizer
        self.batch_size = batch_size
        self.get_batch = get_batch
        self.loss_fn = loss_fn
        self.s_scheduler = s_scheduler
        self.c_scheduler = c_scheduler
        
        # FedProx and SCAFFOLD parameters
        self.fed_type = fed_type
        self.global_client_state = global_client_state
        self.global_server_state = global_server_state
        self.mu = mu  # FedProx proximal term coefficient
        
        # SCAFFOLD control variates
        self.scaffold_c_client = scaffold_c_client
        self.scaffold_c_server = scaffold_c_server
        self.scaffold_c_global_client = scaffold_c_global_client
        self.scaffold_c_global_server = scaffold_c_global_server

        self.diagnostics = dict()

        self.start_time = time.time()

    ####################################################################################
    ####### train_iteration > train_step(client 학습) > train_server 로 물리는 구조 ######
    ####################################################################################
    
    def train_iteration(self, num_steps, iter_num=0, print_logs=False):
        self.client_model.train()
        train_losses = []
        rtg_std_list = []
        rtg_mean_list = [] 

        logs = dict()

        train_start = time.time()

        self.client_model.train()

        for _ in range(num_steps):
            train_loss, w_server, w_client, rtg_std, rtg_mean = self.train_step()
            train_losses.append(train_loss)
            rtg_std_list.append(rtg_std.item())
            rtg_mean_list.append(rtg_mean.item())
            if self.c_scheduler is not None:
                self.c_scheduler.step()
            if self.s_scheduler is not None:
                self.s_scheduler.step()
        #print(rtg_mean_list)
        rtg_std_mean = sum(rtg_std_list) / len(rtg_std_list)
        rtg_mean_avg = sum(rtg_mean_list) / len(rtg_mean_list)

        print("len of rtg :", len(rtg_mean_list))
        print("Mean of rtg_std:", rtg_std_mean)
        print("Mean of rtg_mean:", rtg_mean_avg)

        logs['time/training'] = time.time() - train_start

        eval_start = time.time()

        #self.client_model.eval()
        #for eval_fn in self.eval_fns:
        #    outputs = eval_fn(self.model)
        #    for k, v in outputs.items():
        #        logs[f'evaluation/{k}'] = v

        #logs['time/total'] = time.time() - self.start_time
        #logs['time/evaluation'] = time.time() - eval_start
        logs['training/train_loss_mean'] = np.mean(train_losses)
        logs['training/train_loss_std'] = np.std(train_losses)
        logs['training/time'] = time.time() - self.start_time

        for k in self.diagnostics:
            logs[k] = self.diagnostics[k]

        if print_logs:
            print('=' * 80)
            print(f'Iteration {iter_num}')
            for k, v in logs.items():
                print(f'{k}: {v}')

        # For SCAFFOLD, return updated control variates
        if self.fed_type == 'SCAFFOLD':
            # Calculate client control variate update
            c_client_new = copy.deepcopy(self.scaffold_c_client)
            c_server_new = copy.deepcopy(self.scaffold_c_server)
            
            # Update client control variate: c_i = c_i - c_global + (1/K*lr) * (w_global - w_local)
            for k in c_client_new.keys():
                if k in w_client and k in self.global_client_state:
                    c_client_new[k] = self.scaffold_c_client[k] - self.scaffold_c_global_client[k] + \
                                    (1.0 / (num_steps * self.c_optimizer.param_groups[0]['lr'])) * \
                                    (self.global_client_state[k] - w_client[k])
            
            # Update server control variate similarly
            for k in c_server_new.keys():
                if k in w_server and k in self.global_server_state:
                    c_server_new[k] = self.scaffold_c_server[k] - self.scaffold_c_global_server[k] + \
                                    (1.0 / (num_steps * self.s_optimizer.param_groups[0]['lr'])) * \
                                    (self.global_server_state[k] - w_server[k])
            
            return logs, w_server, w_client, rtg_std_mean, rtg_mean_avg, c_client_new, c_server_new
        else:
            return logs, w_server, w_client, rtg_std_mean, rtg_mean_avg

    def train_step(self):
        #states, actions, rewards, dones, rtg, timesteps, attention_mask = self.get_batch(self.idx, self.batch_size)
        # 모델이 올려져 있는 디바이스 기준으로 배치를 생성하도록 device를 명시 전달
        model_device = next(self.client_model.parameters()).device
        states, actions, rewards, dones, rtg, timesteps, attention_mask = self.get_batch(self.idx, self.batch_size, device=model_device)
        state_target, action_target, reward_target = torch.clone(states), torch.clone(actions), torch.clone(rewards)

        self.c_optimizer.zero_grad()

        ## get std ##

        #rtg_std = (rtg[:, 0, :]-rtg[:,-1,:]).std(unbiased=True)
        #rtg_mean = (rtg[:, 0, :]-rtg[:,-1,:]).mean()
        
        rtg_sum = rewards.sum(dim=1)
        rtg_std = rtg_sum.std(unbiased=True) 
        rtg_mean = rtg_sum.mean()

        ## forward
        fx, stacked_attention_mask = self.client_model.forward(
            states, actions, rewards, rtg[:,:-1], timesteps, attention_mask=attention_mask
        )
        

        client_fx = fx.clone().detach().requires_grad_(True)

        dfx, loss, w_server = self.train_server(client_fx, attention_mask, stacked_attention_mask, action_target)

        ## backward

        fx.backward(dfx)
        
        # Add proximal term for FedProx
        if self.fed_type == 'FedProx' and self.global_client_state is not None:
            for name, param in self.client_model.named_parameters():
                if param.grad is not None and name in self.global_client_state:
                    param.grad.data += self.mu * (param.data - self.global_client_state[name].data)
        
        # Add SCAFFOLD correction
        if self.fed_type == 'SCAFFOLD' and self.scaffold_c_client is not None and self.scaffold_c_global_client is not None:
            for name, param in self.client_model.named_parameters():
                if param.grad is not None and name in self.scaffold_c_client and name in self.scaffold_c_global_client:
                    param.grad.data += self.scaffold_c_global_client[name] - self.scaffold_c_client[name]
        
        self.c_optimizer.step()

        w_client = self.client_model.state_dict()
        # note: currently indexing & masking is not fully correct


        return loss.detach().cpu().item(), w_server, w_client, rtg_std, rtg_mean
    
    def train_server(self, client_fx, attention_mask, stacked_attention_mask, action_target):

        self.server_model.train()

        self.s_optimizer.zero_grad()
        

        ########## forward #############
        state_preds, action_preds, reward_preds = self.server_model(client_fx, attention_mask=stacked_attention_mask)

        act_dim = action_preds.shape[2]
        action_preds = action_preds.reshape(-1, act_dim)[attention_mask.reshape(-1) > 0]
        action_target = action_target.reshape(-1, act_dim)[attention_mask.reshape(-1) > 0]

        loss = self.loss_fn (
            None, action_preds, None,
            None, action_target, None,
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.server_model.parameters(), .25)
        dfx_client = client_fx.grad.clone().detach()
        
        # Add proximal term for FedProx
        if self.fed_type == 'FedProx' and self.global_server_state is not None:
            for name, param in self.server_model.named_parameters():
                if param.grad is not None and name in self.global_server_state:
                    param.grad.data += self.mu * (param.data - self.global_server_state[name].data)
        
        # Add SCAFFOLD correction
        if self.fed_type == 'SCAFFOLD' and self.scaffold_c_server is not None and self.scaffold_c_global_server is not None:
            for name, param in self.server_model.named_parameters():
                if param.grad is not None and name in self.scaffold_c_server and name in self.scaffold_c_global_server:
                    param.grad.data += self.scaffold_c_global_server[name] - self.scaffold_c_server[name]
        
        self.s_optimizer.step()

        w_server = self.server_model.state_dict()

        return dfx_client, loss, w_server
