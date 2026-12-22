import gymnasium
from matplotlib import pyplot
from IPython import display

import random
import torch

import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

class ENV_Pendulum(gymnasium.Wrapper):
    
    def __init__(self):
        env = gymnasium.make('Pendulum-v1', render_mode='rgb_array')
        super().__init__(env)
        self.env = env
        self.step_n = 0
        pass

    def Reset(self):
        state, _ = self.env.reset()
        self.step_n = 0
        return state
    
    def Step(self, action):
        state, reward, terminated, truncated, info = self.env.step([action * 2])
        over = terminated or truncated
        reward = (reward + 8) / 8
        self.step_n += 1
        if self.step_n >= 200:
            over = True
        return state, reward, over
    
    def Show(self):
        frame = self.env.render()
        if not hasattr(self, 'fig'):
            pyplot.ioff()
            self.fig, self.ax = pyplot.subplots(figsize=(6.4, 4.8))
            self.im = self.ax.imshow(frame)
            self.ax.axis('off')
            self.fig.tight_layout(pad=0)
            self.fig.canvas.manager.set_window_title('')
            self.fig.show()
        else:
            self.im.set_data(frame)
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
        pyplot.pause(0.001)
        pass

    def Play(self, model, show=False):
        data = []
        reward_sum = 0
        state = self.Reset()
        over = False
        while not over:
            action = model(torch.FloatTensor(state).reshape(1, 3)).item()
            action += random.normalvariate(mu=0, sigma=0.2)
            next_state, reward, over = self.Step(action)
            data.append((state, action, reward, next_state, over))
            reward_sum += reward
            state = next_state
            if show:
                display.clear_output(wait=True)
                self.Show()
        return data, reward_sum
    
    pass 

class Pool:

    def __init__(self):
        self.pool = []
        pass

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i):
        return self.pool[i]

    def Update(self,model, env):
        
        old_len = len(self.pool)
        while len(self.pool) - old_len < 200:
            self.pool.extend(env.Play(model)[0])
        self.pool = self.pool[-2_0000:]
        pass    

    def Sample(self):
        data = random.sample(self.pool, 64)
        state = torch.FloatTensor([i[0] for i in data]).reshape(-1, 3)
        action = torch.LongTensor([i[1] for i in data]).reshape(-1, 1)
        reward = torch.FloatTensor([i[2] for i in data]).reshape(-1, 1)
        next_state = torch.FloatTensor([i[3] for i in data]).reshape(-1, 3)
        over = torch.FloatTensor([i[4] for i in data]).reshape(-1, 1)
        return state, action, reward, next_state, over
    
    pass

class Help_Function:

    def Soft_Update(_from, _to):
        for _from, _to in zip(_from.parameters(), _to.parameters()):
            value = _to.data * 0.99 + _from.data * 0.01
            _to.data.copy_(value)
        pass

    def Requires_Grad(model, value):
        for param in model.parameters():
            param.requires_grad_(value)
        pass
   
    pass

class Action_Network(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(3, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
            torch.nn.Tanh(),
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=5e-4)
        pass
    
    def forward(self, state):
        return self.fc(state)
        pass

    def Train(self,state,model_critic):
        Help_Function.Requires_Grad(self, True)
        action = self(state)
        input = torch.cat([state, action], dim=1)
        value_1, value_2 = model_critic(input)
        loss = -torch.min(value_1, value_2).mean()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        Help_Function.Requires_Grad(self, False)
        return loss.item()
        pass

class Critic_Network(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Sequential(
            torch.nn.Linear(4, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )
        self.fc2 = torch.nn.Sequential(
            torch.nn.Linear(4, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )
        self.optimizer_1 = torch.optim.Adam(self.fc1.parameters(), lr=5e-3)
        self.optimizer_2 = torch.optim.Adam(self.fc2.parameters(), lr=5e-3)
        pass

    def forward(self, state):
        return self.fc1(state), self.fc2(state)

    def Train(self, state, action, reward, next_state, over, model_action_delay, model_critic_delay, ):
        Help_Function.Requires_Grad(self.fc1, True)
        Help_Function.Requires_Grad(self.fc2, True)
        input = torch.cat([state, action], dim=1)
        value_1, value_2  = self(input)
        with torch.no_grad():
            next_action = model_action_delay(next_state)
            next_input = torch.cat([next_state, next_action], dim=1)
            target_1, target_2 = model_critic_delay(next_input)
        target = torch.min(target_1, target_2)
        target = reward + 0.99 * target * (1 - over)
        loss_1 = torch.nn.functional.mse_loss(value_1, target)
        loss_1.backward()
        self.optimizer_1.step()
        self.optimizer_1.zero_grad()
        loss_2 = torch.nn.functional.mse_loss(value_2, target)
        loss_2.backward()
        self.optimizer_2.step()
        self.optimizer_2.zero_grad()
        Help_Function.Requires_Grad(self.fc1, False)
        Help_Function.Requires_Grad(self.fc2, False)
        return loss_1.item(), loss_2.item()
    
    pass

class TD3_Agent:

    def __init__(self):
        self.model_action = Action_Network()
        self.model_action_delay = Action_Network()
        self.model_critic = Critic_Network()
        self.model_critic_delay = Critic_Network()
        self.model_action_delay.load_state_dict(self.model_action.state_dict())
        self.model_critic_delay.load_state_dict(self.model_critic.state_dict())
        pass

    def Train(self, pool, env):
        self.model_action.train()
        self.model_critic.train()
        for epoch in range(200):
            pool.Update(self.model_action, env)
            for i in range(200):
                state, action, reward, next_state, over = pool.Sample()
                self.model_action.Train(state, self.model_critic)
                value_1, value_2 = self.model_critic. Train(state, action, reward, next_state, over, self.model_action_delay, self.model_critic_delay)
                Help_Function.Soft_Update(self.model_action, self.model_action_delay)
                Help_Function.Soft_Update(self.model_critic, self.model_critic_delay)
            if epoch % 20 == 0:
                test_result = sum([env.Play(self.model_action)[-1] for _ in range(20)]) / 20
                print(epoch, len(pool), value_1, value_2, test_result)
        pass

    pass

def main():
    env = ENV_Pendulum()
    env.Reset()
    pool = Pool()
    model = TD3_Agent()
    pool.Update(model.model_action, env)
    model.Train(pool,env)
    env.Play(model.model_action, show=True)
    pass

if __name__ == '__main__':
    main()
    pass