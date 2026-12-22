import gymnasium
from matplotlib import pyplot
from IPython import display

import random
import torch

import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'
class Hoverboard(gymnasium.Wrapper):
    
    def __init__(self):
        env = gymnasium.make('CartPole-v1', render_mode='rgb_array')
        super().__init__(env)
        self.env = env
        self.step_n = 0
        pass

    def Reset(self):
        state, _ = self.env.reset()
        self.step_n = 0
        return state

    def Step(self, action):
        state, reward, terminated, truncated, info = self.env.step(action)
        over = terminated or truncated
        self.step_n += 1
        if self.step_n >= 200:
            over = True
        if over and self.step_n < 200:
            reward = -1000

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
            action = model(torch.FloatTensor(state).reshape(1, 4)).argmax().item()
            if random.random() < 0.1:
                action = self.env.action_space.sample()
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

    def Get_Prob_Entropy(model, state):
        prob = model(torch.FloatTensor(state).reshape(-1, 4))
        entropy = prob * (prob + 1e-8).log()
        entropy = -entropy.sum(dim=1, keepdim=True)
        return prob, entropy
    
    pass

class Action_Network(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(4, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 2),
            torch.nn.Softmax(dim=1),
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=2e-4)
        pass
    
    def forward(self, state):
        return self.fc(state)

    def Train(self,state,model_critic):
        Help_Function.Requires_Grad(self, True)
        action = self(state)
        input = torch.cat([state, action], dim=1)
        loss = - model_critic(input).mean()
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        Help_Function.Requires_Grad(self, False)
        return loss.item()
    
    pass

class Critic_Network(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(4, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 1),
        )
        self.optimizer = torch.optim.Adam(self.parameters(), lr=5e-3)
        pass

    def forward(self, state):
        return self.fc(state)

    def Train(self, state, action, reward, next_state, over, model_action_delay, model_critic_delay):
        Help_Function.Requires_Grad(self, True)
        input = torch.cat([state, action], dim=1)
        value = self(input)
        with torch.no_grad():
            next_action = model_action_delay(next_state)
            next_input = torch.cat([next_state, next_action], dim=1)
            target = model_critic_delay(next_input)
        target = reward + 0.99 * target * (1 - over)
        loss = torch.nn.functional.mse_loss(value, target)
        loss.backward()
        self.optimizer.step()
        self.optimizer.zero_grad()
        Help_Function.Requires_Grad(self, False)
        return loss.item(), value.mean().item()
    
    pass