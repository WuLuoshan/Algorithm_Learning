import gymnasium
from matplotlib import pyplot
from IPython import display

import random
import torch

import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

class ENV_CartPole(gymnasium.Wrapper):
    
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
        states = []
        actions = []
        rewards = []
        next_states = []
        overs = []
        state = self.Reset()
        over = False
        while not over:
            prob = model(torch.FloatTensor(state).reshape(1, 4))[0].tolist()
            action = random.choices(range(2), prob)[0]
            next_state, reward, over = self.Step(action)
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            next_states.append(next_state)
            overs.append(over)
            state = next_state
            if show:
                display.clear_output(wait=True)
                self.Show()
        states = torch.FloatTensor(states).reshape(-1, 4)
        actions = torch.LongTensor(actions).reshape(-1, 1)
        rewards = torch.FloatTensor(rewards).reshape(-1, 1)
        next_states = torch.FloatTensor(next_states).reshape(-1, 4)
        overs = torch.LongTensor(overs).reshape(-1, 1)
        return states, actions, rewards, next_states, overs, rewards.sum().item()
    
    pass

class Action_Network(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 64)
        self.fc2 = torch.nn.Linear(64, 64)
        self.fc3 = torch.nn.Linear(64, 2)
        self.softmax = torch.nn.Softmax(dim=1)
        self.optimizer = torch.optim.Adam(self.parameters(), lr= 1e-3)
        pass

    def forward(self, state):
        state = torch.nn.functional.relu(self.fc1(state))
        state = torch.nn.functional.relu(self.fc2(state))
        state = self.softmax(self.fc3(state))
        return state

    def Train(self, state, action, value):
        for param in self.parameters():
            param.requires_grad_(True)
        delta = []
        for i in range(len(value)):
            value_sum = 0
            for j in range(i, len(value)):
                value_sum += value[j] * ((0.98 * 0.95) ** (j - i))
            delta.append(value_sum)
        delta = torch.FloatTensor(delta).reshape(-1, 1)
        with torch.no_grad():
            prob_old = self(state).gather(1, action)
        for _ in range(10):
            prob_new = self(state).gather(1, action)
            ratio = prob_new / prob_old
            surr1 = ratio * delta
            surr2 = ratio.clamp(1 - 0.2, 1 + 0.2) * delta
            loss = -torch.min(surr1, surr2).mean()
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
        for param in self.parameters():
            param.requires_grad_(False)
        return loss.item()
    
    pass

class Critic_Network(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.fc1 = torch.nn.Linear(4, 64)
        self.fc2 = torch.nn.Linear(64, 64)
        self.fc3 = torch.nn.Linear(64, 1)
        self.optimizer = torch.optim.Adam(self.parameters(), lr= 1e-2)
        pass

    def forward(self, state):
        state = torch.nn.functional.relu(self.fc1(state))
        state = torch.nn.functional.relu(self.fc2(state))
        state = self.fc3(state)
        return state

    def Train(self, state, reward, next_state, over):
        for param in self.parameters():
            param.requires_grad_(True)
        with torch.no_grad():
            target = self(next_state)
        target = reward + 0.98 * target * (1 - over)
        for _ in range(10):
            value = self(state)
            loss = torch.nn.functional.mse_loss(value, target)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
        for param in self.parameters():
            param.requires_grad_(False)
        return (target - value).detach()
    
    pass

class PPO_Agent:

    def __init__(self):
        self.model_action = Action_Network()
        self.model_critic = Critic_Network()
        pass

    def Train(self, env):
        self.model_action.train()
        self.model_critic.train()
        for epoch in range(1000):
            step = 0
            while step < 200:
                state, action, reward, next_state, over, _ = env.Play(self.model_action, show=False)
                step += len(state)
                delta = self.model_critic.Train(state, reward, next_state, over)
                loss = self.model_action.Train(state, action, delta)
            if epoch % 100 == 0:
                test_result = sum([env.Play(self.model_action, False)[-1] for _ in range(20)]) / 20
                print(f'Epoch {epoch} Loss {loss:.4f} Test result {test_result}') 
        pass

    pass

def main():
    env = ENV_CartPole()
    env.Reset()
    model = PPO_Agent()
    model.Train(env)
    env.Play(model.model_action, show=True)
    pass

if __name__ == '__main__':
    main()
    pass