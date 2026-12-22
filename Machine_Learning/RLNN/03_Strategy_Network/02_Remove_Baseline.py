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
        state = self.Reset()
        over = False
        while not over:
            prob = model(torch.FloatTensor(state).reshape(1, 4))[0].tolist()
            action = random.choices(range(2), prob)[0]
            next_state, reward, over = self.Step(action)
            states.append(state)
            actions.append(action)
            rewards.append(reward)
            state = next_state
            if show:
                display.clear_output(wait=True)
                self.Show()
        states = torch.FloatTensor(states).reshape(-1, 4)
        actions = torch.LongTensor(actions).reshape(-1, 1)
        rewards = torch.FloatTensor(rewards).reshape(-1, 1)
        return states, actions, rewards, rewards.sum().item()
    
    pass

class ReNetwork(torch.nn.Module):

    def __init__(self, action= False):
        super().__init__()
        self.action = action
        self.fc1 = torch.nn.Linear(4, 64)
        self.fc2 = torch.nn.Linear(64, 64)
        if self.action:
            self.fc3 = torch.nn.Linear(64, 2)
            self.softmax = torch.nn.Softmax(dim=1)
            lr = 5e-4
        else:
            self.fc3 = torch.nn.Linear(64, 1)
            lr = 5e-3
        self.optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        pass

    def forward(self, state):
        state = torch.nn.functional.relu(self.fc1(state))
        state = torch.nn.functional.relu(self.fc2(state))
        state = self.fc3(state)
        if self.action:
            state = self.softmax(state)
        return state

    def Train(self, state, action, value, baseline):
        if not self.action:
            baseline = self(state)
            loss = torch.nn.functional.mse_loss(baseline, value)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            return baseline.detach()
        else:
            prob = self(state).gather(dim=1, index=action)
            prob = (prob + 1e-8).log() * (value - baseline)
            for i in range(len(prob)):
                prob[i] = prob[i] * 0.99**i
            loss = -prob.mean()
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            return loss.item()
        
    pass

class Strategy_Agent:

    def __init__(self):
        self.model_action = ReNetwork(True)
        self.model_baseline = ReNetwork(False)
        pass

    def Train(self, env):
        self.model_action.train()
        self.model_baseline.train()
        for epoch in range(1000):
            steps = 0
            while steps < 200:
                state, action, reward, _ = env.Play(self.model_action, False)
                steps += len(state)
                value = []
                for i in range(len(reward)):
                    value_sum = 0
                    for j in range(i, len(reward)):
                        value_sum += reward[j] * 0.99**(j - i)
                    value.append(value_sum)
                value = torch.FloatTensor(value).reshape(-1, 1)
                baseline = self.model_baseline.Train(state, action, value, None)
                loss = self.model_action.Train(state, action, value, baseline)
    
            if epoch % 100 == 0:
                test_result = sum([env.Play(self.model_action, False)[-1] for _ in range(20)]) / 20
                print(f'Epoch {epoch} Loss {loss:.4f} Test result {test_result}')
        pass

    pass

def main():
    env = ENV_CartPole()
    model = Strategy_Agent()
    model.Train(env)
    env.Play(model.model_action, True)[-1]
    pass

if __name__ == '__main__':
    main()
    pass
