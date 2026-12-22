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

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(4, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 2),
            torch.nn.Softmax(dim=1)
        )
        pass

    def forward(self, state):
        return self.fc(state)
    
    def Train(self,env):
        self.train()
        optimizer = torch.optim.Adam(self.parameters(), lr=5e-3)
        for epoch in range(1000):
            step = 0
            while step < 200:
                state, action, reward, _ = env.Play(self, show=False)
                step += len(state)
                value = []
                for i in range(len(reward)):
                    value_sum = 0
                    for j in range(i, len(reward)):
                        value_sum += reward[j] * (0.99 ** (j - i))
                    value.append(value_sum)
                value = torch.FloatTensor(value).reshape(-1, 1)
                prob = self(state).gather(1, action)
                loss = (prob + 1e-8).log() * value
                for i in range(len(loss)):
                    loss[i] = loss[i] * 0.99**i
                loss = -loss.mean()
                entropy = prob * (prob + 1e-8).log()
                entropy = -entropy.mean()
                loss -= entropy * 5
                loss.backward()
                optimizer.step()
                optimizer.zero_grad()
            if epoch % 100 == 0:
                test_result = sum([env.Play(self, False)[-1] for _ in range(20)]) / 20
                print(f'Epoch {epoch} Loss {loss.item():.4f} Test result {test_result}')
        pass

    pass

def main():
    env = ENV_CartPole()
    model = ReNetwork()
    model.Train(env)
    env.Play(model, True)[-1]
    pass

if __name__ == '__main__':
    main()
    pass
