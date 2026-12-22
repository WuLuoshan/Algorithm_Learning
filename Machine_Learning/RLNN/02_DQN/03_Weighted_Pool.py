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
        self.prob = []
        pass

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i):
        return self.pool[i]


    def Update(self,model, env):
        old_len = len(self.pool)
        while len(self.pool) - old_len < 200:
            data = env.Play(model)[0]
            self.pool.extend(data)
            self.prob.extend([1.0]*len(data))
        self.pool = self.pool[-2_0000:]
        self.prob = self.prob[-2_0000:]
        pass    

    def Sample(self):
        idx = torch.FloatTensor(self.prob).clamp(0.1, 1.0).multinomial(64, False)
        data = [self.pool[i] for i in idx]
        state = torch.FloatTensor([i[0] for i in data]).reshape(-1, 4)
        action = torch.LongTensor([i[1] for i in data]).reshape(-1, 1)
        reward = torch.FloatTensor([i[2] for i in data]).reshape(-1, 1)
        next_state = torch.FloatTensor([i[3] for i in data]).reshape(-1, 4)
        over = torch.LongTensor([i[4] for i in data]).reshape(-1, 1)
        return idx, state, action, reward, next_state, over
    
    pass

class QNetwork(torch.nn.Module):

    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Sequential(
            torch.nn.Linear(4, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 2),
        )
        pass

    def forward(self, state):
        return self.fc(state)
    
    pass

class DQNN_Agent:

    def __init__(self):
        self.model = QNetwork()
        self.model_delay = QNetwork()
        self.model_delay.load_state_dict(self.model.state_dict())
        pass

    def Train(self, pool, env):
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=2e-4)
        loss_fn = torch.nn.MSELoss()
        for epoch in range(1000):
            pool.Update(self.model, env)
            for step in range(200):
                idx, state, action, reward, next_state, over = pool.Sample()
                values = self.model(state).gather(1, action)
                with torch.no_grad():
                    target = self.model_delay(next_state)
                target = target.max(1)[0].reshape(-1, 1)
                target = reward + target * 0.9 * (1 - over)
                r = torch.FloatTensor([pool.prob[i] for i in idx])
                r = (1-r).clamp(0.1, 1.0).reshape(-1, 1)
                loss = loss_fn(values, target)
                (loss * r).mean(0).backward()
                optimizer.step()
                optimizer.zero_grad()
                for i, j in zip(idx.tolist(), loss.abs().sigmoid().flatten().tolist()):
                    pool.prob[i] = j
            if (epoch + 1) % 5 == 0:
                self.model_delay.load_state_dict(self.model.state_dict())
            if epoch % 100 == 0:
                test_result = sum(env.Play(self.model, False)[-1] for _ in range(20)) / 20
                print(f'Epoch: {epoch}, Pool Size: {len(pool)}, Loss: {loss.item():.4f}, Test Result: {test_result}')
        pass

    pass

def main():
    env = ENV_CartPole()
    pool = Pool()
    agent = DQNN_Agent()
    agent.Train(pool, env)
    env.Play(agent.model, True)
    pass

if __name__ == '__main__':
    main()
    pass