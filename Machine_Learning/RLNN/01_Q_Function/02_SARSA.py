import gymnasium
from matplotlib import pyplot
from IPython import display

import numpy as np
import random

import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

class ENV_FrozenLake(gymnasium.Wrapper):

    def __init__(self):
        env = gymnasium.make('FrozenLake-v1',render_mode='rgb_array',is_slippery=False)
        super().__init__(env)
        self.env = env
        pass

    def Reset(self):
        state, _ = self.env.reset()
        return state

    def Step(self, action):
        state, reward, terminated, truncated, _ = self.env.step(action)
        over = terminated or truncated
        if not over:
            reward = -1
        if over and reward == 0:
            reward = -100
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

    def Play(self, Q, show=False):
        data = []
        reward_sum = 0
        state = self.Reset()
        over = False
        while not over:
            action = Q[state].argmax()
            if random.random() < 0.1:
                action = self.action_space.sample()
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

    def __init__(self,env):
        self.pool = []
        self.env = env
        pass

    def __len__(self):
        return len(self.pool)

    def __getitem__(self, i):
        return self.pool[i]

    def Update(self,Q):
        old_len = len(self.pool)
        while len(self.pool) - old_len < 200:
            self.pool.extend(self.env.Play(Q)[0])
        self.pool = self.pool[-1_0000:]
        pass    

    def Sample(self):
        return random.choice(self.pool)
    
    pass

def main():
    env = ENV_FrozenLake()
    env.Reset()
    pool = Pool(env)
    Q = np.zeros((16,4))
    for epoch in range(2000):
            pool.Update(Q)
            for i in range(200):
                state, action, reward, next_state, over = pool.Sample()
                value = Q[state, action]
                next_action = Q[next_state].argmax()
                target = reward + Q[next_state, next_action] * 0.9
                update = (target - value) * 0.02
                Q[state, action] += update
    
            if epoch % 100 == 0:
                print(epoch, len(pool), env.Play(Q, False)[-1])
    env.Play(Q, True)
    pass

if __name__ == '__main__':
    main()
