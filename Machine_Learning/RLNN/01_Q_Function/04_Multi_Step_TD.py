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
        state = []
        action = []
        reward = []
        next_state = []
        over = []
        s = self.Reset()
        o = False
        while not o:
            a = Q[s].argmax()
            if random.random() < 0.1:
                a = self.action_space.sample()
            ns, r, o = self.Step(a)
            state.append(s)
            action.append(a)
            reward.append(r)
            next_state.append(ns)
            over.append(o)
            s = ns
            if show:
                display.clear_output(wait=True)
                self.Show()
        return state, action, reward, next_state, over, sum(reward)
    
    pass

def main():
    env = ENV_FrozenLake()
    env.Reset()
    Q = np.zeros((16,4))
    for epoch in range(50000):
            state, action, reward, next_state, over, _ = env.Play(Q)
            for i in range(len(state)):
                value = Q[state[i], action[i]]
                reward_s = 0
                for j in range(i, min(len(state), i + 5)):
                    reward_s += reward[j] * 0.9**(j - i)
                target = Q[next_state[j]].max() * 0.9**(j - i + 1)
                target = target + reward_s
                Q[state[i], action[i]] += (target - value) * 0.05
    
            if epoch % 5000 == 0:
                test_result = sum([env.Play(Q, False)[5] for _ in range(20)]) / 20
                print(epoch, test_result)
    env.Play(Q, True)
    pass

if __name__ == '__main__':
    main()