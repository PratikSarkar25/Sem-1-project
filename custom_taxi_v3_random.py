# custom_taxi_v3_random.py
# A Taxi-v3-style custom Gymnasium environment (5x5 grid) with RANDOM pickup and drop.

import random
import numpy as np
import gymnasium as gym
from gymnasium import spaces

MAP_ROWS = 5
MAP_COLS = 5

class CustomTaxiV3Env(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 4}

    def __init__(self):
        super().__init__()
        self.rows = MAP_ROWS
        self.cols = MAP_COLS

        # Actions: South, North, East, West, Pickup, Dropoff
        self.action_space = spaces.Discrete(6)

        # Observation: taxi_r, taxi_c, cust_r, cust_c, dest_r, dest_c, has_customer
        self.observation_space = spaces.Box(
            low=0,
            high=max(self.rows, self.cols),
            shape=(7,),
            dtype=np.int32
        )

        self.walls = set()
        self._init_walls()

        # Four default Taxi-v3 landmark locations
        self.locs = [(0,0), (0,4), (4,0), (4,3)]

        self.taxi_pos = (0, 0)
        self.customer_pos = (0, 0)
        self.destination_pos = (0, 0)
        self.has_customer = 0

    def _init_walls(self):
        # Standard Taxi-v3 wall layout
        blocked = [
            ((0,0),(0,1)), ((1,0),(1,1)), ((2,0),(2,1)),
            ((0,2),(0,3)), ((1,2),(1,3)), ((2,2),(2,3)),
        ]
        for a, b in blocked:
            self.walls.add((a, b))
            self.walls.add((b, a))

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.taxi_pos = self._random_cell()
        self.customer_pos = self._random_cell(exclude={self.taxi_pos})
        self.destination_pos = self._random_cell(exclude={self.taxi_pos, self.customer_pos})
        self.has_customer = 0
        return self._get_obs(), {}

    def step(self, action):
        reward = -1
        terminated = False

        r, c = self.taxi_pos

        moves = {
            0: (r+1, c),  # South
            1: (r-1, c),  # North
            2: (r, c+1),  # East
            3: (r, c-1),  # West
        }

        if action in moves:
            candidate = moves[action]
            if self._is_valid_move(self.taxi_pos, candidate):
                self.taxi_pos = candidate

        # Pickup
        if action == 4:
            if self.has_customer == 0 and self.taxi_pos == self.customer_pos:
                self.has_customer = 1
                reward = 20
            else:
                reward = -10

        # Dropoff
        if action == 5:
            if self.has_customer == 1 and self.taxi_pos == self.destination_pos:
                reward = 50
                terminated = True
            else:
                reward = -10

        return self._get_obs(), reward, terminated, False, {}

    def _is_valid_move(self, src, dst):
        r, c = dst
        if r < 0 or r >= self.rows or c < 0 or c >= self.cols:
            return False
        if (src, dst) in self.walls:
            return False
        return True

    def _random_cell(self, exclude=None):
        exclude = exclude or set()
        while True:
            r = random.randrange(0, self.rows)
            c = random.randrange(0, self.cols)
            if (r, c) not in exclude:
                return (r, c)

    def _get_obs(self):
        return np.array([
            self.taxi_pos[0], self.taxi_pos[1],
            self.customer_pos[0], self.customer_pos[1],
            self.destination_pos[0], self.destination_pos[1],
            int(self.has_customer)
        ], dtype=np.int32)

    def render(self):
        # ASCII grid
        grid = [[" . " for _ in range(self.cols)] for _ in range(self.rows)]

        tr, tc = self.taxi_pos
        cr, cc = self.customer_pos
        dr, dc = self.destination_pos

        # Mark special tiles
        grid[cr][cc] = " C "
        grid[dr][dc] = " D "
        grid[tr][tc] = " T*" if self.has_customer else " T "

        # Print grid
        print("\n".join("".join(row) for row in grid))


# ---------------------------- DEMO ----------------------------
if __name__ == "__main__":
    env = CustomTaxiV3Env()
    obs, _ = env.reset()
    print("Initial observation:", obs)

    for step in range(30):
        a = env.action_space.sample()
        obs, r, done, _, _ = env.step(a)
        print(f"Step {step}, Action={a}, Reward={r}, Done={done}")
        env.render()
        if done:
            print("Episode finished.")
            break
