from typing import Callable, List, Tuple

import gymnasium
import numpy as np
from stable_baselines3.common.vec_env.subproc_vec_env import (
    SubprocVecEnv as StableBaselines3SubprocVecEnv,
)


class RenderOnStepWrapper(gymnasium.Wrapper):
    """Render the state each step ends in and return it in ``info``.

    The vectorized env resets an env inside its worker as soon as the episode
    ends, so rendering after ``step_wait`` returns would show the next
    episode's initial state instead of the final state of the episode.
    """

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["render_array"] = self.env.render()
        return obs, reward, terminated, truncated, info


def _with_render_on_step(
    env_fn: Callable[[], gymnasium.Env]
) -> Callable[[], gymnasium.Env]:
    def _init() -> gymnasium.Env:
        return RenderOnStepWrapper(env_fn())

    return _init


class SubprocVecEnv(StableBaselines3SubprocVecEnv):
    def __init__(
        self,
        env_fns: List[Callable[[], gymnasium.Env]],
        *args,
        render_dim: Tuple[int, int],
        **kwargs,
    ):
        env_fns = [_with_render_on_step(env_fn) for env_fn in env_fns]
        super().__init__(env_fns, *args, **kwargs)
        self.render_dim = render_dim

    def get_images(self) -> np.ndarray:
        if self.render_mode != "rgb_array":
            raise ValueError("Can only call on render_mode=rgb_array")

        # Send render requests to all subprocesses
        for pipe in self.remotes:
            pipe.send(("render", None))

        renders = np.zeros((self.num_envs, *self.render_dim), dtype=np.uint8)
        completed_indices = set()
        all_indices = set(range(self.num_envs))
        while completed_indices != all_indices:
            for index in all_indices:
                if index not in completed_indices:
                    pipe = self.remotes[index]
                    if pipe.poll():
                        renders[index] = pipe.recv()
                        completed_indices.add(index)
        return renders

    def step_wait(self):
        obs, rew, done, infos = super().step_wait()
        # Frames are rendered in the workers before an ended episode is reset,
        # so the last step of each episode is scored on its own final state.
        render_array = np.zeros((self.num_envs, *self.render_dim), dtype=np.uint8)
        for index, info in enumerate(infos):
            render_array[index] = info.pop("render_array")
        infos[0]["render_array"] = render_array
        return obs, rew, done, infos
