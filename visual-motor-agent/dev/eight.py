"""Task 00460. Moving cursor observations and one simultaneous eight-step forecast."""
import hashlib

import numpy as np
import torch

import cursor_world as cursor
import cursorblock_world as board
import latent_wm
import printed_train
from priming_audit import require
import shared_vision
import square_world as strip

VISION = "5db57aa4c731c8bf7db6a93585030034440410de81ac121895edc0942be2014e"
RANDOM = "734f19325d402c2a6bc1d1a17ceca28f94b48b0d74c0251db88611cf6acc4efa"
SEED = 23301
SAVES = {"demo": (0, 500, 3000, 6000, 12000, 25000, 50000, 100000),
         "play": (500, 3000, 6000, 12000)}
AUDIT = {"demo": (0, 500, 100000), "play": (500, 12000)}
RATE = {"demo": 3.e-5, "play": 3.e-6}
WORLD = {"demo": 46001, "play": 46002}
LIGHT = {"demo": 46003, "play": 46004}
PAST, FUTURE = 24, 8


def initial(vision, device):
    """Verify the new visual code and start the same random predictor as vm431 Control."""
    path = vision / "Moving/vision_40000.pt"
    require(hashlib.sha256(path.read_bytes()).hexdigest() == VISION, "Expected vm444 Moving at 40k")
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        codec = printed_train.vision("cpu")
        data = torch.load(path, map_location="cpu", weights_only=True)
        codec.load_state_dict(data.pop("state"))
        require(data == dict(arm="Moving", tick=40000, source=shared_vision.SHA256,
                             model=codec.cfg), "Unexpected vision format")
        torch.set_rng_state(torch.Generator().manual_seed(SEED).get_state())
        net = latent_wm.Model(codec.cfg).predictor
        weights = torch.nn.utils.parameters_to_vector(net.parameters()).detach().numpy()
        require(hashlib.sha256(weights).hexdigest() == RANDOM, "Changed predictor initialization")
    return (codec.eval().requires_grad_(False).to(device), net.eval().requires_grad_(False).to(device))


@torch.no_grad()
def forecast(codec, net, history):
    require(history.ndim == 4 and history.shape[1:] == (PAST, 64, 64)
            and history.dtype == torch.uint8, "Expected 24 observed frames")
    codes = codec.codes(history)
    future = codes[:, -1:] + net.ahead_block(codes)
    require(codes.shape[1:] == (6, 64, 4, 4) and future.shape[1:] == (2, 64, 4, 4),
            "Expected six input codes and two predictions")
    return (255 * codec.paint(future)).round().clamp_(0, 255).byte()


def actions(pixels):
    """Read every frame separately. The first UDLRC index wins an exact tie."""
    require(pixels.dtype == np.uint8 and pixels.shape[-2:] == (64, 64), "Expected grayscale frames")
    total = np.stack([pixels[..., 4:12, x:x+8].sum((-2, -1), dtype=np.int32)
                      for x in strip.X], axis=-1)
    return total.argmax(-1).astype(np.int8)


def frame(state, action, light):
    """Only one lit square, always over the board *after* executing that command."""
    require(0 <= action < len(strip.X) and light.shape == (8, 8), "Invalid command")
    result = board.draw(*state)
    x = strip.X[action]
    result[4:12, x:x+8] = light
    return result


class Game:
    """Continuous targets. At a click or a live timeout the cursor stays on the board."""
    def __init__(self, phase):
        self.rng = np.random.default_rng(WORLD[phase])
        self.demo = phase == "demo"
        if self.demo:
            legal = cursor.layouts()[1]
            self.goals = [[g for c, g in legal if c == i] for i in range(36)]
            c, g = self.pick(legal)
            self.current = c, g, self.clear(c, g, -1)
        else:
            self.current = self.refresh(int(self.rng.integers(36)), -1, -1)
        self.used = 0

    def pick(self, pool):
        return pool[self.rng.integers(len(pool))]

    def clear(self, c, g, previous):
        occupied = {g, c, previous, *board.reserved(g), *(i for i, _ in cursor.path(c, g))}
        return self.pick([b for b in range(36) if b not in occupied])

    def refresh(self, c, g, b):
        if self.demo:
            goal = self.pick(self.goals[c])
            return c, goal, self.clear(c, goal, b)
        route = int(self.rng.integers(2))
        choices = [p for p in board.candidates(c, b, route) if p[0] != g]
        if not choices:
            choices = [p for p in board.candidates(c, b, 1-route) if p[0] != g]
        goal, block = self.pick(choices)
        return c, goal, block

    def act(self, index):
        c, g, b = self.current
        cmd = cursor.COMMANDS[index]
        hit = cmd == "C" and c == g
        c = board.move(c, cmd, b)
        self.used += 1
        timeout = not self.demo and not hit and self.used == 12
        if hit or timeout:
            self.current = self.refresh(c, g, b)
            self.used = 0
        else:
            self.current = c, g, b
        return hit, timeout


def stream(phase, n):
    return dict(before=np.empty((n, 3), np.uint8), after=np.empty((n, 3), np.uint8),
                actions=np.empty(n, np.int8), hit=np.empty(n, bool), timeout=np.empty(n, bool),
                lights=strip.lights(n, LIGHT[phase])[:, 0].copy())


def advance(game, data, i, command):
    data["before"][i] = game.current
    data["actions"][i] = command
    data["hit"][i], data["timeout"][i] = game.act(command)
    data["after"][i] = game.current
    return frame(game.current, command, data["lights"][i])


def demonstrations(n):
    game, data = Game("demo"), stream("demo", n)
    video = np.empty((PAST+n, 64, 64), np.uint8)
    video[:PAST] = board.draw(*game.current)
    for i in range(n):
        command = cursor.COMMANDS.index(cursor.teacher(*game.current[:2]))
        video[PAST+i] = advance(game, data, i, command)
    return data, video


def complete(video, tick):
    """The last eight frames just matured. tick counts real outcomes, starting at one."""
    if tick < FUTURE or tick + PAST > len(video):
        raise ValueError("Incomplete forecast")
    return video[tick-FUTURE:tick+PAST]
