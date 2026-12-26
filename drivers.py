"""Stage 2, part 1: simulated drivers and the clues another car can see.

Turn codes are the same as in gridcity.py: 0 = right, 1 = straight, 2 = left.
Every number below is an assumption we chose, not a measurement from real traffic.
"""
import numpy as np

TURNS = ["right", "straight", "left"]
MAX_AGE = 20            # a message this many steps old counts as "no message"
CLUES = ["indicator right", "indicator left", "speed", "stopped", "lane position",
         "message says right", "message says straight", "message says left", "message age"]
# columns that belong together, used when we ask which clue matters most
GROUPS = {"indicator": [0, 1], "speed": [2, 3], "lane position": [4], "message": [5, 6, 7, 8]}


def make_cars(n_cars, looks, seed, loss=0.6, silent=0.2, careless=0.25):
    """Each car has one driver and is seen `looks` times, at a new junction each time.

    loss     : chance that any one message is lost
    silent   : share of cars that never send messages
    careless : share of drivers who use the indicator only half the time
    Returns (clues, true turn, message age). Rows of the same car are next to each other.
    """
    rng = np.random.default_rng(seed)
    car = np.repeat(np.arange(n_cars), looks)
    n = len(car)
    turn = rng.integers(0, 3, n)

    # habits that stay with a driver
    uses_indicator = np.where(rng.random(n_cars) < careless, 0.5, 0.95)[car]
    lane_habit = rng.normal(0, 0.2, n_cars)[car]
    pace = rng.normal(0, 1.2, n_cars)[car]
    never_sends = (rng.random(n_cars) < silent)[car]

    # indicator: +1 right, 0 off, -1 left. Some drivers forget it, and 4% show a random signal
    side = np.array([1, 0, -1])
    indicator = np.where(rng.random(n) < uses_indicator, side[turn], 0)
    odd = rng.random(n) < 0.04
    indicator[odd] = rng.integers(-1, 2, odd.sum())

    # speed: turning cars slow down, but a stopped car tells us nothing
    stopped = rng.random(n) < 0.4
    moving_speed = np.array([6.5, 11.0, 7.5])[turn] + pace + rng.normal(0, 1.5, n)
    speed = np.where(stopped, 0.0, np.clip(moving_speed, 0.5, None))

    # lane position in metres: positive means towards the right edge
    lane = np.array([0.45, 0.0, -0.45])[turn] + lane_habit + rng.normal(0, 0.4, n)

    # last message received: older messages are more likely to be out of date
    if loss < 1:
        age = rng.geometric(1 - loss, n) - 1
    else:
        age = np.full(n, MAX_AGE)
    still_true = rng.random(n) < 0.98 * np.exp(-age / 10)
    said = np.where(still_true, turn, (turn + rng.integers(1, 3, n)) % 3)
    nothing = never_sends | (age >= MAX_AGE)
    said = np.where(nothing, -1, said)
    age = np.where(nothing, MAX_AGE, age)

    clues = np.column_stack([
        indicator == 1, indicator == -1, speed, stopped, lane,
        said == 0, said == 1, said == 2, age / MAX_AGE,
    ]).astype(float)
    return clues, turn, age


def trust_indicator(clues):
    """Baseline 1: believe the indicator. No indicator means straight."""
    return np.where(clues[:, 0] == 1, 0, np.where(clues[:, 1] == 1, 2, 1))


def trust_message_then_indicator(clues):
    """Baseline 2: believe the last message if there is one, otherwise the indicator."""
    has_message = clues[:, 5:8].sum(axis=1) > 0
    return np.where(has_message, clues[:, 5:8].argmax(axis=1), trust_indicator(clues))
