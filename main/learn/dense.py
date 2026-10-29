"""Dense rewards of the act groups (ticket 38 of .scratch/training-plan): what a segment
earns between its decisions, on the scale of the run's ±1, and the discounted return
from each decision on.

The rewards are counted from the state every decision's digest holds (`play.digests`:
act, floor, HP, maximum HP, gold, relics) and from the fights' records (an elite won),
so that a round sampled once is priced again under other weights:

- HP, as a potential: Φ = `hp` × (maximum HP / `HP_SCALE`) × f(HP / maximum HP), with
  f(x) = (x + 1 − (1 − x)⁴) / 2 (OpenAI Five's), steeper the lower the HP; a step
  earns ΔΦ. Scaled by the maximum HP, losing maximum HP never raises it.
- Maximum HP, besides: `max_hp` a point, either way.
- An elite won: `elite`, on the step out of the last decision before its floor (the
  choice of the path to it). A boss of the first or second act won: `act_boss`, on the
  step where the act changes.
- A floor gone up: `floor` a floor. Gold gained (spent is not counted): `gold[act − 1]`
  a coin. A relic gained: `relic` each.

A decision's return is G_i = D_i + T: the dense rewards from it on, discounted,
D_i = Σ_{k≥i} γ^(p_{k+1} − p_i) r_k + γ^(p_end − p_i) D_end, and the run's outcome T, the ±1
with what a win adds, not discounted: however far the end, winning is worth the same.
r_k is the reward of the step from decision k to the next, p a decision's progress
((act − 1) × `ACT_FLOORS` + floor: the floors count again from 1 each act) and γ the
`discount` a floor. A segment that reached its wave's cut steps last to the first
decision of the group played on from its save: D_end is that group's mean D_0 and T
its mean outcome. A segment the run ended in counts no change of state after its last
decision (its ±1 is the outcome of it), and D_end is 0.
"""

from dataclasses import asdict, dataclass

VERSION = "dense-v2"  # v1 discounted the outcome too
HP_SCALE = 80.0  # the maximum HP the potential's weight is for
ACT_FLOORS = 17  # the floors an act counts for in a decision's progress


@dataclass(frozen=True)
class DenseRewards:
    hp: float = 0.3
    max_hp: float = 0.005
    elite: float = 0.02
    act_boss: float = 0.05
    floor: float = 0.005
    gold: tuple = (0.0002, 0.0002, 0.0001)  # a coin, by act
    relic: float = 0.02
    discount: float = 0.98  # a floor

    def identity(self):
        """What the advantages written under these rewards are told apart by."""
        return dict(version=VERSION, **{key: list(value) if isinstance(value, tuple) else value
                                        for key, value in asdict(self).items()})

    def potential(self, state):
        """Φ of a decision's state (act, floor, hp, max_hp, gold, relics); None without HP."""
        _, _, hp, top, _, _ = state
        if hp is None or not top:
            return None
        x = min(max(hp / top, 0.0), 1.0)
        return self.hp * top / HP_SCALE * (x + 1 - (1 - x) ** 4) / 2

    def step(self, before, after):
        """The reward of the step from the state `before` to `after`."""
        act, _, _, top, gold, relics = before
        next_act, _, _, next_top, next_gold, next_relics = after
        reward = 0.0
        low, high = self.potential(before), self.potential(after)
        if low is not None and high is not None:
            reward += high - low
        if top and next_top:
            reward += self.max_hp * (next_top - top)
        reward += self.floor * max(0, progress(after) - progress(before))
        if next_act > act and act in (1, 2):
            reward += self.act_boss
        if gold is not None and next_gold is not None and next_gold > gold:
            reward += self.gold[min(max(act, 1), len(self.gold)) - 1] * (next_gold - gold)
        if relics is not None and next_relics is not None and next_relics > relics:
            reward += self.relic * (next_relics - relics)
        return reward

    def returns(self, states, following=None, elites=(), later=0.0):
        """[D_i], the discounted dense rewards from each decision on, of a segment whose
        decisions had `states`: `following` is the first state of the group played on
        from the segment's save (None where the run ended in it), `later` that group's
        mean D_0 (D_end), `elites` the (act, floor) of each elite the segment won."""
        count = len(states)
        rewards = [self.step(states[k], states[k + 1]) for k in range(count - 1)]
        rewards.append(self.step(states[-1], following) if following is not None else 0.0)
        for place in elites:
            before = [k for k in range(count) if states[k][:2] < tuple(place)]
            if before:
                rewards[before[-1]] += self.elite
        places = [progress(state) for state in states] + [progress(following if following is not None else states[-1])]
        found, value = [0.0] * count, later
        for k in reversed(range(count)):
            value = self.discount ** max(0, places[k + 1] - places[k]) * (rewards[k] + value)
            found[k] = value
        return found


def progress(state):
    """A decision's progress in floors: its act's floors before it and its floor."""
    return (state[0] - 1) * ACT_FLOORS + state[1]


# The two arms of the test (ticket 38): the fights' terms alone, and those outside fights besides.
ARMS = {"fight": DenseRewards(floor=0.0, gold=(0.0, 0.0, 0.0), relic=0.0), "full": DenseRewards()}
