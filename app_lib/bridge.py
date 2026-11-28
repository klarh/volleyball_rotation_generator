"""JSON bridge between the JavaScript UI and the optimizers.

`position_optimization_42.py` and `position_optimization_62.py` started as
copies of the older 4-2 and 6-2 projects, which this project supersedes. This
module reproduces what each project's `ui.calculate()` did with their output
(rolling each ordering to start with the first player, de-duplicating
equivalent rotations, collecting per-player position statistics), returning
structured data instead of building HTML.
"""

import json
import time as pytime

import numpy as np

from . import position_optimization_42 as po42
from . import position_optimization_62 as po62

# 4-2: positions within a triplet are (setter, middle, outside); the encoded
# assignment value for triplet member t is 3 * t + position.
ROLES_42 = 'smo'
ROLE_ORDER_42 = 'smo'
# 6-2: summary ordering and display remapping used by the 6-2 UI
ROLE_ORDER_62 = 'smopSldr'


def _seed():
    return int(pytime.time() * 100) % 2**32


def _rolled(perm):
    """Roll an ordering so that player 0 comes first (as the original UIs did)."""
    perm = list(perm)
    roll = -perm.index(0)
    return roll, np.roll(np.array(perm), roll).tolist()


def _counts(counter, order):
    return [[c, int(counter[c])] for c in order if counter[c]]


def _finder_42(req):
    players = req['players']
    positions = np.array(
        [[p['setter'], p['middle'], p['hitting']] for p in players], dtype=float
    )
    return po42.PermutationFinder(
        positions, swap_cost=float(req['settings']['swap_cost'])
    )


def _progress_value_42(scores, N, swap_cost):
    """One number for a 4-2 score pair, ordered like the pair itself.

    4-2 scores compare lexicographically: (mean number of positive
    assignments, mean preference score). The primary moves in steps of at
    least 1/N, and the secondary spans less than 3 + 9 * swap_cost (three
    players, values in 0..1, swap penalties up to 3 * swap_cost each), so
    shrinking the secondary by more than N times that keeps the order.
    """
    span = (3 + 9 * swap_cost) * N + 1
    return float(scores[0] + scores[1] / span)


def run_42(req):
    p = _finder_42(req)
    settings = req['settings']
    pop = p.optimize(
        population=int(settings['population']),
        rounds=int(settings['iterations']),
        seed=_seed(),
    )
    return _results_42(req, p, pop)


def _results_42(req, p, pop):
    players = req['players']
    settings = req['settings']
    rows = int(settings['rows'])
    N = len(players)
    results = []
    handled = set()
    for k, perm, assignments in pop:
        roll, order = _rolled(perm)
        assignments = np.roll(assignments, roll)
        key = tuple(order)
        if key not in handled:
            stats = p.get_assignment_statistics(assignments)
            # rotations[r][t] = role of player order[(r + t) % N], with t=0
            # being right front (position 2) and t=2 left front (position 4)
            rotations = []
            for j in assignments:
                code = po42.assignments[j]
                rotations.append([ROLES_42[c % 3] for c in code])
            results.append(
                dict(
                    order=order,
                    scores=[-v for v in k],
                    summary=[_counts(s, ROLE_ORDER_42) for s in stats],
                    rotations=rotations,
                )
            )
        handled.add(key)
        if len(handled) >= rows:
            break

    return dict(mode='42', n=N, results=results)


def _finder_62(req):
    players = req['players']
    settings = req['settings']
    positions = np.array(
        [
            [p['setter'], p['middle'], p['hitting'], p['pin'], p['back_set']]
            for p in players
        ],
        dtype=float,
    )

    off_right = int(settings['off_right'])
    p = po62.PermutationFinder(
        positions,
        swap_cost=float(settings['swap_cost']),
        flex_power=float(settings['flex_power']),
        off_right=off_right,
        back_row_bonus=float(settings['back_bonus']),
    )
    return p


def run_62(req):
    p = _finder_62(req)
    settings = req['settings']
    pop = p.optimize(
        population=int(settings['population']),
        rounds=int(settings['iterations']),
        seed=_seed(),
    )
    out = _results_62(req, p, pop)
    out['progress'] = [-float(v) for v in p.last_scores]
    return out


def _results_62(req, p, pop):
    players = req['players']
    settings = req['settings']
    off_right = int(settings['off_right'])
    rows = int(settings['rows'])
    N = len(players)
    # same on-court offset as get_scores / get_assignment_statistics
    nskip = min(6, max(0, N - 6 - off_right))
    results = []
    handled = set()
    for k, perm, assignments in pop:
        roll, order = _rolled(perm)
        assignments = np.roll(assignments, roll, axis=0)
        key = tuple(order)
        if key not in handled:
            stats = p.get_assignment_statistics(assignments)
            best = np.argmax(assignments, axis=-1)
            systems = po62.all_systems[best]
            rotations = []
            for r, system in enumerate(systems):
                slots = [(i + r + int(i > 2) * nskip) % N for i in range(6)]
                rotations.append(
                    dict(
                        roles=list(str(system)),
                        slots=slots,
                        score=float(assignments[r, best[r]]),
                    )
                )
            results.append(
                dict(
                    order=order,
                    scores=[-v for v in k],
                    summary=[_counts(s, ROLE_ORDER_62) for s in stats],
                    rotations=rotations,
                )
            )
        handled.add(key)
        if len(handled) >= rows:
            break

    return dict(
        mode='62',
        n=N,
        nskip=nskip,
        results=results,
    )


def score_42(req):
    """Rescore a hand-edited 4-2 result: `order` plus front-row roles."""
    players = req['players']
    positions = np.array(
        [[p['setter'], p['middle'], p['hitting']] for p in players], dtype=float
    )
    order = req['order']
    # role triple -> index into po42.assignments
    codes = {
        ''.join(ROLES_42[c % 3] for c in code): j
        for j, code in enumerate(po42.assignments)
    }
    chosen = np.array([codes[''.join(roles)] for roles in req['rotations']])
    keys = po42.score_assignments(
        positions[order], chosen, swap_cost=float(req['settings']['swap_cost'])
    )
    return dict(scores=[-float(v) for v in keys])


def score_62(req):
    """Rescore a hand-edited 6-2 result: `order` plus each rotation's roles."""
    players = req['players']
    settings = req['settings']
    positions = np.array(
        [
            [p['setter'], p['middle'], p['hitting'], p['pin'], p['back_set']]
            for p in players
        ],
        dtype=float,
    )
    p = po62.PermutationFinder(
        positions,
        swap_cost=float(settings['swap_cost']),
        flex_power=float(settings['flex_power']),
        off_right=int(settings['off_right']),
        back_row_bonus=float(settings['back_bonus']),
    )
    _, table = p.evaluate_permutation(tuple(req['order']))
    systems = list(po62.all_systems)
    rotation_scores = [
        float(table[r, systems.index(''.join(roles))])
        for r, roles in enumerate(req['rotations'])
    ]
    return dict(
        scores=[float(np.mean(rotation_scores))], rotation_scores=rotation_scores
    )


def score(request_json):
    req = json.loads(str(request_json))
    if req['mode'] == '42':
        result = score_42(req)
    else:
        result = score_62(req)
    return json.dumps(result)


# ---- stepwise optimization, so the UI can show progress while it runs ----

_session = None


def start(request_json):
    """Set up an optimization; advance() then runs it a chunk at a time."""
    global _session
    req = json.loads(str(request_json))
    settings = req['settings']
    p = (_finder_42 if req['mode'] == '42' else _finder_62)(req)
    steps = p.optimize_iter(
        population=int(settings['population']),
        rounds=int(settings['iterations']),
        seed=_seed(),
    )
    _session = dict(req=req, p=p, steps=steps, progress=[], scores=None)
    # +1: the initial population counts as a step before the first round
    return json.dumps(dict(total=int(settings['iterations']) + 1))


def advance(n):
    """Run up to n more steps; returns each step's best score as one number."""
    s = _session
    req = s['req']
    N = len(req['players'])
    swap_cost = float(req['settings']['swap_cost'])
    new = []
    done = False
    for _ in range(int(n)):
        try:
            key = next(s['steps'])
        except StopIteration:
            done = True
            break
        scores = [-float(v) for v in key]
        s['scores'] = scores
        if req['mode'] == '42':
            new.append(_progress_value_42(scores, N, swap_cost))
        else:
            new.append(scores[0])
    s['progress'].extend(new)
    return json.dumps(dict(values=new, scores=s['scores'], done=done))


def finish():
    """Results of the finished optimization, in the same form as run()."""
    global _session
    s, _session = _session, None
    req, p = s['req'], s['p']
    if req['mode'] == '42':
        out = _results_42(req, p, p.population)
    else:
        out = _results_62(req, p, p.population)
    out['progress'] = s['progress']
    return json.dumps(out)


def run(request_json):
    req = json.loads(str(request_json))
    if req['mode'] == '42':
        result = run_42(req)
    else:
        result = run_62(req)
    return json.dumps(result)
