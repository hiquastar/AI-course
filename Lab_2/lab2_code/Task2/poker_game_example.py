"""
Lab 2 - Task 2: Poker bidding
Needs poker_environment.py in the same folder.
Run:  python lab2_poker.py
"""
import copy
import time
import heapq
from collections import deque

import poker_environment as pe_
from poker_environment import BETTING_ACTIONS

INIT_STACK = 400
TARGET = INIT_STACK + 100      # agent must have MORE than this (> 500)
MAX_HANDS = 4

# fixed order of actions, so that BFS/DFS give the same result every run
ACTION_ORDER = ['CALL', 'BET5', 'BET10', 'BET25', 'FOLD']


# ------------------------------------------------------------------
# Player and state classes (from poker_game_example.py)
# ------------------------------------------------------------------
class PokerPlayer(object):
    def __init__(self, current_hand_=None, stack_=INIT_STACK, action_=None, action_value_=None):
        self.current_hand = current_hand_
        self.current_hand_type = []
        self.current_hand_strength = []
        self.stack = stack_
        self.action = action_
        self.action_value = action_value_

    def evaluate_hand(self):
        self.current_hand_type = pe_.identify_hand(self.current_hand)
        self.current_hand_strength = pe_.Types[self.current_hand_type[0]] * len(pe_.Ranks) + pe_.Ranks[self.current_hand_type[1]]

    # changed: returns a list in a fixed order (the example returned a set)
    def get_actions(self):
        actions_ = []
        for _action_ in ACTION_ORDER:
            if _action_[:3] == 'BET' and int(_action_[3:]) >= self.stack:
                _action_ = 'FOLD'          # not enough coins to bet
            if _action_ not in actions_:
                actions_.append(_action_)
        return actions_


class GameState(object):
    def __init__(self, nn_current_hand_=None, nn_current_bidding_=None, phase_=None, pot_=None,
                 acting_agent_=None, parent_state_=None, children_state_=None,
                 agent_=None, opponent_=None):
        self.nn_current_hand = nn_current_hand_
        self.nn_current_bidding = nn_current_bidding_
        self.phase = phase_
        self.pot = pot_
        self.acting_agent = acting_agent_
        self.parent_state = parent_state_
        self.children = children_state_
        self.agent = agent_
        self.opponent = opponent_
        self.showdown_info = None

    # fixed hands, so the same hands come every run
    def dealing_cards_fixed(self):
        self.agent.current_hand = pe_.fixed_hands[self.nn_current_hand][0]
        self.agent.evaluate_hand()
        self.opponent.current_hand = pe_.fixed_hands[self.nn_current_hand][1]
        self.opponent.evaluate_hand()

    def showdown(self):
        if self.agent.current_hand_strength == self.opponent.current_hand_strength:
            self.showdown_info = 'draw'
            if self.acting_agent == 'agent':
                self.agent.stack += (self.pot - 5) / 2. + 5
                self.opponent.stack += (self.pot - 5) / 2.
            else:
                self.agent.stack += (self.pot - 5) / 2.
                self.opponent.stack += (self.pot - 5) / 2. + 5
        elif self.agent.current_hand_strength > self.opponent.current_hand_strength:
            self.showdown_info = 'agent win'
            self.agent.stack += self.pot
        else:
            self.showdown_info = 'opponent win'
            self.opponent.stack += self.pot


def copy_state(game_state):
    _state = copy.copy(game_state)
    _state.agent = copy.copy(game_state.agent)
    _state.opponent = copy.copy(game_state.opponent)
    return _state


# ------------------------------------------------------------------
# Successor function (from poker_game_example.py, small fixes marked)
# ------------------------------------------------------------------
def get_next_states(last_state):

    if last_state.phase == 'SHOWDOWN' or last_state.acting_agent == 'opponent' or last_state.phase == 'INIT_DEALING':
        # new betting turn, agent acts
        states = []
        for _action_ in last_state.agent.get_actions():

            _state_ = copy_state(last_state)
            _state_.acting_agent = 'agent'

            if last_state.phase == 'SHOWDOWN' or last_state.phase == 'INIT_DEALING':
                _state_.dealing_cards_fixed()

            if _action_ == 'CALL':
                pay = min(5, _state_.agent.stack)      # fix: call with less than 5 coins
                _state_.phase = 'SHOWDOWN'
                _state_.agent.action = _action_
                _state_.agent.action_value = pay
                _state_.agent.stack -= pay
                _state_.pot += pay
                _state_.showdown()
                _state_.nn_current_hand += 1
                _state_.nn_current_bidding = 0
                _state_.pot = 0
                _state_.parent_state = last_state
                states.append(_state_)

            elif _action_ == 'FOLD':
                _state_.phase = 'SHOWDOWN'
                _state_.agent.action = _action_
                _state_.showdown_info = 'agent fold'   # fix: old value was copied from the last hand
                _state_.opponent.stack += _state_.pot
                _state_.nn_current_hand += 1
                _state_.nn_current_bidding = 0
                _state_.pot = 0
                _state_.parent_state = last_state
                states.append(_state_)

            elif _action_ in BETTING_ACTIONS:
                _state_.phase = 'BIDDING'
                _state_.agent.action = _action_
                _state_.agent.action_value = int(_action_[3:])
                _state_.agent.stack -= int(_action_[3:])
                _state_.pot += int(_action_[3:])
                _state_.nn_current_bidding += 1
                _state_.parent_state = last_state
                states.append(_state_)

            else:
                print('...unknown action...')
                exit()
        return states

    elif last_state.phase == 'BIDDING' and last_state.acting_agent == 'agent':
        # opponent answers
        states = []
        _state_ = copy_state(last_state)
        _state_.acting_agent = 'opponent'

        opponent_action, opponent_action_value = pe_.poker_strategy_example(
            last_state.opponent.current_hand_type[0],
            last_state.opponent.current_hand_type[1],
            last_state.opponent.stack,
            last_state.agent.action,
            last_state.agent.action_value,
            last_state.agent.stack,
            last_state.pot,
            last_state.nn_current_bidding)

        if opponent_action == 'CALL':
            pay = min(5, _state_.opponent.stack)
            _state_.phase = 'SHOWDOWN'
            _state_.opponent.action = opponent_action
            _state_.opponent.action_value = pay
            _state_.opponent.stack -= pay
            _state_.pot += pay
            _state_.showdown()
            _state_.nn_current_hand += 1
            _state_.nn_current_bidding = 0
            _state_.pot = 0
            _state_.parent_state = last_state
            states.append(_state_)

        elif opponent_action == 'FOLD':
            _state_.phase = 'SHOWDOWN'
            _state_.opponent.action = opponent_action
            _state_.showdown_info = 'opponent fold'
            _state_.agent.stack += _state_.pot
            _state_.nn_current_hand += 1
            _state_.nn_current_bidding = 0
            _state_.pot = 0
            _state_.parent_state = last_state
            states.append(_state_)

        elif opponent_action + str(opponent_action_value) in BETTING_ACTIONS:
            _state_.phase = 'BIDDING'
            _state_.opponent.action = opponent_action
            _state_.opponent.action_value = opponent_action_value
            _state_.opponent.stack -= opponent_action_value
            _state_.pot += opponent_action_value
            _state_.nn_current_bidding += 1
            _state_.parent_state = last_state
            states.append(_state_)

        else:
            print('unknown_action')
            exit()
        return states


# ------------------------------------------------------------------
# Goal / terminal tests
# ------------------------------------------------------------------
def is_success(state):
    # a finished hand and the agent has more than 500 coins
    return state.phase == 'SHOWDOWN' and state.agent.stack > TARGET


def is_terminal(state):
    # branch stops: success, 4 hands done, or somebody has no coins
    if state.phase != 'SHOWDOWN':
        return False
    return (is_success(state) or state.nn_current_hand >= MAX_HANDS
            or state.agent.stack <= 0 or state.opponent.stack <= 0)


def make_start_state():
    agent = PokerPlayer(stack_=INIT_STACK)
    opponent = PokerPlayer(stack_=INIT_STACK)
    return GameState(nn_current_hand_=0, nn_current_bidding_=0, phase_='INIT_DEALING',
                     pot_=0, acting_agent_=None, agent_=agent, opponent_=opponent)


# ------------------------------------------------------------------
# Task 2a: count all states before the fifth hand
# (tree is cut only after 4 hands; same situations are counted once
#  and reused, so it runs fast)
# ------------------------------------------------------------------
def count_states(state, memo):
    key = (state.nn_current_hand, state.nn_current_bidding, state.phase, state.acting_agent,
           state.agent.stack, state.opponent.stack, state.pot, state.agent.action_value)
    if key in memo:
        return memo[key]
    total = 1
    if not (state.phase == 'SHOWDOWN' and state.nn_current_hand >= MAX_HANDS):
        for child in get_next_states(state):
            total += count_states(child, memo)
    memo[key] = total
    return total


# ------------------------------------------------------------------
# Task 2b: BFS and DFS
# "expanded" = how many states we called get_next_states on
# "generated" = how many child states were created
# ------------------------------------------------------------------
def bfs(start):
    queue = deque([start])
    expanded = 0
    generated = 0
    while queue:
        node = queue.popleft()
        expanded += 1
        for child in get_next_states(node):
            generated += 1
            if is_success(child):
                return child, expanded, generated
            if not is_terminal(child):
                queue.append(child)
    return None, expanded, generated


def dfs(start):
    stack = [start]
    expanded = 0
    generated = 0
    while stack:
        node = stack.pop()
        expanded += 1
        children = get_next_states(node)
        # push in reverse so the first action in ACTION_ORDER is tried first
        for child in reversed(children):
            generated += 1
            if is_success(child):
                return child, expanded, generated
            if not is_terminal(child):
                stack.append(child)
    return None, expanded, generated


# ------------------------------------------------------------------
# Task 2c: heuristic search
# h = estimated number of moves still needed to get above 500.
# If our hand is stronger than the opponent's hand in the current hand,
# the pot is counted as (probably) ours. One move can win at most about 25 coins.
# Not admissible, only a guess.
# ------------------------------------------------------------------
def heuristic(state):
    value = state.agent.stack
    if state.phase == 'BIDDING' and state.agent.current_hand_strength > state.opponent.current_hand_strength:
        value += state.pot
    missing = TARGET + 1 - value
    if missing <= 0:
        return 0
    return missing / 25.0


def best_first(start, use_g):
    """use_g=False -> greedy search, use_g=True -> A* (f = g + h, g = number of actions)"""
    counter = 0
    heap = [(heuristic(start), counter, 0, start)]
    expanded = 0
    generated = 0
    while heap:
        f, _, g, node = heapq.heappop(heap)
        if is_success(node):
            return node, expanded, generated
        expanded += 1
        for child in get_next_states(node):
            generated += 1
            if is_terminal(child) and not is_success(child):
                continue
            counter += 1
            g_child = g + 1
            h = heuristic(child)
            priority = g_child + h if use_g else h
            heapq.heappush(heap, (priority, counter, g_child, child))
    return None, expanded, generated


# ------------------------------------------------------------------
# Output helpers
# ------------------------------------------------------------------
def get_path(state):
    path = []
    while state.parent_state is not None:
        path.append(state)
        state = state.parent_state
    path.reverse()
    return path


def count_total_bets(path):
    # every BIDDING state is one bet (agent or opponent); calls and folds are SHOWDOWN states
    return sum(1 for s in path if s.phase == 'BIDDING')


def print_solution(path):
    for s in path:
        if s.phase == 'SHOWDOWN':
            hand_no = s.nn_current_hand
        else:
            hand_no = s.nn_current_hand + 1
        if s.acting_agent == 'agent':
            who, act, val = 'agent   ', s.agent.action, s.agent.action_value
        else:
            who, act, val = 'opponent', s.opponent.action, s.opponent.action_value
        if act == 'FOLD':
            text = 'FOLD'
        else:
            text = '%s %s' % (act, val)
        line = 'hand %d | %s | %s' % (hand_no, who, text)
        if s.phase == 'SHOWDOWN':
            line += '  -> %s | agent stack %.1f, opponent stack %.1f' % (s.showdown_info, s.agent.stack, s.opponent.stack)
        print(line)


def run_search(name, func, start):
    t0 = time.time()
    goal, expanded, generated = func(start)
    t = time.time() - t0
    print('\n=========== %s ===========' % name)
    print('time: %.2f s' % t)
    print('expanded nodes:', expanded)
    print('generated nodes:', generated)
    if goal is None:
        print('Success: No')
        return {'name': name, 'success': False, 'expanded': expanded, 'hands': '-', 'bets': '-', 'actions': '-'}
    path = get_path(goal)
    print('Success: Yes')
    print('final agent stack:', goal.agent.stack, '(gain %.1f)' % (goal.agent.stack - INIT_STACK))
    print('completed hands:', goal.nn_current_hand)
    print('actions in sequence:', len(path))
    print('total bets (both players, no calls/folds):', count_total_bets(path))
    print('action sequence:')
    print_solution(path)
    return {'name': name, 'success': True, 'expanded': expanded, 'hands': goal.nn_current_hand,
            'bets': count_total_bets(path), 'actions': len(path)}


if __name__ == '__main__':

    # Task 2a
    print('Task 2a: total number of states (4 hands, root state included)')
    n_states = count_states(make_start_state(), {})
    print('total states:', n_states)

    # Task 2b + 2c
    results = []
    results.append(run_search('BFS', bfs, make_start_state()))
    results.append(run_search('DFS', dfs, make_start_state()))
    results.append(run_search('Greedy (heuristic)', lambda s: best_first(s, False), make_start_state()))
    results.append(run_search('A* (heuristic)', lambda s: best_first(s, True), make_start_state()))

    # summary table (Table 2 in the report)
    print('\n%-20s %-8s %-10s %-10s %-10s %-8s' % ('Algorithm', 'Success', 'Expanded', 'Hands', 'Total bets', 'Actions'))
    for r in results:
        print('%-20s %-8s %-10s %-10s %-10s %-8s' % (r['name'], 'Yes' if r['success'] else 'No',
                                                   r['expanded'], r['hands'], r['bets'], r['actions']))