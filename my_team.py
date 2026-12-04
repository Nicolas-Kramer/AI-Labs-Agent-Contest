# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html

'''
OFENSIVE:
- explicitly penalizes dying
- chases food, capsules scared ghosts (and pacmans when at home)
- avoid enemy ghosts
- returns home (half boundary) when chased or carrying some food
- reversing or stopping is slightly penalized

DEFENSIVE:
- stays on defense
- chases invaders and eats them
'''

import random
import traceback
import contest.util as util

from contest.capture_agents import CaptureAgent
from contest.game import Directions
from contest.util import nearest_point


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='OffensiveReflexAgent', second='DefensiveReflexAgent', num_training=0):
    """
    This function should return a list of two agents that will form the
    team, initialized using firstIndex and secondIndex as their agent
    index numbers.  isRed is True if the red team is being created, and
    will be False if the blue team is being created.

    As a potentially helpful development aid, this function can take
    additional string-valued keyword arguments ("first" and "second" are
    such arguments in the case of this function), which will come from
    the --red_opts and --blue_opts command-line arguments to capture.py.
    For the nightly contest, however, your team will be created without
    any extra arguments, so you should make sure that the default
    behavior is what you want for the nightly contest.
    """
    return [eval(first)(first_index), eval(second)(second_index)]


##########
# Agents #
##########

class ReflexCaptureAgent(CaptureAgent):
    """
    A base class for reflex agents that choose score-maximizing actions
    """

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.border = []    # para tener registrada la frontera
        self.mid_x = None   # x of our half's boundary column
        self.dead_ends = set()

    def register_initial_state(self, game_state):
        CaptureAgent.register_initial_state(self, game_state)
        self.start = game_state.get_agent_position(self.index)

        # registra nuestra mitad del campo
        width = game_state.data.layout.width
        height = game_state.data.layout.height
        x = (width // 2) - 1 if self.red else (width // 2)
        # no registres paredes como frontera
        self.border = [(x, y) for y in range(height) if not game_state.has_wall(x, y)]
        self.mid_x = x
        self.dead_ends = self.find_dead_ends(game_state)

    ##### helpers #####

    def distance_to_home(self, pos):
        """
        Calculats the shortest distance from position to home. (ignores ghosts)
        """
        if not self.border:
            return self.get_maze_distance(pos, self.start)
        return min(self.get_maze_distance(pos, b) for b in self.border)

    def moves_left(self, game_state):
        """
        Calculates the number of moves that the agent has left in the game
        """
        timeleft = getattr(game_state.data, 'timeleft', 1200)
        # divided by 4 bc there are 4 agents total
        return timeleft // 4

    ##### A* search (ghost-aware) #####

    MOVES = [(Directions.NORTH, (0, 1)),
             (Directions.SOUTH, (0, -1)),
             (Directions.EAST, (1, 0)),
             (Directions.WEST, (-1, 0))]

    def is_enemy_side(self, pos):
        return pos[0] > self.mid_x if self.red else pos[0] < self.mid_x

    def find_dead_ends(self, game_state):
        """
        Whole dead-end branches: repeatedly prune cells that have at most one
        free neighbour that is not already pruned.
        """
        walls = game_state.get_walls()
        free = set((x, y) for x in range(walls.width) for y in range(walls.height)
                   if not walls[x][y])
        dead = set()
        changed = True
        while changed:
            changed = False
            for (x, y) in free:
                if (x, y) in dead:
                    continue
                n = sum(1 for _, (dx, dy) in self.MOVES
                        if (x + dx, y + dy) in free and (x + dx, y + dy) not in dead)
                if n <= 1:
                    dead.add((x, y))
                    changed = True
        return dead

    def get_dangerous_ghosts(self, game_state):
        """
        Visible enemy ghosts that can eat us: not scared long enough for us to
        reach (and eat) them. Same rule as 'prey' in the offensive features.
        """
        my_pos = game_state.get_agent_position(self.index)
        ghosts = []
        for i in self.get_opponents(game_state):
            e = game_state.get_agent_state(i)
            pos = e.get_position()
            if e.is_pacman or pos is None:
                continue
            if e.scared_timer > self.get_maze_distance(my_pos, pos) + 1:
                continue
            ghosts.append(e)
        return ghosts

    def step_cost(self, pos, steps, ghost_positions):
        """
        Extra cost (on top of 1 per move) of standing on `pos` after `steps` moves.
        - the closer a ghost is to the cell, the worse
        - if a nearby ghost (<= 4) can reach the cell no later than we do, it is a
          death trap
        - dead ends are traps while someone is hunting us
        """
        cost = 0
        for gp in ghost_positions:
            d = self.get_maze_distance(pos, gp)
            if d <= 4:
                cost += (5 - d) * 5
                # close to the cell AND able to get there no later than us
                if d <= steps:
                    cost += 100
        if ghost_positions and pos in self.dead_ends:
            cost += 20
        return cost

    def astar(self, game_state, start, goals, ghosts, stay_home=False, max_nodes=800):
        """
        A* over the maze grid.
          g(n) = steps + ghost-aware step costs
          h(n) = maze distance to the nearest goal (admissible)
        Returns the list of directions to the cheapest goal ([] if none / already
        there / node budget exceeded). stay_home=True never enters enemy cells
        (unless the cell is a goal).
        """
        goals = set(goals)
        if not goals:
            return []
        walls = game_state.get_walls()
        ghost_positions = [g.get_position() for g in ghosts]

        queue = util.PriorityQueue()
        queue.push((start, [], 0), 0)
        visited = set()
        expanded = 0

        while not queue.is_empty():
            pos, path, cost = queue.pop()
            if pos in visited:
                continue
            visited.add(pos)
            if pos in goals:
                return path
            expanded += 1
            if expanded > max_nodes:
                break

            x, y = pos
            for direction, (dx, dy) in self.MOVES:
                nxt = (x + dx, y + dy)
                if nxt in visited or walls[nxt[0]][nxt[1]]:
                    continue
                if stay_home and nxt not in goals and self.is_enemy_side(nxt):
                    continue
                steps = len(path) + 1
                new_cost = cost + 1 + self.step_cost(nxt, steps, ghost_positions)
                h = min(self.get_maze_distance(nxt, g) for g in goals)
                queue.push((nxt, path + [direction], new_cost), new_cost + h)
        return []


    def choose_action(self, game_state):
        """
        Picks among the actions with the highest Q(s,a).
        """
        actions = game_state.get_legal_actions(self.index)

        # try/excepcion por si acaso algo falla, que no se de el partido por perdido
        try:
            # You can profile your evaluation time by uncommenting these lines
            # start = time.time()
            values = [self.evaluate(game_state, a) for a in actions]
            # print 'eval time for agent %d: %.4f' % (self.index, time.time() - start)

            max_value = max(values)
            best_actions = [a for a, v in zip(actions, values) if v == max_value]

            food_left = len(self.get_food(game_state).as_list())

            if food_left <= 2:
                best_dist = 9999
                best_action = None
                for action in actions:
                    successor = self.get_successor(game_state, action)
                    pos2 = successor.get_agent_position(self.index)
                    dist = self.get_maze_distance(self.start, pos2)
                    if dist < best_dist:
                        best_action = action
                        best_dist = dist
                return best_action
            
            return random.choice(best_actions)
        
        except Exception:
            return random.choice(actions)

    def get_successor(self, game_state, action):
        """
        Finds the next successor which is a grid position (location tuple).
        """
        successor = game_state.generate_successor(self.index, action)
        pos = successor.get_agent_state(self.index).get_position()
        if pos != nearest_point(pos):
            # Only half a grid position was covered
            return successor.generate_successor(self.index, action)
        else:
            return successor

    def evaluate(self, game_state, action):
        """
        Computes a linear combination of features and feature weights
        """
        features = self.get_features(game_state, action)
        weights = self.get_weights(game_state, action)
        return features * weights

    def get_features(self, game_state, action):
        """
        Returns a counter of features for the state
        """
        features = util.Counter()
        successor = self.get_successor(game_state, action)
        features['successor_score'] = self.get_score(successor)
        return features

    def get_weights(self, game_state, action):
        """
        Normally, weights do not depend on the game state.  They can be either
        a counter or a dictionary.
        """
        return {'successor_score': 1.0}


class OffensiveReflexAgent(ReflexCaptureAgent):
    """
    Reflex agent that seeks food, banks it, avoids ghosts and eats scared ghosts.
    A reflex agent that seeks food, goes bank it, avoids ghosts and dying, 
    eats capsules, eats scared ghosts.
    """

    # vamos a jugar un poco con esta variable para decidir cuando volver a casa
    CARRY_LIMIT = 6
    # cuando va dejar de acercarse a los fantasmas asustados
    SCARED_SAFE_MARGIN = 4  
    # maze distance within which a visible ghost forces us to head home
    THREAT_RADIUS = 7

    def return_modes(self, game_state):
        """
        Decides whether we should head home (return_mode) or run home
        (urgent_return_mode). Shared by the features and the A* planner.
        """
        cur_state = game_state.get_agent_state(self.index)
        cur_pos = cur_state.get_position()
        carrying = cur_state.num_carrying
        dist_home_now = self.distance_to_home(cur_pos)

        return_mode = carrying > 0

        cur_enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        # a threat only counts if we are on their side (pacman), the ghost can
        # really eat us (not scared long enough) and it is within THREAT_RADIUS
        cur_threat_visible = cur_state.is_pacman and any(
            self.get_maze_distance(cur_pos, g.get_position()) <= self.THREAT_RADIUS
            for g in self.get_dangerous_ghosts(game_state))
        scared_timers = [e.scared_timer for e in cur_enemies]
        end_close = self.moves_left(game_state) <= dist_home_now + 3

        # urgent return if end is close, threat or carrying a lot
        urgent_return_mode = end_close or cur_threat_visible or carrying >= self.CARRY_LIMIT
        # scared ghosts nos permiten seguir a por comida
        if (not end_close and min(scared_timers) > dist_home_now + self.SCARED_SAFE_MARGIN):
            urgent_return_mode = False
            return_mode = False
        return return_mode, urgent_return_mode, scared_timers

    def choose_action(self, game_state):
        """
        A* when the situation needs a real path (running home, or moving
        around visible ghosts); otherwise the feature-based reflex decides.
        """
        try:
            action = self.plan_action(game_state)
            if action is not None:
                return action
        except Exception:
            traceback.print_exc()
        return super().choose_action(game_state)

    def plan_action(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        my_pos = game_state.get_agent_position(self.index)
        carrying = my_state.num_carrying
        ghosts = self.get_dangerous_ghosts(game_state)
        return_mode, urgent, _ = self.return_modes(game_state)

        # 1) must bank: A* to the nearest border cell, around the ghosts
        if my_state.is_pacman and urgent and carrying > 0:
            plan = self.astar(game_state, my_pos, self.border, ghosts)
            if plan:
                return plan[0]

        # 2) ghosts in sight: A* to the cheapest food / capsule instead of the
        #    greedy reflex, so the path itself avoids the ghosts
        if ghosts:
            food = self.get_food(game_state).as_list()
            goals = sorted(food, key=lambda f: self.get_maze_distance(my_pos, f))[:6]
            opponents_active = any(e.scared_timer == 0 for e in
                                   [game_state.get_agent_state(i)
                                    for i in self.get_opponents(game_state)
                                    if not game_state.get_agent_state(i).is_pacman])
            if opponents_active:
                goals += list(self.get_capsules(game_state))
            # with nothing left to fetch (or a hopeless path) fall back to home
            if my_state.is_pacman and (not goals or carrying > 0):
                goals = list(self.border)
            plan = self.astar(game_state, my_pos, goals, ghosts)
            if plan:
                return plan[0]

        return None

    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)

        # state and position (both before and after the action)
        cur_state = game_state.get_agent_state(self.index)
        cur_pos = cur_state.get_position()
        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()

        ## OPONENTES ###
        enemies = [successor.get_agent_state(i) for i in self.get_opponents(successor)]
        ghosts = [e for e in enemies if not e.is_pacman and e.get_position() is not None]

        # threat si no está (muy ausustado)
        threats = [g for g in ghosts if g.scared_timer <= 2]
        # prey si está asustado y suficientemente cerca
        prey = [g for g in ghosts if g.scared_timer > self.get_maze_distance(my_pos, g.get_position()) + 1]
        

        ##########
        ## DIED ##
        # no queremos que nos maten, si nos manda al inicio, mal.
        if my_pos == self.start and cur_pos != self.start:
            features['died'] = 1

        #####################
        ## CASHING IN FOOD ##
        food_list = self.get_food(successor).as_list()
        features['num_food'] = len(food_list)

        return_mode, urgent_return_mode, scared_timers = self.return_modes(game_state)

        if return_mode:
            features['distance_to_home'] = self.distance_to_home(my_pos)
        if urgent_return_mode:
            # esta mod probablemente debería de ser su propia feature
            features['distance_to_home'] = 10*self.distance_to_home(my_pos) 
        if len(food_list) > 0:
            features['distance_to_food'] = min(self.get_maze_distance(my_pos, f) for f in food_list)
        
        ##################
        ## EAT CAPSULES ##
        capsules_now = self.get_capsules(game_state)
        opponents_active = any(t == 0 for t in scared_timers)
        if capsules_now and opponents_active:
            capsules = self.get_capsules(successor)
            features['num_capsule'] = len(capsules)
            if capsules:
                features['distance_to_capsule'] = min(self.get_maze_distance(my_pos, c) for c in capsules)

        ##################
        ## AVOID GHOSTS ##
        if my_state.is_pacman and threats:
            d = min(self.get_maze_distance(my_pos, g.get_position()) for g in threats)
            if d <= 5:
                features['ghost_close'] = (6 - d)
        
        ################
        ## EAT GHOSTS ##
        if prey:
            features['num_ghosts'] = len(prey)
            features['distance_to_scared'] = min(self.get_maze_distance(my_pos, g.get_position()) for g in prey)
        
        ###################
        ## CHASE AT HOME ##
        if not my_state.is_pacman and cur_state.scared_timer == 0:
            invaders = [e for e in enemies if e.is_pacman and e.get_position() is not None]
            features['num_invaders'] = len(invaders)
            if invaders:
                features['invader_distance'] = min(
                    self.get_maze_distance(my_pos, a.get_position()) for a in invaders)
        
        #######################
        ## MALAS COSTUMBRES ##
        # mejor no parar o girar
        if action == Directions.STOP: features['stop'] = 1
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev: features['reverse'] = 1
        
        return features

    def get_weights(self, game_state, action):
        return {'num_food': -100, 'distance_to_food': -2,
                'num_capsule': -100, 'distance_to_capsule': -3,
                'num_ghosts': -300, 'distance_to_scared': -2,
                'num_invaders': -300, 'invader_distance': -3,
                'distance_to_home': -1,
                'ghost_close': -20, 'died': -1000,
                'stop': -50, 'reverse': -2}


class DefensiveReflexAgent(ReflexCaptureAgent):
    """
    Keeps our side Pacman-free.
    """

    ESTIMATE_MEMORY = 6         # turns we trust an unseen estimate...
    ESTIMATE_MEMORY_KNOWN = 12  # ...or this many while an enemy pacman is on our side
    PATROL_MAX_AGE = 12         # turns before picking a new patrol target
    SCARED_KEEP_AWAY = 4        # while scared, stay at least this far from invaders

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.prev_food = set()          # defended food at the previous turn
        self.prev_capsules = set()      # defended capsules at the previous turn
        self.invader_estimate = None    # estimated invader position
        self.invader_estimate_time = 0  # turns since the estimate was refreshed
        self.patrol_target = None
        self.patrol_age = 0
        self.middle = None              # cached "middle of our food" cell
        self.middle_key = None

    def register_initial_state(self, game_state):
        super().register_initial_state(game_state)
        self.prev_food = set(self.get_food_you_are_defending(game_state).as_list())
        self.prev_capsules = set(self.get_capsules_you_are_defending(game_state))
        self.invader_estimate = None
        self.invader_estimate_time = 0
        self.patrol_target = None
        self.patrol_age = 0
        self.middle = None
        self.middle_key = None

    ##### tracking (runs once per turn) #####

    def update_tracking(self, game_state):
        my_pos = game_state.get_agent_position(self.index)

        enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        # is_pacman is known even for enemies we cannot see
        n_invaders = sum(1 for e in enemies if e.is_pacman)
        visible = [e for e in enemies if e.is_pacman and e.get_position() is not None]

        # evidence from eaten food / capsules since the last turn
        food = set(self.get_food_you_are_defending(game_state).as_list())
        capsules = set(self.get_capsules_you_are_defending(game_state))
        eaten = (self.prev_food - food) | (self.prev_capsules - capsules)
        self.prev_food, self.prev_capsules = food, capsules

        if visible:
            closest = min(visible, key=lambda e: self.get_maze_distance(my_pos, e.get_position()))
            self.invader_estimate = closest.get_position()
            self.invader_estimate_time = 0
        elif n_invaders == 0:
            # nobody is on our side any more (left or died): any lead is stale
            self.invader_estimate = None
            self.invader_estimate_time = 0
        elif eaten:
            self.invader_estimate = min(eaten, key=lambda p: self.get_maze_distance(my_pos, p))
            self.invader_estimate_time = 0
        else:
            # an invader is around but unseen: age the estimate, drop it when
            # stale or when we are standing on it and found nobody
            self.invader_estimate_time += 1
            if (self.invader_estimate is not None and
                    (self.invader_estimate_time > self.ESTIMATE_MEMORY_KNOWN or
                     my_pos == self.invader_estimate)):
                self.invader_estimate = None
                self.invader_estimate_time = 0

        # idle: keep moving instead of parking
        if self.invader_estimate is None:
            self.patrol_age += 1
            if (self.patrol_target is None or my_pos == self.patrol_target or
                    self.patrol_age > self.PATROL_MAX_AGE):
                self.patrol_target = self.pick_patrol_target(food, my_pos)
                self.patrol_age = 0
        else:
            self.patrol_target = None

    def pick_patrol_target(self, food, my_pos):
        """
        Candidates: up to 3 boundary cells close to our food (at least 3 rows
        apart) plus the 6 pellets nearest the middle of the boundary.
        """
        if not food or not self.border:
            return None
        by_food = sorted(self.border,
                         key=lambda b: sum(self.get_maze_distance(b, f) for f in food))
        chosen = []
        for b in by_food:
            if all(abs(b[1] - c[1]) >= 3 for c in chosen):
                chosen.append(b)
            if len(chosen) == 3:
                break
        mid = self.border[len(self.border) // 2]
        pellets = sorted(food, key=lambda p: self.get_maze_distance(p, mid))[:6]
        candidates = [c for c in chosen + pellets if c != my_pos]
        return random.choice(candidates) if candidates else None

    def get_middle(self, game_state):
        """
        The cell of our half that minimises the total maze distance to the food
        we defend (the 'middle' of it). Cached until the food count changes.
        """
        food = self.get_food_you_are_defending(game_state).as_list()
        key = len(food)
        if self.middle is not None and self.middle_key == key:
            return self.middle
        if not food:
            self.middle = self.border[len(self.border) // 2] if self.border else self.start
        else:
            walls = game_state.get_walls()
            cells = [(x, y) for x in range(walls.width) for y in range(walls.height)
                     if not walls[x][y] and not self.is_enemy_side((x, y))]
            self.middle = min(cells, key=lambda c: sum(self.get_maze_distance(c, f) for f in food))
        self.middle_key = key
        return self.middle

    ##### action selection #####

    def choose_action(self, game_state):
        try:
            self.update_tracking(game_state)
            action = self.chase_estimate(game_state)
            if action is not None:
                return action
        except Exception:
            traceback.print_exc()
        return super().choose_action(game_state)

    def chase_estimate(self, game_state):
        """A* to the invader / eaten food without ever leaving our half."""
        my_state = game_state.get_agent_state(self.index)
        if (self.invader_estimate is None or my_state.is_pacman
                or my_state.scared_timer > 0):
            return None
        my_pos = game_state.get_agent_position(self.index)
        plan = self.astar(game_state, my_pos, [self.invader_estimate], [], stay_home=True)
        return plan[0] if plan else None

    ##### evaluation (read-only) #####

    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)

        cur_state = game_state.get_agent_state(self.index)
        cur_pos = cur_state.get_position()
        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()
        scared = cur_state.scared_timer > 0

        features['on_defense'] = 0 if my_state.is_pacman else 1
        # a scared ghost that is touched goes back to the start
        if my_pos == self.start and cur_pos != self.start:
            features['died'] = 1

        enemies = [successor.get_agent_state(i) for i in self.get_opponents(successor)]
        invaders = [a for a in enemies if a.is_pacman and a.get_position() is not None]
        d_visible = (min(self.get_maze_distance(my_pos, a.get_position()) for a in invaders)
                     if invaders else None)

        middle = None
        if scared:
            # cannot fight: keep away from invaders and wait near the middle
            if d_visible is not None:
                features['scared_near'] = max(0, self.SCARED_KEEP_AWAY - d_visible)
            middle = self.get_middle(game_state)
            features['scared_middle'] = self.get_maze_distance(my_pos, middle)
        else:
            features['num_invaders'] = len(invaders)
            if d_visible is not None:
                features['invader_distance'] = d_visible
            elif self.invader_estimate is not None:
                features['invader_distance'] = self.get_maze_distance(my_pos, self.invader_estimate)
            elif self.patrol_target is not None:
                features['patrol_distance'] = self.get_maze_distance(my_pos, self.patrol_target)

        # standing still is fine when we are scared and already at the middle
        if action == Directions.STOP and not (scared and cur_pos == middle):
            features['stop'] = 1
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev:
            features['reverse'] = 1

        return features

    def get_weights(self, game_state, action):
        return {'num_invaders': -1000, 'on_defense': 10000, 'invader_distance': -10,
                'scared_near': -100, 'scared_middle': -5,
                'patrol_distance': -3, 'died': -1000,
                'stop': -100, 'reverse': -2}
