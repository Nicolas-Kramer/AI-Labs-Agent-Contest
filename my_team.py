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
- indirect tracking by food
- standing close to the middle food considering the entry point
'''

import random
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
    #This is added in order to stop the offensive agent from stopping
    FORBID_STOP = False

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.border = []    # para tener registrada la frontera

    def register_initial_state(self, game_state):
        CaptureAgent.register_initial_state(self, game_state)
        self.start = game_state.get_agent_position(self.index)

        # registra nuestra mitad del campo
        width = game_state.data.layout.width
        height = game_state.data.layout.height
        x = (width // 2) - 1 if self.red else (width // 2)
        # no registres paredes como frontera
        self.border = [(x, y) for y in range(height) if not game_state.has_wall(x, y)]

    ##### helpers #####

    def distance_to_home(self, pos):
        """
        Calculats the shortest distance from position to home. (ignores ghosts)
        """
        if not self.border:
            return self.get_maze_distance(pos, self.start)
        return min(self.get_maze_distance(pos, b) for b in self.border)

    def a_star(self, game_state, start, goal):
        """Find a shortest route to goal using maze distance as the heuristic."""
        if start is None or goal is None:
            return None

        moves = (
            (Directions.NORTH, 0, 1),
            (Directions.SOUTH, 0, -1),
            (Directions.EAST, 1, 0),
            (Directions.WEST, -1, 0),
        )
        frontier = util.PriorityQueue()
        frontier.push([start, [], 0], self.get_maze_distance(start, goal))
        expanded = set()

        while not frontier.is_empty():
            # choose node from frontier: node added first
            node, path, cost = frontier.pop()
            # add n to expanded nodes
            if node in expanded:
                continue
            if node == goal:
                return path
            expanded.add(node)

            x, y = node
            for direction, dx, dy in moves:
                neighbor = (x + dx, y + dy)
                if game_state.has_wall(neighbor[0], neighbor[1]):
                    continue

                new_cost = cost + 1
                new_path = path + [direction]
                priority = new_cost + self.get_maze_distance(neighbor, goal)
                frontier.push([neighbor, new_path, new_cost], priority)

        return None

    def get_planned_action(self, game_state):
        return None

    def moves_left(self, game_state):
        """
        Calculates the number of moves that the agent has left in the game
        """
        timeleft = getattr(game_state.data, 'timeleft', 1200)
        # divided by 4 bc there are 4 agents total
        return timeleft // 4


    def choose_action(self, game_state):
        """
        Picks among the actions with the highest Q(s,a).
        """
        actions = game_state.get_legal_actions(self.index)
        #If there are other legal actions along with STOP, STOP is discarded. Otherwise it still is a legal action 
        if self.FORBID_STOP and len(actions) > 1:
            actions = [action for action in actions if action != Directions.STOP]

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

            planned_action = self.get_planned_action(game_state)
            if planned_action in best_actions:
                return planned_action
            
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
    #Stopping is of no use to an offensive agent, if it needs to avoid a defender it just needs to reverse
    FORBID_STOP = True

    # vamos a jugar un poco con esta variable para decidir cuando volver a casa
    CARRY_LIMIT = 6
    # cuando va dejar de acercarse a los fantasmas asustados
    SCARED_SAFE_MARGIN = 4  
    #this function implements the A* star
    def get_planned_action(self, game_state):
        current_state = game_state.get_agent_state(self.index)
        position = current_state.get_position()
        if position is None or position != nearest_point(position):
            return None

        enemies = [
            game_state.get_agent_state(index)
            for index in self.get_opponents(game_state)
        ]
        visible_threat = any(
            not enemy.is_pacman
            and enemy.get_position() is not None
            and enemy.scared_timer <= 2
            for enemy in enemies
        )

        distance_home = self.distance_to_home(position)
        should_return = (
            visible_threat
            or current_state.num_carrying >= self.CARRY_LIMIT
            or self.moves_left(game_state) <= distance_home + 3
        )

        if should_return and self.border:
            goal = min(
                self.border,
                key=lambda border_pos: self.get_maze_distance(position, border_pos)
            )
        else:
            capsules = self.get_capsules(game_state)
            opponents_active = any(enemy.scared_timer == 0 for enemy in enemies)
            if capsules and opponents_active:
                goals = capsules
            else:
                goals = self.get_food(game_state).as_list()

            if not goals:
                return None
            goal = min(
                goals,
                key=lambda target: self.get_maze_distance(position, target)
            )

        path = self.a_star(game_state, position, goal)
        return path[0] if path else None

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

        carrying = cur_state.num_carrying
        dist_home_now = self.distance_to_home(cur_pos)

        return_mode = False
        if carrying > 0:
            return_mode = True
        
        cur_enemies = [game_state.get_agent_state(i) for i in self.get_opponents(game_state)]
        cur_threat_visible = any((not e.is_pacman) and e.get_position() is not None and e.scared_timer <= 2 for e in cur_enemies)
        scared_timers = [e.scared_timer for e in cur_enemies]
        end_close =  self.moves_left(game_state) <= dist_home_now + 3
        
        # urgent return if end is close, threat or carrying a lot
        urgent_return_mode = False
        if end_close or cur_threat_visible or carrying >= self.CARRY_LIMIT:
            urgent_return_mode = True
        # scared ghosts nos permiten seguir a por comida
        if (not end_close and min(scared_timers) > dist_home_now + self.SCARED_SAFE_MARGIN):
            urgent_return_mode = False
            return_mode = False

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
                'stop': -500, 'reverse': -2} #NICOLAS: I'll try to increase the negative weigths of stop and reverse to further discourage the agent from doing those


class DefensiveReflexAgent(ReflexCaptureAgent):
    """
    A reflex agent that keeps its side Pacman-free.
    """
    # init in order to store some variables
    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        # store food grid and estimation
        self.prev_food = set() # grid
        self.invader_estimate = None # estimated position
        self.invader_estimate_time = 0 # estimated time

    def get_planned_action(self, game_state):
        my_state = game_state.get_agent_state(self.index)
        position = my_state.get_position()
        if (position is None or position != nearest_point(position)
                or my_state.is_pacman or my_state.scared_timer > 0):
            return None

        invaders = [
            game_state.get_agent_state(index)
            for index in self.get_opponents(game_state)
        ]
        invader_positions = [
            invader.get_position()
            for invader in invaders
            if invader.is_pacman and invader.get_position() is not None
        ]

        if invader_positions:
            goal = min(
                invader_positions,
                key=lambda target: self.get_maze_distance(position, target)
            )
        else:
            goal = self.invader_estimate

        if goal is None:
            return None

        path = self.a_star(game_state, position, goal)
        return path[0] if path else None
        
    def get_features(self, game_state, action):
        features = util.Counter()
        successor = self.get_successor(game_state, action)

        my_state = successor.get_agent_state(self.index)
        my_pos = my_state.get_position()
        # register if it is scared
        scared = game_state.get_agent_state(self.index).scared_timer > 0

        # Computes whether we're on defense (1) or offense (0)
        features['on_defense'] = 1
        if my_state.is_pacman: features['on_defense'] = 0

        ##############
        ## TRACKING ##
        # Computes distance to invaders we can see
        enemies = [successor.get_agent_state(i) for i in self.get_opponents(successor)]
        # (seen) invaders
        invaders = [a for a in enemies if a.is_pacman and a.get_position() is not None]

        updated_tracking = False
        ## VISIBLE TRACKING ##
        d = game_state.data.layout.width * game_state.data.layout.height
        for i in invaders:
            p = i.get_position()
            distance = self.get_maze_distance(my_pos, p)
            if self.get_maze_distance(my_pos, p) < d:
                d = distance
                self.invader_estimate = p
                updated_tracking = True


        ## INDIRECT TRACKING ##
        # indirectly track inveaders by food they eat
        food = set(self.get_food_you_are_defending(game_state).as_list())
        if not updated_tracking:
            eaten = self.prev_food - food   # which were eaten
            self.prev_food = food   # update the food grid
            d = game_state.data.layout.width * game_state.data.layout.height
            for p in eaten:
                distance = self.get_maze_distance(my_pos, p)
                if self.get_maze_distance(my_pos, p) < d:
                    d = distance
                    self.invader_estimate = p
                    updated_tracking = True

        # puntuación al comer fantasma
        features['num_invaders'] = len(invaders)

        if self.invader_estimate:
            d = self.get_maze_distance(my_pos, self.invader_estimate)
            if invaders:
                if scared:
                    # stay away from pacman if scared
                    features['scared_near'] = max(0, 3 - d)
                else:
                    # otherwise get close to invaders
                    features['invader_distance'] = d


        ## STAND IN THE MIDDLE OF FOOD ##
        # calculate squared sum of distances of all points of food from the previous registered invader_estimate
        if not updated_tracking and (self.invader_estimate_time < 6 or self.invader_estimate_time == None):
            sum_distances = 0
            for p in food:
                # otherwise calculate from the center of the board
                mid = (self.border[0][0], self.border[len(self.border)//2][1])
                mid_d = self.get_maze_distance(p, mid)**2
                sum_distances += self.get_maze_distance(p, my_pos)/mid_d
            features['food_covering'] = sum_distances / len(food)
            
            self.invader_estimate_time += 1
        else:
            self.invader_estimate_time = 0
            self.invader_estimate = None
        
        
        if action == Directions.STOP: features['stop'] = 1
        rev = Directions.REVERSE[game_state.get_agent_state(self.index).configuration.direction]
        if action == rev: features['reverse'] = 1

        return features

    def get_weights(self, game_state, action):
        return {'num_invaders': -1000, 'on_defense': 10000, 'invader_distance': -10,
                'scared_near': -100, 
                'food_covering': -2,
                'stop': -1, 'reverse': -1}