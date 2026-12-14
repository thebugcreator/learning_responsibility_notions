import polars as pl
import numpy as np
from itertools import product, combinations
from typing import Dict, List, Tuple, Iterable, Optional
from dataclasses import dataclass
import os, argparse, random
from tqdm import tqdm

from utilities import check_path, set_random_seeds

Literal = Tuple[str, bool]
Clause  = List[Literal]
State   = Dict[str, int]

VAR_NAMES   = [f"p{i}" for i in range(1, 100)]

# ======= Helper functions ===========


# ======= Real code ==================
@dataclass(frozen=True)
class TendingGame:
    variables: List[str]
    controllers: Dict[int, List[str]]
    clauses: List[Clause]
    desired_goal: int   = 1

    def evaluate(self, state: State) -> int:
        for clause in self.clauses:
            clause_true = False
            for var, positive in clause:
                val     = state[var]
                lit_true= (val == 1) if positive else (val == 0)
                if lit_true:
                    clause_true = True
                    break
            if not clause_true:
                return 0
        return 1

    def agent_order(self) -> List[int]:
        return sorted(self.controllers.keys())

    def all_states(self) -> Iterable[State]:
        # Get all the states
        for bits in product([0, 1], repeat=len(self.variables)):
            yield dict(zip(self.variables, bits))

    def local_actions(self, agent: int) -> List[State]:
        # Get action by agent
        vars_i = self.controllers[agent]
        return [dict(zip(vars_i, bits)) for bits in product([0, 1], repeat=len(vars_i))]

    def overwrite(self, state: State, partial: State) -> State:
        out = dict(state)
        out.update(partial)
        return out

    def agent_action_in_state(self, state: State, agent: int) -> State:
        return {v: state[v] for v in self.controllers[agent]}

    def other_agents_profiles(self, agent: int) -> Iterable[State]:
        other_vars  = [
            v
            for a in self.agent_order()
            if a != agent
            for v in self.controllers[a]
        ]
        for bits in product([0, 1], repeat=len(other_vars)):
            yield dict(zip(other_vars, bits))

    def encode_goal_clause_matrix(self, max_clauses: int) -> List[List[int]]:
        # Pad clauses so all games have the same matrix shape for the NN input
        rows    = []
        for clause in self.clauses:
            pos = [0] * len(self.variables)
            neg = [0] * len(self.variables)
            for var, positive in clause:
                idx = self.variables.index(var)
                if positive:
                    pos[idx] = 1
                else:
                    neg[idx] = 1
            rows.append(pos + neg)
        # Pad remaining clauses with zeros
        while len(rows) < max_clauses:
            rows.append([0] * (2 * len(self.variables)))
        return rows

    def encode_sigma(self, state: State) -> List[int]:
        return [state[v] for v in self.variables]

    def encode_pi(self) -> List[int]:
        agents  = self.agent_order()
        rows    = []
        for agent in agents:
            row = [0] * len(self.variables)
            for v in self.controllers[agent]:
                row[self.variables.index(v)] = 1
            rows.extend(row)
        return rows

    def encode_agent(self, agent: int) -> List[int]:
        agents  = self.agent_order()
        return [1 if a == agent else 0 for a in agents]


def get_literals(n=3) -> List[Literal]:
    # positive and negative literals for each variable
    return [(v, True) for v in VAR_NAMES][:n] + [(v, False) for v in VAR_NAMES][:n]

def generate_clauses(
    n_literals: int = 3,
    allow_tautologies: bool = False
) -> List[Clause]:
    """
    Generate (n_literals**3)-1 clauses (because the empty clause is excluded as it isn't possible to evaluate)
    """
    lits = get_literals(n_literals)
    clauses: List[Clause] = []
    for k in range(1, n_literals + 1):
        for combo in combinations(lits, k):
            clause  = list(combo)
            # Remove tautologies such as (p1 ∨ ¬p1 ∨ p2) if desired
            if not allow_tautologies:
                vars_positive = {v for (v, pos) in clause if pos}
                vars_negative = {v for (v, pos) in clause if not pos}
                if vars_positive & vars_negative:
                    continue

            # Remove duplicate literals inside a clause
            if len({(v, pos) for (v, pos) in clause}) != len(clause):
                continue

            clauses.append(clause)
    return clauses

def get_canonical_cnf(n_players: int, truth_table: Tuple[int, ...]) -> List[Clause]:
    """
    Converts a truth table (tuple of 1s and 0s) into a Canonical CNF.
    Canonical CNF creates one clause for every '0' in the truth table.
    """
    var_names   = [f"p{i}" for i in range(1, n_players + 1)]
    states      = list(product([0, 1], repeat=n_players))
    
    # If the function is a tautology (always evaluates to 1)
    if all(truth_table):
        # We can encode Tautology as a single clause: (p1 V NOT p1)
        return [[(var_names[0], True), (var_names[0], False)]]
        
    clauses = []
    for state_idx, val in enumerate(truth_table):
        if val == 0:
            state   = states[state_idx]
            clause  = []
            for i, v_name in enumerate(var_names):
                # If variable is 1 in this False-state, we need (NOT v_name) in the clause
                # If variable is 0 in this False-state, we need (v_name) in the clause
                is_positive = (state[i] == 0)
                clause.append((v_name, is_positive))
            clauses.append(clause)
    return clauses

def generate_random_cnf_game(n_players: int, max_clauses: int = 5, seed: int = 14) -> TendingGame:
    """Samples a single random CNF game from the distribution of possible games."""
    var_names   = [f"p{i}" for i in range(1, n_players + 1)]
    controllers = {i: [f"p{i}"] for i in range(1, n_players + 1)}
    
    num_clauses = random.randint(1, max_clauses)
    clauses     = []
    
    for _ in range(num_clauses):
        # Random clause length between 1 and n_players
        clause_len  = random.randint(1, n_players)
        
        # Pick random variables for this clause
        chosen_vars = random.sample(var_names, clause_len)
        
        # Randomly assign positive (True) or negative (False) literals
        clause  = [(v, random.choice([True, False])) for v in chosen_vars]
        clauses.append(clause)
        
    return TendingGame(var_names, controllers, clauses, desired_goal=1)

def generate_random_canonical_game(n_players: int) -> TendingGame:
    """
    Samples a game uniformly from the true distribution of all possible boolean functions.
    This exactly matches the data distribution of your exhaustive method, but uses i.i.d. sampling.
    """
    var_names   = [f"p{i}" for i in range(1, n_players + 1)]
    controllers = {i: [f"p{i}"] for i in range(1, n_players + 1)}
    
    num_states  = 2 ** n_players
    
    # Generate a purely random truth table
    # We enforce that the game isn't "always false" or "always true" to ensure
    # there is actually some meaningful logic to learn.
    while True:
        truth_table = tuple(random.choice([0, 1]) for _ in range(num_states))
        if sum(truth_table) > 0 and sum(truth_table) < num_states:
            break
            
    # Convert to CNF using your existing function
    clauses = get_canonical_cnf(n_players, truth_table)
    
    return TendingGame(var_names, controllers, clauses, desired_goal=1)

# --- Generate the dataset ------
def generate_pac_dataset(n_players: int, num_samples: int, use_policy:bool=True, flatten:bool=True) -> pl.DataFrame:
    """
    Generates exactly `num_samples` i.i.d instances.
    Matches the PAC framework: m samples drawn from distribution D.
    """
    dataset = []
    
    # Maximum clauses used for padding the G_flat embedding
    MAX_CLAUSES = 2**n_players
    
    query_encoders  = {"a": [1, 0, 0], "w": [0, 1, 0], "s": [0, 0, 1]}
    query_keys  = list(query_encoders.keys())
    
    for _ in range(num_samples):
        # 1. Sample a random game
        game    = generate_random_cnf_game(n_players, max_clauses=MAX_CLAUSES)
        
        # 2. Sample a random state (strategy profile)
        random_bits = [random.choice([0, 1]) for _ in range(n_players)]
        state   = {f"p{i+1}": bit for i, bit in enumerate(random_bits)}
        
        # 3. Sample a random agent
        agent   = random.randint(1, n_players)
        
        # 4. Sample a random query type (active, weak-passive, strong-passive)
        q_type  = random.choice(query_keys)
        q_onehot= query_encoders[q_type]
        
        # --- Compute labels and embeddings ---
        # (Assuming your active_responsible, etc. functions are defined)
        if q_type == "a":
            label   = int(active_responsible(game, state, agent))
        elif q_type == "w":
            label   = int(weak_passive_responsible(game, state, agent))
        else:
            label   = int(strong_passive_responsible(game, state, agent))
            
        G_matrix    = game.encode_goal_clause_matrix(max_clauses=MAX_CLAUSES)
        if flatten:
            G_flat  = [item for row in G_matrix for item in row]  # Flatten matrix
        else:
            G_flat  = encode_game_truth_table(game) # Just take the truth table
        # G_flat = [item for row in G_matrix for item in row]
        sigma   = game.encode_sigma(state)
        P_i     = game.encode_pi()
        a_i     = game.encode_agent(agent)
        
        if use_policy:
            base_embedding = G_flat + sigma + P_i + a_i
        else:
            base_embedding = G_flat + sigma + a_i
        features = base_embedding + q_onehot
        
        row = {"agent": agent, "qtype": q_type,}
        # row = {}
        for f_idx, f_val in enumerate(features):
            row[f"f_{f_idx}"] = f_val
        row["label"]    = label
        dataset.append(row)
        
    return pl.DataFrame(dataset)

def generate_balanced_pac_dataset(n_players: int, 
                                  num_samples_per_class: int, 
                                  query_keys: list = ["a", "w", "s"],
                                  flatten:bool=True,
                                  use_policy:bool=False,
                                  ):
    dataset = []
    # Track labels we have for each query type
    counts = {
        "a": {0: 0, 1: 0},
        "w": {0: 0, 1: 0},
        "s": {0: 0, 1: 0}
    }
    MAX_CLAUSES = 2**n_players
    
    
    query_encoders  = {"a": [1, 0, 0], "w": [0, 1, 0], "s": [0, 0, 1]}
    # n_q query types * 2 classes * num_samples_per_class total rows
    target_total    = len(query_keys) * 2 * num_samples_per_class
    
    # safety shutdown
    MAX_ATTEMPTS= target_total * 1000
    attempts    = 0
    # Just a reminder
    pbar        = tqdm(total=target_total, desc="Generating balanced dataset")
    
    while len(dataset) < target_total:
        attempts    += 1
        # Generate random scenario
        game    = generate_random_cnf_game(n_players, max_clauses=2**n_players)
        state   = {f"p{i+1}": random.choice([0, 1]) for i in range(n_players)}
        agent   = random.randint(1, n_players)
        q_type  = random.choice(query_keys)
        
        # Calculate label
        if q_type == "a":
            label   = int(active_responsible_forcing(game, state, agent))
        elif q_type == "w":
            label   = int(weak_passive_responsible(game, state, agent))
        else:
            label   = int(strong_passive_responsible(game, state, agent))
            
        # Check if we still need this specific (q_type, label) combination
        if counts[q_type][label] < num_samples_per_class:
            # We need it! Encode and save it.
            counts[q_type][label] += 1
            q_onehot    = query_encoders[q_type]
            G_matrix    = game.encode_goal_clause_matrix(max_clauses=MAX_CLAUSES)
            if flatten:
                G_flat  = [item for row in G_matrix for item in row]  # Flatten matrix
            else:
                G_flat  = encode_game_truth_table(game) # Just take the truth table
            sigma       = game.encode_sigma(state)
            P_i = game.encode_pi()
            a_i = game.encode_agent(agent)
            if use_policy:
                base_embedding = G_flat + sigma + P_i + a_i
            else:
                base_embedding = G_flat + sigma + a_i
            features    = base_embedding + q_onehot
            row = {"agent": agent, "qtype": q_type}
            for f_idx, f_val in enumerate(features):
                row[f"f_{f_idx}"] = f_val
            row["label"]    = label
            dataset.append(row)
            pbar.update(1)
        if attempts > MAX_ATTEMPTS:
            print("Breaking away from the huge loop")
            break
    pbar.close()
    return pl.DataFrame(dataset)

def generate_balanced_canonical_dataset(n_players: int, 
                                  num_samples_per_class: int, 
                                  query_keys: list = ["a", "w", "s"],
                                  flatten:bool=True,
                                  use_policy:bool=False,
                                  ):
    dataset = []
    # Track labels we have for each query type
    counts = {
        "a": {0: 0, 1: 0},
        "w": {0: 0, 1: 0},
        "s": {0: 0, 1: 0}
    }
    MAX_CLAUSES = 2**n_players
    
    
    query_encoders = {"a": [1, 0, 0], "w": [0, 1, 0], "s": [0, 0, 1]}
    # n_q query types * 2 classes * num_samples_per_class total rows
    target_total = len(query_keys) * 2 * num_samples_per_class
    
    # safety shutdown to prevent perpertual loops
    MAX_ATTEMPTS= target_total * 1000
    attempts = 0
    # Just a reminder
    pbar = tqdm(total=target_total, desc="Generating balanced dataset")
    
    while len(dataset) < target_total:
        attempts    += 1
        # Generate random scenario
        game    = generate_random_canonical_game(n_players)
        state   = {f"p{i+1}": random.choice([0, 1]) for i in range(n_players)}
        agent   = random.randint(1, n_players)
        q_type  = random.choice(query_keys)
        
        # Calculate label
        if q_type == "a":
            label   = int(active_responsible(game, state, agent))
        elif q_type == "w":
            label   = int(weak_passive_responsible(game, state, agent))
        else:
            label   = int(strong_passive_responsible(game, state, agent))
            
        # Check if we still need this specific (q_type, label) combination
        if counts[q_type][label] < num_samples_per_class:
            # We need it! Encode and save it.
            counts[q_type][label] += 1
            q_onehot    = query_encoders[q_type]
            G_matrix    = game.encode_goal_clause_matrix(max_clauses=MAX_CLAUSES)
            if flatten:
                G_flat  = [item for row in G_matrix for item in row]  # Flatten matrix
            else:
                G_flat  = encode_game_truth_table(game) # Just take the truth table
            sigma   = game.encode_sigma(state)
            P_i = game.encode_pi()
            a_i = game.encode_agent(agent)
            if use_policy:
                base_embedding = G_flat + sigma + P_i + a_i
            else:
                base_embedding = G_flat + sigma + a_i
            features = base_embedding + q_onehot
            row = {"agent": agent, "qtype": q_type}
            for f_idx, f_val in enumerate(features):
                row[f"f_{f_idx}"] = f_val
            row["label"]    = label
            dataset.append(row)
            pbar.update(1)
        if attempts > MAX_ATTEMPTS:
            print("Breaking away from the huge loop")
            break
    pbar.close()
    return pl.DataFrame(dataset)
# ---------- Model checking algorithms ----------
def forces_goal(game: TendingGame, agent: int, action: State) -> bool:
    # action: local assignment for this agent
    for others in game.other_agents_profiles(agent):
        state = game.overwrite(others, action)
        if game.evaluate(state) != game.desired_goal:
            return False
    return True

def weak_for_not_goal(game: TendingGame, agent: int, action: State) -> bool:
    # there exists some others-profile where this action leads to ¬goal
    for others in game.other_agents_profiles(agent):
        state = game.overwrite(others, action)
        if game.evaluate(state) != game.desired_goal:
            return True
    return False

def active_responsible_forcing(game: TendingGame, state: State, agent: int) -> bool:
    current_action = game.agent_action_in_state(state, agent)

    # (i) current action forces the goal (winning for goal under E = “all others’ moves allowed”)
    if not forces_goal(game, agent, current_action):
        return False

    # (ii) there exists some alternative action that is weak for ¬goal
    for alt in game.local_actions(agent):
        if alt == current_action:
            continue
        if weak_for_not_goal(game, agent, alt):
            return True

    return False


def active_responsible(game: TendingGame, state: State, agent: int) -> bool:
    current = game.evaluate(state)
    if current != game.desired_goal:
        # The goal isn't achieved, no responsibility from this dude
        return False
    current_action = game.agent_action_in_state(state, agent)
    for alt in game.local_actions(agent):
        if alt == current_action:
            continue
        # Same others' actions, agent switches to alt
        new_state = game.overwrite(state, alt)
        if game.evaluate(new_state) != game.desired_goal:
            return True
    return False


def weak_passive_responsible(game: TendingGame, state: State, agent: int) -> bool:
    current = game.evaluate(state)
    if current == game.desired_goal:
        return False
    current_action = game.agent_action_in_state(state, agent)
    for alt in game.local_actions(agent):
        if alt == current_action:
            continue
        if game.evaluate(game.overwrite(state, alt)) == game.desired_goal:
            return True
    return False


def weakly_dominates_for_goal(
    game: TendingGame,
    agent: int,
    better_action: State,
    worse_action: State,
) -> bool:
    strict_somewhere = False
    for others in game.other_agents_profiles(agent):
        s_better = game.overwrite(others, better_action)
        s_worse = game.overwrite(others, worse_action)
        outcome_better = int(game.evaluate(s_better) == game.desired_goal)
        outcome_worse = int(game.evaluate(s_worse) == game.desired_goal)
        if outcome_better < outcome_worse:
            return False
        if outcome_better > outcome_worse:
            strict_somewhere = True
    return strict_somewhere


def strong_passive_responsible(game: TendingGame, state: State, agent: int) -> bool:
    if not weak_passive_responsible(game, state, agent):
        return False
    current_action = game.agent_action_in_state(state, agent)
    for alt in game.local_actions(agent):
        if alt == current_action:
            continue
        if (
            game.evaluate(game.overwrite(state, alt)) == game.desired_goal
            and weakly_dominates_for_goal(game, agent, alt, current_action)
        ):
            return True
    return False

def encode_game_truth_table(game: TendingGame) -> List[int]:
    """Returns the exact outcome (0 or 1) for all possible states."""
    return [game.evaluate(state) for state in game.all_states()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("n_players", type=int, default=3, help="Number of players")
    parser.add_argument("n_samples", type=int, default=3000)
    parser.add_argument("--policy", type=bool, default=False, help="Do with repetitive game policy")
    parser.add_argument("--flatten", type=bool, default=True, help="Flatten matrix into vector")
    parser.add_argument("--export_path", type=str, default="datasets/pac/", help="Export path")
    args = parser.parse_args()
    arg_n_players   = args.n_players
    arg_n_samples   = args.n_samples
    arg_policy      = args.policy
    arg_flatten     = args.flatten
    arg_export_path = args.export_path
    # Randomisation seed
    set_random_seeds(14)
    
    export_path = check_path(arg_export_path)
    df          = generate_pac_dataset(n_players=arg_n_players, num_samples=arg_n_samples)
    df          = generate_balanced_pac_dataset(n_players=arg_n_players, 
                                                num_samples_per_class=arg_n_samples, 
                                                query_keys=["s"])
    if arg_export_path:
        df.write_csv(f"{export_path}cnf{arg_n_players}_{arg_n_samples}.csv")
    print(f"Dataset generated")