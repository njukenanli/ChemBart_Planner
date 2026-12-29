import os, sys, json
import traceback
from queue import Queue
sys.path.append(os.path.dirname(os.path.abspath(__file__))+"/functions/ChemBart")
from CB_Planner.functions.mcts_base import MCTS_BASE
from CB_Planner.functions.nn import PV, TY
from CB_Planner.functions.utils import utils
import torch.multiprocessing
torch.multiprocessing.set_start_method('spawn', force = True)
from torch.multiprocessing import Pool, Manager
import torch
from copy import deepcopy

class MY_MCTS(MCTS_BASE):
    # I suggest using dict and set for find operation because in python dict and set are based on Hash table so find operation takes O(1)
    def __init__(self, pv, params, basic_mol_path):
        with open(basic_mol_path) as f:
            self.end_set = set(json.load(f)) # this is buyable molecule set from Emolecules with chirality
        self.pv = pv
        params = params.copy()
        self.solve_input_basic_mols = params.pop("solve_input_basic_mols", False)
        self.input_to_solve = None
        super().__init__(gen_choice = self.gen_choice, is_end = self.is_end, gen_value = self.gen_value, **params)
        return

    def play(self, root, *args, **kwargs):
        if not self.solve_input_basic_mols:
            return super().play(root, *args, **kwargs)

        # Limit the exclusion to this search, even if this instance is reused.
        was_listed = root in self.end_set
        self.input_to_solve = root
        self.end_set.discard(root)
        try:
            return super().play(root, *args, **kwargs)
        finally:
            if was_listed:
                self.end_set.add(root)
            self.input_to_solve = None

    def gen_choice(self, status, ancestors=frozenset()):
        return self.pv.GenChildnodePolicy(status, ancestors)
    def gen_value(self, status):
        return self.pv.Value(status)
    def is_end(self, status):
        # The small-molecule shortcut is independent of the building-block set.
        if status == self.input_to_solve:
            return False
        return utils.general_basic_mol(status) or (status in self.end_set)

class CB_Planner():
    def __init__(self, config):
        self.config = config
    def paraller_unit(self, pv, target, idx, alternatives, train_data_lock = None):
        root = utils.canonize(target)
        if root is None: return {"answers_"+str(idx)+"_"+target+"_route_0": [{"success" : -1 , "probability" : 0}, {target: "wrong smiles!"}, {target: "wrong smiles!"}]}
        paths = self.config["paths"]
        mcts = MY_MCTS(pv = pv, params = self.config["mcts"], basic_mol_path = paths["basic_mol"])
        return mcts.play(root, idx, file_path = paths["save_path"], alternatives = alternatives, train = self.config["getdata"]["train"], max_train_data_num = self.config["getdata"]["max_train_data_num"], train_data_lock = train_data_lock)
    def plan(self, tasklist):
        paths = self.config["paths"]
        nn_config = self.config["nn"]
        pv = PV(
            chembart_path = paths["chembart_path"],
            rl_path = paths["rl_path"],
            gen_dev = nn_config["gen_dev"],
            pro_dev = nn_config["pro_dev"],
            agt_dev = nn_config["agt_dev"],
            rl_dev = nn_config["rl_dev"],
            topk = nn_config["topk"],
            topp = nn_config["topp"],
            sampling_method = nn_config["sampling_method"],
            num_samples = nn_config["num_samples"],
        )
        ty = TY(ty_path = paths["ty_path"], dev = nn_config["temp_yield_dev"])
        results = [None] * len(tasklist)

        def finish_target(i, target_routes):
            ty.AddTemperatureYield(target_routes)
            self.save_to_file(target_routes)
            results[i] = target_routes

        if len(tasklist) == 1 or (not self.config["parallel"]["process_parallel"]):
            for i, (target, alternatives) in enumerate(tasklist):
                try:
                    finish_target(i, self.paraller_unit(pv, target, i, alternatives))
                except Exception:
                    print(f"Error planning target {i} ({target}), skipping", file=sys.stderr)
                    traceback.print_exc()
        else:
            with Manager() as manager:
                locklist = [manager.Semaphore(self.config["parallel"][key]) for key in (
                    "semaphore_retro_model", "semaphore_reagt_model",
                    "semaphore_prod_model", "semaphore_rl_model",
                )]
                train_data_lock = manager.Lock() if self.config["getdata"]["train"] else None
                pv.share_memory(*locklist)
                with Pool(self.config["parallel"]["pool_size"]) as pool:
                    res = []
                    completed = Queue()
                    for i, (target, alternatives) in enumerate(tasklist):
                        def notify(_, idx=i):
                            completed.put(idx)
                        res.append(pool.apply_async(
                            self.paraller_unit, (pv, target, i, alternatives, train_data_lock),
                            callback=notify, error_callback=notify,
                        ))
                    pool.close()
                    for _ in res:
                        i = completed.get()
                        try:
                            finish_target(i, res[i].get())
                        except Exception:
                            print(f"Error planning target {i} ({tasklist[i][0]}), skipping", file=sys.stderr)
                            traceback.print_exc()
                    pool.join()
        # Preserve task order in the return value even when workers finish out of order.
        routes = dict()
        for target_routes in results:
            if target_routes is not None:
                routes.update(target_routes)
        return routes
    def save_to_file(self, routes):
        save_path = self.config["paths"]["save_path"]
        os.makedirs(save_path, exist_ok=True)
        for route_name in routes:
            with open(os.path.join(save_path, route_name.replace("/", "")), mode = "w+") as f:
                print(route_name, file = f)
                json.dump(routes[route_name][0], f, indent = True)
                print("\nsynthesis route:", file = f)
                json.dump(routes[route_name][1], f, indent = True)
                print("\nreaction information per step:", file = f)
                json.dump(routes[route_name][2], f, indent = True)
        return
