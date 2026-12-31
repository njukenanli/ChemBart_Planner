import json


def load_tasks(task_file):
    with open(task_file, encoding="utf-8") as f:
        tasks = json.load(f)

    if not isinstance(tasks, list) or not tasks:
        raise ValueError(f"{task_file} must contain a non-empty JSON array of tasks")
    for index, task in enumerate(tasks, start=1):
        if not isinstance(task, list) or len(task) != 2:
            raise ValueError(f"Task {index} in {task_file} must be [SMILES, route_count]")
        smiles, route_count = task
        if not isinstance(smiles, str) or not smiles.strip():
            raise ValueError(f"Task {index} in {task_file} needs a non-empty SMILES string")
        if type(route_count) is not int or route_count < 1:
            raise ValueError(f"Task {index} in {task_file} needs a positive integer route count")
    return tasks


if __name__ == '__main__':
    from config import config

    tasklist = load_tasks(config["paths"]["task_file"])

    from CB_Planner.board import CB_Planner
    planner = CB_Planner(config)
    all_generated_routes = planner.plan(tasklist)
    # If you want to further process the generated routes,
    # add your new processing codes here...
