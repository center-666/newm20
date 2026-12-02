"""Static audit of inherited reward weights without importing Isaac Sim.

This reads the known default inheritance chain and its reward helper. It does
not instantiate an environment or replace the runtime env.yaml/contract.json.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

from bootstrap import DEFAULT_SOURCE
from spec import REWARD_WEIGHTS,manifest

M20_CONFIG = Path("source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/config/wheeled/deeprobotics_m20")


def reward_weights():
    sources = {
        "velocity":DEFAULT_SOURCE/"source/rl_training/rl_training/tasks/manager_based/locomotion/velocity/velocity_env_cfg.py",
        "rough":DEFAULT_SOURCE/M20_CONFIG/"rough_env_cfg.py",
        "flat":DEFAULT_SOURCE/M20_CONFIG/"flat_env_cfg.py",
        "old":DEFAULT_SOURCE/M20_CONFIG/"perceptive_moe_env_cfg.py",
        "new":Path(__file__).resolve().parent/"env_cfg.py",
    }
    parsed = {key:ast.parse(path.read_text(encoding="utf-8-sig")) for key,path in sources.items()}
    classes = {node.name:(source,node) for source,tree in parsed.items() for node in tree.body if isinstance(node,ast.ClassDef)}
    weights = {}
    functions = {}
    locations = {}

    def value(expr):
        if isinstance(expr,ast.Subscript) and isinstance(expr.value,ast.Name) and expr.value.id == "REWARD_WEIGHTS":
            return REWARD_WEIGHTS[ast.literal_eval(expr.slice)]
        return ast.literal_eval(expr)

    def apply(statements,source):
        for statement in statements:
            if isinstance(statement,ast.Assign):
                for target in statement.targets:
                    name = ast.unparse(target)
                    parts = name.split(".")
                    if len(parts) in (3,4) and parts[0] in ("self","cfg") and parts[1] == "rewards":
                        term = parts[2]
                        if len(parts) == 3:
                            if isinstance(statement.value,ast.Call) and ast.unparse(statement.value.func) in ("RewTerm","RewardTermCfg"):
                                kwargs = {item.arg:item.value for item in statement.value.keywords}
                                weights[term] = value(kwargs["weight"])
                                functions[term] = ast.unparse(kwargs["func"])
                                locations[term] = f"{sources[source].name}:{statement.lineno}"
                            elif isinstance(statement.value,ast.Constant) and statement.value.value is None:
                                weights.pop(term,None)
                        elif parts[-1] == "weight":
                            weights[term] = value(statement.value)
                            locations[term] = f"{sources[source].name}:{statement.lineno}"
                        elif parts[-1] == "func":
                            functions[term] = ast.unparse(statement.value)
            elif isinstance(statement,ast.Expr) and isinstance(statement.value,ast.Call):
                call = statement.value
                name = ast.unparse(call.func)
                if name == "_configure_stair_v2_rewards":
                    helper = next(node for node in parsed["old"].body if isinstance(node,ast.FunctionDef) and node.name == name)
                    apply(helper.body,"old")
                elif name == "self.disable_zero_weight_rewards":
                    for term in list(weights):
                        if weights[term] == 0:
                            weights.pop(term)
            elif isinstance(statement,ast.If):
                # The helper's optional zero-command term branches both set
                # the same weight. The final SinglePolicy class is never one
                # of the exact legacy-class pruning guards.
                if "self.__class__.__name__" not in ast.unparse(statement.test):
                    apply(statement.body,source)
                    apply(statement.orelse,source)
            elif isinstance(statement,ast.For):
                apply(statement.body,source)

    for name in ("RewardsCfg","DeeproboticsM20RewardsCfg"):
        source,node = classes[name]
        for statement in node.body:
            if not isinstance(statement,ast.Assign) or not isinstance(statement.value,ast.Call):
                continue
            if ast.unparse(statement.value.func) != "RewTerm":
                continue
            kwargs = {item.arg:item.value for item in statement.value.keywords}
            term = statement.targets[0].id
            weights[term] = value(kwargs["weight"])
            functions[term] = ast.unparse(kwargs["func"])
            locations[term] = f"{sources[source].name}:{statement.lineno}"
    chain = []
    current = "SinglePolicyTeacherEnvCfg"
    while current in classes:
        chain.append(current)
        node = classes[current][1]
        current = ast.unparse(node.bases[0]).split(".")[-1] if node.bases else ""
    for name in reversed(chain):
        source,node = classes[name]
        method = next((n for n in node.body if isinstance(n,ast.FunctionDef) and n.name == "__post_init__"),None)
        if method:
            apply(method.body,source)
    for name in ("hipy_joint_pos_penalty","joint_pos_penalty"):
        if name in weights:
            functions[name] = "rewards.platform_joint_position_cost"
    return {"method":"Static AST audit of the default source inheritance; runtime env.yaml remains authoritative.",
        "inheritance":list(reversed(chain)),
        "rewards":{name:{"weight":weight,"function":functions.get(name),"weight_source":locations.get(name)}
                   for name,weight in sorted(weights.items()) if weight != 0}}


def snapshot():
    from kinematics import model_geometry
    return {"contract":manifest(),"kinematics":model_geometry(),"reward_audit":reward_weights()}


if __name__ == "__main__":
    path = Path(__file__).resolve().parent/"训练配置快照.json"
    path.write_text(json.dumps(snapshot(),ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(f"Wrote {path}")
    audit = reward_weights()
    report = Path(__file__).resolve().parent/"训练设置详细报告.md"
    if report.is_file():
        table = "| 奖励项 | 外层权重 | 当前函数 |\n|---|---:|---|\n"
        for name,term in audit["rewards"].items():
            table += f"| `{name}` | {term['weight']:g} | `{term['function']}` |\n"
        report.write_text(re.sub(r"<!-- REWARD_TABLE -->[\s\S]*?<!-- /REWARD_TABLE -->",
            lambda _:"<!-- REWARD_TABLE -->\n\n"+table+"\n<!-- /REWARD_TABLE -->",
            report.read_text(encoding="utf-8")),encoding="utf-8")
    print(f"Audited {len(audit['rewards'])} active default reward terms.")
