"""功能拓扑参数空间定义。"""
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class TopoParams:
    n_coord: int
    branching: int
    depth: int
    backup: bool
    p_backup: float
    term_conc: int
    n_term: Optional[int]

    # None 表示使用原来的 branching * depth 自动计算模式
    # 非 None 表示每个协调节点固定分配的中继节点数
    n_relay_per_coord: Optional[int] = None

    # 可选：指定每个末端节点的中继入度；None表示沿用term_conc均匀分配
    terminal_degree_sequence: Optional[tuple] = None

    def resolved_n_term(self) -> int:
        if self.n_term is not None:
            return self.n_term
        return self.n_coord * self.branching

    def resolved_n_relay(self) -> int:
        if self.n_relay_per_coord is not None:
            return self.n_coord * self.n_relay_per_coord
        return self.n_coord * self.branching * self.depth

    def n_nodes(self) -> int:
        return (
            self.n_coord
            + self.resolved_n_relay()
            + self.resolved_n_term()
        )


def param_grid(cfg: dict):
    """按配置产出全部参数组合。"""
    from itertools import product

    for nc, b, d, bk, k in product(
        cfg["n_coord"],
        cfg["branching"],
        cfg["depth"],
        cfg["backup"],
        cfg["term_conc"],
    ):
        yield TopoParams(
            n_coord=int(nc),
            branching=int(b),
            depth=int(d),
            backup=bool(bk),
            p_backup=float(cfg["p_backup"]),
            term_conc=int(k),
            n_term=cfg.get("n_term", None),
            n_relay_per_coord=cfg.get("n_relay_per_coord", None),
            terminal_degree_sequence=(
                tuple(int(x) for x in cfg["terminal_degree_sequence"])
                if cfg.get("terminal_degree_sequence") is not None
                else None
            ),
        )
