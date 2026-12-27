"""Задача 1: среднее значение, convergecast по BFS-дереву (не LVP)."""
import asyncio
import json
import logging
from collections import deque
from pathlib import Path

import spade
from spade.agent import Agent
from spade.behaviour import OneShotBehaviour
from spade.message import Message

PORT = 6222
DOMAIN = "localhost"


def load_graph():
    lines = [
        line.strip()
        for line in Path(__file__).with_name("graph.txt").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    n = int(lines[0])
    values = [float(v) for v in lines[1].split()]
    e = int(lines[2])
    edges = [tuple(map(int, lines[3 + i].split())) for i in range(e)]
    return n, values, edges


def bfs_tree(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    parent = [-1] * n
    children = [[] for _ in range(n)]
    level = [-1] * n
    level[0] = 0
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if level[v] < 0:
                level[v] = level[u] + 1
                parent[v] = u
                children[u].append(v)
                queue.append(v)
    return parent, children, max(level)


class Node(Agent):
    def __init__(self, i, value, parent, children, stats, done):
        super().__init__(f"node{i}@{DOMAIN}", "secret", port=PORT)
        self.i = i
        self.total = value
        self.count = 1
        self.parent = None if parent[i] < 0 else f"node{parent[i]}@{DOMAIN}"
        self.children_left = len(children[i])
        self.stats = stats
        self.done = done

    async def setup(self):
        self.add_behaviour(Collect())


class Collect(OneShotBehaviour):
    async def run(self):
        a = self.agent
        for _ in range(a.children_left):
            msg = await self.receive(timeout=30)
            data = json.loads(msg.body)
            a.total += data["sum"]
            a.stats["s"] += 1
            a.count += data["count"]
            a.stats["s"] += 1

        if a.parent is None:
            average = a.total / a.count
            a.stats["p"] += 1
            print(f"\nСреднее: {average}")
            print("m =", a.stats["m"])
            print("M = 1")
            print("s =", a.stats["s"])
            print("p =", a.stats["p"])
            print("e =", 5 * a.stats["N"] - 1)
            print("N =", a.stats["N"])
            print("d =", a.stats["d"])
            a.done.set()
        else:
            msg = Message(to=a.parent)
            msg.body = json.dumps({"sum": a.total, "count": a.count})
            await self.send(msg)
            a.stats["m"] += 1


async def main():
    n, values, edges = load_graph()
    parent, children, depth = bfs_tree(n, edges)
    stats = {"m": 0, "s": 0, "p": 0, "N": n, "d": depth}
    done = asyncio.Event()
    agents = [Node(i, values[i], parent, children, stats, done) for i in range(n)]

    await spade.start_agents(agents, barrier=True)
    await done.wait()
    await asyncio.gather(*(a.stop() for a in agents))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("SPADE").setLevel(logging.WARNING)
    spade.run(
        main(),
        embedded_xmpp_server=True,
        xmpp_server_options={"client_port": PORT, "server_port": 6269},
    )
