"""Задача 2: LVP с шумом, задержками, потерями и мерцающим ребром."""
import asyncio
import json
import logging
import random
from collections import deque
from pathlib import Path

import spade
from spade.agent import Agent
from spade.behaviour import OneShotBehaviour
from spade.message import Message

PORT = 6222
DOMAIN = "localhost"

T = 500               # число итераций LVP
ALPHA_FACTOR = 0.2    # alpha = ALPHA_FACTOR / (max_deg + 1) <= 1/(max_deg+1)
NOISE = 1.0           # шум U[-1, 1]
P_LOSS = 0.15         # вероятность потери сообщения
P_DELAY = 0.25        # вероятность задержки
P_FLICKER = 0.5       # вероятность присутствия мерцающего ребра
TICK = 0.001          # длительность задержки в секундах
SEED = 42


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
    u, v = map(int, lines[3 + e].split()[1:])
    return n, values, edges, (u, v)


def bfs_depth(n, edges):
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)
    level = [-1] * n
    level[0] = 0
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for v in adj[u]:
            if level[v] < 0:
                level[v] = level[u] + 1
                queue.append(v)
    return max(level)


class Node(Agent):
    def __init__(self, i, value, adj, flicker, schedule, alpha, stats, info, rng):
        super().__init__(f"node{i}@{DOMAIN}", "secret", port=PORT)
        self.i = i
        self.x = value
        self.adj = adj[i]
        self.flicker = flicker
        self.schedule = schedule
        self.alpha = alpha
        self.stats = stats
        self.info = info
        self.rng = rng
        self.behaviour = LVP()

    async def setup(self):
        self.add_behaviour(self.behaviour)


class LVP(OneShotBehaviour):
    def __init__(self):
        super().__init__()
        self.closed = asyncio.Event()
        self.expected = []
        self.got = {}

    async def run(self):
        await self.closed.wait()

    def neighbors(self, t):
        a = self.agent
        result = list(a.adj)
        u, v = a.flicker
        if a.schedule[t]:
            if a.i == u:
                result.append(v)
            elif a.i == v:
                result.append(u)
        return result

    async def send_round(self, t):
        a = self.agent
        self.expected = self.neighbors(t)
        self.got = {}
        snapshot = a.x
        for j in self.expected:
            while True:
                a.stats["m"] += 1
                if a.rng.random() < P_LOSS:
                    continue  # потеря: повторяем передачу
                if a.rng.random() < P_DELAY:
                    await asyncio.sleep(a.rng.randint(1, 3) * TICK)
                msg = Message(to=f"node{j}@{DOMAIN}")
                value = snapshot + a.rng.uniform(-NOISE, NOISE)
                msg.body = json.dumps({"from": a.i, "x": value})
                await self.send(msg)
                break

    async def collect(self):
        while len(self.got) < len(self.expected):
            msg = await self.receive(timeout=10)
            data = json.loads(msg.body)
            self.got[data["from"]] = data["x"]

    async def update(self):
        a = self.agent
        diff_sum = 0.0
        for j in self.expected:
            diff_sum += self.got[j] - a.x
            a.stats["s"] += 2
        a.x = a.x + a.alpha * diff_sum
        a.stats["p"] += 1
        a.stats["s"] += 1

    def report(self):
        a = self.agent
        values = a.info["values"]
        diff = abs(values[0] - a.info["true_average"])
        print(f"\nСреднее (LVP): {values[0]}")
        print(f"Точное среднее: {a.info['true_average']}")
        print(f"Отклонение: {diff:.4f}")
        print("alpha =", round(a.alpha, 4))
        print("m =", a.stats["m"])
        print("M = 1")
        print("s =", a.stats["s"])
        print("p =", a.stats["p"])
        print("e =", a.info["e"])
        print("N =", a.info["N"])
        print("d =", a.info["d"])


async def main():
    n, values, edges, flicker = load_graph()
    adj = [[] for _ in range(n)]
    for u, v in edges:
        adj[u].append(v)
        adj[v].append(u)

    rnd = random.Random(SEED)
    schedule = [rnd.random() < P_FLICKER for _ in range(T)]
    flicker_nodes = set(flicker)
    max_deg = max(len(adj[i]) + (i in flicker_nodes) for i in range(n))
    alpha = ALPHA_FACTOR / (max_deg + 1)
    stats = {"m": 0, "s": 0, "p": 0}
    info = {
        "e": 3 * n + 2 * len(edges) + 2,
        "N": n,
        "d": bfs_depth(n, edges),
        "values": [0.0] * n,
        "true_average": sum(values) / n,
    }

    agents = [
        Node(i, values[i], adj, flicker, schedule, alpha, stats, info, random.Random(SEED + i + 1))
        for i in range(n)
    ]
    behaviours = [a.behaviour for a in agents]

    await spade.start_agents(agents, barrier=True)
    for t in range(T):
        await asyncio.gather(*(b.send_round(t) for b in behaviours))
        await asyncio.gather(*(b.collect() for b in behaviours))
        await asyncio.gather(*(b.update() for b in behaviours))

    info["values"] = [a.x for a in agents]
    behaviours[0].report()
    for b in behaviours:
        b.closed.set()
    await asyncio.gather(*(a.stop() for a in agents))


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("SPADE").setLevel(logging.WARNING)
    spade.run(
        main(),
        embedded_xmpp_server=True,
        xmpp_server_options={"client_port": PORT, "server_port": 6269},
    )
