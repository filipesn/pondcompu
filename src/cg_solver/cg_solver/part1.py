"""Parte 1: navegação com mapa.

Pede o mapa completo ao jogo (/get_map), calcula a rota mais curta com
NetworkX e manda o robô percorrê-la via /move_command.
"""
import time

import networkx as nx
import rclpy
from rclpy.node import Node

from cg_interfaces.srv import GetMap, MoveCmd

# Deslocamento (linha, coluna) -> comando aceito pelo /move_command
DIRECTIONS = {(-1, 0): 'up', (1, 0): 'down', (0, -1): 'left', (0, 1): 'right'}

STEP_DELAY = 0.1  # segundos entre passos, só para dar para ver o robô andando


def build_graph(grid):
    """Grafo em grade 4-vizinhos, sem as células de parede ('b')."""
    rows, cols = len(grid), len(grid[0])
    graph = nx.grid_2d_graph(rows, cols)
    walls = [(r, c) for r in range(rows) for c in range(cols) if grid[r][c] == 'b']
    graph.remove_nodes_from(walls)
    return graph


def find(grid, value):
    for r, row in enumerate(grid):
        for c, cell in enumerate(row):
            if cell == value:
                return (r, c)
    raise ValueError(f"'{value}' não encontrado no mapa")


def path_to_commands(path):
    """[(r0,c0), (r1,c1), ...] -> ['right', 'down', ...]"""
    return [DIRECTIONS[(b[0] - a[0], b[1] - a[1])] for a, b in zip(path, path[1:])]


class Part1(Node):
    def __init__(self, node_name='cg_solver_part1'):
        super().__init__(node_name)
        self.map_client = self.create_client(GetMap, 'get_map')
        self.move_client = self.create_client(MoveCmd, 'move_command')

    def call(self, client, request):
        while not client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info(f'Esperando o serviço {client.srv_name}... (o jogo está rodando?)')
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future)
        return future.result()

    def get_map(self):
        response = self.call(self.map_client, GetMap.Request())
        rows, cols = response.occupancy_grid_shape
        flat = response.occupancy_grid_flattened
        return [flat[r * cols:(r + 1) * cols] for r in range(rows)]

    def move(self, direction):
        request = MoveCmd.Request()
        request.direction = direction
        return self.call(self.move_client, request)

    def run(self):
        grid = self.get_map()
        start, target = find(grid, 'r'), find(grid, 't')
        self.get_logger().info(f'Mapa {len(grid)}x{len(grid[0])} | robô em {start} | alvo em {target}')

        path = nx.shortest_path(build_graph(grid), start, target)
        commands = path_to_commands(path)
        self.get_logger().info(f'Rota com {len(commands)} passos: {" ".join(commands)}')

        for i, direction in enumerate(commands, 1):
            response = self.move(direction)
            if not response.success:
                self.get_logger().error(f'Passo {i} ({direction}) falhou em {tuple(int(x) for x in response.robot_pos)}')
                return
            time.sleep(STEP_DELAY)

        self.get_logger().info(f'Chegou! Posição final {tuple(int(x) for x in response.robot_pos)} em {len(commands)} passos.')


def main():
    rclpy.init()
    node = Part1()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
