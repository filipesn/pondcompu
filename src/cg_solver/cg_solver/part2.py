"""Parte 2: mapeamento do labirinto por exploração de fronteira.

1. O robô começa sem mapa, em (0, 0) (coordenadas relativas ao início).
2. A cada passo, o sensor revela as 8 células vizinhas, que entram no mapa
   e no grafo (NetworkX) de células livres.
3. Uma BFS no grafo conhecido acha a célula livre não visitada mais próxima,
   e o robô anda até ela. Repete até o problema estar resolvido: alvo
   visto e rota comprovadamente mínima (otimista == pessimista).
4. Comprovação: compara o mapa construído com o /get_map (célula a célula
   e tamanho da rota da Parte 1), reinicia o jogo e executa a rota.
"""
import time

import networkx as nx
import rclpy
from rclpy.qos import qos_profile_sensor_data

from cg_interfaces.msg import RobotSensors
from cg_interfaces.srv import Reset

from .part1 import DIRECTIONS, Part1, build_graph, find, path_to_commands

DELTA = {name: delta for delta, name in DIRECTIONS.items()}  # 'up' -> (-1, 0)
SENSORS = {
    'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1),
    'up_left': (-1, -1), 'up_right': (-1, 1),
    'down_left': (1, -1), 'down_right': (1, 1),
}
ROUTE_STEP_DELAY = 0.05  # segundos entre passos ao executar a rota final


def shift(cell, delta):
    return (cell[0] + delta[0], cell[1] + delta[1])


class MazeMap:
    """Mapa construído aos poucos a partir das leituras do sensor."""

    def __init__(self):
        self.cells = {}          # (linha, coluna) -> 'b' | 'f' | 't'; ausente = desconhecido
        self.graph = nx.Graph()  # só células livres ('f'); o alvo fica de fora para o robô não pisar nele
        self.target = None

    def add(self, cell, value):
        if cell in self.cells:
            return
        self.cells[cell] = value
        if value == 't':
            self.target = cell
        elif value == 'f':
            self.graph.add_node(cell)
            for delta in DELTA.values():
                neighbor = shift(cell, delta)
                if self.cells.get(neighbor) == 'f':
                    self.graph.add_edge(cell, neighbor)

    def route_graph(self, unknown_is_free):
        """Grafo para calcular rotas até o alvo.

        unknown_is_free=False (pessimista): só o que foi visto livre -> rota que existe de verdade.
        unknown_is_free=True  (otimista): desconhecido conta como livre -> nenhuma rota real é menor.
        A caixa vai 1 célula além do que foi visto, para o otimista poder "contornar" por fora.
        """
        rows = [r for r, _ in self.cells]
        cols = [c for _, c in self.cells]
        graph = nx.grid_2d_graph(range(min(rows) - 1, max(rows) + 2),
                                 range(min(cols) - 1, max(cols) + 2))
        blocked = [cell for cell in graph
                   if self.cells.get(cell) == 'b' or (cell not in self.cells and not unknown_is_free)]
        graph.remove_nodes_from(blocked)
        return graph

    def proven_route(self, start):
        """Rota até o alvo se ela for comprovadamente mínima; senão None."""
        if self.target is None:
            return None
        try:
            route = nx.shortest_path(self.route_graph(False), start, self.target)
        except nx.NetworkXNoPath:
            return None
        optimistic = nx.shortest_path_length(self.route_graph(True), start, self.target)
        return route if len(route) - 1 == optimistic else None

    def to_text(self, route=()):
        """Desenho ASCII: # parede, . livre, T alvo, ? desconhecido, o rota, R início."""
        rows = [r for r, _ in self.cells]
        cols = [c for _, c in self.cells]
        on_route = set(route)
        lines = []
        for r in range(min(rows), max(rows) + 1):
            line = ''
            for c in range(min(cols), max(cols) + 1):
                value = self.cells.get((r, c))
                if (r, c) == (0, 0):
                    line += 'R'
                elif value == 't':
                    line += 'T'
                elif (r, c) in on_route:
                    line += 'o'
                else:
                    line += {'b': '#', 'f': '.'}.get(value, '?')
            lines.append(line)
        return '\n'.join(lines)


class Part2(Part1):
    def __init__(self):
        super().__init__('cg_solver_part2')
        self.reset_client = self.create_client(Reset, 'reset')
        # O jogo publica com QoS "sensor data" (best effort): o subscriber precisa usar o mesmo
        self.create_subscription(RobotSensors, '/culling_games/robot_sensors',
                                 self.on_sensors, qos_profile_sensor_data)
        self.last_reading = None
        self.readings = 0

    def on_sensors(self, msg):
        self.last_reading = msg
        self.readings += 1

    def sense(self):
        """Leitura fresca do sensor, garantidamente de depois do último movimento.

        O tópico sai a cada 10 ms e não diz onde o robô está; mensagens publicadas antes do
        movimento ainda podem estar a caminho. Esperar 3 novas descarta essas leituras velhas.
        """
        goal = self.readings + 3
        while self.readings < goal:
            rclpy.spin_once(self, timeout_sec=0.1)
        return {name: getattr(self.last_reading, name) for name in SENSORS}

    def sense_into(self, maze, pos):
        for name, value in self.sense().items():
            maze.add(shift(pos, SENSORS[name]), value)

    def step(self, direction):
        response = self.move(direction)
        if not response.success:
            raise RuntimeError(f'Movimento {direction} falhou em {tuple(int(x) for x in response.robot_pos)}')

    # ---------------- exploração ----------------
    def explore(self):
        start = pos = (0, 0)
        maze = MazeMap()
        maze.add(start, 'f')
        visited = {start}
        steps = 0
        next_log = 50
        self.sense_into(maze, pos)

        while True:
            route = maze.proven_route(start)
            if route is not None:
                self.get_logger().info(f'Rota comprovada após {steps} passos: alvo visto e otimista == pessimista.')
                return maze, route, steps, pos

            # BFS a partir do robô em todo o grafo conhecido; escolhe a não visitada mais próxima
            paths = nx.single_source_shortest_path(maze.graph, pos)
            candidates = [path for cell, path in paths.items() if cell not in visited]
            if not candidates:
                self.get_logger().info(f'Labirinto todo explorado após {steps} passos.')
                return maze, maze.proven_route(start), steps, pos
            path = min(candidates, key=len)

            for direction in path_to_commands(path):
                self.step(direction)
                steps += 1
                pos = shift(pos, DELTA[direction])
                visited.add(pos)
                self.sense_into(maze, pos)
            if steps >= next_log:
                self.get_logger().info(f'{steps} passos | {maze.graph.number_of_nodes()} células livres mapeadas')
                next_log += 50

    # ---------------- comprovação ----------------
    def run(self):
        self.get_logger().info('Explorando o labirinto sem mapa...')
        maze, route, steps, pos = self.explore()
        if route is None:
            self.get_logger().error('Não foi possível comprovar uma rota até o alvo com o mapa construído.')
            return
        commands = path_to_commands(route)
        self.get_logger().info(f'Mapa construído ({steps} passos de exploração), rota em "o":\n{maze.to_text(route)}')
        self.get_logger().info(f'Rota pelo mapa construído: {len(commands)} passos: {" ".join(commands)}')

        # Só agora consulta o gabarito. O robô está em `pos` (relativo) e em find(grid, 'r') (real):
        # a diferença converte as coordenadas relativas do mapa construído para as do jogo.
        grid = self.get_map()
        here = find(grid, 'r')
        real_start = (here[0] - pos[0], here[1] - pos[1])
        part1_len = nx.shortest_path_length(build_graph(grid), real_start, find(grid, 't'))

        wrong = []
        for (r, c), value in maze.cells.items():
            real = grid[r + real_start[0]][c + real_start[1]]
            if (real if real != 'r' else 'f') != value:
                wrong.append((r, c))
        self.get_logger().info(
            f'Conferência com /get_map: {len(maze.cells)} células mapeadas, {len(wrong)} divergentes | '
            f'rota da Parte 1: {part1_len} passos, rota do mapa construído: {len(commands)} passos -> '
            + ('IGUAIS' if part1_len == len(commands) else 'DIFERENTES'))

        # Volta o robô ao início do mesmo mapa. O reset só é aplicado num quadro seguinte do
        # pygame, então espera até o /get_map mostrar o robô de volta no início.
        self.call(self.reset_client, Reset.Request(is_random=False))
        deadline = time.time() + 5.0
        while find(self.get_map(), 'r') != real_start:
            if time.time() > deadline:
                self.get_logger().error('O reset não levou o robô de volta ao início.')
                return
            time.sleep(0.1)

        self.get_logger().info('Executando a rota a partir do início...')
        for direction in commands:
            response = self.move(direction)
            if not response.success:
                self.get_logger().error(f'Passo {direction} falhou em {tuple(int(x) for x in response.robot_pos)}')
                return
            time.sleep(ROUTE_STEP_DELAY)
        self.get_logger().info(f'Chegou! Posição final {tuple(int(x) for x in response.robot_pos)} em {len(commands)} passos.')


def main():
    rclpy.init()
    node = Part2()
    try:
        node.run()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
