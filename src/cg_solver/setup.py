from setuptools import setup

package_name = 'cg_solver'

setup(
    name=package_name,
    version='0.0.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='filipesn',
    description='Solver de labirinto para o Culling Games',
    license='MIT',
    entry_points={
        'console_scripts': [
            'part1 = cg_solver.part1:main',
            'part2 = cg_solver.part2:main',
        ],
    },
)
