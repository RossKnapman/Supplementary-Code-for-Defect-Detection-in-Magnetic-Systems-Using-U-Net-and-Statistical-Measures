import os

from config import (
    SIMULATIONS_DIRECTORY,
    NO_SIMULATIONS,
    GRID_SIZE,
    CELL_SIZE_XY,
    CELL_SIZE_Z,
    EXCHANGE_STIFFNESS,
    ANISOTROPY_STRENGTH,
    SATURATION_MAGNETISATION,
    GILBERT_DAMPING,
    TEMPERATURE,
    SAVE_INTERVAL,
    RUN_TIME,
    NUM_DEFECTS,
    DEFECT_CHARACTERISTIC_SIZE,
)
from Utils import generate_irregular_defects_by_region

SIMULATION_PATH = SIMULATIONS_DIRECTORY
os.makedirs(SIMULATION_PATH, exist_ok=True)


for sim in range(NO_SIMULATIONS):

    defect_points = generate_irregular_defects_by_region(
        GRID_SIZE,
        NUM_DEFECTS,
        DEFECT_CHARACTERISTIC_SIZE
    )

    impurities_block = ''

    for defect_point in defect_points:

        region = defect_point[2]
        x = defect_point[0]
        y = defect_point[1]

        impurities_block += f'DefRegionCell({region}, {x}, {y}, 0)\n'
        
    with open('Sim.mx3.template', 'r') as in_file:
        script_template = in_file.read()
        
    script_template = script_template.replace('{{ GridSize }}', str(GRID_SIZE))
    script_template = script_template.replace('{{ CellSizeXY }}', str(CELL_SIZE_XY))
    script_template = script_template.replace('{{ CellSizeZ }}', str(CELL_SIZE_Z))
    script_template = script_template.replace('{{ ExchangeStiffness }}', str(EXCHANGE_STIFFNESS))
    script_template = script_template.replace('{{ AnisotropyStrength }}', str(ANISOTROPY_STRENGTH))
    script_template = script_template.replace('{{ SaturationMagnetisation }}', str(SATURATION_MAGNETISATION))
    script_template = script_template.replace('{{ GilbertDamping }}', str(GILBERT_DAMPING))
    script_template = script_template.replace('{{ Temperature }}', str(TEMPERATURE))
    script_template = script_template.replace('{{ SaveInterval }}', str(SAVE_INTERVAL))
    script_template = script_template.replace('{{ RunTime }}', str(RUN_TIME))
    script_template = script_template.replace('{{ ImpuritiesBlock }}', impurities_block)

    with open(SIMULATION_PATH + f'/{sim}.mx3', 'w') as out_file:
        out_file.write(script_template)
