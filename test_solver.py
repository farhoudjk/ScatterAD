from solver import Solver
import sys

config = {
    'lr': 0.0001,
    'gpu': '0',
    'num_epochs': 1,
    'anormly_ratio': 1,
    'batch_size': 32,
    'seed': 2,
    'win_size': 110,
    'input_c': 55,
    'output_c': 55,
    'dataset': 'MSL',
    'data_path': './AnomalyDataset/MSL',
    'd_model': 256,
    'e_layers': 1,
    'describe': 'none',
    'mode': 'train',
    'model_save_path': 'cpt'
}

print('Creating Solver...')
sys.stdout.flush()
solver = Solver(config)
print('Solver created successfully!')
print(f'Model has {sum(p.numel() for p in solver.model.parameters())} parameters')
