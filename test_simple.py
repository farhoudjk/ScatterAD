#!/usr/bin/env python
"""
Simplified testing script that works around Thunder Compute limitations by using CPU.
"""
import torch
import numpy as np
import os
from tqdm import tqdm
from model.ScatterAD import Model
from data_factory.data_loader import get_graph_loader
from metrics.metrics import combine_all_evaluation_scores
import time

# Configuration
config = {
    'anormly_ratio': 1.0,
    'batch_size': 128,
    'win_size': 110,
    'input_c': 55,
    'd_model': 256,
    'e_layers': 1,
    'dataset': 'MSL',
    'data_path': './AnomalyDataset/MSL',
    'model_save_path': 'cpt'
}

print("======================TEST MODE (Simple)======================")
print('Configuration:', config)

# Use CPU device
device = torch.device('cpu')
print(f'\nUsing device: {device}')

# Build model
print('\nCreating model...')
model = Model(input_dim=config['input_c'], hidden_dim=config['d_model'], num_layers=config['e_layers'])
model_path = os.path.join(config['model_save_path'], f"{config['dataset']}_checkpoint.pth")

print(f'Loading model from: {model_path}')
# Load model state_dict to CPU
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

total_params = sum(p.numel() for p in model.parameters())
print(f'Total parameters: {total_params}')

# (1) Find the threshold
print('\nCalculating anomaly threshold...')
thre_loader = get_graph_loader(config['data_path'], batch_size=config['batch_size'], win_size=config['win_size'], mode='thre', dataset=config['dataset'])
attens_energy = []
with torch.no_grad():
    pbar_thre = tqdm(thre_loader, desc='Calculating Threshold')
    for i, (input_data, _) in enumerate(pbar_thre):
        batch = input_data.to(device)
        scores = model.model.get_anomaly_scores(batch.x, batch.edge_index).cpu().numpy()
        attens_energy.append(scores)

attens_energy = np.concatenate(attens_energy, axis=0).reshape(-1)
thresh = np.percentile(attens_energy, 100 - config['anormly_ratio'])
print(f"Threshold: {thresh:.4f}")

# (2) Evaluation on the test set
print('\nEvaluating on test set...')
test_loader = get_graph_loader(config['data_path'], batch_size=config['batch_size'], win_size=config['win_size'], mode='test', dataset=config['dataset'])
test_labels = []
attens_energy = []
with torch.no_grad():
    pbar_test = tqdm(test_loader, desc='Evaluating')
    for i, (input_data, labels) in enumerate(pbar_test):
        batch = input_data.to(device)
        scores = model.model.get_anomaly_scores(batch.x, batch.edge_index).cpu().numpy()
        attens_energy.append(scores)
        test_labels.append(labels)

attens_energy = np.concatenate(attens_energy, axis=0).reshape(-1)
test_labels = np.concatenate(test_labels, axis=0).reshape(-1)

pred = (attens_energy > thresh).astype(int)
gt = test_labels.astype(int)

print("\n======================EVALUATION RESULTS======================")
# Note: The original project seems to have multiple evaluation metrics.
# We are calling the same function which should print them.
print(combine_all_evaluation_scores(pred, gt))
print("======================TESTING COMPLETE======================")
