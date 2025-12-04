#!/usr/bin/env python
"""
Simplified training script that works around Thunder Compute limitations
"""
import torch
import numpy as np
import os
from tqdm import tqdm
from model.ScatterAD import Model
from data_factory.data_loader import get_graph_loader
import time

# Configuration
config = {
    'lr': 0.0001,
    'num_epochs': 2,
    'batch_size': 32,
    'win_size': 110,
    'input_c': 55,
    'd_model': 256,
    'e_layers': 1,
    'dataset': 'MSL',
    'data_path': './AnomalyDataset/MSL',
    'model_save_path': 'cpt'
}

print("======================TRAIN MODE======================")
print('Configuration:', config)

# Create model
device = torch.device('cpu')
print(f'\nUsing device: {device}')

print('\nCreating model...')
model = Model(input_dim=config['input_c'], hidden_dim=config['d_model'], num_layers=config['e_layers']).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=config['lr'])
total_params = sum(p.numel() for p in model.parameters())
print(f'Total parameters: {total_params}')

# Create checkpoint directory
if not os.path.exists(config['model_save_path']):
    os.makedirs(config['model_save_path'])

# Training loop
print('\nLoading training data...')
train_loader = get_graph_loader(config['data_path'], batch_size=config['batch_size'],
                                win_size=config['win_size'], mode='train', dataset=config['dataset'])
print(f'Training batches: {len(train_loader)}')

print('\nStarting training...')
for epoch in range(config['num_epochs']):
    loss_list = []
    epoch_time = time.time()
    model.train()

    pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{config["num_epochs"]}')
    for i, (input_data, _) in enumerate(pbar):
        optimizer.zero_grad()
        batch = input_data.to(device)

        h_pred, h_target = model(batch)
        loss = model.model.compute_loss(batch.x, h_pred, h_target, batch.edge_index)

        loss.backward(retain_graph=True)
        optimizer.step()
        model.model.update_target()

        loss_list.append(loss.item())
        pbar.set_postfix({'loss': f'{loss.item():.4f}'})

    train_loss = np.mean(loss_list)
    epoch_time = time.time() - epoch_time

    # Save checkpoint
    checkpoint_path = os.path.join(config['model_save_path'], f"{config['dataset']}_checkpoint.pth")
    torch.save(model.state_dict(), checkpoint_path)

    print(f"\nEpoch [{epoch+1}/{config['num_epochs']}] - Loss: {train_loss:.4f} - Time: {epoch_time:.2f}s")

print("\n======================TRAINING COMPLETE======================")
print(f"Model saved to: {checkpoint_path}")
