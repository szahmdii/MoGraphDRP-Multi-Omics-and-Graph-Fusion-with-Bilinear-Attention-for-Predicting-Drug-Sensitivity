"""
Module for plotting training results.
"""

import matplotlib.pyplot as plt
import os

def draw_loss(train_losses, val_losses, save_path):
    plt.figure()
    plt.plot(train_losses, label='Train Loss')
    plt.plot(val_losses, label='Validation Loss')
    plt.title('Loss Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()

def draw_pearson(pearsons, save_path):
    plt.figure()
    plt.plot(pearsons, label='Validation Pearson')
    plt.title('Pearson Correlation Curve')
    plt.xlabel('Epoch')
    plt.ylabel('Pearson')
    plt.legend()
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path)
    plt.close()
