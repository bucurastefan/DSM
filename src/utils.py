import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

def plot_history(train_losses, valid_losses, train_accs, valid_accs, save_dir):
    """
    Plots training and validation loss and accuracy.
    
    Args:
        train_losses (list): List of training losses.
        valid_losses (list): List of validation losses.
        train_accs (list): List of training accuracies.
        valid_accs (list): List of validation accuracies.
        save_dir (str): Directory to save the plots.
    """
    epochs = range(1, len(train_losses) + 1)

    # Plot Loss
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_losses, 'b-o', label='Training Loss')
    plt.plot(epochs, valid_losses, 'r-o', label='Validation Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'loss_plot.png'))
    plt.close()

    # Plot Accuracy
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_accs, 'b-o', label='Training Accuracy')
    plt.plot(epochs, valid_accs, 'r-o', label='Validation Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, 'accuracy_plot.png'))
    plt.close()
