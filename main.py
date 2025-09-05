from src.train import train_model
from src.evaluate import evaluate_model
from src.visualize import plot_history

if __name__ == "__main__":
    model, history, (x_test, y_test) = train_model(epochs=10)
    plot_history(history)
    evaluate_model(model, x_test, y_test)
