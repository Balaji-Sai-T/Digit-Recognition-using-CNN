from src.data_preprocessing import load_data
from src.model import build_model

def train_model(epochs=10, batch_size=128):
    (x_train, y_train), (x_test, y_test) = load_data()
    model = build_model()
    history = model.fit(x_train, y_train,
                        validation_data=(x_test, y_test),
                        epochs=epochs, batch_size=batch_size)
    model.save("results/model_mnist.h5")
    return model, history, (x_test, y_test)
