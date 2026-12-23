"""
CNN Image Classification (MNIST) and Streamlit Marks Calculator

Part A: python StudentName_CNN_Streamlit_Project.py
Part B: streamlit run StudentName_CNN_Streamlit_Project.py
"""

import streamlit as st
from streamlit import runtime


# ==================== PART A: CNN ====================

def run_cnn():
    # Imported here so the Streamlit app does not load TensorFlow
    import matplotlib.pyplot as plt
    import numpy as np
    from tensorflow import keras
    from tensorflow.keras import layers

    keras.utils.set_random_seed(42)

    # 1. Load and understand the data
    (x_train, y_train), (x_test, y_test) = keras.datasets.mnist.load_data()
    print("Train shape:", x_train.shape, " Test shape:", x_test.shape)
    print("Classes:", np.unique(y_train))

    plt.figure(figsize=(10, 4))
    for i in range(10):
        plt.subplot(2, 5, i + 1)
        plt.imshow(x_train[i], cmap="gray")
        plt.title(f"Label: {y_train[i]}")
        plt.axis("off")
    plt.savefig("sample_images.png")
    plt.show()

    # 2. Preprocess: scale pixels to 0-1, add channel axis, one-hot labels
    x_train = x_train.astype("float32")[..., np.newaxis] / 255.0
    x_test = x_test.astype("float32")[..., np.newaxis] / 255.0
    y_train_cat = keras.utils.to_categorical(y_train, 10)
    y_test_cat = keras.utils.to_categorical(y_test, 10)

    # 3. Build and train the model
    model = keras.Sequential([
        keras.Input(shape=(28, 28, 1)),
        layers.Conv2D(32, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Conv2D(64, 3, activation="relu"),
        layers.MaxPooling2D(),
        layers.Flatten(),
        layers.Dropout(0.3),
        layers.Dense(128, activation="relu"),
        layers.Dense(10, activation="softmax"),
    ])
    model.summary()
    model.compile(optimizer="adam", loss="categorical_crossentropy",
                  metrics=["accuracy"])
    history = model.fit(x_train, y_train_cat, epochs=8, batch_size=128,
                        validation_split=0.1)

    # Accuracy and loss graphs
    plt.figure(figsize=(10, 4))
    for i, metric in enumerate(["accuracy", "loss"]):
        plt.subplot(1, 2, i + 1)
        plt.plot(history.history[metric], label="Training")
        plt.plot(history.history["val_" + metric], label="Validation")
        plt.title(metric.title())
        plt.xlabel("Epoch")
        plt.legend()
    plt.savefig("training_curves.png")
    plt.show()

    # 4. Evaluate on test data
    loss, accuracy = model.evaluate(x_test, y_test_cat, verbose=0)
    print(f"Test accuracy: {accuracy:.4f}  Test loss: {loss:.4f}")

    # 5. Correct and incorrect predictions
    predicted = np.argmax(model.predict(x_test), axis=1)
    groups = {
        "correct": np.where(predicted == y_test)[0][:5],
        "incorrect": np.where(predicted != y_test)[0][:5],
    }
    for name, indexes in groups.items():
        plt.figure(figsize=(10, 3))
        for i, idx in enumerate(indexes):
            plt.subplot(1, 5, i + 1)
            plt.imshow(x_test[idx].squeeze(), cmap="gray")
            plt.title(f"Actual {y_test[idx]}, Pred {predicted[idx]}")
            plt.axis("off")
        plt.suptitle(f"{name.title()} predictions")
        plt.tight_layout()
        plt.savefig(f"{name}_predictions.png")
        plt.show()


# ==================== PART B: STREAMLIT APP ====================

def get_grade(percentage):
    for minimum, grade in [(90, "A+"), (80, "A"), (70, "B"), (60, "C"), (40, "D")]:
        if percentage >= minimum:
            return grade
    return "F"


def run_app():
    st.title("Student Marks Calculator")
    st.write("Enter your name and marks (0 to 100), then click Calculate.")

    name = st.text_input("Student name")
    subjects = ["Maths", "Science", "English", "Computer", "Social Studies"]
    marks = {s: st.text_input(f"{s} marks") for s in subjects}

    if not st.button("Calculate"):
        return

    # Invalid-input handling
    if not name.strip():
        st.error("Please enter the student name.")
        return
    scores = {}
    for subject, value in marks.items():
        try:
            score = float(value)
        except ValueError:
            st.error(f"{subject}: please enter a number.")
            return
        if not 0 <= score <= 100:
            st.error(f"{subject}: marks must be between 0 and 100.")
            return
        scores[subject] = score

    total = sum(scores.values())
    percentage = total / len(scores)
    passed = all(score >= 40 for score in scores.values())

    st.subheader(f"Result for {name.strip()}")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total", f"{total:g} / {len(scores) * 100}")
    col2.metric("Percentage", f"{percentage:.2f}%")
    col3.metric("Grade", get_grade(percentage) if passed else "F")
    if passed:
        st.success("Passed")
    else:
        st.warning("Failed: at least 40 is needed in every subject.")
    st.bar_chart(scores)


if __name__ == "__main__":
    if runtime.exists():
        run_app()
    else:
        run_cnn()
