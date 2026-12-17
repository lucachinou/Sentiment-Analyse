# Sentiment Analyzer
This project is a sentiment analyzer that uses n-grams to classify text messages as either; negative, neutral or positive. The classifier is trained on a dataset of text messages and their corresponding labels (0, 1, 2). The n-grams are generated from the text messages and used as features for the classifier.
You can try easily by running inference.py file.

- Dataset: By me
- Pre Processing: Generating n-grams from the text messages and converting them into a bag of words representation.
- Architecture: A simple neural network with 2 hidden layers and ReLU activation functions.
- Training Method: Supervised training with CrossEntropyLoss loss function and Adam optimizer.
- Used metrics: mostly Accuracy
- Limits: *Dataset is small*

You can also train the model by running training.py file. The model will be saved as "model.pt" and can be used in inference.py file.
I will add more features to this project in the future. If you have any suggestions, please feel free to open an issue or a pull request.
