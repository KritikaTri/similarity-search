class ExampleEmbeddingModel:
    def __init__(self):
        self.calls = []

    def encode(self, texts):
        self.calls.append(list(texts))
        vectors = {"car": [1.0, 0.0], "automobile": [1.0, 0.0], "ocean": [0.0, 1.0]}
        return [vectors[text] for text in texts]