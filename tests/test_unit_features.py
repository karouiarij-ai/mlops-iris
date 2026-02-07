from sklearn.datasets import load_iris


def test_iris_has_4_features():
    data = load_iris()
    X = data.data
    assert X.shape[1] == 4
