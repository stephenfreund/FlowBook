"""A Keras model's copy must behave like the original, and using a model must not look like changing it."""
import random

import numpy as np
import pytest

keras = pytest.importorskip("keras")

from flowbook.kernel_support.deepcopy import deepcopy
from flowbook.kernel_support.diff import Diff

X = np.random.default_rng(0).random((64, 4))
Y = X.sum(1)


def same(a, b):
    return Diff().diff({"m": a}, {"m": b}) == {}


def sequential():
    return keras.Sequential([
        keras.layers.Input((4,)), keras.layers.Dense(8, activation="relu"),
        keras.layers.BatchNormalization(), keras.layers.Dropout(0.2), keras.layers.Dense(1)])


def functional():
    inputs = keras.Input((4,))
    hidden = keras.layers.Dropout(0.2)(keras.layers.Dense(5)(inputs))
    return keras.Model(inputs, keras.layers.Dense(1)(hidden))


def custom_loss(y_true, y_pred):
    return keras.ops.mean((y_true - y_pred) ** 2)


def by_name():
    return dict(optimizer="adam", loss="mse", metrics=["mae"])


def by_object():
    rate = keras.optimizers.schedules.ExponentialDecay(0.01, 10, 0.9)
    return dict(optimizer=keras.optimizers.SGD(rate, momentum=0.9), loss=custom_loss,
                metrics=[keras.metrics.MeanAbsoluteError(name="q")])


@pytest.fixture(params=[sequential, functional])
def model(request):
    keras.utils.set_random_seed(1)
    return request.param()


def fit(m):
    np.random.seed(3)
    m.fit(X, Y, verbose=0, shuffle=False, epochs=2)


@pytest.mark.parametrize("arguments", [by_name, by_object])
def test_copy_continues_training_identically(model, arguments):
    model.compile(**arguments())
    fit(model)
    copied = deepcopy(model)
    assert same(model, copied)
    fit(model)
    assert not same(model, copied)
    fit(copied)
    for a, b in zip(model.get_weights(), copied.get_weights()):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-5)


@pytest.mark.parametrize("arguments", [by_name, by_object])
def test_predict_and_evaluate_change_nothing(model, arguments):
    model.compile(**arguments())
    untrained = deepcopy(model)
    model.predict(X, verbose=0)
    model.evaluate(X, Y, verbose=0)
    assert same(model, untrained)
    fit(model)
    trained = deepcopy(model)
    model.predict(X, verbose=0)
    model.evaluate(X, Y, verbose=0)
    assert same(model, trained)


def test_copying_leaves_python_random_alone(model):
    before = random.getstate()
    deepcopy(model)
    assert random.getstate() == before


def test_changes_other_than_weights_are_seen_and_copied(model):
    copied = deepcopy(model)
    model.compile(**by_name())
    assert not same(model, copied)
    fit(model)

    copied = deepcopy(model)
    model.optimizer.learning_rate = 0.5
    assert not same(model, copied)

    copied = deepcopy(model)
    model.note = {"a": 1}
    assert not same(model, copied)
    copied = deepcopy(model)
    assert copied.note == {"a": 1} and copied.note is not model.note

    model.layers[-1].trainable = False
    assert not same(model, copied)
    copied = deepcopy(model)
    assert same(model, copied) and copied.layers[-1].trainable is False


@pytest.mark.parametrize("value", [[1, 2], {"a": [1, 2]}, [{"a": 1}], {1, 2}, (1, [2]), np.arange(3)], ids=repr)
def test_added_containers_are_compared_by_content(model, value):
    model.compile(**by_name())
    fit(model)
    model.note = value
    model.layers[-1].note = value
    copied = deepcopy(model)
    assert same(model, copied)
    model.predict(X, verbose=0)
    assert same(model, copied)
    model.layers[-1].note = None
    assert not same(model, copied)


@pytest.mark.parametrize("position", range(4))
def test_frozen_layer_is_copied(position):
    m = sequential()
    m.compile(**by_name())
    fit(m)
    m.layers[position].trainable = False
    copied = deepcopy(m)
    assert same(m, copied) and copied.layers[position].trainable is False


# Models with classes the user defined, deliberately not registered with Keras

class Scale(keras.layers.Layer):
    def __init__(self, units):  # no get_config, no **kwargs
        super().__init__()
        self.units = units
        self._calls = []
        self.inner = keras.layers.Dense(units)

    def build(self, shape):
        self.w = self.add_weight(shape=(self.units,), initializer="ones")
        self.inner.build(shape)

    def call(self, x):
        return self.inner(x) * self.w


class Net(keras.Model):
    def __init__(self):
        super().__init__()
        self.blocks = [Scale(4), keras.layers.Dropout(0.2), keras.layers.BatchNormalization()]
        self.head = keras.layers.Dense(1)
        self.seen = 0
        self.log = {"loss": []}

    def call(self, x, training=False):
        for block in self.blocks:
            x = block(x, training=training) if not isinstance(block, Scale) else block(x)
        return self.head(x)


def user_sequential():
    return keras.Sequential([keras.layers.Input((4,)), Scale(3), keras.layers.Dropout(0.2), keras.layers.Dense(1)])


def user_functional():
    inputs = keras.Input((4,))
    return keras.Model(inputs, keras.layers.Dense(1)(Scale(3)(inputs)))


USER_MODELS = [Net, user_sequential, user_functional]


@pytest.mark.parametrize("arguments", [by_name, by_object])
@pytest.mark.parametrize("make", USER_MODELS)
def test_user_model_copy_continues_training_identically(make, arguments):
    keras.utils.set_random_seed(1)
    m = make()
    m.compile(**arguments())
    fit(m)
    expected = m.predict(X, verbose=0)
    copied = deepcopy(m)
    assert same(m, copied)
    m.predict(X, verbose=0)
    m.evaluate(X, Y, verbose=0)
    assert same(m, copied)
    fit(m)
    assert not same(m, copied)
    np.testing.assert_array_equal(copied.predict(X, verbose=0), expected)
    fit(copied)
    for a, b in zip(m.get_weights(), copied.get_weights()):
        np.testing.assert_allclose(a, b, rtol=1e-3, atol=1e-5)


def test_user_model_state_is_copied_and_compared():
    m = Net()
    m.compile(**by_name())
    fit(m)
    m.seen, m.log["loss"] = 5, [1.5, 1.2]
    m.blocks[0]._calls.append("x")
    copied = deepcopy(m)
    assert copied.seen == 5 and copied.log == {"loss": [1.5, 1.2]} and copied.blocks[0]._calls == ["x"]
    assert copied.head is copied.layers[-1] and copied.head is not m.head
    assert same(m, copied)
    m.log["loss"].append(1.0)
    assert not same(m, copied)
    assert copied.log == {"loss": [1.5, 1.2]}


def test_unbuilt_user_model_can_be_copied_and_then_trained():
    m = Net()
    copied = deepcopy(m)
    copied.compile(**by_name())
    fit(copied)
    assert not m.built and copied.built


def test_user_model_copy_shares_nothing_that_changes():
    for make in USER_MODELS:
        m = make()
        m.compile(**by_name())
        fit(m)
        copied = deepcopy(m)
        assert not {id(v) for v in m.variables + m.optimizer.variables} & {
            id(v) for v in copied.variables + copied.optimizer.variables}
        assert not {id(layer) for layer in m.layers} & {id(layer) for layer in copied.layers}
