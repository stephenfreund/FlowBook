"""
Copying Keras 3 models that contain user-defined classes.

``clone_model`` rebuilds a model from its configuration, so it only works for
Sequential and Functional models, and loses whatever a user's class keeps outside
``get_config()``. Keras's own ``deepcopy`` saves and reloads the model, with the
same loss, and needs the class to be registered. Here the instance is copied as
it is: every attribute, private ones included, with the layers, variables,
metrics and optimizer it holds. Nothing is rebuilt, so ``get_config()`` and
registration are not needed.
"""

import collections
import copy
import types
from typing import Any, Dict

import numpy as np

# Compiled graphs of the original's methods; Keras rebuilds them on next use
_COMPILED_FUNCTIONS = ('train_function', 'test_function', 'predict_function')
# Per-instance method wrappers, made for the copy by Layer.__new__
_INSTANCE_WRAPPERS = ('build', 'quantize')
_SHARED_TYPES = (str, bytes, int, float, complex, bool, type(None), type, types.FunctionType,
                 types.BuiltinFunctionType, types.ModuleType, np.generic)


def _from_package(obj: Any, *packages: str) -> bool:
    module = type(obj).__module__
    return isinstance(module, str) and module.split('.')[0] in packages


class _StructuralCopier:
    def __init__(self, memo: Dict[int, Any]):
        from keras.src.backend import Variable
        from keras.src.layers.layer import Layer
        from keras.src.saving.keras_saveable import KerasSaveable

        self.memo = memo
        self.Variable, self.Layer, self.KerasSaveable = Variable, Layer, KerasSaveable
        self.new_ids: Dict[int, int] = {}  # id of an original -> id of its copy
        self.by_id = []  # copies whose attributes are keyed by object id

    def copy(self, x: Any) -> Any:
        if isinstance(x, _SHARED_TYPES):
            return x
        if id(x) in self.memo:
            return self.memo[id(x)]
        if isinstance(x, self.Variable):
            return self._remember(x, self._variable(x))
        if isinstance(x, types.MethodType):
            return types.MethodType(x.__func__, self.copy(x.__self__))
        if isinstance(x, (list, dict, set)) and (
                type(x) in (list, dict, set, collections.defaultdict, collections.OrderedDict)
                or _from_package(x, 'keras', 'tensorflow')):
            return self._container(x)
        if isinstance(x, tuple) and (type(x) is tuple or hasattr(x, '_fields')):
            items = [self.copy(v) for v in x]
            return self._remember(x, type(x)(*items) if hasattr(x, '_fields') else tuple(items))
        if isinstance(x, self.KerasSaveable) or _from_package(x, 'keras'):
            return self._instance(x)
        if _from_package(x, 'tensorflow') and not hasattr(x, 'assign'):
            return x  # strategies, dtypes, specs
        if _from_package(x, 'tensorflow'):
            return self._remember(x, copy.deepcopy(x))
        from flowbook.kernel_support.deepcopy import deepcopy
        return deepcopy(x, self.memo)

    def _remember(self, x: Any, new: Any) -> Any:
        self.memo[id(x)] = new
        self.new_ids[id(x)] = id(new)
        return new

    def _variable(self, x: Any) -> Any:
        new = object.__new__(type(x))
        new.__dict__.update(x.__dict__)
        if x._value is not None:
            new.__dict__['_value'] = copy.deepcopy(x._value)
        return new

    def _container(self, x: Any) -> Any:
        if _from_package(x, 'tensorflow'):  # wrappers that only serve TensorFlow's own checkpoints
            new = [] if isinstance(x, list) else {} if isinstance(x, dict) else set()
        else:
            new = type(x).__new__(type(x))
        if isinstance(x, collections.defaultdict):
            new.default_factory = x.default_factory
        self._remember(x, new)
        # The base-class methods: Keras's tracked containers would track again
        if isinstance(x, list):
            list.extend(new, [self.copy(v) for v in x])
        elif isinstance(x, dict):
            for key, value in x.items():
                dict.__setitem__(new, self.copy(key), self.copy(value))
        else:
            set.update(new, [self.copy(v) for v in x])
        if _from_package(x, 'keras'):
            new.__dict__.update({k: self.copy(v) for k, v in vars(x).items()})
        return new

    def _instance(self, x: Any) -> Any:
        is_layer = isinstance(x, self.Layer)
        if not hasattr(x, '__dict__'):
            return x
        new = self._remember(x, type(x).__new__(type(x)) if is_layer else object.__new__(type(x)))
        for key, value in list(x.__dict__.items()):
            if is_layer and key in _INSTANCE_WRAPPERS and isinstance(value, types.FunctionType):
                continue
            new.__dict__[key] = None if is_layer and key in _COMPILED_FUNCTIONS else self.copy(value)
        if 'stored_ids' in new.__dict__ or '_trainable_variables_indices' in new.__dict__:
            self.by_id.append(new)
        return new

    def finish(self) -> None:
        """Trackers and optimizers look objects up by identity: use the copies'."""
        renamed = self.new_ids
        for obj in self.by_id:
            stored = obj.__dict__.get('stored_ids')
            if stored is not None:
                obj.__dict__['stored_ids'] = {
                    name: {renamed.get(i, i) for i in ids} for name, ids in stored.items()}
            indices = obj.__dict__.get('_trainable_variables_indices')
            if indices is not None:
                obj.__dict__['_trainable_variables_indices'] = {
                    obj._var_key(v): i for i, v in enumerate(obj._trainable_variables)}


def copy_keras_structure(model: Any, memo: Dict[int, Any]) -> Any:
    """An independent copy of ``model``; raises TypeError if it cannot be made."""
    own_memo = dict(memo)
    copier = _StructuralCopier(own_memo)
    try:
        new = copier.copy(model)
        copier.finish()
        before, after = list(model.variables), list(new.variables)
        if len(before) != len(after) or {id(v) for v in before} & {id(v) for v in after}:
            raise TypeError("the copy does not have its own variables")
        for a, b in zip(before, after):
            if not np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True):
                raise TypeError(f"variable {a.path} was not copied")
    except Exception as e:
        raise TypeError(f"Cannot checkpoint Keras model '{type(model).__name__}': {e!r}") from e
    memo.update(own_memo)
    return new
