"""
Opaque object handling for checkpoint/diff operations.

================================================================================
OVERVIEW
================================================================================

This module provides infrastructure for handling "opaque" objects - objects with
complex internal structures that should not be deeply traversed for alias detection
or standard deepcopy. Instead, these objects are treated as atomic units with
extractable mutable state.

Examples of opaque objects:
- Keras models (millions of internal TensorFlow objects, but only weights change)
- PyTorch models (similar complexity)
- Database connections (can't be copied, should be excluded)

The key insight is that many complex objects have:
1. Immutable structure (architecture, configuration)
2. Mutable state (weights, parameters)
3. Custom attributes (user-defined state on the object)

By extracting mutable state AND custom attributes, we can:
- Reduce alias tracking from O(millions) to O(1) for internal structure
- Still traverse custom attributes for alias detection
- Make deepcopy fast via structure sharing + state copying
- Preserve user-defined attributes that aren't part of the framework's state
- Provide clear extension points for new object types

================================================================================
SUPPORTED FEATURES
================================================================================

Keras Models (KerasModelHandler)
--------------------------------
- Sequential, Functional, and Model subclasses
- Model weights via get_weights() / set_weights()
- Optimizer state (best-effort, may fail for some optimizers)
- Custom model-level __dict__ attributes (e.g., model.my_counter = 0)
- Custom layer-level __dict__ attributes (e.g., model.layers[0].my_scale = 2.0)
- Alias tracking for custom attributes (detects shared references)

PyTorch Models (PyTorchModelHandler)
------------------------------------
- All nn.Module subclasses (Linear, Sequential, custom modules, etc.)
- Model state via state_dict() / load_state_dict()
- Training mode preservation (model.train() / model.eval())
- Device placement (best-effort restoration to original device)
- Forward/backward hooks (preserved via stdlib deepcopy)
- Custom module-level __dict__ attributes (e.g., model.custom_data = [...])
- Custom submodule __dict__ attributes (e.g., model.fc1.my_attr = 42)
- Alias tracking for custom attributes

================================================================================
KNOWN LIMITATIONS
================================================================================

Keras Limitations
-----------------
1. UNBUILT MODELS: Models must be built (have defined input shape) before
   checkpointing. Unbuilt models will raise an error.

2. DISTRIBUTE STRATEGY: Models created under tf.distribute.MirroredStrategy
   lose their strategy context after checkpoint. The strategy is external
   to the model object and cannot be captured.

3. DEVICE PLACEMENT: TensorFlow manages device placement. After restore,
   tensors may be on different devices depending on TF's auto-placement.

4. KERAS CALLBACKS: Callbacks like EarlyStopping are separate objects,
   not model attributes. They must be checkpointed separately if needed.

5. NON-SERIALIZABLE CUSTOM ATTRS: Custom attributes that can't be deepcopied
   (e.g., file handles, database connections) will cause a TypeError.
   Remove or replace these attributes before checkpointing.

6. OPTIMIZER STATE: Optimizer weight restoration is best-effort. Some
   optimizers with complex state may not restore perfectly.

PyTorch Limitations
-------------------
1. LAZY MODULES: Models with uninitialized lazy modules (e.g., LazyLinear
   that hasn't seen input) cannot be checkpointed. Run a forward pass first.

2. FORWARD/BACKWARD HOOKS: Hooks registered via register_forward_hook() or
   register_backward_hook() ARE preserved (stdlib deepcopy preserves them).
   Note: If hooks reference external state, the copy will share that state.

3. OPTIMIZER STATE: PyTorch optimizers are separate objects (by design).
   To checkpoint training state, checkpoint both model AND optimizer:
     - model.state_dict()
     - optimizer.state_dict()

4. GRADIENTS: Accumulated gradients (.grad tensors) are NOT preserved.
   They are transient training state typically cleared between steps.

5. DATAPARALLEL: DataParallel/DistributedDataParallel wrappers are NOT
   supported. Checkpointing will fail with a clear error directing you to
   checkpoint model.module (the underlying model) instead.

6. JIT/SCRIPTED MODELS: TorchScript (JIT compiled) models are NOT supported.
   Checkpointing will fail with a clear error. Checkpoint the original
   nn.Module before scripting, or use torch.jit.save/load.

7. QUANTIZED MODELS: Quantized models are NOT supported. Checkpointing
   will fail with a clear error. Checkpoint the model before quantization,
   or use torch.save/load for quantized models.

8. NON-SERIALIZABLE CUSTOM ATTRS: Custom attributes that can't be deepcopied
   (e.g., file handles, sockets) will cause a TypeError. Remove or replace
   these attributes before checkpointing.

================================================================================
ARCHITECTURE
================================================================================

OpaqueHandler (ABC)
    Abstract base class defining the handler interface:
    - can_handle(obj) -> bool: Check if handler applies
    - is_checkpointable(obj) -> (bool, error_msg): Validate checkpointability
    - get_mutable_state(obj) -> state: Extract copyable state
    - copy_with_state(obj, state, memo) -> copy: Create copy from state
    - states_equal(state1, state2) -> bool: Compare states
    - get_traversable_attrs(obj) -> dict: Attrs for alias detection

OpaqueRegistry
    Singleton registry managing handlers:
    - register(handler): Add a handler
    - get_handler(obj) -> handler: Get handler for object (triggers lazy reg)
    - is_opaque(obj) -> bool: Check if object has a handler

Lazy Registration
    Handlers are registered lazily on first encounter to avoid:
    - Expensive imports at module load time (TensorFlow ~3s, PyTorch ~1s)
    - Import errors when frameworks aren't installed
    - Matplotlib backend initialization issues

================================================================================
USAGE
================================================================================

Basic usage (automatic via deepcopy/checkpoint):

    from flowbook.kernel_support.deepcopy import deepcopy

    # Keras
    model = keras.Sequential([...])
    model.custom_attr = 42  # Will be preserved!
    model_copy = deepcopy(model, {})

    # PyTorch
    model = nn.Linear(10, 5)
    model.my_data = [1, 2, 3]  # Will be preserved!
    model_copy = deepcopy(model, {})

Direct handler usage:

    from flowbook.kernel_support.opaque import OpaqueRegistry

    handler = OpaqueRegistry.get_handler(model)
    if handler:
        can_cp, error = handler.is_checkpointable(model)
        if can_cp:
            state = handler.get_mutable_state(model)
            copy = handler.copy_with_state(model, state, {})

Adding custom handlers:

    class MyHandler(OpaqueHandler):
        def can_handle(self, obj):
            return isinstance(obj, MyComplexType)
        # ... implement other methods ...

    OpaqueRegistry.register(MyHandler())

================================================================================
TESTING
================================================================================

Test files:
- test_opaque_keras.py: Core Keras handler tests
- test_opaque_pytorch.py: Core PyTorch handler tests
- test_opaque_keras_gaps.py: Documents Keras limitations (many now fixed)
- test_opaque_pytorch_gaps.py: Documents PyTorch limitations
- test_keras_deepcopy.py: Keras deepcopy integration tests
- test_pytorch_diff.py: PyTorch diff comparison tests
"""

import types
import random
import inspect
import functools
import contextlib
import dis
from abc import ABC, abstractmethod
from typing import Any, Optional, List, Tuple, Dict
import numpy as np


class OpaqueHandler(ABC):
    """
    Handler for objects that should not be deeply traversed.

    Implementations define how to:
    - Check if an object can be checkpointed
    - Extract mutable state (including custom attributes)
    - Create copies with given state
    - Compare states for equality
    - Return attributes that should be traversed for alias detection
    """

    @abstractmethod
    def can_handle(self, obj: Any) -> bool:
        """Return True if this handler applies to obj."""
        pass

    @abstractmethod
    def is_checkpointable(self, obj: Any) -> Tuple[bool, Optional[str]]:
        """
        Check if object can be checkpointed.

        Returns:
            Tuple of (can_checkpoint, error_message_if_not)
        """
        pass

    @abstractmethod
    def get_mutable_state(self, obj: Any) -> Any:
        """
        Extract the mutable state that needs to be copied.

        The returned state should be fully independent (deep copied)
        so that mutations to the original don't affect the state.

        This should include:
        - Framework-specific state (weights, parameters)
        - Custom user-defined attributes on the object
        """
        pass

    @abstractmethod
    def copy_with_state(self, obj: Any, state: Any, memo: dict) -> Any:
        """
        Create a copy of obj with the given state.

        The copy should:
        - Share immutable structure with original where possible
        - Have independent mutable state from the provided state
        - Restore custom user-defined attributes
        - Be registered in memo to handle circular references
        """
        pass

    @abstractmethod
    def states_equal(self, state1: Any, state2: Any) -> bool:
        """Compare two states for equality."""
        pass

    def get_alias_id(self, obj: Any) -> int:
        """
        Return a single ID to represent this object in alias tracking.

        Default: use the object's id(). Opaque objects are treated as atomic,
        so we don't recurse into their internals.
        """
        return id(obj)

    def get_traversable_attrs(self, obj: Any) -> Dict[str, Any]:
        """
        Return custom attributes that should be traversed for alias detection.

        These are user-defined attributes that may contain references to other
        objects in the namespace. They should be traversed to detect aliasing,
        even though the internal framework structure is skipped.

        Returns:
            Dict mapping attribute name/path to attribute value.
            Default: empty dict (fully opaque, no traversal).
        """
        return {}


class OpaqueRegistry:
    """
    Registry of handlers for opaque objects.

    Handlers are checked in registration order. First matching handler wins.
    """

    _handlers: List[OpaqueHandler] = []
    _initialized: bool = False

    @classmethod
    def _ensure_initialized(cls):
        """Lazily initialize handlers to avoid import-time side effects."""
        if cls._initialized:
            return
        cls._initialized = True

        # Register built-in handlers
        # Keras handler is registered lazily when first Keras object is seen
        # to avoid importing TensorFlow at module load time

    @classmethod
    def register(cls, handler: OpaqueHandler):
        """Register a handler. Earlier handlers take priority."""
        cls._handlers.append(handler)

    @classmethod
    def get_handler(cls, obj: Any) -> Optional[OpaqueHandler]:
        """Get the handler for an object, or None if not opaque."""
        cls._ensure_initialized()

        # Check if this looks like a Keras model and register handler if needed
        _maybe_register_keras_handler(obj)

        # Check if this looks like a PyTorch model and register handler if needed
        _maybe_register_pytorch_handler(obj)

        # Check if this looks like a known ML library object (catboost, xgboost,
        # lightgbm, shap, sklearn) and register alias-only handler if needed
        _maybe_register_ml_handler(obj)

        for handler in cls._handlers:
            if handler.can_handle(obj):
                return handler
        return None

    @classmethod
    def is_opaque(cls, obj: Any) -> bool:
        """Check if an object is opaque (has a registered handler)."""
        return cls.get_handler(obj) is not None

    @classmethod
    def clear(cls):
        """Clear all handlers. Mainly for testing."""
        cls._handlers = []
        cls._initialized = False


# =============================================================================
# Keras Model Handler
# =============================================================================

# Keras internal attributes that should NOT be captured as custom state
KERAS_MODEL_INTERNALS = frozenset({
    # Core Keras model attributes
    'layers', 'inputs', 'outputs', 'input', 'output',
    'input_spec', 'output_names', 'input_names',
    'built', 'trainable', 'dtype', 'name',
    'optimizer', 'loss', 'metrics', 'compiled_loss', 'compiled_metrics',
    'distribute_strategy', 'run_eagerly', 'jit_compile',
    # Training-related
    'history', 'stop_training',
    # Common attribute names that are Keras-managed
    'supports_masking', 'stateful', 'dynamic',
    # Methods Keras 3 wraps per instance (Layer.__new__), so they sit in __dict__
    'build', 'quantize',
    # Compiled step functions Keras caches on the model by fit/evaluate/predict
    'train_function', 'test_function', 'predict_function',
})

KERAS_LAYER_INTERNALS = frozenset({
    # Core layer attributes
    'kernel', 'bias', 'weights', 'trainable_weights', 'non_trainable_weights',
    'input_spec', 'built', 'trainable', 'dtype', 'name',
    'supports_masking', 'stateful', 'dynamic',
    # Recurrent layer specifics
    'states', 'cell', 'return_sequences', 'return_state',
    # Methods Keras 3 wraps per instance (Layer.__new__), so they sit in __dict__
    'build', 'quantize',
    # Compiled step functions Keras caches on the model by fit/evaluate/predict
    'train_function', 'test_function', 'predict_function',
})


def is_keras_model(obj: Any) -> bool:
    """Is ``obj`` a Keras model, of Keras's own or a user-defined class? Does not import Keras."""
    models = [base for base in type(obj).__mro__ if base.__name__ in ('Model', 'Sequential')]
    return bool(models) and (_is_keras_class(type(obj)) or any(map(_is_keras_class, models)))


def _is_keras_class(cls: type) -> bool:
    module = getattr(cls, '__module__', None)
    return isinstance(module, str) and module.startswith(('keras', 'tensorflow.keras', 'tf_keras'))


def has_user_keras_classes(model: Any) -> bool:
    """Is the model, or a layer in it, of a class defined outside Keras?"""
    if not _is_keras_class(type(model)):
        return True
    return any(not _is_keras_class(type(layer)) for layer in model._flatten_layers())


def _holds_keras_parts(value: Any) -> bool:
    """Is ``value``, or anything in the container ``value``, a layer, variable or metric?"""
    if isinstance(value, dict):
        return any(_holds_keras_parts(v) for v in value.values())
    if isinstance(value, (list, tuple, set)):
        return any(_holds_keras_parts(v) for v in value)
    return any(base.__name__ in ('Layer', 'Variable', 'KerasVariable', 'Metric', 'SeedGenerator', 'BaseOptimizer')
               and _is_keras_class(base) for base in type(value).__mro__)


def _stored_attribute_names(code) -> set:
    """Names assigned as attributes (``x.name = ...``) anywhere in a code object."""
    names = {i.argval for i in dis.get_instructions(code) if i.opname == "STORE_ATTR"}
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            names |= _stored_attribute_names(const)
    return names


@functools.lru_cache(maxsize=None)
def _keras_assigned_attributes(cls: type) -> frozenset:
    """
    Attribute names that Keras's own code assigns on instances of ``cls``.

    Keras keeps its configuration and caches in public instance attributes
    (``units``, ``kernel_initializer``, ``supports_jit``, ``predict_function``),
    and the set differs by version and by layer type. Reading the names out of
    the Keras classes in the MRO separates them from attributes the user added,
    without listing them by hand. Classes outside Keras are not read, so the
    attributes of a user's own layer class count as custom.
    """
    names = set()
    for base in cls.__mro__:
        if not (base.__module__ or "").startswith(("keras", "tensorflow.keras")):
            continue
        for member in vars(base).values():
            if isinstance(member, property):
                functions = [member.fget, member.fset]
            else:
                functions = [getattr(member, "__func__", member)]
            for function in functions:
                try:
                    function = inspect.unwrap(function)
                except ValueError:
                    continue
                code = getattr(function, "__code__", None)
                if code is not None:
                    names |= _stored_attribute_names(code)
    return frozenset(names)


def _keras_custom_attributes(obj: Any, internals: frozenset) -> Dict[str, Any]:
    """The public attributes of a Keras model or layer that the user added."""
    assigned = _keras_assigned_attributes(type(obj))
    return {key: value for key, value in obj.__dict__.items()
            if not key.startswith('_') and key not in internals and key not in assigned}


def _untracked(value: Any) -> Any:
    """
    Plain list/dict/set for the Tracked* containers Keras 3 stores in place of an
    assigned one. The wrappers refer to the model's tracker, whose object ids
    differ between any two models; Keras wraps again on assignment to the copy.
    """
    if type(value).__name__ in ('TrackedList', 'TrackedDict', 'TrackedSet'):
        if isinstance(value, dict):
            return {k: _untracked(v) for k, v in value.items()}
        return (list if isinstance(value, list) else set)(_untracked(v) for v in value)
    if type(value) in (list, tuple):
        return type(value)(_untracked(v) for v in value)
    if type(value) is dict:
        return {k: _untracked(v) for k, v in value.items()}
    return value


def keras_optimizer_state(model: Any) -> Optional[Dict[str, Any]]:
    """Configuration and variable values of a compiled model's optimizer, or None."""
    optimizer = getattr(model, 'optimizer', None)
    if optimizer is None:
        return None
    if hasattr(optimizer, 'get_weights'):  # Keras 2
        values = [np.array(w) for w in optimizer.get_weights()]
    else:
        values = [np.array(v) for v in optimizer.variables]
    return {'config': optimizer.get_config(), 'built': bool(getattr(optimizer, 'built', values)),
            'weights': values}


def _keras_values_equal(a: Any, b: Any) -> bool:
    """Equality for captured attributes; arrays are compared by content."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_keras_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and type(a) is type(b):
        return len(a) == len(b) and all(map(_keras_values_equal, a, b))
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        return np.array_equal(a, b)
    return bool(a == b)


class KerasModelHandler(OpaqueHandler):
    """
    Handler for Keras Sequential and Functional models.

    Keras models have millions of internal TensorFlow objects for tracking,
    but only the weights actually change during training. This handler:

    1. Rejects unbuilt models (architecture not frozen yet)
    2. Extracts weights via get_weights() for checkpointing
    3. Captures custom user-defined attributes on model and layers
    4. Creates copies via clone_model() + set_weights() + restore custom attrs
    5. Compares models by weight and custom attribute equality
    """

    def can_handle(self, obj: Any) -> bool:
        """Check if obj is a Keras model."""
        return is_keras_model(obj)

    def is_checkpointable(self, obj: Any) -> Tuple[bool, Optional[str]]:
        """Check if model is built and can be checkpointed."""
        if not hasattr(obj, 'built'):
            return False, "Object does not have 'built' attribute"

        if not obj.built:
            return False, (
                f"Keras model '{type(obj).__name__}' is not built. "
                "Call model.build(input_shape) or run model.fit()/model.predict() first."
            )

        return True, None

    def _capture_custom_dict(self, obj: Any, internals: frozenset, obj_desc: str = "model") -> Dict[str, Any]:
        """
        Capture custom attributes from an object's __dict__.

        Filters out:
        - Private attributes (starting with _)
        - Known framework internals and attributes Keras's own code assigns

        Raises:
            TypeError: If any custom attribute cannot be deepcopied
        """
        from flowbook.kernel_support.deepcopy import deepcopy as flowbook_deepcopy

        captured = {}
        for key, value in _keras_custom_attributes(obj, internals).items():
            if _holds_keras_parts(value):
                continue  # covered by the layers and weights
            # Attempt to deep copy - fail if not possible
            try:
                captured[key] = flowbook_deepcopy(_untracked(value), {})
            except Exception as e:
                raise TypeError(
                    f"Cannot checkpoint Keras {obj_desc}: custom attribute '{key}' "
                    f"(type: {type(value).__name__}) is not serializable. "
                    f"Remove or replace this attribute before checkpointing. "
                    f"Original error: {e}"
                ) from e

        return captured

    def _capture_model_dict(self, model: Any) -> Dict[str, Any]:
        """Capture custom attributes from model's __dict__."""
        return self._capture_custom_dict(model, KERAS_MODEL_INTERNALS)

    def _capture_layer_dicts(self, model: Any) -> List[Dict[str, Any]]:
        """Capture custom attributes from each layer's __dict__."""
        layer_dicts = []
        if hasattr(model, 'layers'):
            for i, layer in enumerate(model.layers):
                layer_name = getattr(layer, 'name', f'layer_{i}')
                layer_dicts.append(
                    self._capture_custom_dict(layer, KERAS_LAYER_INTERNALS, f"layer '{layer_name}'")
                )
        return layer_dicts

    def get_mutable_state(self, obj: Any) -> Dict[str, Any]:
        """
        Extract weights, optimizer state, and custom attributes.

        Returns dict with:
        - 'weights': list of numpy arrays (deep copied)
        - 'optimizer_weights': optimizer state if compiled, else None
        - 'optimizer_config', 'compile_args': to compile the copy the same way
        - 'variables': every variable, including dropout seeds
        - 'input_shape': for rebuilding
        - 'model_dict': custom model-level attributes
        - 'layer_dicts': custom layer-level attributes
        """
        # Deep copy weights (they're numpy arrays)
        weights = obj.get_weights()
        state = {
            'weights': [w.copy() for w in weights],
            'input_shape': obj.input_shape,
            'optimizer_weights': None,
            'optimizer_config': None,
            'compile_args': None,
            # Custom attributes
            'model_dict': self._capture_model_dict(obj),
            'layer_dicts': self._capture_layer_dicts(obj),
        }

        # Random seeds (dropout) and the like, which get_weights() leaves out
        state['variables'] = [np.array(v) for v in getattr(obj, 'variables', [])]

        # Capture optimizer state if model is compiled
        optimizer = keras_optimizer_state(obj)
        if optimizer is not None:
            state['optimizer_config'] = optimizer['config']
            if optimizer['built']:
                state['optimizer_weights'] = optimizer['weights']
            state['compile_args'] = self._compile_args(obj)

        return state

    @staticmethod
    def _compile_args(model: Any) -> Dict[str, Any]:
        """The arguments of the model's compile() call, except the optimizer."""
        compile_config = getattr(model, '_compile_config', None)
        recorded = getattr(compile_config, 'config', None)
        if recorded is None:  # Keras 2
            return {'loss': model.loss, 'metrics': [m.name for m in model.metrics] or None}
        return {key: value for key, value in recorded.items() if key != 'optimizer'}

    @staticmethod
    def _fresh_metrics(value: Any) -> Any:
        """Metric objects accumulate state, so the copy gets its own."""
        if isinstance(value, dict):
            return {k: KerasModelHandler._fresh_metrics(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return type(value)(KerasModelHandler._fresh_metrics(v) for v in value)
        if hasattr(value, 'update_state') and hasattr(value, 'get_config'):
            return type(value).from_config(value.get_config())
        return value

    def copy_with_state(self, obj: Any, state: Dict[str, Any], memo: dict) -> Any:
        """
        Create a copy by cloning architecture and applying saved state.

        Strategy:
        1. Clone the model architecture (shares layer class definitions)
        2. Build with same input shape
        3. Set weights from state
        4. Restore custom model and layer attributes
        5. Optionally restore optimizer state
        """
        from flowbook.kernel_support.deepcopy import deepcopy as flowbook_deepcopy

        obj_id = id(obj)
        if obj_id in memo:
            return memo[obj_id]

        # Import here to avoid loading TensorFlow at module import time
        try:
            from tensorflow.keras.models import clone_model
        except ImportError:
            from keras.models import clone_model

        # A distributed model's copy belongs to the same strategy
        strategy = getattr(obj, '_distribute_strategy', None)
        scope = strategy.scope() if strategy is not None else contextlib.nullcontext()

        # Clone architecture (fast - just recreates layer structure). Keras draws
        # initializer seeds from Python's generator; the user's sequence must not move.
        python_random_state = random.getstate()
        try:
            with scope:
                model_copy = clone_model(obj)
                # Build with same input shape
                if state['input_shape'] is not None and not model_copy.built:
                    model_copy.build(state['input_shape'])
        finally:
            random.setstate(python_random_state)

        # Restore weights
        model_copy.set_weights(state['weights'])
        variables = list(getattr(model_copy, 'variables', []))
        if [tuple(v.shape) for v in variables] == [v.shape for v in state['variables']]:
            for variable, value in zip(variables, state['variables']):
                variable.assign(value)

        # Register in memo before restoring custom attrs
        memo[obj_id] = model_copy

        # Restore custom model-level attributes
        if state.get('model_dict'):
            for key, value in state['model_dict'].items():
                try:
                    setattr(model_copy, key, flowbook_deepcopy(value, {}))
                except Exception:
                    pass

        # Restore custom layer-level attributes
        if state.get('layer_dicts') and hasattr(model_copy, 'layers'):
            for i, layer_dict in enumerate(state['layer_dicts']):
                if i < len(model_copy.layers):
                    for key, value in layer_dict.items():
                        try:
                            setattr(model_copy.layers[i], key, flowbook_deepcopy(value, {}))
                        except Exception:
                            pass

        if state.get('optimizer_config') is not None:
            self._restore_compiled(obj, model_copy, state)

        return model_copy

    def _restore_compiled(self, obj: Any, model_copy: Any, state: Dict[str, Any]) -> None:
        """Compile the copy as the original was and restore the optimizer's variables."""
        optimizer = type(obj.optimizer).from_config(state['optimizer_config'])
        compile_args = {key: self._fresh_metrics(value) if 'metrics' in key else value
                        for key, value in state['compile_args'].items()}
        model_copy.compile(optimizer=optimizer, **compile_args)
        values = state['optimizer_weights']
        if values is None:
            return
        if hasattr(optimizer, 'get_weights'):  # Keras 2
            optimizer.build(model_copy.trainable_variables)
            optimizer.set_weights(values)
            return
        # The slots belong to the variables the optimizer was built for, which are not
        # the currently trainable ones if a layer was frozen or unfrozen since
        counterpart = {id(v): c for v, c in zip(obj.variables, model_copy.variables, strict=True)}
        model_copy.optimizer.build([counterpart[id(v)] for v in obj.optimizer._trainable_variables])
        for variable, value in zip(model_copy.optimizer.variables, values, strict=True):
            variable.assign(value)

    def states_equal(self, state1: Dict[str, Any], state2: Dict[str, Any]) -> bool:
        """Compare weights and custom attributes for equality."""
        # Compare weights
        weights1 = state1['weights']
        weights2 = state2['weights']

        if len(weights1) != len(weights2):
            return False

        for w1, w2 in zip(weights1, weights2):
            if w1.shape != w2.shape:
                return False
            if not np.allclose(w1, w2, rtol=1e-5, atol=1e-8):
                return False

        return (_keras_values_equal(state1.get('model_dict'), state2.get('model_dict'))
                and _keras_values_equal(state1.get('layer_dicts'), state2.get('layer_dicts')))

    def get_traversable_attrs(self, obj: Any) -> Dict[str, Any]:
        """
        Return custom attributes that should be traversed for alias detection.

        These are user-defined attributes on the model and its layers that
        may contain references to objects in the notebook namespace.
        """
        attrs = {}

        attrs.update(_keras_custom_attributes(obj, KERAS_MODEL_INTERNALS))
        for i, layer in enumerate(getattr(obj, 'layers', ())):
            for key, value in _keras_custom_attributes(layer, KERAS_LAYER_INTERNALS).items():
                attrs[f"layers[{i}].{key}"] = value

        return attrs


# =============================================================================
# Lazy Registration
# =============================================================================

_keras_handler_registered = False


def _maybe_register_keras_handler(obj: Any) -> None:
    """Register Keras handler if obj looks like a Keras model."""
    global _keras_handler_registered
    if _keras_handler_registered:
        return

    if is_keras_model(obj):
        OpaqueRegistry.register(KerasModelHandler())
        _keras_handler_registered = True


def reset_keras_handler():
    """Reset Keras handler registration. For testing."""
    global _keras_handler_registered
    _keras_handler_registered = False


# =============================================================================
# PyTorch Model Handler
# =============================================================================

# PyTorch internal attributes that should NOT be captured as custom state
PYTORCH_MODULE_INTERNALS = frozenset({
    # Core nn.Module attributes
    'training', 'forward',
    # Parameter/buffer related (managed by state_dict)
    'weight', 'bias',
})


class PyTorchModelHandler(OpaqueHandler):
    """
    Handler for PyTorch nn.Module objects.

    PyTorch models are simpler than Keras in some ways:
    - copy.deepcopy() works directly (unlike Keras)
    - state_dict() captures all parameters and buffers

    But have unique challenges:
    - Lazy modules that aren't initialized
    - Device management (CPU/GPU)
    - DataParallel wrappers
    - Forward/backward hooks (not serializable)

    This handler:
    1. Rejects uninitialized lazy modules
    2. Extracts state via state_dict() + custom attributes
    3. Creates copies via deepcopy + load_state_dict
    4. Preserves training mode and device placement
    """

    def can_handle(self, obj: Any) -> bool:
        """Check if obj is a PyTorch nn.Module.

        Handles both built-in torch modules (nn.Linear, nn.Sequential, etc.)
        and custom subclasses defined in user code.
        """
        # Check MRO for nn.Module base class
        # This handles both torch modules and custom subclasses
        for base in type(obj).__mro__:
            base_module = getattr(base, '__module__', '') or ''
            if base.__name__ == 'Module' and 'torch.nn' in base_module:
                return True

        return False

    def _is_scripted(self, obj: Any) -> bool:
        """Check if obj is a TorchScript (JIT compiled) model."""
        cls_name = type(obj).__name__
        # ScriptModule, RecursiveScriptModule, etc.
        if 'Script' in cls_name:
            return True
        # Check module path
        module = getattr(type(obj), '__module__', '') or ''
        if 'torch.jit' in module:
            return True
        return False

    def _is_quantized(self, obj: Any) -> bool:
        """Check if obj is a quantized model."""
        module = getattr(type(obj), '__module__', '') or ''
        if 'torch.ao.quantization' in module or 'torch.quantization' in module:
            return True
        # Check for quantized submodules
        for name, submodule in obj.named_modules():
            submodule_name = type(submodule).__name__
            # Common quantized layer patterns
            if any(q in submodule_name for q in ['Quantized', 'QLinear', 'QConv']):
                return True
        return False

    def _is_data_parallel(self, obj: Any) -> bool:
        """Check if obj is a DataParallel or DistributedDataParallel wrapper."""
        cls_name = type(obj).__name__
        return cls_name in ('DataParallel', 'DistributedDataParallel')

    def is_checkpointable(self, obj: Any) -> Tuple[bool, Optional[str]]:
        """
        Check if model is ready for checkpointing.

        Rejects:
        - JIT/scripted models (TorchScript)
        - Quantized models
        - DataParallel/DistributedDataParallel wrappers
        - Models with uninitialized lazy modules
        """
        # Check for JIT/scripted models
        if self._is_scripted(obj):
            return False, (
                f"TorchScript (JIT) models are not supported. "
                "Checkpoint the original nn.Module before scripting, or use "
                "torch.jit.save/torch.jit.load for TorchScript models."
            )

        # Check for quantized models
        if self._is_quantized(obj):
            return False, (
                f"Quantized models are not supported. "
                "Checkpoint the model before quantization, or use "
                "torch.save/torch.load for quantized models."
            )

        # Check for DataParallel wrappers
        if self._is_data_parallel(obj):
            return False, (
                f"DataParallel/DistributedDataParallel wrappers are not supported. "
                "Checkpoint the underlying model instead: use model.module for "
                "checkpointing, then re-wrap after restore."
            )

        # Check for uninitialized lazy modules in any submodule
        for name, module in obj.named_modules():
            if hasattr(module, 'has_uninitialized_params'):
                try:
                    if module.has_uninitialized_params():
                        return False, (
                            f"PyTorch model has uninitialized lazy module '{name}'. "
                            "Call model(sample_input) to initialize all lazy layers first."
                        )
                except Exception:
                    pass

        return True, None

    def _get_device(self, obj: Any) -> Optional[str]:
        """Get the device of the first parameter, or None if no params."""
        try:
            first_param = next(obj.parameters(), None)
            if first_param is not None:
                return str(first_param.device)
        except StopIteration:
            pass
        return None

    def _capture_custom_dict(self, obj: Any) -> Dict[str, Any]:
        """
        Capture custom attributes from a module's __dict__.

        Filters out:
        - Private attributes (starting with _)
        - Known framework internals

        Raises:
            TypeError: If any custom attribute cannot be deepcopied
        """
        from flowbook.kernel_support.deepcopy import deepcopy as flowbook_deepcopy

        captured = {}
        for key, value in obj.__dict__.items():
            # Skip private/internal PyTorch attributes
            if key.startswith('_'):
                continue
            # Skip known internals
            if key in PYTORCH_MODULE_INTERNALS:
                continue
            # Attempt to deep copy - fail if not possible
            try:
                captured[key] = flowbook_deepcopy(value, {})
            except Exception as e:
                raise TypeError(
                    f"Cannot checkpoint PyTorch model: custom attribute '{key}' "
                    f"(type: {type(value).__name__}) is not serializable. "
                    f"Remove or replace this attribute before checkpointing. "
                    f"Original error: {e}"
                ) from e

        return captured

    def _capture_submodule_dicts(self, model: Any) -> Dict[str, Dict[str, Any]]:
        """Capture custom attributes from all named submodules."""
        from flowbook.kernel_support.deepcopy import deepcopy as flowbook_deepcopy

        submodule_dicts = {}
        for name, module in model.named_modules():
            if name == '':  # Skip root module (handled by model_dict)
                continue

            # Capture custom attrs for this submodule
            captured = {}
            for key, value in module.__dict__.items():
                if key.startswith('_'):
                    continue
                if key in PYTORCH_MODULE_INTERNALS:
                    continue
                try:
                    captured[key] = flowbook_deepcopy(value, {})
                except Exception as e:
                    raise TypeError(
                        f"Cannot checkpoint PyTorch model: custom attribute '{name}.{key}' "
                        f"(type: {type(value).__name__}) is not serializable. "
                        f"Remove or replace this attribute before checkpointing. "
                        f"Original error: {e}"
                    ) from e

            if captured:  # Only store if there are custom attrs
                submodule_dicts[name] = captured

        return submodule_dicts

    def get_mutable_state(self, obj: Any) -> Dict[str, Any]:
        """
        Extract state_dict, training mode, device, and custom attributes.

        Returns dict with:
        - 'state_dict': model parameters and buffers (cloned tensors)
        - 'training': training mode flag
        - 'device': device of first parameter
        - 'model_dict': custom model-level attributes
        - 'submodule_dicts': custom submodule attributes
        """
        # Clone state_dict tensors to ensure independence
        state_dict = {}
        for key, tensor in obj.state_dict().items():
            state_dict[key] = tensor.clone().detach().cpu()

        return {
            'state_dict': state_dict,
            'training': obj.training,
            'device': self._get_device(obj),
            'model_dict': self._capture_custom_dict(obj),
            'submodule_dicts': self._capture_submodule_dicts(obj),
        }

    def copy_with_state(self, obj: Any, state: Dict[str, Any], memo: dict) -> Any:
        """
        Create a copy of the PyTorch model with the given state.

        Strategy:
        1. Use copy.deepcopy() for architecture (works for PyTorch)
        2. Load state_dict
        3. Restore training mode
        4. Restore device placement
        5. Restore custom attributes
        """
        import copy as stdlib_copy
        from flowbook.kernel_support.deepcopy import deepcopy as flowbook_deepcopy

        obj_id = id(obj)
        if obj_id in memo:
            return memo[obj_id]

        # Import torch here to avoid loading at module import time
        import torch

        # Deep copy creates independent model with same architecture
        model_copy = stdlib_copy.deepcopy(obj)

        # Register in memo early
        memo[obj_id] = model_copy

        # Convert state_dict tensors back and load
        converted_state_dict = {}
        for key, tensor in state['state_dict'].items():
            converted_state_dict[key] = tensor.clone()
        model_copy.load_state_dict(converted_state_dict)

        # Restore training mode
        if state['training']:
            model_copy.train()
        else:
            model_copy.eval()

        # Restore device if specified
        if state['device'] is not None:
            try:
                model_copy.to(state['device'])
            except Exception:
                pass  # Device restoration is best-effort

        # Restore custom model-level attributes
        if state.get('model_dict'):
            for key, value in state['model_dict'].items():
                try:
                    setattr(model_copy, key, flowbook_deepcopy(value, {}))
                except Exception:
                    pass

        # Restore custom submodule attributes
        if state.get('submodule_dicts'):
            named_modules = dict(model_copy.named_modules())
            for name, module_dict in state['submodule_dicts'].items():
                if name in named_modules:
                    submodule = named_modules[name]
                    for key, value in module_dict.items():
                        try:
                            setattr(submodule, key, flowbook_deepcopy(value, {}))
                        except Exception:
                            pass

        return model_copy

    def states_equal(self, state1: Dict[str, Any], state2: Dict[str, Any]) -> bool:
        """Compare PyTorch model states for equality."""
        import torch

        # Compare state_dicts
        sd1 = state1['state_dict']
        sd2 = state2['state_dict']

        if set(sd1.keys()) != set(sd2.keys()):
            return False

        for key in sd1.keys():
            t1, t2 = sd1[key], sd2[key]
            if t1.shape != t2.shape:
                return False
            if t1.dtype != t2.dtype:
                return False
            if not torch.allclose(t1.float(), t2.float(), rtol=1e-5, atol=1e-8):
                return False

        # Compare training mode
        if state1['training'] != state2['training']:
            return False

        # Compare custom model attributes
        if state1.get('model_dict') != state2.get('model_dict'):
            return False

        # Compare custom submodule attributes
        if state1.get('submodule_dicts') != state2.get('submodule_dicts'):
            return False

        return True

    def get_traversable_attrs(self, obj: Any) -> Dict[str, Any]:
        """
        Return custom attributes that should be traversed for alias detection.

        These are user-defined attributes on the module and its submodules
        that may contain references to objects in the notebook namespace.
        """
        attrs = {}

        # Model-level custom attributes
        for key, value in obj.__dict__.items():
            if key.startswith('_'):
                continue
            if key in PYTORCH_MODULE_INTERNALS:
                continue
            attrs[key] = value

        # Submodule custom attributes
        for name, module in obj.named_modules():
            if name == '':
                continue
            for key, value in module.__dict__.items():
                if key.startswith('_'):
                    continue
                if key in PYTORCH_MODULE_INTERNALS:
                    continue
                attrs[f"{name}.{key}"] = value

        return attrs


# =============================================================================
# PyTorch Lazy Registration
# =============================================================================

_pytorch_handler_registered = False


def _maybe_register_pytorch_handler(obj: Any) -> None:
    """Register PyTorch handler if obj looks like a PyTorch nn.Module."""
    global _pytorch_handler_registered
    if _pytorch_handler_registered:
        return

    module = type(obj).__module__ or ""
    if module.startswith("torch"):
        # Check MRO for nn.Module base class
        for base in type(obj).__mro__:
            base_module = getattr(base, '__module__', '') or ''
            if base.__name__ == 'Module' and 'torch.nn' in base_module:
                OpaqueRegistry.register(PyTorchModelHandler())
                _pytorch_handler_registered = True
                return


def reset_pytorch_handler():
    """Reset PyTorch handler registration. For testing."""
    global _pytorch_handler_registered
    _pytorch_handler_registered = False


# =============================================================================
# ML Model Handler (alias-only)
# =============================================================================
#
# Handles ML library objects that have deeply nested __dict__ hierarchies
# which cause expensive alias traversal but don't need full opaque handling
# (deepcopy/diff already handled by their respective dispatch tables).
#
# Covered types (matching deepcopy.py dispatch):
# - CatBoost: CatBoostRegressor, CatBoostClassifier, CatBoostRanker, Pool
# - XGBoost: XGBRegressor, XGBClassifier, XGBRanker, XGBRFRegressor, XGBRFClassifier
# - LightGBM: LGBMRegressor, LGBMClassifier, LGBMRanker, LGBMModel
# - SHAP: Explanation, TreeExplainer
# - sklearn: TargetEncoder, StackingRegressor, StackingClassifier

# Module prefixes and class names for each library
_ML_LIBRARY_SPECS: Dict[str, set] = {
    'catboost': {
        'CatBoostRegressor', 'CatBoostClassifier', 'CatBoostRanker',
        'Pool', '_PoolBase',
    },
    'xgboost': {
        'XGBRegressor', 'XGBClassifier', 'XGBRanker',
        'XGBRFRegressor', 'XGBRFClassifier',
    },
    'lightgbm': {
        'LGBMRegressor', 'LGBMClassifier', 'LGBMRanker', 'LGBMModel',
    },
    'shap': {
        'Explanation', 'TreeExplainer',
    },
    'sklearn': {
        'TargetEncoder', 'StackingRegressor', 'StackingClassifier',
    },
}


class MLModelOpaqueHandler(OpaqueHandler):
    """
    Alias-only opaque handler for ML library objects.

    These objects have deeply nested __dict__ structures (model internals,
    fitted state, etc.) that cause O(100K+) object traversal during alias
    collection, but their internals never alias with user notebook variables.

    This handler short-circuits _collect_reachable_ids at the top level,
    reducing alias:collect from ~700ms to ~2ms for namespaces with ML models.

    Deepcopy and diff are handled by existing dispatch tables in deepcopy.py
    and diff.py respectively — this handler only participates in alias detection.
    """

    def can_handle(self, obj: Any) -> bool:
        """Check if obj is a known ML library object by module and class name."""
        cls = type(obj)
        module = getattr(cls, '__module__', '') or ''
        class_name = cls.__name__

        for module_prefix, class_names in _ML_LIBRARY_SPECS.items():
            if module_prefix in module and class_name in class_names:
                return True

        return False

    def is_checkpointable(self, obj: Any) -> Tuple[bool, Optional[str]]:
        """ML objects are checkpointable via deepcopy dispatch, not opaque handler."""
        return True, None

    def get_mutable_state(self, obj: Any) -> Any:
        """Not used — deepcopy.py handles checkpointing for these types."""
        raise NotImplementedError(
            "MLModelOpaqueHandler is alias-only. "
            "Checkpointing is handled by deepcopy.py dispatch."
        )

    def copy_with_state(self, obj: Any, state: Any, memo: dict) -> Any:
        """Not used — deepcopy.py handles copying for these types."""
        raise NotImplementedError(
            "MLModelOpaqueHandler is alias-only. "
            "Copying is handled by deepcopy.py dispatch."
        )

    def states_equal(self, state1: Any, state2: Any) -> bool:
        """Not used — diff.py handles comparison for these types."""
        raise NotImplementedError(
            "MLModelOpaqueHandler is alias-only. "
            "Comparison is handled by diff.py dispatch."
        )

    def get_traversable_attrs(self, obj: Any) -> Dict[str, Any]:
        """No traversal — ML model internals don't alias notebook variables."""
        return {}


_ml_handler_registered = False


def _maybe_register_ml_handler(obj: Any) -> None:
    """Register ML model handler if obj looks like a known ML library object."""
    global _ml_handler_registered
    if _ml_handler_registered:
        return

    module = getattr(type(obj), '__module__', '') or ''
    for module_prefix in _ML_LIBRARY_SPECS:
        if module_prefix in module:
            OpaqueRegistry.register(MLModelOpaqueHandler())
            _ml_handler_registered = True
            return


def reset_ml_handler():
    """Reset ML handler registration. For testing."""
    global _ml_handler_registered
    _ml_handler_registered = False
