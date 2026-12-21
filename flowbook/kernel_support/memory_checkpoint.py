"""
MemoryCheckpoint management for kernel state snapshots.

This module provides functionality to save and restore kernel namespace state,
enabling features like undo, state comparison, and reproducible execution.

================================================================================
                              DESIGN DOCUMENT
================================================================================

1. OVERVIEW
-----------
The checkpoint module implements a snapshotting system for Jupyter kernel
namespaces. It allows saving the complete state of user-defined variables
at any point during execution and restoring them later. This enables:

  - Undo/Redo functionality for notebook execution
  - State comparison between execution points (via diff)
  - Reproducible execution by resetting to known states
  - Debugging by inspecting historical variable values
  - Speculative execution with easy rollback

The core challenge is creating true deep copies of complex Python objects
while maintaining reasonable performance for large data science workloads.


2. CRITICAL LIMITATIONS (READ THIS FIRST!)
-------------------------------------------
Before using checkpoints, be aware of these fundamental limitations:

❌ CLASS VARIABLES ARE NOT RESTORED (Section 8.4)
   - User-defined classes can be checkpointed
   - BUT mutable class variables (class-level attributes) will NOT be restored
   - Only instance attributes are properly checkpointed
   - Workaround: Use instance attributes instead of class variables
   - Example of what DOESN'T work:
       class Counter:
           count = 0  # ← This won't be restored!
       cp.save('before', user_ns)
       Counter.count = 100
       cp.restore('before', user_ns)
       # Counter.count is STILL 100 (not restored to 0)

⚠️  NOT THREAD-SAFE
   - Concurrent save/restore operations will corrupt data
   - Use external locking if checkpointing from multiple threads

⚠️  MATPLOTLIB OBJECTS EXCLUDED (Section 8.2)
   - Matplotlib figures, axes, etc. are automatically filtered out
   - They cannot be reliably deep copied

⚠️  GENERATORS & ITERATORS MAY FAIL (Section 7.7)
   - Generators cannot be pickled (maintain execution state)
   - Iterators may produce unexpected results after restore
   - These will be tracked in the "removed" dictionary


3. ARCHITECTURE
---------------
Key Components:

  MemoryCheckpoint          - Single snapshot containing deep-copied namespace
  MemoryCheckpoints         - Manager for multiple named checkpoints
  filter_user_namespace() - Filters namespace to user-defined variables
  deepcopy module     - Custom deepcopy with pandas/function support

Data Flow:
  user_ns → filter → deep copy → MemoryCheckpoint
  MemoryCheckpoint → deep copy → user_ns (on restore)

Dependency Graph:
  checkpoint.py
    ├── deepcopy.py      - Custom deepcopy implementation
    ├── diff.py          - Structured comparison between checkpoints
    ├── extended_types.py - TypeModel generation for reporting
    └── output.py        - Logging and timing utilities


3. DESIGN GOALS
---------------
  a) Correctness: Mutations to restored variables must NOT affect the
     stored checkpoint. Conversely, mutations to the live namespace
     must NOT affect stored checkpoints.

  b) Performance: Checkpointing should be fast enough for interactive use.
     Target: <1s for typical data science notebooks (DataFrames up to ~1M rows).

  c) Memory Efficiency: Use copy-on-write for non-object DataFrame/Series
     columns to minimize memory overhead until mutation occurs.

  d) Transparency: Users shouldn't need to understand checkpointing internals.
     Variable behavior should be identical before/after checkpoint/restore.


4. DESIGN DECISIONS & RATIONALE
-------------------------------

4.1 Custom Deepcopy Module
---------------------------
Problem: Python's copy.deepcopy() doesn't handle pandas objects optimally.
  - DataFrames need special handling for object dtype columns
  - Series need special handling for object dtype
  - Functions need closure and mutable default copying

Solution: Custom deepcopy module (flowbook.kernel.deepcopy) that:
  - Follows standard library's dispatch pattern for consistency
  - Adds custom handlers for pd.DataFrame, pd.Series, types.FunctionType
  - Falls back to standard deepcopy logic for everything else
  - Maintains shared memo dictionary for circular reference handling

The memo dictionary is shared across all copies to ensure that if the same
object appears multiple times in the namespace, it's only copied once and
all references point to the same copy.


4.2 Copy-on-Write (CoW) Integration
-----------------------------------
Pandas 2.0+ supports copy-on-write mode (pd.options.mode.copy_on_write = True).
When enabled:
  - Shallow copies of DataFrames share underlying data until mutation
  - First write to either copy triggers actual data duplication
  - This makes shallow copy O(1) for memory/time initially

We enable CoW globally and rely on it for non-object columns. Object columns
still require explicit deep copying because the objects they contain could
be mutable (lists, dicts, custom objects).


4.3 Restore Creates New Copies
------------------------------
When restoring a checkpoint, we deep copy from the checkpoint rather than
just updating references. This ensures:
  - Multiple restores from the same checkpoint work correctly
  - The stored checkpoint remains pristine
  - Mutations after restore don't affect the checkpoint


4.5 Namespace Filtering
-----------------------
Not all variables in the kernel namespace should be checkpointed:

Excluded by name:
  - Variables starting with underscore (_private, __dunder__)
  - IPython system variables (In, Out, _, __, ___, _i, _ii, etc.)

Excluded by type:
  - Module objects (import numpy as np → np is not checkpointed)
  - Matplotlib objects (figures, axes - can't be reliably deep copied)

This filtering happens at checkpoint time and restore time to ensure
consistency.


5. IMPLEMENTATION DETAILS
-------------------------

5.1 _deep_copy_user_ns() Method
-------------------------------
Central method that handles all deep copying:

  def _deep_copy_user_ns(variables):
      copied = {}
      memo = {}      # Shared across all copies
      failed = {}    # Track failures

      for name, value in variables.items():
          try:
              copied[name] = deepcopy(value, memo)
          except Exception as e:
              failed[name] = e

      return copied, memo, failed

The memo dictionary is crucial: it ensures objects referenced multiple
times in the namespace are copied only once.


5.2 Deepcopy Module Implementation
----------------------------------
The deepcopy module uses a dispatch table pattern identical to Python's
standard library copy module:

  _deepcopy_dispatch = {
      pd.DataFrame: _deepcopy_dataframe,
      pd.Series: _deepcopy_series,
      types.FunctionType: _deepcopy_function,
      list: _deepcopy_list,
      dict: _deepcopy_dict,
      # ... etc
  }

Custom handlers:
  - _deepcopy_dataframe: shallow copy + deep copy object columns
  - _deepcopy_series: shallow copy + deep copy if object dtype
  - _deepcopy_function: deep copy closure and mutable defaults

See flowbook/kernel/deepcopy.py for full implementation.


5.3 Sanity Check Mode
---------------------
Optional sanity_check=True mode in MemoryCheckpoints:
  - After saving, compares original namespace to checkpoint
  - Uses Diff class from diff.py for structured comparison
  - Raises ValueError if differences found
  - Useful for debugging but expensive (doubles comparison work)


6. ASSUMPTIONS
--------------
  a) Pandas CoW is enabled globally (we set it in deepcopy.py)
  b) Object dtype columns contain only picklable/deepcopyable objects
  c) Variables follow Python naming conventions (underscore prefix = private)
  d) Namespaces are dict-like with string keys
  e) Matplotlib objects are not critical to checkpoint (excluded)
  f) Users don't rely on exact object identity across checkpoint/restore


7. CORNER CASES
---------------

7.1 Circular References
-----------------------
Handled correctly via deepcopy's memo mechanism:
  a = []
  a.append(a)  # Self-referential list

The memo ensures the copied list references itself, not the original.


7.2 Object Columns with Mixed Types
-----------------------------------
  df["mixed"] = [1, "string", [1, 2, 3], None]

All object columns are deep copied, so the list is properly isolated.


7.3 Namespace Changes During MemoryCheckpoint
---------------------------------------
If code modifies the namespace while save() is running (threading),
behavior is undefined. This module is NOT thread-safe.


7.4 Variables with Custom __deepcopy__
--------------------------------------
Objects implementing __deepcopy__ are handled by deepcopy module's
standard path. The memo is passed through, so object-level customization
is respected.


7.5 Extension Types (Cython, C extensions)
------------------------------------------
May or may not be deepcopyable. Failures are caught and tracked in the
`failed` dict returned by _deep_copy_user_ns(). The save() method reports
these as `removed` variables.


7.6 Large Objects
-----------------
No size limits are enforced. A 10GB DataFrame will be copied (slowly).
Consider this when using checkpoints with large data.


7.7 Generators and Iterators
----------------------------
Cannot be meaningfully copied - their state is internal/hidden.
Will likely appear in `failed` dict or produce empty/exhausted copies.


7.8 Open File Handles, Network Connections
------------------------------------------
These are excluded if they have matplotlib-like modules or fail deepcopy.
No special handling - rely on deepcopy failures.


7.9 Modules Referenced From Inside Objects (scipy result types)
----------------------------------------------------------------
Top-level module variables (`import numpy as np`) are filtered out of the
namespace before checkpointing and are never copied. A module reached *through*
an object is different: deepcopy.py registers types.ModuleType as atomic, so
the copy shares the one module object. This is required for scipy >= 1.15,
whose Array API support stores the array namespace on result objects:
TtestResult (ttest_ind / ttest_1samp / ttest_rel) keeps `_xp` (the numpy
module) for its confidence_interval() method. Standard copy.deepcopy raises
"cannot pickle 'module' object" on these, which used to drop `result` from
every checkpoint and read-block it in later cells. Sharing the module is
correct: the copy must use the same array library as the original.


8. KNOWN ISSUES & LIMITATIONS
-----------------------------

8.1 Memory Overhead
-------------------
Each checkpoint duplicates all mutable data. With CoW, non-mutated data
shares memory, but:
  - Object columns are always fully copied
  - Modifying either original or copy triggers full copy of modified column
  - Multiple checkpoints multiply memory usage

Mitigation: Clear unneeded checkpoints via delete() or clear()


8.2 Matplotlib Exclusion
------------------------
Matplotlib figures/axes are excluded entirely because:
  - They contain circular references to backend objects
  - Their state includes C-level resources
  - Copying often fails or produces broken objects

Users must recreate plots after restore.


8.3 Function/Lambda Checkpointing
---------------------------------
Functions are handled via deepcopy module's _deepcopy_function():
  - Closure cell contents are deep copied using the shared memo
  - New cell objects are created with the copied contents
  - Mutable default arguments ([], {}, set()) are deep copied
  - A new function object is built with the new closure and defaults
  - Functions without closures AND without mutable defaults are unchanged

This ensures that restored functions have isolated closure and default state.

Design notes (NOT problems in normal usage):
  - __globals__ is shared and points to user_ns. Since restore() modifies
    user_ns in place, functions automatically see restored global values.
  - Lambdas are FunctionType objects, handled identically to regular functions.
  - Bound methods: deepcopy + memo ensures __self__ points to the same
    copied object as the namespace variable.
  - Recursive functions: work correctly because __globals__ (user_ns) is
    modified in place during restore, so recursive calls find the restored
    function.

EDGE CASE WARNING - Direct checkpoint access:
  If you access checkpoint.user_ns['func'] directly WITHOUT restoring,
  the function's __globals__ still points to the LIVE user_ns, not the
  checkpoint's namespace. Calling such functions will:
    - Use LIVE global variable values (not checkpoint values)
    - Make recursive calls to LIVE functions (not checkpoint copies)
    - Modify LIVE namespace (not checkpoint)

  This is only an issue for unusual usage patterns. Normal usage
  (restore then use) works correctly.


8.4 Class Definitions Not Properly Checkpointed
------------------------------------------------
User-defined classes are NOT properly deep copied. Python's copy.deepcopy()
returns the same class object for types. This causes several issues:

PROBLEM 1: Mutable class variables are NOT restored
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  class Counter:
      count = 0  # Mutable class variable
      instances = []  # Another mutable class variable

  obj = Counter()
  checkpoint.save('test', user_ns)

  Counter.count = 100
  Counter.instances.append(obj)

  checkpoint.restore('test', user_ns)
  # Counter.count is STILL 100, not 0!
  # Counter.instances is STILL [obj], not []!

PROBLEM 2: Methods added/removed from classes persist
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  class Extensible:
      def original(self):
          return "original"

  checkpoint.save('test', user_ns)

  Extensible.new_method = lambda self: "new"
  del Extensible.original

  checkpoint.restore('test', user_ns)
  # Extensible.new_method STILL exists!
  # Extensible.original is STILL deleted!

PROBLEM 3: Class redefinition DOES work (but may confuse)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  class MyClass:
      value = 1

  checkpoint.save('test', user_ns)

  class MyClass:  # Completely new class object
      value = 999

  checkpoint.restore('test', user_ns)
  # MyClass.value is 1 (restored correctly because it's a different object)

WHY THIS HAPPENS:
  - copy.deepcopy(SomeClass) returns SomeClass (same object)
  - The checkpoint stores a reference to the live class, not a copy
  - Modifying the class modifies the checkpoint's reference too

WORKAROUND 1: Use instance attributes instead of class variables
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  # BAD - class variable won't be restored
  class Counter:
      count = 0

  # GOOD - instance attribute will be restored
  class Counter:
      def __init__(self):
          self.count = 0

WORKAROUND 2: Store mutable state in a separate variable
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  # BAD
  class Config:
      settings = {'debug': False}

  # GOOD
  class Config:
      pass
  config_settings = {'debug': False}  # Stored separately, will be restored

WORKAROUND 3: Redefine the class entirely after restore
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  # If you need to reset a class, redefine it after restore:
  checkpoint.restore('test', user_ns)
  class Counter:  # Redefine to get fresh class
      count = 0

INSTANCES ARE CHECKPOINTED CORRECTLY:
  - Instance attributes (__dict__) are deep copied
  - Only class-level state has issues
  - If your class only uses instance attributes, checkpointing works fine


9. PERFORMANCE CONSIDERATIONS
-----------------------------

9.1 Timing Characteristics
--------------------------
Operation timings for typical data science notebook:
  - Empty namespace: <1ms
  - 100 scalar variables: ~10ms
  - 1MB DataFrame (no object cols): ~50ms (mostly CoW setup)
  - 1MB DataFrame (object cols): ~500ms (must iterate cells)
  - 100MB DataFrame (no object cols): ~100ms
  - 100MB DataFrame (object cols): ~5s

Key insight: object dtype columns dominate checkpoint time.


9.2 Optimization Flags
----------------------
Constructor options:
  - convert_object_to_specialized=True (default): Convert object→specialized dtype

Disabling this may be useful for debugging but hurts performance.


9.3 Memory/Time Tradeoff
------------------------
  - Shallow copy + CoW: Fast, memory-efficient until mutation
  - Deep copy: Slow, doubles memory immediately

The current strategy (shallow + selective deep) balances both.


9.4 Large Primitive List Caching
--------------------------------
For large lists (>= 1000 elements) containing only PRIMITIVE immutable types
(None, bool, int, float, complex, str, bytes), the deepcopy module caches
the checkpoint copy and reuses it on subsequent checkpoints if the list
hasn't changed.

IMPORTANT: Only primitive types are cached - NOT tuples, frozensets, etc.
This keeps the eligibility check very fast (O(n) type checks, no recursion).

How it works:
  1. First checkpoint: O(n) primitive check + O(n) hash + O(n) shallow copy
  2. Subsequent checkpoints (unchanged): O(n) hash check only → cache hit
  3. If list modified: O(n) hash detects change → new copy created

Alias traversal optimization:
  The cache is also used by alias detection (_collect_reachable_ids):
  - Cached lists contain only primitives → no nested mutable references
  - Alias detection skips element-by-element traversal for cached lists
  - This turns O(n) traversal into O(1) cache lookup + O(n) hash

Benefits:
  - Repeated checkpoints of unchanged large lists are much faster
  - Alias detection is faster for large primitive lists
  - Common in data science: large lists of indices, feature names, etc.

Cache management:
  - Cache cleared when all checkpoints are deleted (MemoryCheckpoints.clear())
  - Cache cleared when last checkpoint is deleted (MemoryCheckpoints.delete())
  - Cache auto-prunes when it exceeds 100 entries
  - Cache entries keyed by list id + content hash for change detection

Configuration (in flowbook.kernel.deepcopy):
  - _LARGE_LIST_THRESHOLD = 1000 (minimum list size for caching)
  - _MAX_LIST_CACHE_SIZE = 100 (maximum cached lists)

Diagnostics:
  - get_list_cache_stats() returns cache size and configuration
  - Log messages show cache hits/misses when FLOWBOOK_LOG=1


10. USAGE EXAMPLES
------------------

Example 1: Basic Save/Restore
    from flowbook.kernel_support.checkpoint import MemoryCheckpoints

    cp = MemoryCheckpoints()

    # Save current state
    saved, removed = cp.save("before_experiment", user_ns)
    print(f"Saved {len(saved)} variables, removed {len(removed)}")

    # ... run experiments that modify user_ns ...

    # Restore to saved state
    cp.restore("before_experiment", user_ns)

Example 2: Undo/Redo Pattern
    cp = MemoryCheckpoints()

    # Stack of checkpoints for undo
    undo_stack = []

    def save_checkpoint(name):
        cp.save(name, user_ns)
        undo_stack.append(name)

    def undo():
        if undo_stack:
            name = undo_stack.pop()
            cp.restore(name, user_ns)

    # Usage
    save_checkpoint("state_1")
    # ... make changes ...
    save_checkpoint("state_2")
    # ... make more changes ...
    undo()  # Back to state_2
    undo()  # Back to state_1

Example 3: Speculative Execution with Rollback
    cp = MemoryCheckpoints()

    # Save before risky operation
    cp.save("before_experiment", user_ns)

    try:
        # Run experimental code that might fail or produce bad results
        df = complex_data_transformation(df)
        model = train_model(df)

        if model.score < 0.8:
            # Results not good enough, rollback
            cp.restore("before_experiment", user_ns)
            print("Rolled back due to poor results")
        else:
            print("Success! Keeping changes")
    except Exception as e:
        # Error occurred, rollback
        cp.restore("before_experiment", user_ns)
        print(f"Rolled back due to error: {e}")

Example 4: Debugging with Historical State
    cp = MemoryCheckpoints()

    # Save state at various execution points
    cp.save("after_data_load", user_ns)
    # ... process data ...
    cp.save("after_cleaning", user_ns)
    # ... train model ...
    cp.save("after_training", user_ns)

    # Later, inspect historical values
    cleaning_state = cp.get("after_cleaning")
    print(f"Data shape after cleaning: {cleaning_state.user_ns['df'].shape}")

    # Restore to investigate specific point
    cp.restore("after_cleaning", user_ns)
    # ... debug data cleaning issues ...

Example 5: Optional Features
    # Disable size warnings for large checkpoints
    cp.save("big_data", user_ns, max_size_mb=None)

    # Enable sanity checking (expensive, for debugging)
    cp = MemoryCheckpoints(sanity_check=True)

    # Disable class warnings if you know what you're doing
    cp = MemoryCheckpoints(warn_classes=False)

Example 6: Comparing MemoryCheckpoints
    from flowbook.kernel_support.checkpoint import MemoryCheckpoint

    cp = MemoryCheckpoints()

    cp.save("version_1", user_ns)
    # ... make changes ...
    cp.save("version_2", user_ns)

    # Compare two versions
    cp1 = cp.get("version_1")
    cp2 = cp.get("version_2")

    diff_result = MemoryCheckpoint.diff(cp1, cp2)
    if diff_result.differences:
        print("Variables changed:")
        for diff in diff_result.differences:
            print(f"  {diff}")

Example 7: Managing Multiple MemoryCheckpoints
    cp = MemoryCheckpoints()

    # Save multiple states
    for i in range(5):
        # ... process iteration ...
        cp.save(f"iteration_{i}", user_ns)

    # List all checkpoints
    print(f"Saved checkpoints: {cp.list()}")

    # Check if checkpoint exists
    if cp.exists("iteration_3"):
        cp.restore("iteration_3", user_ns)

    # Delete old checkpoints
    cp.delete("iteration_0")
    cp.delete("iteration_1")

    # Clear all checkpoints
    # cp.clear()

Example 8: Performance Tips
    cp = MemoryCheckpoints()

    # For large DataFrames, checkpointing object columns with mutable values is expensive
    # Consider using specialized dtypes when possible
    df['int_col'] = df['int_col'].astype('Int64')  # Not object
    df['str_col'] = df['str_col'].astype('string')  # Not object

    # Monitor checkpoint time
    import time
    start = time.time()
    cp.save("big_checkpoint", user_ns)
    print(f"MemoryCheckpoint took {time.time() - start:.2f} seconds")


11. DEPENDENCIES
----------------
Internal:
  - flowbook.kernel.deepcopy: Custom deepcopy implementation
  - flowbook.kernel.diff.Diff: Structured diff between checkpoints
  - flowbook.kernel.extended_types.TypeModel, get_type_model: Type introspection
  - flowbook.util.output.log, timer: Logging and performance instrumentation

External:
  - datetime, decimal, time, types: Standard library utilities
  - numpy: Array handling and scalar types
  - pandas: DataFrame/Series handling and dtype inference


12. DEEP ALIAS DETECTION
------------------------
MemoryCheckpoints support deep alias detection - identifying when variables share
ANY internal references, not just top-level object identity. This is critical
for the SDC enforcer's backward mutation checking.

12.1 Why It Matters
~~~~~~~~~~~~~~~~~~~
When a cell accesses only some variables, we must still detect changes to
variables that share internal references. Example:

  a = {"b": {"data": 1}}
  c = {"b": a["b"]}  # c["b"] is same object as a["b"]

  # Cell accesses only 'a' and modifies a["b"]["data"]
  a["b"]["data"] = 2  # This ALSO changes c!

Without deep alias detection, we'd miss the change to 'c' and could allow
backward mutations that should be blocked.

12.2 Data Structures
~~~~~~~~~~~~~~~~~~~~
The alias index is built LAZILY on first query and stored in MemoryCheckpoint:

  _reachable_ids: Dict[var_name, Set[obj_id]]
      All object IDs reachable from each variable via nested traversal.

  _id_to_vars: Dict[obj_id, Set[var_name]]
      Reverse index: maps each object ID to all variables containing it.
      Enables O(1) lookup: "which variables contain this object?"

  _id_to_paths: Dict[obj_id, Dict[var_name, path_str]]
      Path tracking for logging (e.g., "a['b'] ↔ c['b']").
      Only populated when FLOWBOOK_LOG_DEEP_ALIASES=1.

12.3 What Gets Tracked
~~~~~~~~~~~~~~~~~~~~~~
  - Containers: dict, list, tuple, set, frozenset
  - Pandas: DataFrame (via _mgr), Series, object-dtype columns/elements
  - NumPy: ndarray (via .base for views), object-dtype array elements
  - Custom objects: via __dict__ and __slots__

12.4 What Gets Skipped
~~~~~~~~~~~~~~~~~~~~~~
  - Immutable atomics: None, bool, int, float, str, bytes
      Can't be mutated in-place, no aliasing concern.

  - Singleton types: type, FunctionType, ModuleType, etc.
      Class objects, functions, and modules are singletons in Python.
      Finding them in multiple variables doesn't indicate meaningful aliasing.

      Example: If user creates `base = LGBMRegressor(...)`, the instance
      `base` contains references to the `LGBMRegressor` class object. The
      class object is the same singleton everywhere. Without skipping types,
      we'd falsely mark `base` as aliasing with `LGBMRegressor` and every
      other ML class that shares internal type machinery.

      This was causing 24-minute diff times when a 1-variable diff expanded
      to 47 variables due to false class aliases.

  - Temporary objects: .values, .data properties
      These create temporary arrays/memoryviews whose id() can be reused
      by Python's memory allocator after garbage collection.

  - Circular references: Handled via visited set to prevent infinite loops.

  - Large primitive containers: lists, sets, dicts with >= 1000 elements
      containing only primitive types (None, bool, int, float, str, bytes).
      These are detected via deepcopy's is_primitive_container() function.
      Since primitives can't contain nested mutable refs, element-by-element
      traversal is skipped entirely. This optimization applies to both
      original containers and their cached checkpoint copies.

12.5 Usage
~~~~~~~~~~
  checkpoint = MemoryCheckpoint(name, user_ns)

  # Alias index is built lazily on first call
  accessed = {"a", "b"}
  all_relevant = checkpoint.get_aliases_for_vars(accessed, log_aliases=True)
  # Returns accessed + any variables sharing internal references

12.6 Performance
~~~~~~~~~~~~~~~~
  - Index built once per checkpoint (checkpoints are immutable)
  - Lookup is O(accessed_vars + number_of_aliases)
  - Much faster than O(total_objects_in_namespace) runtime traversal

12.7 Environment Variables
~~~~~~~~~~~~~~~~~~~~~~~~~~
  FLOWBOOK_LOG_DEEP_ALIASES=1
      Enable detailed logging of discovered alias relationships.
      Shows paths like "a['b'] ↔ c['b'] (share internal ref)".

  FLOWBOOK_SLOW_ALIAS_THRESHOLD=1000
      Warn if alias collection takes too long for a variable.
      Default: 1000 object-dtype elements.


13. CUDF (GPU DATAFRAME) SUPPORT
---------------------------------
cuDF objects are transparently handled during checkpoint operations.

13.1 MemoryCheckpoint Save
~~~~~~~~~~~~~~~~~~~~
When saving, cuDF objects are converted to pandas:
- cudf.DataFrame → pd.DataFrame (GPU→CPU transfer)
- cudf.Series → pd.Series
- cudf.Index → pd.Index

This conversion uses cudf_compat.to_pandas() which handles both:
- Native cuDF objects (calls .to_pandas())
- cudf.pandas proxy objects (extracts _fsproxy_slow)

13.2 Origin Tracking
~~~~~~~~~~~~~~~~~~~~
CuDFOriginTracker records which variables were originally cuDF:
- Before save: cudf_origins.record(var_name, value)
- After restore: cudf_origins.should_convert_back(var_name) → bool

This enables optional GPU restore (not currently implemented).

13.3 cudf.pandas Proxy Mode
~~~~~~~~~~~~~~~~~~~~~~~~~~~
cudf.pandas provides transparent GPU acceleration. Proxies wrap pandas
objects and route operations to GPU when beneficial. Key challenges:
- type(proxy).__name__ == 'DataFrame' but may not pass isinstance checks
- Proxies have _fsproxy_slow (pandas) and _fsproxy_fast (cudf) attributes
- Accessing attributes can trigger infinite recursion in wrapped code

Solution: cudf_compat provides safe detection and extraction utilities.


14. OPAQUE OBJECT PATTERN
--------------------------
Some complex objects have simple mutable state. The opaque pattern
provides efficient handling without deep traversal.

14.1 Architecture
~~~~~~~~~~~~~~~~~
OpaqueRegistry (in opaque.py) manages handlers:
- OpaqueHandler.can_handle(obj) → True if handler applies
- OpaqueHandler.get_mutable_state(obj) → extract checkpointable state
- OpaqueHandler.copy_with_state(obj, state, memo) → create copy
- OpaqueHandler.states_equal(state1, state2) → equality check

14.2 Keras Model Handler
~~~~~~~~~~~~~~~~~~~~~~~~
KerasModelHandler checkpoints Keras Sequential/Functional models:
- Only model weights change during training
- Weights extracted via model.get_weights()
- Copy via keras.models.clone_model() + set_weights()
- Rejects unbuilt models (architecture not frozen)

This reduces checkpointing from millions of objects to weight arrays.

14.3 Deferred Keras Import
~~~~~~~~~~~~~~~~~~~~~~~~~~
Importing Keras/TensorFlow takes ~3 seconds. To avoid this penalty:
- _is_keras_model(obj) detects Keras models WITHOUT importing Keras
- Uses module name inspection: 'keras' in type(obj).__module__
- Keras handlers registered lazily when first Keras model encountered

This is implemented in both deepcopy.py and diff.py.


15. CHECKPOINT.DIFF TIMERS
---------------------------
MemoryCheckpoint.diff() includes timing for debugging performance issues:

  with timer(key="checkpoint_diff:setup", message="[diff] Setup"):
      # Import and mode initialization
  with timer(key="checkpoint_diff:create", message="[diff] Create Diff object"):
      # Diff constructor
  with timer(key="checkpoint_diff:compare", message="[diff] Compare namespaces"):
      # Actual comparison

Additional profiling available via FLOWBOOK_PROFILE_DIFF=1 environment variable.


16. FUTURE WORK / TODOS
-----------------------
  - [ ] Incremental checkpointing (store only changes from previous)
  - [ ] MemoryCheckpoint compression for memory efficiency
  - [ ] Async checkpoint creation (background deep copy)
  - [ ] MemoryCheckpoint serialization (save to disk)
  - [ ] Configurable exclusion patterns (not just matplotlib)
  - [ ] Thread safety (at least via locking)
  - [ ] Size estimation before checkpoint (warn on large data)


17. MULTIINDEX COLUMN SUPPORT
-----------------------------
DataFrames with MultiIndex columns (hierarchical column labels) are fully
supported throughout the checkpoint system. This includes:

  - Deep copying of MultiIndex DataFrames
  - Alias detection for variables containing MultiIndex DataFrames
  - MemoryCheckpoint diffing between MultiIndex DataFrames

17.1 Implementation Details
~~~~~~~~~~~~~~~~~~~~~~~~~~~
When iterating over DataFrame columns, we use positional indexing
(`.iloc[:, col_idx]`) rather than label-based indexing (`df[col]`).
This avoids issues where `df[tuple]` might return a DataFrame instead
of a Series when pandas interprets the tuple as a partial key.

Example patterns used:
  # CORRECT - always returns a Series
  for col_idx in range(len(df.columns)):
      series = df.iloc[:, col_idx]

  # PROBLEMATIC - may return DataFrame for MultiIndex
  for col in df.columns:
      series = df[col]  # Could be DataFrame!

17.2 Supported MultiIndex Features
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
  - 2-level and 3+ level column hierarchies
  - Mixed-type level values (strings, integers, None)
  - Duplicate column names within MultiIndex
  - Object-dtype columns with mutable elements
  - Empty MultiIndex DataFrames


================================================================================
                            END DESIGN DOCUMENT
================================================================================
"""

from __future__ import annotations

import os
import re
import time
import functools
import types
from typing import Any, Dict, List, Optional, Set

import numpy as np
import pandas as pd

from flowbook.kernel_support.deepcopy import (
    deepcopy,
    _IMMUTABLE_INFERRED_KINDS,
    _convert_object_column_dtype,
    _has_mutable_defaults,
    is_primitive_container,
    _LARGE_LIST_THRESHOLD,
    _large_list_cache,
    _large_dict_cache,
    _large_set_cache,
    _ndarray_cache,
)
from flowbook.kernel_support import cudf_compat
from flowbook.kernel_support.diff import Diff
from flowbook.kernel_support.opaque import OpaqueRegistry
from pandas.api.types import infer_dtype
from flowbook.kernel_support.extended_types import TypeModel, get_type_model
from flowbook.util.output import log, output, timer
from flowbook.kernel_support.df_subset_detector import (
    DataFrameSubsetDetector,
    SubsetRelation,
    SubsetDetectionResult,
    reconstruct_from_subset,
    topological_sort_relations,
)


# Enable copy-on-write mode for better performance with DataFrame copies
# (always enabled in pandas >= 3.0, but needs to be set for pandas 2.x)
if pd.__version__ < "3" and hasattr(pd.options.mode, "copy_on_write"):
    pd.options.mode.copy_on_write = True

# Enable string inference so read_csv() returns StringDtype instead of object dtype.
# This avoids slow object->string conversion during checkpoint deepcopy.
# (always enabled in pandas >= 3.0, but needs to be set for pandas 2.x)
if hasattr(pd.options, "future") and hasattr(pd.options.future, "infer_string"):
    pd.options.future.infer_string = True

# Environment variable to enable detailed checkpoint profiling
# Set FLOWBOOK_PROFILE_CHECKPOINT=1 to record deepcopy timings keyed by type
_PROFILE_CHECKPOINT = os.environ.get("FLOWBOOK_PROFILE_CHECKPOINT", "0") == "1"


# System variables to filter out from user namespace
SYSTEM_VARIABLES = {
    "get_ipython",
    "In",
    "Out",
    "exit",
    "quit",
    "_",
    "__",
    "___",
    "_i",
    "_ii",
    "_iii",
    "_dh",
    # Built-in function that may be patched by VFS for file tracking
    "open",
}


# =============================================================================
# LEAF OBJECT DETECTION FOR INCREMENTAL CHECKPOINTING
# =============================================================================


def _is_known_leaf_object(v: Any) -> bool:
    """
    Check if an object is a "leaf" object with no internal pointers to other
    Python objects. Leaf objects can be safely reused without deep copying
    because they cannot alias other objects in the namespace.

    A leaf object is one where:
    - Modifying it cannot affect other Python objects
    - Its identity (id) uniquely identifies its state

    Returns True for:
    - Numeric ndarrays (dtype.kind != 'O') that own their data (base is None)
    - Primitive containers cached in deepcopy module (lists/dicts/sets with only primitives)
    - Scalar primitives (None, bool, int, float, complex, str, bytes)

    Returns False for:
    - Object-dtype ndarrays (contain Python object pointers)
    - Arrays that are views of other arrays (base is not None)
    - DataFrames, Series (contain multiple arrays and complex internal state)
    - User-defined classes (may have arbitrary internal state)
    - Uncached containers (may contain non-primitive elements)
    """
    obj_id = id(v)

    # Numeric ndarray that owns its data
    if isinstance(v, np.ndarray):
        return v.dtype.kind != "O" and v.base is None

    # Primitive container cached by deepcopy module
    if isinstance(v, list) and obj_id in _large_list_cache:
        return True
    if isinstance(v, dict) and obj_id in _large_dict_cache:
        return True
    if isinstance(v, set) and obj_id in _large_set_cache:
        return True

    # Scalar primitives (always leaf)
    if v is None or isinstance(v, (bool, int, float, complex, str, bytes)):
        return True

    return False


# =============================================================================
# OBJECT TYPE CONVERSION HELPERS
# =============================================================================


def convert_series_object_to_specialized(series: pd.Series) -> pd.Series:
    """
    Convert object dtype Series to appropriate dtypes when possible.

    Handles: integers, floats, strings, decimals, complex, booleans,
    datetimes, timedeltas, and categorical data. Does NOT parse strings to numbers.

    Args:
        series: Series to convert

    Returns:
        Converted Series (or original if no conversion possible)
    """
    return _convert_object_column_dtype(series)


def convert_dataframe_object_to_specialized(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert object dtype columns in DataFrame to appropriate dtypes when possible.

    Args:
        df: DataFrame to convert

    Returns:
        DataFrame with converted columns
    """
    df2 = df.copy()
    obj_cols = df2.select_dtypes(include=["object"]).columns

    for col in obj_cols:
        df2[col] = convert_series_object_to_specialized(df2[col])

    return df2


def _deep_copy_function(
    func: types.FunctionType, memo: dict[int, Any], skip_immutable: bool = True
) -> types.FunctionType:
    """
    Deep copy a function, including its closure contents.

    Standard deepcopy doesn't copy closure cell contents, leaving the copied
    function referencing the same objects as the original. This function
    creates a true deep copy by:
    1. Deep copying each cell's contents using the shared memo
    2. Creating new cell objects with the copied contents
    3. Building a new function with the new closure

    Args:
        func: Function to copy
        memo: Shared memo dict for tracking copied objects
        skip_immutable: If True, skip copying immutable objects in closure

    Returns:
        New function with deep-copied closure
    """
    # If no closure and no mutable defaults, return the same function
    if func.__closure__ is None and not _has_mutable_defaults(func):
        return func

    # If no closure but has mutable defaults, need to copy defaults only
    if func.__closure__ is None:
        new_func = types.FunctionType(
            func.__code__,
            func.__globals__,
            func.__name__,
            func.__defaults__,
            None,
        )
        memo[id(func)] = new_func

        new_defaults = (
            tuple(deepcopy(d, memo) for d in func.__defaults__)
            if func.__defaults__
            else None
        )
        new_kwdefaults = (
            {k: deepcopy(v, memo) for k, v in func.__kwdefaults__.items()}
            if func.__kwdefaults__
            else None
        )

        new_func.__defaults__ = new_defaults
        new_func.__kwdefaults__ = new_kwdefaults
        new_func.__annotations__ = (
            func.__annotations__.copy() if func.__annotations__ else {}
        )
        for k, v in func.__dict__.items():
            new_func.__dict__[k] = deepcopy(v, memo)
        new_func.__doc__ = func.__doc__

        return new_func

    # Create a temporary function and register in memo to handle circular refs
    temp_func = types.FunctionType(
        func.__code__,
        func.__globals__,
        func.__name__,
        func.__defaults__,
        func.__closure__,
    )
    memo[id(func)] = temp_func

    # Deep copy closure contents
    new_cells = []
    for cell in func.__closure__:
        try:
            copied_contents = deepcopy(cell.cell_contents, memo)
            new_cells.append(types.CellType(copied_contents))
        except ValueError:
            # Empty cell (variable referenced but not yet bound)
            new_cells.append(types.CellType())

    new_closure = tuple(new_cells)

    # Deep copy defaults
    new_defaults = (
        tuple(deepcopy(d, memo) for d in func.__defaults__)
        if func.__defaults__
        else None
    )
    new_kwdefaults = (
        {k: deepcopy(v, memo) for k, v in func.__kwdefaults__.items()}
        if func.__kwdefaults__
        else None
    )

    # Create the actual new function with deep-copied closure and defaults
    new_func = types.FunctionType(
        func.__code__,
        func.__globals__,
        func.__name__,
        new_defaults,
        new_closure,
    )
    new_func.__kwdefaults__ = new_kwdefaults
    new_func.__annotations__ = (
        func.__annotations__.copy() if func.__annotations__ else {}
    )
    for k, v in func.__dict__.items():
        new_func.__dict__[k] = deepcopy(v, memo)
    new_func.__doc__ = func.__doc__

    # Update memo to point to the actual function
    memo[id(func)] = new_func

    return new_func


# IPython's bookkeeping names: output history (_, __, ___, _<n>), input
# history (_i, _ii, _iii, _i<n>, _ih), _oh, _dh and _exit_code.
_IPYTHON_PRIVATE_NAME = re.compile(r"^(_|__|___|_\d+|_i|_ii|_iii|_i\d+|_ih|_oh|_dh|_exit_code)$")


def is_valid_variable_name(name: str) -> bool:
    """
    Check if a variable name should be included in processing.

    Filters out:
    - IPython system variables and bookkeeping names (``_``, ``_3``, ``_i``,
      ``_oh``, ...; see _IPYTHON_PRIVATE_NAME)
    - dunder names (``__name__``, ``__builtins__``, ...)
    - FlowBook's own names (``_flowbook_*``)

    Other names starting with an underscore (``_tmp``, ``_cache``) are user
    variables and are tracked, checkpointed and rolled back like any other.

    Args:
        name: Variable name to check

    Returns:
        True if the variable should be included, False otherwise
    """
    if name in SYSTEM_VARIABLES:
        return False
    if name.startswith("_"):
        if name.startswith("__") and name.endswith("__"):
            return False
        if name.startswith("_flowbook") or _IPYTHON_PRIVATE_NAME.match(name):
            return False
    return True


def is_valid_variable(name: str, value: Any) -> bool:
    """
    Check if a variable (name and value) should be included in processing.

    Filters out:
    - Names starting with underscore (private/internal)
    - IPython system variables
    - Module objects

    Args:
        name: Variable name to check
        value: Variable value to check

    Returns:
        True if the variable should be included, False otherwise
    """
    return is_valid_variable_name(name) and not isinstance(value, types.ModuleType)


def filter_user_namespace(user_ns: dict[str, Any]) -> dict[str, Any]:
    """
    Filter a user namespace to include only valid variables.

    This is a convenience function that applies is_valid_variable() to
    an entire namespace dictionary.

    Args:
        user_ns: User namespace dictionary

    Returns:
        Filtered dictionary with only valid variables
    """
    return {k: v for k, v in user_ns.items() if is_valid_variable(k, v)}


# =============================================================================
# DEEP ALIAS DETECTION
# =============================================================================
# These helpers support the OPT_ACCESSED_VARS_ONLY optimization by detecting
# deep/nested aliases - cases where two variables share internal references.
#
# Example: If a["b"] and c["b"] point to the same object, modifying a["b"]
# also changes c. We need to detect this to ensure correctness.
#
# The index is built ONCE during checkpoint creation (checkpoints are immutable)
# and reused for all subsequent alias expansion queries.
# =============================================================================

# Immutable types that don't need alias tracking (can't be mutated in-place)
_IMMUTABLE_ATOMIC_TYPES = (type(None), bool, int, float, complex, str, bytes)

# Singleton types that should be SKIPPED for alias tracking.
# These are shared objects - finding them in multiple variables does NOT
# indicate meaningful aliasing that could cause backward mutation issues.
#
# Key insight: A user creating `base = LGBMRegressor(...)` will have `base`
# contain references to the class `LGBMRegressor` (through __class__, methods,
# etc.). The `LGBMRegressor` class object is a singleton - it's the same object
# everywhere. If we track its id(), we'll incorrectly mark `base` as aliasing
# with `LGBMRegressor`, `CatBoostClassifier`, and any other class that shares
# internal type machinery.
#
# This caused 24-minute diff times when ML model classes were falsely detected
# as aliases, expanding a 1-variable diff to 47 variables.
_SINGLETON_TYPES = (
    type,  # Class objects (LGBMRegressor, pd.DataFrame, etc.)
    types.FunctionType,  # User-defined functions
    types.BuiltinFunctionType,  # Built-in functions like len, print
    types.BuiltinMethodType,  # Built-in methods
    types.MethodType,  # Bound methods
    types.ModuleType,  # Imported modules
    types.MethodDescriptorType,  # Method descriptors on types
    types.WrapperDescriptorType,  # Wrapper descriptors on types
    types.GetSetDescriptorType,  # getset descriptors
    types.MemberDescriptorType,  # Member descriptors
)

# Environment variable to control deep alias logging
_LOG_DEEP_ALIASES = os.environ.get("FLOWBOOK_LOG_DEEP_ALIASES", "").lower() in (
    "1",
    "true",
    "yes",
    "on",
)

# Threshold for warning about slow object-dtype traversal.
# If a container has more object-dtype elements than this, log a warning.
_SLOW_OBJECT_DTYPE_THRESHOLD = int(
    os.environ.get("FLOWBOOK_SLOW_ALIAS_THRESHOLD", "1000")
)



def _callable_referents(obj: Any):
    """Objects a callable holds on to, for alias detection (AUDIT-14).

    A bound method (``L.append``, ``obj.method``) holds its ``__self__`` and a
    ``functools.partial`` holds its func, args and keywords: calling either
    mutates those objects, so they alias the variables that name them.
    Returns a list of (path suffix, value) or None if ``obj`` is not such a
    callable.
    """
    if isinstance(obj, functools.partial):
        refs = [(".func", obj.func)]
        refs += [(f".args[{i}]", a) for i, a in enumerate(obj.args)]
        refs += [(f".keywords[{k!r}]", v) for k, v in (obj.keywords or {}).items()]
        return refs
    if isinstance(obj, (types.MethodType, types.BuiltinMethodType)):
        owner = getattr(obj, "__self__", None)
        if owner is None or isinstance(owner, (types.ModuleType, type)):
            return None
        return [(".__self__", owner)]
    return None


def _collect_reachable_ids_with_paths(
    obj: Any,
    path: str,
    visited: Set[int],
    id_to_path: Dict[int, str],
) -> None:
    """
    Recursively collect all object IDs reachable from obj, tracking paths.

    This traverses the object graph and records both the object ID and
    the path to reach it (e.g., "['key'].attr[0]").

    Args:
        obj: The object to traverse
        path: Current path string (e.g., "['key']" or ".attr")
        visited: Set of already-visited object IDs (to handle cycles)
        id_to_path: Dict mapping object ID to the first path that reached it
    """
    obj_id = id(obj)
    if obj_id in visited:
        return  # Already visited (handles circular refs)

    # Skip immutable atomics - can't be mutated, no aliasing concern
    if isinstance(obj, _IMMUTABLE_ATOMIC_TYPES):
        return

    # Skip numpy scalar types
    if isinstance(obj, (np.integer, np.floating, np.complexfloating, np.bool_)):
        return

    refs = _callable_referents(obj)
    if refs is not None:
        visited.add(obj_id)
        for suffix, v in refs:
            _collect_reachable_ids_with_paths(v, path + suffix, visited, id_to_path)
        return

    # Skip singleton types (classes, functions, modules, etc.)
    # These are shared objects - finding them in multiple variables doesn't
    # indicate meaningful aliasing. See _SINGLETON_TYPES comment for details.
    if isinstance(obj, _SINGLETON_TYPES):
        return

    # Handle opaque objects (e.g., Keras/PyTorch models) - treat internal structure as
    # atomic, but DO traverse custom attributes for alias detection
    handler = OpaqueRegistry.get_handler(obj)
    if handler is not None:
        visited.add(obj_id)
        if obj_id not in id_to_path:
            id_to_path[obj_id] = path

        # Traverse custom attributes that we capture in get_mutable_state()
        # These may contain aliased references to other notebook variables
        try:
            custom_attrs = handler.get_traversable_attrs(obj)
            for attr_name, attr_value in custom_attrs.items():
                _collect_reachable_ids_with_paths(
                    attr_value, f"{path}.{attr_name}", visited, id_to_path
                )
        except Exception:
            pass  # Best-effort traversal

        return  # Don't recurse into internal opaque object structure

    visited.add(obj_id)
    # Record the first path to this object
    if obj_id not in id_to_path:
        id_to_path[obj_id] = path

    # Recurse into containers
    try:
        if isinstance(obj, dict):
            # OPTIMIZATION: Skip large dicts with only primitive values.
            if len(obj) >= _LARGE_LIST_THRESHOLD and is_primitive_container(obj):
                return
            for k, v in obj.items():
                key_repr = repr(k) if not isinstance(k, str) else f"'{k}'"
                _collect_reachable_ids_with_paths(
                    v, f"{path}[{key_repr}]", visited, id_to_path
                )
        elif isinstance(obj, (list, tuple)):
            # OPTIMIZATION: Skip large lists/tuples known to contain only primitives.
            if len(obj) >= _LARGE_LIST_THRESHOLD and is_primitive_container(obj):
                return
            for i, item in enumerate(obj):
                _collect_reachable_ids_with_paths(
                    item, f"{path}[{i}]", visited, id_to_path
                )
        elif isinstance(obj, (set, frozenset)):
            # OPTIMIZATION: Skip large sets with only primitive elements.
            if (
                isinstance(obj, set)
                and len(obj) >= _LARGE_LIST_THRESHOLD
                and is_primitive_container(obj)
            ):
                return
            for item in obj:
                _collect_reachable_ids_with_paths(
                    item, f"{path}<set>", visited, id_to_path
                )
        elif cudf_compat.is_cudf_object(obj):
            # cuDF objects live on GPU — their internal buffers can't alias with
            # other Python-level notebook variables. Just track the top-level ID.
            return
        elif isinstance(obj, pd.DataFrame):
            # Track internal block manager (persistent object)
            if hasattr(obj, "_mgr"):
                mgr_id = id(obj._mgr)
                visited.add(mgr_id)
                if mgr_id not in id_to_path:
                    id_to_path[mgr_id] = f"{path}._mgr"
            # NOTE: We do NOT track df[col].values because .values creates a
            # TEMPORARY array whose id() can be reused by the memory allocator.
            # We only recurse into object-dtype columns to find nested references.
            # Optimization: Check dtype directly, iterate Series (avoids .values array creation)
            # Use iloc to avoid issues with MultiIndex columns
            for col_idx in range(len(obj.columns)):
                try:
                    col = obj.columns[col_idx]
                    series = obj.iloc[:, col_idx]
                    if series.dtype == object:
                        # FAST PATH: Skip object columns with immutable scalars (strings, ints, etc.)
                        # These can't have nested mutable references
                        kind = infer_dtype(series, skipna=True)
                        if kind in _IMMUTABLE_INFERRED_KINDS:
                            continue  # All scalars are immutable, no nested refs possible
                        col_repr = repr(col) if not isinstance(col, str) else f"'{col}'"
                        for i, item in enumerate(series):
                            _collect_reachable_ids_with_paths(
                                item, f"{path}[{col_repr}][{i}]", visited, id_to_path
                            )
                except Exception:
                    pass
        elif isinstance(obj, pd.Series):
            # NOTE: We do NOT track series.values because .values creates a
            # TEMPORARY array whose id() can be reused by the memory allocator.
            # We only recurse into object-dtype series to find nested references.
            # Optimization: Check dtype directly, iterate Series (avoids .values array creation)
            try:
                if obj.dtype == object:
                    # FAST PATH: Skip object Series with immutable scalars
                    kind = infer_dtype(obj, skipna=True)
                    if kind not in _IMMUTABLE_INFERRED_KINDS:
                        for i, item in enumerate(obj):
                            _collect_reachable_ids_with_paths(
                                item, f"{path}[{i}]", visited, id_to_path
                            )
            except Exception:
                pass
        elif isinstance(obj, np.ndarray):
            # Track base array if this is a view (for proper view aliasing)
            # The base array is a persistent object, not a temporary.
            if obj.base is not None:
                base_id = id(obj.base)
                visited.add(base_id)
                if base_id not in id_to_path:
                    id_to_path[base_id] = f"{path}.base"
                _collect_reachable_ids_with_paths(
                    obj.base, f"{path}.base", visited, id_to_path
                )
            if obj.dtype == object:
                try:
                    for i, item in enumerate(obj.flat):
                        _collect_reachable_ids_with_paths(
                            item, f"{path}[{i}]", visited, id_to_path
                        )
                except Exception:
                    pass
        elif hasattr(obj, "__dict__"):
            for attr, v in obj.__dict__.items():
                _collect_reachable_ids_with_paths(
                    v, f"{path}.{attr}", visited, id_to_path
                )
        elif hasattr(obj, "__slots__"):
            for slot in obj.__slots__:
                if hasattr(obj, slot):
                    _collect_reachable_ids_with_paths(
                        getattr(obj, slot), f"{path}.{slot}", visited, id_to_path
                    )
    except Exception:
        pass


def _collect_reachable_ids(obj: Any, visited: Set[int]) -> None:
    """
    Recursively collect all object IDs reachable from obj.

    This traverses the object graph and adds the ID of every mutable object
    to the visited set. Used to build the alias detection index.

    Args:
        obj: The object to traverse
        visited: Set to add object IDs to (modified in place)
    """
    obj_id = id(obj)
    if obj_id in visited:
        return  # Already visited (handles circular refs)

    # Skip immutable atomics - can't be mutated, no aliasing concern
    if isinstance(obj, _IMMUTABLE_ATOMIC_TYPES):
        return

    # Skip numpy scalar types
    if isinstance(obj, (np.integer, np.floating, np.complexfloating, np.bool_)):
        return

    refs = _callable_referents(obj)
    if refs is not None:
        visited.add(obj_id)
        for _suffix, v in refs:
            _collect_reachable_ids(v, visited)
        return

    # Skip singleton types (classes, functions, modules, etc.)
    # These are shared objects - finding them in multiple variables doesn't
    # indicate meaningful aliasing. See _SINGLETON_TYPES comment for details.
    if isinstance(obj, _SINGLETON_TYPES):
        return

    # Handle opaque objects (e.g., Keras/PyTorch models) - treat internal structure as
    # atomic, but DO traverse custom attributes for alias detection
    handler = OpaqueRegistry.get_handler(obj)
    if handler is not None:
        visited.add(obj_id)

        # Traverse custom attributes that we capture in get_mutable_state()
        # These may contain aliased references to other notebook variables
        try:
            custom_attrs = handler.get_traversable_attrs(obj)
            for attr_value in custom_attrs.values():
                _collect_reachable_ids(attr_value, visited)
        except Exception:
            pass  # Best-effort traversal

        return  # Don't recurse into internal opaque object structure

    visited.add(obj_id)

    # Recurse into containers
    try:
        if isinstance(obj, dict):
            # OPTIMIZATION: Skip large dicts with only primitive values.
            if len(obj) >= _LARGE_LIST_THRESHOLD and is_primitive_container(obj):
                return
            for v in obj.values():
                _collect_reachable_ids(v, visited)
        elif isinstance(obj, (list, tuple)):
            # OPTIMIZATION: Skip large lists/tuples known to contain only primitives.
            if len(obj) >= _LARGE_LIST_THRESHOLD and is_primitive_container(obj):
                return
            for item in obj:
                _collect_reachable_ids(item, visited)
        elif isinstance(obj, (set, frozenset)):
            # OPTIMIZATION: Skip large sets with only primitive elements.
            if (
                isinstance(obj, set)
                and len(obj) >= _LARGE_LIST_THRESHOLD
                and is_primitive_container(obj)
            ):
                return
            for item in obj:
                _collect_reachable_ids(item, visited)
        elif cudf_compat.is_cudf_object(obj):
            # cuDF objects live on GPU — their internal buffers (rmm DeviceBuffer,
            # cudf Column, etc.) can't alias with other Python-level notebook
            # variables. Just track the top-level ID and skip internal traversal.
            # This avoids O(num_columns) __dict__ traversal that causes check times
            # to scale severely with DataFrame width.
            return
        elif isinstance(obj, pd.DataFrame):
            # Track internal block manager (persistent object)
            if hasattr(obj, "_mgr"):
                visited.add(id(obj._mgr))
            # NOTE: We do NOT track df[col].values because .values creates a
            # TEMPORARY array whose id() can be reused by the memory allocator.
            # We only recurse into object-dtype columns to find nested references.
            # Optimization: Check dtype directly, iterate Series (avoids .values array creation)
            # Use iloc to avoid issues with MultiIndex columns
            for col_idx in range(len(obj.columns)):
                try:
                    series = obj.iloc[:, col_idx]
                    if series.dtype == object:
                        # FAST PATH: Skip object columns with immutable scalars (strings, ints, etc.)
                        # These can't have nested mutable references
                        kind = infer_dtype(series, skipna=True)
                        if kind in _IMMUTABLE_INFERRED_KINDS:
                            continue  # All scalars are immutable, no nested refs possible
                        for item in series:
                            _collect_reachable_ids(item, visited)
                except Exception:
                    pass
        elif isinstance(obj, pd.Series):
            # NOTE: We do NOT track series.values because .values creates a
            # TEMPORARY array whose id() can be reused by the memory allocator.
            # We only recurse into object-dtype series to find nested references.
            # Optimization: Check dtype directly, iterate Series (avoids .values array creation)
            try:
                if obj.dtype == object:
                    # FAST PATH: Skip object Series with immutable scalars
                    kind = infer_dtype(obj, skipna=True)
                    if kind not in _IMMUTABLE_INFERRED_KINDS:
                        for item in obj:
                            _collect_reachable_ids(item, visited)
            except Exception:
                pass
        elif isinstance(obj, np.ndarray):
            # Track base array if this is a view (persistent object)
            if obj.base is not None:
                visited.add(id(obj.base))
                _collect_reachable_ids(obj.base, visited)
            # For object-dtype arrays, recurse into elements
            if obj.dtype == object:
                try:
                    for item in obj.flat:
                        _collect_reachable_ids(item, visited)
                except Exception:
                    pass
        elif hasattr(obj, "__dict__"):
            # User-defined objects
            for v in obj.__dict__.values():
                _collect_reachable_ids(v, visited)
        elif hasattr(obj, "__slots__"):
            # Slots-based objects
            for slot in obj.__slots__:
                if hasattr(obj, slot):
                    _collect_reachable_ids(getattr(obj, slot), visited)
    except Exception:
        # If traversal fails, we've at least captured the top-level object
        pass


def _is_notebook_class(v: Any) -> bool:
    """A class defined in the notebook (``__module__ == "__main__"``)."""
    return isinstance(v, type) and getattr(v, "__module__", None) == "__main__"


def _class_data_attrs(cls: type) -> Dict[str, Any]:
    """The data attributes a class holds in its own ``__dict__``: class
    variables such as ``n = 0``. Methods, descriptors (properties,
    classmethods, staticmethods), nested classes and dunder names are code,
    not state, and are left out."""
    out: Dict[str, Any] = {}
    for k, v in vars(cls).items():
        if k.startswith("__") and k.endswith("__"):
            continue
        if isinstance(v, type) or hasattr(type(v), "__get__"):
            continue
        out[k] = v
    return out


def _snapshot_class_state(values: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Deep copies of the data attributes of every notebook class in
    ``values`` (variable name -> class). Classes themselves are checkpointed by
    reference (instances and ``isinstance`` depend on their identity), so
    without this a cell that changes ``C.n`` is invisible to the diff and
    rollback cannot undo it. An attribute that cannot be copied is skipped."""
    state: Dict[str, Dict[str, Any]] = {}
    for name, v in values.items():
        if not _is_notebook_class(v):
            continue
        attrs: Dict[str, Any] = {}
        for k, a in _class_data_attrs(v).items():
            try:
                attrs[k] = deepcopy(a, {})
            except Exception:
                continue
        state[name] = attrs
    return state


class MemoryCheckpoint:
    """
    A snapshot of the kernel's user namespace at a point in time.

    MemoryCheckpoints store deep copies of variables along with metadata for
    deep alias detection (via precomputed alias index).

    Attributes:
        name: Identifier for this checkpoint
        user_ns: Deep-copied user namespace variables

    Deep Alias Detection Attributes (built lazily on first query, see section 12):
        _reachable_ids: Dict[var_name, Set[obj_id]] - all object IDs reachable
            from each variable via traversing nested containers. Used to find
            which variables share internal references.
        _id_to_vars: Dict[obj_id, Set[var_name]] - reverse index mapping each
            object ID to all variable names that contain it. Enables efficient
            lookup of aliases for a given set of accessed variables.
        _id_to_paths: Dict[obj_id, Dict[var_name, path_str]] - maps each object
            ID to the paths within each variable that reach it (e.g., "a['b'][0]").
            Used for detailed logging of alias relationships (only when FLOWBOOK_LOG_DEEP_ALIASES=1).
        _alias_index_built: bool - True if the alias index has been built.

    Note:
        The alias index only tracks PERSISTENT objects - not temporary objects
        created by property accessors like .values or .data which can have their
        id() reused by Python's memory allocator after garbage collection.
    """

    def __init__(
        self,
        name: str,
        user_ns: dict[str, Any],
        cudf_origins: Optional["cudf_compat.CuDFOriginTracker"] = None,
        original_ids: Optional[Dict[str, int]] = None,
        df_subset_relations: Optional[List["SubsetRelation"]] = None,
    ):
        """
        Create a new checkpoint.

        Args:
            name: Identifier for this checkpoint
            user_ns: Deep-copied user namespace variables
            cudf_origins: Optional tracker for cudf object origins (for restore)
            original_ids: Optional mapping from variable names to original object IDs
                (before deep copy). Used for incremental checkpointing to detect
                which objects can be reused without comparison.
            df_subset_relations: Optional list of DataFrame subset relations for
                optimized storage. When present, child DataFrames are stored as
                indices into parent DataFrames rather than full copies.
        """
        self.name = name
        self.user_ns = user_ns

        # Original object IDs for incremental checkpointing (var_name -> id(original))
        # When set, enables identity-based short-circuit during diff:
        # if checkpoint has same original_id as live object, diff can skip comparison
        self._original_ids: Dict[str, int] = original_ids or {}

        # cuDF origin tracking (for restore)
        from flowbook.kernel_support import cudf_compat

        self._cudf_origins = cudf_origins or cudf_compat.CuDFOriginTracker()

        # DataFrame subset relations for optimized storage
        # See df_subset_detector.py for details
        self._df_subset_relations: List["SubsetRelation"] = df_subset_relations or []

        # Deep alias detection index (built lazily on first query)
        self._reachable_ids: Dict[str, Set[int]] = {}
        self._id_to_vars: Dict[int, Set[str]] = {}
        # Path tracking for alias logging: maps (var_name, obj_id) -> path string
        self._id_to_paths: Dict[int, Dict[str, str]] = {}
        self._alias_index_built: bool = False

        # Names that were bound but could not be copied (generators, open
        # files, ...) mapped to the id of the object they were bound to. A
        # restore leaves such a binding alone while it still holds that object
        # (AUDIT-11); set by MemoryCheckpoints.save / save_incremental.
        self._uncopied_ids: Dict[str, int] = {}

        # Data attributes of notebook classes at save time (variable name ->
        # {attr: deep copy}); see _snapshot_class_state. Set by
        # MemoryCheckpoints.save / save_incremental.
        self._class_state: Dict[str, Dict[str, Any]] = {}

    def materialized_ns(self, keys: "set[str] | None" = None) -> dict[str, Any]:
        """user_ns plus DataFrame subsets reconstructed from their relations.

        ``save`` stores subset DataFrames as relations to a parent instead of
        copies, so ``user_ns`` lacks them. Comparing ``user_ns`` directly
        against a live namespace reports every subset as different. This
        returns a namespace with the subsets named in ``keys`` (all when None)
        rebuilt, resolving parent chains first. Returns ``user_ns`` itself when
        there are no relations.
        """
        if not self._df_subset_relations:
            return self.user_ns
        needed = None
        if keys is not None:
            needed = set(keys)
            # pull in parents (transitively) of any wanted subset
            grew = True
            while grew:
                grew = False
                for r in self._df_subset_relations:
                    if r.child_var in needed and r.parent_var not in needed:
                        needed.add(r.parent_var)
                        grew = True
        ns = dict(self.user_ns)
        for relation in topological_sort_relations(self._df_subset_relations):
            if needed is not None and relation.child_var not in needed:
                continue
            parent_df = ns.get(relation.parent_var)
            if parent_df is None:
                continue
            try:
                ns[relation.child_var] = reconstruct_from_subset(parent_df, relation)
            except Exception as e:  # pragma: no cover - defensive, mirrors restore()
                log(f"WARNING: Failed to reconstruct subset '{relation.child_var}' for diff: {e}")
        return ns

    def _build_alias_index(self) -> None:
        """
        Build the deep alias detection index.

        This computes:
        - _reachable_ids: Maps each variable name to set of all object IDs reachable from it
        - _id_to_vars: Reverse index - maps object ID to all variable names containing it
        - _id_to_paths: Maps object ID to dict of {var_name: path_string} for logging

        These indexes are used by _expand_with_deep_aliases() in sdc_enforcer.py to
        efficiently find all variables that share internal references with a given
        set of accessed variables.

        Called once during checkpoint creation. Since checkpoints are immutable,
        the index never needs to be recomputed.
        """
        from collections import defaultdict

        with timer(
            key="alias:build_index",
            message=f"Building alias index for checkpoint '{self.name}'",
        ):
            self._reachable_ids = {}
            self._id_to_vars = defaultdict(set)
            self._id_to_paths = defaultdict(dict)

            total_ids_collected = 0

            # Phase 1: Collect all reachable IDs for each variable
            # Optimization: Only track paths when logging is enabled (saves ~30-50% time)
            track_paths = _LOG_DEEP_ALIASES
            slow_vars = []

            with timer(key="alias:collect", message="Collecting reachable IDs"):
                for var_name, var_value in self.user_ns.items():
                    visited: Set[int] = set()

                    t0 = time.perf_counter()
                    if track_paths:
                        # Full path tracking for detailed alias logging
                        id_to_path: Dict[int, str] = {}
                        _collect_reachable_ids_with_paths(
                            var_value, var_name, visited, id_to_path
                        )
                        # Store paths
                        for obj_id, path in id_to_path.items():
                            self._id_to_paths[obj_id][var_name] = path
                    else:
                        # Fast path: no path tracking
                        _collect_reachable_ids(var_value, visited)
                    var_collect_time = time.perf_counter() - t0

                    self._reachable_ids[var_name] = visited
                    total_ids_collected += len(visited)

                    # Track slow variables for warning
                    if (
                        len(visited) > _SLOW_OBJECT_DTYPE_THRESHOLD
                        or var_collect_time > 0.005
                    ):
                        slow_vars.append(
                            (var_name, len(visited), var_collect_time * 1000)
                        )

            # Log warnings for slow variables
            for var_name, num_ids, time_ms in slow_vars:
                # Identify the cause
                var_value = self.user_ns[var_name]
                cause = ""
                if isinstance(var_value, pd.DataFrame):
                    # Use iloc to avoid issues with MultiIndex columns
                    obj_cols = [
                        var_value.columns[i]
                        for i in range(len(var_value.columns))
                        if var_value.iloc[:, i].dtype == object
                    ]
                    if obj_cols:
                        total_obj_elements = sum(len(var_value) for _ in obj_cols)
                        cause = f" (DataFrame with {len(obj_cols)} object-dtype columns, {total_obj_elements} elements)"
                elif isinstance(var_value, pd.Series) and var_value.dtype == object:
                    cause = f" (Series with {len(var_value)} object-dtype elements)"
                elif isinstance(var_value, np.ndarray) and var_value.dtype == object:
                    cause = f" (ndarray with {var_value.size} object-dtype elements)"
                log(
                    f"[alias-index] WARNING: slow var '{var_name}' (type={type(var_value).__name__}): {num_ids} IDs in {time_ms:.1f}ms{cause}"
                )

            # Phase 2: Build reverse index in one pass
            # This is O(total_ids) but we batch the set.add calls per variable
            with timer(key="alias:reverse", message="Building reverse index"):
                for var_name, visited in self._reachable_ids.items():
                    for obj_id in visited:
                        self._id_to_vars[obj_id].add(var_name)

            # Convert defaultdicts to regular dicts
            self._id_to_vars = dict(self._id_to_vars)
            self._id_to_paths = dict(self._id_to_paths)

            # Log summary
            num_vars = len(self.user_ns)
            num_unique_ids = len(self._id_to_vars)
            log(
                f"[alias-index] {num_vars} vars, {total_ids_collected} total IDs, {num_unique_ids} unique IDs"
            )

            self._alias_index_built = True

    def get_aliases_for_vars(
        self, accessed_vars: Set[str], log_aliases: bool = False
    ) -> Set[str]:
        """
        Get all variables that share internal references with the given variables.

        This uses the precomputed alias index to efficiently find aliases.
        The index is built lazily on first call.
        O(accessed_vars + number_of_aliases) instead of O(total_objects_in_namespace).

        Args:
            accessed_vars: Set of variable names to find aliases for
            log_aliases: If True, log discovered alias relationships

        Returns:
            Set of all variable names that share any internal reference with
            the accessed variables (including the original accessed_vars)
        """
        # Lazy index building: only build when first needed
        if not self._alias_index_built:
            self._build_alias_index()

        if not self._reachable_ids:
            # Empty namespace - just return accessed_vars
            return accessed_vars

        # Step 1: Collect all reachable IDs from accessed vars
        all_reachable_ids: Set[int] = set()
        accessed_ids_by_var: Dict[str, Set[int]] = {}
        for var_name in accessed_vars:
            if var_name in self._reachable_ids:
                var_ids = self._reachable_ids[var_name]
                all_reachable_ids |= var_ids
                accessed_ids_by_var[var_name] = var_ids

        # Step 2: Find all vars containing any of these IDs
        all_relevant_vars: Set[str] = set()
        # Track which IDs caused each alias for logging
        alias_reasons: Dict[str, List[tuple]] = (
            {}
        )  # alias_var -> [(accessed_var, path1, path2)]

        for obj_id in all_reachable_ids:
            vars_with_id = self._id_to_vars.get(obj_id, set())
            for alias_var in vars_with_id:
                if (
                    alias_var not in accessed_vars
                    and alias_var not in all_relevant_vars
                ):
                    # This is a newly discovered alias
                    if log_aliases or _LOG_DEEP_ALIASES:
                        # Find which accessed var shares this ID
                        for accessed_var, acc_ids in accessed_ids_by_var.items():
                            if obj_id in acc_ids:
                                # Get paths for both variables
                                paths = self._id_to_paths.get(obj_id, {})
                                acc_path = paths.get(accessed_var, accessed_var)
                                alias_path = paths.get(alias_var, alias_var)
                                if alias_var not in alias_reasons:
                                    alias_reasons[alias_var] = []
                                alias_reasons[alias_var].append(
                                    (accessed_var, acc_path, alias_path)
                                )
                                break
                all_relevant_vars.add(alias_var)

        # Log discovered aliases
        if (log_aliases or _LOG_DEEP_ALIASES) and alias_reasons:
            for alias_var, reasons in sorted(alias_reasons.items()):
                for accessed_var, acc_path, alias_path in reasons:
                    log(f"[deep-alias] {acc_path} ↔ {alias_path} (share internal ref)")

        # Step 3: Include original accessed vars (for new variable case)
        all_relevant_vars |= accessed_vars

        return all_relevant_vars

    @staticmethod
    def diff(
        a: MemoryCheckpoint,
        b: "MemoryCheckpoint | dict",
        keys_to_include: set[str] | None = None,
        use_leq: bool = False,
        column_rbw: Optional[Dict[str, Set[str]]] = None,
        structural_reads: Optional[Dict[str, Set[str]]] = None,
        structural_mode: Optional["StructuralTrackingMode"] = None,
    ):
        """
        Compare a checkpoint against another checkpoint or a raw namespace dict.

        Args:
            a: First checkpoint to compare (pre-execution state)
            b: Second checkpoint or raw namespace dict to compare (post-execution state).
               Accepts raw dict to support diffing against live namespace without
               creating a post-checkpoint (optimization: eliminates ~50% of checkpoint
               overhead by avoiding the second deep copy).
            keys_to_include: Optional set of keys to limit comparison to
            use_leq: If True, use leq mode where extra keys in b are allowed
                     and DataFrames in b can have extra columns
            column_rbw: Optional column-level reads-before-writes mapping.
                       Maps variable path to set of column names that were RBW.
                       When provided with use_leq=True, only these columns are
                       compared for each DataFrame.
            structural_reads: Optional structural attribute reads mapping.
                       Maps variable path to set of structural attributes read
                       (e.g., 'columns', 'shape', 'len'). Used with structural_mode.
            structural_mode: How to handle structural reads (OFF, WARN, ENFORCE).
                       If None, defaults to OFF.

        Returns:
            MemoryCheckpointDiffResult: Structured diff tree with only differences
        """
        with timer(key="checkpoint_diff:setup", message="[diff] Setup"):
            from flowbook.kernel_support.structural_tracking import (
                StructuralTrackingMode,
            )

            if structural_mode is None:
                structural_mode = StructuralTrackingMode.OFF

        with timer(key="checkpoint_diff:create", message="[diff] Create Diff object"):
            differ = Diff(
                strict=False,
                report_close=False,
                atol=0,
                rtol=0,
                exact=True,
                use_leq=use_leq,
                column_rbw=column_rbw,
                structural_reads=structural_reads or {},
                structural_mode=structural_mode,
            )

        # Support both MemoryCheckpoint and raw dict for argument b.
        # Subset DataFrames are stored as relations, not in user_ns, so a
        # checkpoint side must be materialized or every subset compares as
        # missing against the live namespace (a phantom "changed" write).
        a_ns = a.materialized_ns(keys_to_include)
        b_ns = b.materialized_ns(keys_to_include) if isinstance(b, MemoryCheckpoint) else b

        with timer(key="checkpoint_diff:compare", message="[diff] Compare namespaces"):
            result = differ.diff(a_ns, b_ns, keys_to_include)

        # Notebook classes are held by reference, so the comparison above sees
        # the same object on both sides; compare their data attributes with
        # the snapshot taken at save time.
        for var, before in getattr(a, "_class_state", {}).items():
            if keys_to_include is not None and var not in keys_to_include:
                continue
            if var in result.differences:
                continue
            cls = b_ns.get(var)
            if cls is None or cls is not a_ns.get(var):
                continue  # rebound or deleted: the comparison above reports it
            if isinstance(b, MemoryCheckpoint):
                after = getattr(b, "_class_state", {}).get(var, {})
            else:
                after = _class_data_attrs(cls)
            node = differ._compare_values(before, after, var)
            if node:
                result.differences[var] = node

        return result


class MemoryCheckpoints:
    """
    Manager for multiple named checkpoints of kernel state.

    Provides save, restore, and comparison operations for kernel namespace
    snapshots. Handles deep copying with special optimizations for pandas
    objects via custom deepcopy module.

    Attributes:
        sanity_check: If True, verify copies match originals after save
        saved: Dictionary mapping checkpoint names to MemoryCheckpoint objects
        _instance: Class variable pointing to the most recently created instance
                   (used for external access to checkpoint costs)
    """

    # Class variable to hold reference to the active instance
    # This allows external code (like compare_baseline) to access checkpoint costs
    _instance: "MemoryCheckpoints | None" = None

    def __init__(
        self,
        sanity_check: bool = False,
        warn_classes: bool = True,
        optimize_df_subsets: bool = False,
        df_subset_min_rows: int = 100,
        df_subset_min_savings_bytes: int = 10 * 1024,
        df_subset_max_dataframes: int = 20,
        df_subset_timeout_ms: float = 1000,
    ):
        """
        Initialize the checkpoint manager.

        Args:
            sanity_check: If True, verify copies match originals after save
            warn_classes: If True, warn when user-defined classes are checkpointed, since
                class variables won't be properly restored. Default True.
            optimize_df_subsets: If True, detect DataFrame subset relationships and
                store indices instead of full copies. Default False: with pandas
                copy-on-write a checkpoint already shares unchanged data with the
                namespace, while detection compares every value of the common
                columns before each cell (seconds for millions of rows).
                %df_subset_checkpoints on enables it.
            df_subset_min_rows: Minimum rows for a DataFrame to be considered for
                subset optimization. Default 100.
            df_subset_min_savings_bytes: Minimum bytes saved to create a subset
                relation. Default 10 KB.
            df_subset_max_dataframes: Maximum number of DataFrames to analyze for
                subset relationships. Default 20.
            df_subset_timeout_ms: Maximum time in ms for subset detection. Default 1000.
        """
        self.sanity_check = sanity_check
        self.warn_classes = warn_classes
        self.saved: dict[str, MemoryCheckpoint] = {}

        # DataFrame subset optimization settings
        self.optimize_df_subsets = optimize_df_subsets
        self._df_subset_detector = DataFrameSubsetDetector(
            min_rows=df_subset_min_rows,
            min_savings_bytes=df_subset_min_savings_bytes,
            max_dataframes=df_subset_max_dataframes,
            timeout_ms=df_subset_timeout_ms,
        )

        # Register this instance as the singleton
        MemoryCheckpoints._instance = self

        # Memo dict from the last deepcopy operation, exposed for StableIdMap transfer
        # Maps id(original) → copy_object. See flowbook/kernel/loc_ids.py
        self._last_memo: dict[int, Any] = {}

        # Per-variable memory costs from last deepcopy (populated by Scalene tracking)
        self._last_var_memory_costs: dict[str, dict] = {}

        # Per-checkpoint memory costs (keyed by checkpoint name)
        # This allows tracking pre and post checkpoint costs separately
        self._var_memory_costs_by_checkpoint: dict[str, dict[str, dict]] = {}

        # Ensure copy-on-write is enabled for performance (pandas 2.x only;
        # always on in pandas >= 3.0 and accessing the option triggers a warning)
        if pd.__version__ < "3" and hasattr(pd.options.mode, "copy_on_write"):
            if not pd.options.mode.copy_on_write:
                log(
                    "WARNING: pandas copy_on_write was disabled - re-enabling for checkpoint performance"
                )
                pd.options.mode.copy_on_write = True

    def set_df_subset_optimization(self, enabled: bool) -> None:
        """
        Enable or disable DataFrame subset optimization.

        When enabled, the checkpoint system detects DataFrames that are row-subsets
        of other DataFrames and stores only indices instead of full copies.

        Args:
            enabled: True to enable, False to disable
        """
        self.optimize_df_subsets = enabled
        log(
            f"DataFrame subset checkpoint optimization: {'enabled' if enabled else 'disabled'}"
        )

    def get_df_subset_optimization_status(self) -> dict:
        """
        Get current DataFrame subset optimization settings.

        Returns:
            Dictionary with current settings including enabled state and thresholds.
        """
        return {
            "enabled": self.optimize_df_subsets,
            "min_rows": self._df_subset_detector.min_rows,
            "min_savings_bytes": self._df_subset_detector.min_savings_bytes,
            "max_dataframes": self._df_subset_detector.max_dataframes,
            "timeout_ms": self._df_subset_detector.timeout_ms,
        }

    def _estimate_size(self, variables: dict[str, Any]) -> int:
        """
        Estimate the memory size of variables in bytes.

        This is a rough estimate using sys.getsizeof() which may underestimate
        for complex nested structures. It's meant for warning purposes only.

        Args:
            variables: Dictionary of variables to estimate

        Returns:
            Estimated size in bytes
        """
        import sys

        total_size = 0
        for k, v in variables.items():
            try:
                # Get size of the object
                size = sys.getsizeof(v)

                # For pandas DataFrames/Series, use memory_usage()
                if isinstance(v, pd.DataFrame):
                    size = v.memory_usage(deep=True).sum()
                elif isinstance(v, pd.Series):
                    size = v.memory_usage(deep=True)
                elif isinstance(v, np.ndarray):
                    size = v.nbytes

                total_size += size
            except Exception:
                # If we can't estimate, skip this variable
                pass

        return total_size

    def _deep_copy_user_ns(
        self, variables: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[int, Any], dict[str, Exception]]:
        """
        Deep copy a dictionary of variables using custom deepcopy module.

        Uses flowbook.kernel.deepcopy which has special handling for:
        - pandas DataFrames: shallow copy + deep copy object columns
        - pandas Series: shallow copy + deep copy if object dtype
        - Functions: deep copy closure and mutable defaults

        If Scalene memory tracking is enabled, also records the memory
        cost of copying each variable, stored in self._last_var_memory_costs.

        Args:
            variables: Dictionary of variables to copy

        Returns:
            Tuple of (copied dictionary, memo dictionary for tracking copied objects,
                     dictionary of failed variables with their exceptions)
        """
        from flowbook.kernel_support.heap_size import HeapSizer

        copied = {}
        memo = {}
        failed = {}
        var_memory_costs = {}  # Per-variable memory tracking

        # Use HeapSizer for memory tracking
        sizer = HeapSizer()

        loop_start = time.time()
        for k, v in variables.items():
            try:
                # Measure object size only when profiling (expensive for complex objects)
                if _PROFILE_CHECKPOINT:
                    sizeof_start = time.time()
                    obj_size = sizer.sizeof(v, owned_only=True)
                    sizeof_ms = (time.time() - sizeof_start) * 1000
                else:
                    obj_size = 0
                    sizeof_ms = 0

                # Use custom deepcopy which handles pandas and functions specially
                start_time = time.time()
                copied[k] = deepcopy(v, memo)
                end_time = time.time()
                duration_ms = (end_time - start_time) * 1000  # Convert to milliseconds

                # Store both memory and timing costs per variable
                var_memory_costs[k] = {
                    "bytes": obj_size,
                    "type": type(v).__name__,
                    "module": type(v).__module__,
                    "deepcopy_ms": duration_ms,  # Per-variable checkpoint timing
                    "sizeof_ms": sizeof_ms,  # Per-variable sizeof timing
                }

                if _PROFILE_CHECKPOINT:
                    # Record timing keyed by type name (in milliseconds)
                    type_module = type(v).__module__
                    type_name = type(v).__name__
                    output.add_timing(
                        f"deepcopy:{type_module}.{type_name}", duration_ms
                    )

                if duration_ms > 10 or _PROFILE_CHECKPOINT:  # 10ms threshold
                    log(f"Deep copying variable {k} took {duration_ms:.1f} ms")
            except Exception as e:
                error_msg = f"Failed to deep copy variable {k}: {type(e).__name__}: {e}"

                # Add helpful hints based on the type
                if isinstance(v, types.GeneratorType):
                    error_msg += "\n  Hint: Generators cannot be checkpointed (they maintain execution state)"
                elif hasattr(type(v), "__module__") and type(v).__module__.startswith(
                    "matplotlib"
                ):
                    error_msg += (
                        "\n  Hint: Matplotlib objects are excluded from checkpoints"
                    )
                elif isinstance(v, types.ModuleType):
                    error_msg += "\n  Hint: Modules cannot be checkpointed"
                elif hasattr(v, "__iter__") and not isinstance(
                    v, (str, bytes, list, tuple, dict, set, frozenset)
                ):
                    error_msg += "\n  Hint: Iterator objects may not be checkpointable"
                elif "thread" in str(type(v)).lower() or "lock" in str(type(v)).lower():
                    error_msg += "\n  Hint: Thread/lock objects cannot be pickled"

                # add traceback to error message
                import traceback

                error_msg += "\n  Traceback:\n" + "".join(
                    traceback.format_tb(e.__traceback__)
                )

                log(error_msg)
                # Track variables that failed to copy
                failed[k] = e

        if _PROFILE_CHECKPOINT:
            loop_duration_ms = (time.time() - loop_start) * 1000
            output.add_timing("deepcopy:loop_total", loop_duration_ms)

        # Store memory costs for later retrieval
        if var_memory_costs:
            self._last_var_memory_costs = var_memory_costs

        return copied, memo, failed

    def _is_user_defined_class(self, v: Any) -> bool:
        """
        Check if a value is a user-defined class (not an instance).

        Args:
            v: Value to check

        Returns:
            True if v is a user-defined class, False otherwise
        """
        # Check if it's a type/class
        if not isinstance(v, type):
            return False

        # Exclude built-in types
        if v.__module__ in ("builtins", "__builtin__"):
            return False

        # Exclude common library classes
        if v.__module__.startswith(("pandas", "numpy", "matplotlib", "sklearn")):
            return False

        # It's a user-defined class
        return True

    def checkpointable_value(self, v: Any) -> bool:
        """
        Check if a value can be included in a checkpoint.

        Filters out modules and matplotlib objects which cannot be
        reliably deep copied.

        Args:
            v: Value to check

        Returns:
            True if the value can be checkpointed, False otherwise
        """
        # Skip modules
        if isinstance(v, types.ModuleType):
            return False

        # Skip matplotlib objects (safe access to __module__)
        module = getattr(type(v), "__module__", "")
        if module.startswith("matplotlib"):
            return False

        # Skip numpy arrays containing matplotlib objects
        if isinstance(v, np.ndarray):
            if v.dtype == object:
                try:
                    for item in v.flat:
                        item_module = getattr(type(item), "__module__", "")
                        if item_module.startswith("matplotlib"):
                            return False
                except (AttributeError, TypeError):
                    # If we can't iterate, be conservative and skip
                    return False

        return True

    def checkpointable_vars(self, user_ns: dict[str, Any]) -> dict[str, Any]:
        """
        Filter namespace to variables with valid names.

        Args:
            user_ns: User namespace dictionary

        Returns:
            Filtered dictionary excluding private/system variables
        """
        return filter_user_namespace(user_ns)

    def checkpointable_values(self, user_ns: dict[str, Any]) -> dict[str, Any]:
        """
        Filter namespace to values that can be checkpointed.

        Args:
            user_ns: User namespace dictionary

        Returns:
            Filtered dictionary excluding non-checkpointable values
        """
        return {k: v for k, v in user_ns.items() if self.checkpointable_value(v)}

    def save(
        self, name: str, user_ns: dict[str, Any], max_size_mb: int | None = 1000
    ) -> tuple[dict[str, TypeModel], dict[str, TypeModel]]:
        """
        Save a checkpoint of the current namespace.

        Note: Object dtype columns in DataFrames/Series are automatically converted
        to specialized dtypes (Int64, string, datetime64, etc.) during the deepcopy
        operation. This happens for all DataFrames, including those nested in
        other data structures.

        Args:
            name: Identifier for this checkpoint (overwrites if exists)
            user_ns: User namespace dictionary to checkpoint
            max_size_mb: Warn if estimated checkpoint size exceeds this many MB.
                Set to None to disable size warnings. Default: 1000 MB.

        Returns:
            Tuple of (saved variables with type models, removed variables with type models).
            Removed includes variables that couldn't be checkpointed or failed to copy.

        Raises:
            ValueError: If checkpoint name is empty or whitespace-only
        """
        # Validate checkpoint name
        if not name or not name.strip():
            raise ValueError("MemoryCheckpoint name cannot be empty or whitespace-only")

        # Filter variables ONCE and reuse (optimization: avoid redundant filtering)
        with timer(key="checkpoint:filter_vars", message="Filtering variables"):
            checkpointable_vars = self.checkpointable_vars(user_ns)
            checkpointable_values = self.checkpointable_values(checkpointable_vars)

        # Estimate size and warn if needed (reuses filtered values)
        if max_size_mb is not None:
            estimated_bytes = self._estimate_size(checkpointable_values)
            estimated_mb = estimated_bytes / (1024 * 1024)

            if estimated_mb > max_size_mb:
                log(
                    f"WARNING: MemoryCheckpoint '{name}' estimated at {estimated_mb:.1f} MB (threshold: {max_size_mb} MB)"
                )
                log(
                    f"         Large checkpoints may consume significant memory and time"
                )

        # Warn about user-defined classes if enabled (reuses filtered values)
        if self.warn_classes:
            for var_name, var_value in checkpointable_values.items():
                # Notebook classes have their data attributes snapshotted
                # (_snapshot_class_state); classes imported from elsewhere
                # are checkpointed by reference only.
                if self._is_user_defined_class(var_value) and not _is_notebook_class(var_value):
                    log(
                        f"WARNING: Variable '{var_name}' is a class defined outside the notebook ({var_value.__name__})"
                    )
                    log(
                        f"         Its class variables (mutable class attributes) will NOT be checkpointed or restored"
                    )

        with timer(key="checkpoint:deep_copy", message="Deep copying user namespace"):
            saved = {}
            removed = {}
            df_subset_relations: List[SubsetRelation] = []

            for k in checkpointable_vars.keys() - checkpointable_values.keys():
                removed[k] = get_type_model(user_ns[k])

            # Record cudf origins before deep copy (cudf objects become pandas)
            with timer(key="checkpoint:cudf_origins", message="Recording cudf origins"):
                from flowbook.kernel_support import cudf_compat

                cudf_origins = cudf_compat.CuDFOriginTracker()
                for k, v in checkpointable_values.items():
                    cudf_origins.record(k, v)

            # Track original IDs before deep copy (for incremental checkpointing)
            original_ids = {k: id(v) for k, v in checkpointable_values.items()}

            # Detect DataFrame subset relationships if enabled
            child_vars: Set[str] = set()
            if self.optimize_df_subsets:
                with timer(
                    key="checkpoint:df_subset_detect",
                    message="Detecting DataFrame subsets",
                ):
                    subset_result = self._df_subset_detector.detect(
                        checkpointable_values
                    )
                    child_vars = subset_result.child_vars
                    df_subset_relations = subset_result.relations

                    if subset_result.total_estimated_savings_bytes > 0:
                        savings_mb = subset_result.total_estimated_savings_bytes / (
                            1024 * 1024
                        )
                        log(
                            f"DataFrame subset optimization: {len(df_subset_relations)} relations, "
                            f"~{savings_mb:.1f} MB savings, {subset_result.detection_time_ms:.1f} ms"
                        )

            # Separate variables: copy non-subset vars, store subset vars as relations
            vars_to_copy = {
                k: v for k, v in checkpointable_values.items() if k not in child_vars
            }

            # Use helper to deep copy non-subset variables
            with timer(key="checkpoint:deepcopy", message="Deep copying variables"):
                cp, memo, failed = self._deep_copy_user_ns(vars_to_copy)

            # Expose memo for StableIdMap transfer (see loc_ids.py)
            self._last_memo = memo

            # Remove failed variables from original_ids
            for k in failed:
                original_ids.pop(k, None)

            # Store memory costs keyed by checkpoint name (if Scalene tracking was enabled)
            if self._last_var_memory_costs:
                self._var_memory_costs_by_checkpoint[name] = (
                    self._last_var_memory_costs.copy()
                )

            # Track successfully copied variables
            with timer(key="checkpoint:type_models", message="Generating type models"):
                for k in cp:
                    saved[k] = get_type_model(checkpointable_values[k])

                # Also track child variables (stored as relations, not full copies)
                for relation in df_subset_relations:
                    saved[relation.child_var] = get_type_model(
                        checkpointable_values[relation.child_var]
                    )

                # Track variables that failed to copy
                for k in failed:
                    removed[k] = get_type_model(checkpointable_values[k])

            self.saved[name] = MemoryCheckpoint(
                name, cp, cudf_origins, original_ids, df_subset_relations
            )
            self.saved[name]._uncopied_ids = {
                k: id(user_ns[k]) for k in removed if k in user_ns
            }
            self.saved[name]._class_state = _snapshot_class_state(checkpointable_values)

        if self.sanity_check:
            with timer(key="checkpoint:sanity_check", message="Running sanity check"):
                original = {
                    k: v for k, v in checkpointable_values.items() if k in saved
                }
                differ = Diff(strict=False, report_close=False, atol=0, rtol=0)
                diff_result = differ.diff(original, cp)
                if diff_result.differences:
                    raise ValueError(f"Sanity check failed: {diff_result.differences}")

        return saved, removed

    def save_incremental(
        self,
        name: str,
        user_ns: dict[str, Any],
        accessed_vars: Set[str],
        prior_checkpoint_name: str,
        max_size_mb: int | None = 1000,
    ) -> tuple[dict[str, TypeModel], dict[str, TypeModel]]:
        """
        Save a checkpoint with incremental optimization for untouched variables.

        This is an optimized version of save() that reuses deep copies from a prior
        checkpoint for variables that were not accessed during cell execution AND
        are known "leaf" objects (objects with no internal pointers to other Python
        objects that could create aliasing issues).

        The optimization works by:
        1. Expanding accessed_vars with deep aliases from prior checkpoint
        2. For variables NOT in expanded set with same id as prior AND is_leaf:
           - Reuse the deep copy from prior checkpoint (no copy needed)
           - Store original_id for identity short-circuit during diff
        3. For all other variables: deep copy as usual

        Args:
            name: Identifier for this checkpoint
            user_ns: User namespace dictionary to checkpoint
            accessed_vars: Set of variable names that were accessed (read or written)
                during the cell execution. Typically from TrackingDict.
            prior_checkpoint_name: Name of the prior checkpoint to use for
                alias expansion and value reuse
            max_size_mb: Warn if estimated checkpoint size exceeds this many MB

        Returns:
            Tuple of (saved variables with type models, removed variables with type models)

        Raises:
            ValueError: If checkpoint name is empty
            KeyError: If prior_checkpoint_name doesn't exist
        """
        # Validate inputs
        if not name or not name.strip():
            raise ValueError("MemoryCheckpoint name cannot be empty or whitespace-only")

        prior_cp = self.saved.get(prior_checkpoint_name)
        if prior_cp is None:
            # Fallback to regular save if prior checkpoint doesn't exist
            log(
                f"Prior checkpoint '{prior_checkpoint_name}' not found, using regular save"
            )
            return self.save(name, user_ns, max_size_mb)

        # Filter variables ONCE and reuse
        with timer(key="checkpoint:filter_vars", message="Filtering variables"):
            checkpointable_vars = self.checkpointable_vars(user_ns)
            checkpointable_values = self.checkpointable_values(checkpointable_vars)

        # Expand accessed_vars with deep aliases using prior checkpoint's index
        with timer(key="checkpoint:expand_aliases", message="Expanding aliases"):
            expanded_accessed = self._expand_accessed_vars(
                accessed_vars, prior_cp, checkpointable_values
            )

        # Determine which variables can be reused vs must be copied
        with timer(key="checkpoint:classify_vars", message="Classifying variables"):
            reusable_vars: Dict[str, Any] = {}  # var_name -> prior checkpoint value
            must_copy_vars: Dict[str, Any] = {}  # var_name -> current value
            original_ids: Dict[str, int] = {}  # var_name -> id(current value)

            for var_name, current_value in checkpointable_values.items():
                current_id = id(current_value)

                # Check if variable can be reused from prior checkpoint
                if self._can_reuse_from_prior(
                    var_name, current_value, current_id, expanded_accessed, prior_cp
                ):
                    reusable_vars[var_name] = prior_cp.user_ns[var_name]
                    # Track original ID for identity short-circuit during diff
                    original_ids[var_name] = current_id
                else:
                    must_copy_vars[var_name] = current_value

        # Log reuse statistics
        total_vars = len(checkpointable_values)
        reused_count = len(reusable_vars)
        if reused_count > 0:
            log(
                f"Incremental checkpoint: reusing {reused_count}/{total_vars} variables"
            )

        # Size warning (only for variables that need copying)
        if max_size_mb is not None and must_copy_vars:
            estimated_bytes = self._estimate_size(must_copy_vars)
            estimated_mb = estimated_bytes / (1024 * 1024)
            if estimated_mb > max_size_mb:
                log(
                    f"WARNING: Incremental checkpoint '{name}' copying ~{estimated_mb:.1f} MB"
                )

        # Deep copy only the variables that need it
        with timer(
            key="checkpoint:deep_copy", message="Deep copying modified variables"
        ):
            saved = {}
            removed = {}

            for k in checkpointable_vars.keys() - checkpointable_values.keys():
                removed[k] = get_type_model(user_ns[k])

            # Record cudf origins before deep copy
            with timer(key="checkpoint:cudf_origins", message="Recording cudf origins"):
                from flowbook.kernel_support import cudf_compat

                cudf_origins = cudf_compat.CuDFOriginTracker()
                for k, v in checkpointable_values.items():
                    cudf_origins.record(k, v)

            # Deep copy only variables that need it
            with timer(key="checkpoint:deepcopy", message="Deep copying variables"):
                copied, memo, failed = self._deep_copy_user_ns(must_copy_vars)

            # Expose memo for StableIdMap transfer (see loc_ids.py)
            self._last_memo = memo

            # Merge reused variables into the checkpoint
            cp = dict(copied)
            cp.update(reusable_vars)

            # Store memory costs if available
            if self._last_var_memory_costs:
                self._var_memory_costs_by_checkpoint[name] = (
                    self._last_var_memory_costs.copy()
                )

            # Track type models
            with timer(key="checkpoint:type_models", message="Generating type models"):
                for k in cp:
                    saved[k] = get_type_model(checkpointable_values[k])
                for k in failed:
                    removed[k] = get_type_model(checkpointable_values[k])

            self.saved[name] = MemoryCheckpoint(name, cp, cudf_origins, original_ids)
            self.saved[name]._uncopied_ids = {
                k: id(user_ns[k]) for k in removed if k in user_ns
            }
            self.saved[name]._class_state = _snapshot_class_state(checkpointable_values)

        if self.sanity_check:
            with timer(key="checkpoint:sanity_check", message="Running sanity check"):
                original = {
                    k: v for k, v in checkpointable_values.items() if k in saved
                }
                differ = Diff(strict=False, report_close=False, atol=0, rtol=0)
                diff_result = differ.diff(original, cp)
                if diff_result.differences:
                    raise ValueError(f"Sanity check failed: {diff_result.differences}")

        return saved, removed

    def _expand_accessed_vars(
        self,
        accessed_vars: Set[str],
        prior_cp: MemoryCheckpoint,
        current_values: Dict[str, Any],
    ) -> Set[str]:
        """
        Expand accessed variables to include all deep aliases from prior checkpoint.

        Uses the prior checkpoint's precomputed alias index to find variables that
        share internal references with any accessed variable.

        Args:
            accessed_vars: Set of directly accessed variable names
            prior_cp: Prior checkpoint with alias index
            current_values: Current variable values (for logging)

        Returns:
            Expanded set including all deep aliases
        """
        # Ensure alias index is built
        prior_cp._build_alias_index()

        # Start with directly accessed vars (intersected with current namespace)
        expanded = set(accessed_vars) & set(current_values.keys())

        # Find all object IDs reachable from accessed variables
        accessed_ids: Set[int] = set()
        for var_name in list(expanded):
            if var_name in prior_cp._reachable_ids:
                accessed_ids.update(prior_cp._reachable_ids[var_name])

        # Find all variables that share any of these IDs
        for obj_id in accessed_ids:
            if obj_id in prior_cp._id_to_vars:
                for alias_var in prior_cp._id_to_vars[obj_id]:
                    if alias_var in current_values and alias_var not in expanded:
                        expanded.add(alias_var)

        return expanded

    def _can_reuse_from_prior(
        self,
        var_name: str,
        current_value: Any,
        current_id: int,
        expanded_accessed: Set[str],
        prior_cp: MemoryCheckpoint,
    ) -> bool:
        """
        Check if a variable's value can be reused from the prior checkpoint.

        A variable can be reused if:
        1. It was NOT accessed (including deep aliases) during cell execution
        2. It exists in the prior checkpoint
        3. It has the same object identity as in prior checkpoint (same id)
        4. It is a known "leaf" object (no internal pointers that could alias)

        Args:
            var_name: Name of the variable
            current_value: Current value in namespace
            current_id: id(current_value)
            expanded_accessed: Set of accessed variables (expanded with aliases)
            prior_cp: Prior checkpoint to potentially reuse from

        Returns:
            True if the variable can be safely reused
        """
        # Must not have been accessed
        if var_name in expanded_accessed:
            return False

        # Must exist in prior checkpoint
        if var_name not in prior_cp.user_ns:
            return False

        # Must have same object identity
        prior_original_id = prior_cp._original_ids.get(var_name)
        if prior_original_id is not None:
            # Prior checkpoint was also incremental - check against its original
            if prior_original_id != current_id:
                return False
        else:
            # Prior checkpoint was regular - we can't verify identity, must copy
            # This is conservative but safe
            return False

        # Must be a leaf object (no internal pointers)
        if not _is_known_leaf_object(current_value):
            return False

        return True

    def restore(self, name: str, user_ns: dict[str, Any]) -> None:
        """
        Restore a checkpoint to the namespace.

        Clears all checkpointable variables from the namespace and replaces
        them with deep copies from the checkpoint, except bindings that could
        not be copied at save time and still hold the same object. DataFrame subsets stored
        as relations are reconstructed from their parent DataFrames.

        Args:
            name: Name of checkpoint to restore
            user_ns: User namespace dictionary to restore into

        Raises:
            KeyError: If checkpoint name doesn't exist
        """
        cp = self.saved[name]

        # Deep copy the checkpoint before restoring to keep the checkpoint pristine
        # This ensures that modifications to restored variables don't affect the checkpoint.
        # Copy BEFORE clearing the namespace: a user-defined __deepcopy__ runs
        # with the notebook namespace as its globals and may look up names
        # (its own class, helpers) that the clearing below would remove. Copying
        # after the clear made such a copy raise, and the variable was dropped
        # as uncopyable: the rollback deleted it.
        restored_vars, memo, _ = self._deep_copy_user_ns(cp.user_ns)

        checkpointable_vars = self.checkpointable_vars(user_ns)

        # Keep bindings that could not be copied when the checkpoint was taken
        # and still hold the same object: deleting them would lose state the
        # rollback cannot bring back (AUDIT-11). Everything else checkpointable
        # is replaced, which also removes names the failed cell created.
        uncopied = getattr(cp, "_uncopied_ids", {})
        for k, v in checkpointable_vars.items():
            if k in uncopied and uncopied[k] == id(v) and k not in cp.user_ns:
                continue
            del user_ns[k]

        # Expose memo for StableIdMap transfer (see loc_ids.py)
        self._last_memo = memo

        # Convert pandas objects back to cudf if they originated from cudf
        for k in list(restored_vars.keys()):
            restored_vars[k] = cp._cudf_origins.restore_value(k, restored_vars[k])

        user_ns.update(restored_vars)

        # Classes come back as the same objects (checkpointed by reference):
        # put their data attributes back, and drop ones the cell added.
        for var, attrs in getattr(cp, "_class_state", {}).items():
            cls = user_ns.get(var)
            if cls is None or cls is not cp.user_ns.get(var):
                continue
            for k in set(_class_data_attrs(cls)) - set(attrs):
                try:
                    delattr(cls, k)
                except (AttributeError, TypeError):
                    pass
            for k, v in attrs.items():
                try:
                    setattr(cls, k, deepcopy(v, {}))
                except Exception:
                    pass

        # Reconstruct DataFrame subsets from relations
        if cp._df_subset_relations:
            with timer(
                key="restore:df_subsets", message="Reconstructing DataFrame subsets"
            ):
                # Sort relations to restore parents before children (handles chains)
                sorted_relations = topological_sort_relations(cp._df_subset_relations)

                for relation in sorted_relations:
                    try:
                        parent_df = user_ns.get(relation.parent_var)
                        if parent_df is None:
                            log(
                                f"WARNING: Parent '{relation.parent_var}' not found for "
                                f"subset '{relation.child_var}'"
                            )
                            continue

                        child_df = reconstruct_from_subset(parent_df, relation)
                        user_ns[relation.child_var] = child_df

                    except Exception as e:
                        log(
                            f"WARNING: Failed to reconstruct subset '{relation.child_var}': {e}"
                        )

    def type_models(self, user_ns: dict[str, Any]) -> dict[str, TypeModel]:
        """
        Get type models for all checkpointable variables in namespace.

        Args:
            user_ns: User namespace dictionary

        Returns:
            Dictionary mapping variable names to their TypeModel representations
        """
        return {
            k: get_type_model(v) for k, v in self.checkpointable_vars(user_ns).items()
        }

    def get_last_var_memory_costs(self) -> dict[str, dict]:
        """
        Get per-variable memory costs from the last deepcopy operation.

        This data is only available when Scalene memory tracking is enabled
        and a checkpoint save or restore operation has been performed.

        Returns:
            Dictionary mapping variable names to memory cost info:
            {
                'var_name': {
                    'bytes': int,   # Memory allocated for this variable
                    'type': str,    # Type name of the variable
                    'module': str,  # Module of the variable's type
                }
            }

            Returns empty dict if no Scalene tracking data is available.
        """
        return self._last_var_memory_costs.copy()

    def get_var_memory_costs_for_checkpoint(self, name: str) -> dict[str, dict]:
        """
        Get per-variable memory costs for a specific checkpoint.

        Args:
            name: Checkpoint name (e.g., "_pre_abc1", "_post_abc1")

        Returns:
            Dictionary mapping variable names to memory cost info.
            Returns empty dict if checkpoint not found or no tracking data.
        """
        return self._var_memory_costs_by_checkpoint.get(name, {}).copy()

    def get_cell_checkpoint_costs(self, cell_id: str) -> dict[str, dict]:
        """
        Get combined per-variable memory costs for a cell's checkpoints.

        Combines the costs from both pre and post checkpoints for a cell,
        summing the bytes for each variable. This gives the total memory
        overhead of checkpointing for that cell.

        Args:
            cell_id: Cell ID (e.g., "abc1")

        Returns:
            Dictionary mapping variable names to combined memory cost info:
            {
                'var_name': {
                    'bytes': int,   # Combined pre + post memory allocated
                    'type': str,    # Type name of the variable
                    'module': str,  # Module of the variable's type
                    'pre_bytes': int,   # Memory from pre-checkpoint
                    'post_bytes': int,  # Memory from post-checkpoint
                    'deepcopy_ms': float,  # Combined pre + post deepcopy time in ms
                }
            }

            Returns empty dict if no checkpoint data found for the cell.
        """
        pre_name = f"_pre_{cell_id}"
        post_name = f"_post_{cell_id}"

        pre_costs = self._var_memory_costs_by_checkpoint.get(pre_name, {})
        post_costs = self._var_memory_costs_by_checkpoint.get(post_name, {})

        if not pre_costs and not post_costs:
            return {}

        # Combine costs from both checkpoints
        combined: dict[str, dict] = {}

        # Add pre-checkpoint costs
        for var_name, cost_info in pre_costs.items():
            combined[var_name] = {
                "bytes": cost_info.get("bytes", 0),
                "type": cost_info.get("type", "unknown"),
                "module": cost_info.get("module", "unknown"),
                "pre_bytes": cost_info.get("bytes", 0),
                "post_bytes": 0,
                "deepcopy_ms": cost_info.get("deepcopy_ms", 0),
            }

        # Add post-checkpoint costs
        for var_name, cost_info in post_costs.items():
            post_bytes = cost_info.get("bytes", 0)
            post_deepcopy_ms = cost_info.get("deepcopy_ms", 0)
            if var_name in combined:
                combined[var_name]["bytes"] += post_bytes
                combined[var_name]["post_bytes"] = post_bytes
                combined[var_name]["deepcopy_ms"] += post_deepcopy_ms
            else:
                combined[var_name] = {
                    "bytes": post_bytes,
                    "type": cost_info.get("type", "unknown"),
                    "module": cost_info.get("module", "unknown"),
                    "pre_bytes": 0,
                    "post_bytes": post_bytes,
                    "deepcopy_ms": post_deepcopy_ms,
                }

        return combined

    def get_all_checkpoint_costs(self) -> dict[str, dict[str, dict]]:
        """
        Get all per-checkpoint memory costs.

        Returns:
            Dictionary mapping checkpoint names to their per-variable costs.
        """
        return {k: v.copy() for k, v in self._var_memory_costs_by_checkpoint.items()}

    def get_overhead_breakdown(self) -> dict[str, int]:
        """
        Calculate memory overhead breakdown by category.

        Returns memory used by different FlowBook components in bytes:
        - checkpoints: Variable copies stored in all checkpoints (from cached costs)
        - tracking_metadata: Estimated size of internal tracking structures
        - other: Rough estimate of other overhead

        Returns:
            Dict with keys 'checkpoints_bytes', 'tracking_metadata_bytes', 'other_bytes'
        """
        checkpoints_bytes = 0
        num_vars = 0

        # Single pass through cached costs - just sum the bytes values
        for costs in self._var_memory_costs_by_checkpoint.values():
            for cost_info in costs.values():
                checkpoints_bytes += cost_info.get("bytes", 0)
                num_vars += 1

        # Estimate tracking metadata: ~200 bytes per variable entry (conservative)
        tracking_metadata_bytes = num_vars * 200

        # Estimate other overhead: ~1KB per checkpoint
        other_bytes = len(self.saved) * 1024

        return {
            "checkpoints_bytes": checkpoints_bytes,
            "tracking_metadata_bytes": tracking_metadata_bytes,
            "other_bytes": other_bytes,
        }

    def get_checkpoint_size(
        self, name: str, exclude_cached: bool = False
    ) -> "CheckpointSize":
        """
        Get detailed size breakdown for a checkpoint using HeapSizer.

        This provides accurate memory measurement using heap traversal,
        properly handling numpy views, pandas CoW, and shared references.

        Args:
            name: Checkpoint name (e.g., "_pre_abc1", "_post_abc1")
            exclude_cached: If True, exclude objects in deepcopy caches.
                Default is False to measure full checkpoint size including
                cached objects (since those ARE part of checkpoint storage).

        Returns:
            CheckpointSize with total bytes, per-variable breakdown, per-type breakdown.
            Returns empty CheckpointSize if checkpoint not found.
        """
        from flowbook.kernel_support.heap_size import HeapSizer, CheckpointSize

        ckpt = self.saved.get(name)
        if not ckpt:
            return CheckpointSize(0, {}, {}, 0)

        sizer = HeapSizer()
        return sizer.sizeof_checkpoint(ckpt, exclude_cached=exclude_cached)

    def get_total_checkpoint_size(self) -> "AllCheckpointsSize":
        """
        Get total size of ALL checkpoints together, accounting for sharing.

        This is the correct way to measure cumulative checkpoint memory because
        checkpoints share objects via the deepcopy memo dict. Measuring each
        checkpoint separately and summing would overcount shared memory.

        Returns:
            AllCheckpointsSize with:
            - total_bytes: Deduplicated total memory
            - by_variable: Memory by variable name
            - by_type: Memory by type name
            - by_checkpoint: Memory contribution per checkpoint
        """
        from flowbook.kernel_support.heap_size import HeapSizer, AllCheckpointsSize

        if not self.saved:
            return AllCheckpointsSize(0, {}, {}, {})

        sizer = HeapSizer()
        # Use exclude_cached=False to measure full checkpoint size including
        # objects in the deepcopy cache, since those ARE part of checkpoint storage
        return sizer.sizeof_all_checkpoints(self.saved, exclude_cached=False)

    def get_cumulative_checkpoint_size_at_cell(
        self, cell_id: str
    ) -> "AllCheckpointsSize":
        """
        Get cumulative checkpoint size including all checkpoints up to and including
        the given cell.

        This measures all checkpoints from _pre_* to _post_{cell_id} (or _pre_{cell_id}
        in syntactic mode) together, properly accounting for memory sharing between checkpoints.

        Args:
            cell_id: Cell ID (e.g., "abc1")

        Returns:
            AllCheckpointsSize with deduplicated cumulative memory
        """
        from flowbook.kernel_support.heap_size import HeapSizer, AllCheckpointsSize

        # Get all checkpoint names up to and including this cell
        pre_name = f"_pre_{cell_id}"
        post_name = f"_post_{cell_id}"
        checkpoints_to_include = {}

        # Include all checkpoints up to the target cell
        # Break on _post_{cell_id} (semantic mode) or _pre_{cell_id} (syntactic mode)
        for name, ckpt in self.saved.items():
            checkpoints_to_include[name] = ckpt
            if name == post_name or name == pre_name:
                break

        if not checkpoints_to_include:
            return AllCheckpointsSize(0, {}, {}, {})

        sizer = HeapSizer()
        # Use exclude_cached=False to measure full checkpoint size including
        # objects in the deepcopy cache, since those ARE part of checkpoint storage
        return sizer.sizeof_all_checkpoints(
            checkpoints_to_include, exclude_cached=False
        )

    def get_overhead_beyond_namespace(
        self,
        cell_id: str,
        namespace: dict,
    ) -> dict:
        """
        Get checkpoint memory overhead beyond what's in the namespace.

        This correctly handles Copy-on-Write sharing - memory shared between
        checkpoints and namespace is not double-counted.

        Uses cumulative measurement:
        1. Measure namespace first (marks objects as seen)
        2. Measure each checkpoint in order (only NEW objects counted)

        Args:
            cell_id: Cell ID to measure up to (inclusive)
            namespace: Current user namespace dict (should be filtered)

        Returns:
            Dict with:
            - total_mb: Total checkpoint memory beyond namespace
            - by_checkpoint: Per-checkpoint delta in MB
            - by_variable: Per-variable totals in MB (across all checkpoints)
            - cumulative: Running total at each checkpoint in MB
        """
        from flowbook.kernel_support.heap_size import HeapSizer

        pre_name = f"_pre_{cell_id}"
        post_name = f"_post_{cell_id}"

        # Collect checkpoints in order up to this cell
        checkpoints = []
        for name, ckpt in self.saved.items():
            checkpoints.append((name, ckpt))
            if name == post_name or name == pre_name:
                break

        if not checkpoints:
            return {
                "total_mb": 0.0,
                "by_checkpoint": {},
                "by_variable": {},
                "cumulative": {},
            }

        sizer = HeapSizer()
        result = sizer.sizeof_checkpoints_beyond_namespace(namespace, checkpoints)

        # Convert dataclass to dict for easy serialization
        return {
            "total_mb": result.total_mb,
            "by_checkpoint": dict(result.by_checkpoint),
            "by_variable": dict(result.by_variable),
            "cumulative": dict(result.cumulative),
            "by_checkpoint_by_var": {
                k: dict(v) for k, v in result.by_checkpoint_by_var.items()
            },
        }

    def get_overhead_beyond_user_namespace(
        self,
        cell_id: str,
        globals_dict: dict,
    ) -> dict:
        """
        Get checkpoint memory overhead beyond what's in the user namespace.

        This is a convenience wrapper around get_overhead_beyond_namespace that
        handles filtering of globals() internally to avoid __import__('types')
        in user_expressions, which can trigger dbm imports on some systems.

        Args:
            cell_id: Cell ID to measure up to (inclusive)
            globals_dict: The globals() dictionary from the kernel

        Returns:
            Dict with total_mb, by_checkpoint, by_variable, cumulative
        """
        import types

        filtered = {
            k: v
            for k, v in globals_dict.items()
            if not k.startswith("_")
            and not isinstance(v, types.ModuleType)
            and not isinstance(v, (types.FunctionType, types.BuiltinFunctionType, type))
        }
        return self.get_overhead_beyond_namespace(cell_id, filtered)

    def get_logical_checkpoint_sizes(
        self,
        cell_id: str,
    ) -> dict:
        """
        Get LOGICAL checkpoint sizes - what's stored, regardless of sharing.

        Unlike get_overhead_beyond_namespace which measures UNIQUE memory not
        shared with namespace, this measures what data IS in each checkpoint.
        Useful for understanding checkpoint content even when CoW means overhead is 0.

        Args:
            cell_id: Cell ID to measure up to (inclusive)

        Returns:
            Dict with:
            - total_mb: Sum of all checkpoint logical sizes
            - by_checkpoint: Per-checkpoint logical size in MB
            - by_variable: Per-variable totals in MB (across all checkpoints)
            - by_checkpoint_by_var: {checkpoint_name: {var_name: mb}}
        """
        from flowbook.kernel_support.heap_size import HeapSizer

        pre_name = f"_pre_{cell_id}"
        post_name = f"_post_{cell_id}"

        # Collect checkpoints in order up to this cell
        checkpoints = []
        for name, ckpt in self.saved.items():
            checkpoints.append((name, ckpt))
            if name == post_name or name == pre_name:
                break

        if not checkpoints:
            return {
                "total_mb": 0.0,
                "by_checkpoint": {},
                "by_variable": {},
                "by_checkpoint_by_var": {},
            }

        sizer = HeapSizer()
        result = sizer.sizeof_checkpoints_logical(checkpoints)

        # Convert dataclass to dict for easy serialization
        return {
            "total_mb": result.total_mb,
            "by_checkpoint": dict(result.by_checkpoint),
            "by_variable": dict(result.by_variable),
            "by_checkpoint_by_var": {
                k: dict(v) for k, v in result.by_checkpoint_by_var.items()
            },
        }

    def get_pre_post_checkpoint_sizes_at_cell(self, cell_id: str) -> dict:
        """
        Get separate sizes for pre and post checkpoints up to and including a cell.

        This enables analyzing how much memory would be saved by eliminating
        post checkpoints (NO_POST plan).

        IMPORTANT: Pre and post checkpoints share memory via the deepcopy memo.
        To get accurate savings from removing post checkpoints:
        - total_bytes: All checkpoints measured together (accounts for all sharing)
        - pre_only_bytes: Only pre checkpoints measured together (accounts for sharing within pre)
        - post_savings_bytes: total_bytes - pre_only_bytes (actual memory saved by removing post)

        Args:
            cell_id: Cell ID (e.g., "abc1")

        Returns:
            Dict with:
            - pre_only_bytes: Bytes if only _pre_* checkpoints existed (with sharing)
            - total_bytes: Total bytes in all checkpoints (with sharing)
            - post_savings_bytes: Memory saved by removing post checkpoints
            - pre_checkpoint_count: Number of pre checkpoints
            - post_checkpoint_count: Number of post checkpoints
        """
        from flowbook.kernel_support.heap_size import HeapSizer

        pre_name = f"_pre_{cell_id}"
        post_name = f"_post_{cell_id}"

        pre_checkpoints = {}
        post_checkpoints = {}

        # Collect checkpoints up to and including this cell
        # Break on _post_{cell_id} (semantic mode) or _pre_{cell_id} (syntactic mode)
        for name, ckpt in self.saved.items():
            if name.startswith("_pre_"):
                pre_checkpoints[name] = ckpt
            elif name.startswith("_post_"):
                post_checkpoints[name] = ckpt
            if name == post_name or name == pre_name:
                break

        sizer = HeapSizer()

        # Measure all checkpoints together (true total with all sharing)
        all_checkpoints = {**pre_checkpoints, **post_checkpoints}
        total_size = (
            sizer.sizeof_all_checkpoints(all_checkpoints, exclude_cached=False)
            if all_checkpoints
            else None
        )
        total_bytes = total_size.total_bytes if total_size else 0

        sizer.reset()

        # Measure only pre checkpoints (pre-only scenario with sharing within pre)
        pre_size = (
            sizer.sizeof_all_checkpoints(pre_checkpoints, exclude_cached=False)
            if pre_checkpoints
            else None
        )
        pre_only_bytes = pre_size.total_bytes if pre_size else 0

        # Post savings = total - pre_only (actual memory saved by removing post)
        post_savings_bytes = total_bytes - pre_only_bytes

        return {
            "pre_only_bytes": pre_only_bytes,
            "total_bytes": total_bytes,
            "post_savings_bytes": post_savings_bytes,
            "pre_checkpoint_count": len(pre_checkpoints),
            "post_checkpoint_count": len(post_checkpoints),
        }

    def get_internal_sizes(self) -> dict[str, int]:
        """
        Get sizes of FlowBook internal data structures using HeapSizer.

        This provides accurate memory measurement of FlowBook's internal overhead,
        separate from user data.

        Returns:
            Dictionary with sizes in bytes:
            - checkpoints_total: Total size of all checkpoint user_ns data (excluding cached)
            - deepcopy_cache_total: Size of objects in deepcopy caches (shared across checkpoints)
            - alias_index_total: Size of deep alias detection indexes
            - var_costs_cache: Size of cached memory cost data
        """
        import sys
        from flowbook.kernel_support.heap_size import HeapSizer

        sizer = HeapSizer()
        sizes: dict[str, int] = {
            "checkpoints_total": 0,
            "deepcopy_cache_total": 0,
            "alias_index_total": 0,
            "var_costs_cache": 0,
        }

        # Measure deepcopy cache separately (shared across checkpoints)
        try:
            from flowbook.kernel_support.deepcopy import get_cached_objects_size

            sizes["deepcopy_cache_total"] = get_cached_objects_size()
        except ImportError:
            pass

        # Measure checkpoint contents
        for name, ckpt in self.saved.items():
            sizes["checkpoints_total"] += sizer.sizeof(ckpt.user_ns)

            # Measure alias index if built
            if ckpt._alias_index_built:
                sizes["alias_index_total"] += sys.getsizeof(ckpt._reachable_ids)
                sizes["alias_index_total"] += sys.getsizeof(ckpt._id_to_vars)
                sizes["alias_index_total"] += sys.getsizeof(ckpt._id_to_paths)
                # Add set sizes
                for var_ids in ckpt._reachable_ids.values():
                    sizes["alias_index_total"] += sys.getsizeof(var_ids)
                for var_set in ckpt._id_to_vars.values():
                    sizes["alias_index_total"] += sys.getsizeof(var_set)

            sizer.reset()  # Reset for next checkpoint

        # Measure var costs cache
        sizes["var_costs_cache"] = sizer.sizeof(self._var_memory_costs_by_checkpoint)

        return sizes

    def clear_var_memory_costs(self) -> None:
        """Clear stored per-variable memory costs."""
        self._last_var_memory_costs = {}
        self._var_memory_costs_by_checkpoint = {}

    def delete(self, name: str) -> None:
        """
        Delete a checkpoint by name.

        Also clears the large list cache when the last checkpoint is deleted,
        since cached list copies may reference data from deleted checkpoints.

        Args:
            name: Name of checkpoint to delete (no-op if doesn't exist)
        """
        if name in self.saved:
            del self.saved[name]
            # Clear list cache when last checkpoint is deleted to free memory
            # and avoid stale references
            if not self.saved:
                from flowbook.kernel_support.deepcopy import clear_list_cache

                clear_list_cache()

    def list(self) -> list[str]:
        """
        List all checkpoint names.

        Returns:
            List of checkpoint names in insertion order
        """
        return list(self.saved.keys())

    def clear(self) -> None:
        """
        Delete all checkpoints.

        Also clears the large list cache to free memory and avoid stale
        references to data from deleted checkpoints.
        """
        self.saved.clear()
        # Clear list cache to free memory held by cached list copies
        from flowbook.kernel_support.deepcopy import clear_list_cache

        clear_list_cache()

    def get(self, name: str) -> MemoryCheckpoint:
        """
        Get a checkpoint by name.

        Args:
            name: Name of checkpoint to retrieve

        Returns:
            The MemoryCheckpoint object

        Raises:
            KeyError: If checkpoint name doesn't exist
        """
        return self.saved[name]

    def exists(self, name: str) -> bool:
        """
        Check if a checkpoint with the given name exists.

        Args:
            name: Name of checkpoint to check

        Returns:
            True if checkpoint exists, False otherwise
        """
        return name in self.saved

    def get_memory_snapshot(self, globals_dict: dict[str, Any]) -> dict[str, Any]:
        """
        Get unified memory snapshot: namespace + ALL checkpoint overhead.

        This is the simplified v5 API for memory measurement. It measures:
        1. User namespace size (filtered)
        2. Total checkpoint overhead BEYOND namespace (handles CoW sharing)
        3. Per-variable checkpoint overhead aggregated across all checkpoints

        The key insight is that HeapSizer's sizeof_checkpoints_beyond_namespace()
        measures namespace FIRST (populating seen_ids), then measures checkpoints
        (only counting IDs NOT already seen). This correctly handles CoW sharing.

        Args:
            globals_dict: The kernel globals() dictionary

        Returns:
            Dictionary with:
            - user_ns_bytes: int - Size of user namespace objects
            - gpu_bytes: int - GPU memory (if torch available)
            - checkpoint_bytes: int - Total checkpoint overhead beyond namespace
            - checkpoint_vars: Dict[str, int] - {var_name: bytes} aggregated across checkpoints
        """
        from flowbook.kernel_support.heap_size import HeapSizer

        # Filter namespace (exclude private, modules, functions, types)
        filtered = {}
        for k, v in globals_dict.items():
            if k.startswith("_"):
                continue
            if k in ("In", "Out", "get_ipython"):
                continue
            if isinstance(v, types.ModuleType):
                continue
            if isinstance(v, (types.FunctionType, types.BuiltinFunctionType, type)):
                continue
            # Exclude IPython internal objects
            try:
                mod = getattr(type(v), "__module__", "") or ""
                if mod.startswith(("IPython", "ipykernel", "zmq")):
                    continue
            except Exception:
                pass
            filtered[k] = v

        # Get ALL checkpoints as list of (name, checkpoint) tuples
        checkpoints = list(self.saved.items())

        # Create a fresh HeapSizer for this measurement
        sizer = HeapSizer()

        # Measure namespace first (this populates seen_ids)
        ns_result = sizer.sizeof_user_namespace(globals_dict)

        if checkpoints:
            # Measure checkpoints beyond namespace (uses accumulated seen_ids)
            overhead = sizer.sizeof_checkpoints_beyond_namespace(filtered, checkpoints)
            total_checkpoint_bytes = int(overhead.total_mb * 1024 * 1024)

            # Aggregate per-variable across all checkpoints (already in MB)
            checkpoint_vars = {}
            checkpoint_var_types = {}
            for ckpt_name, ckpt_vars in overhead.by_checkpoint_by_var.items():
                for var_name, mb in ckpt_vars.items():
                    checkpoint_vars[var_name] = checkpoint_vars.get(var_name, 0) + int(
                        mb * 1024 * 1024
                    )
                    # Get type from the checkpoint's user_ns
                    if var_name not in checkpoint_var_types:
                        for name, ckpt in checkpoints:
                            if (
                                name == ckpt_name
                                and hasattr(ckpt, "user_ns")
                                and var_name in ckpt.user_ns
                            ):
                                val = ckpt.user_ns[var_name]
                                checkpoint_var_types[var_name] = type(val).__name__
                                break
        else:
            total_checkpoint_bytes = 0
            checkpoint_vars = {}
            checkpoint_var_types = {}

        # Get GPU memory using the proper API (pynvml-based, per-process)
        from flowbook.util.gpu_memory import get_gpu_memory_mb

        gpu_mb = get_gpu_memory_mb()
        gpu_bytes = int(gpu_mb * 1024 * 1024)

        # GPU checkpoint overhead (separate from CPU checkpoint overhead)
        gpu_checkpoint_bytes = 0
        gpu_checkpoint_vars = {}
        if checkpoints and hasattr(overhead, "gpu_total_mb"):
            gpu_checkpoint_bytes = int(overhead.gpu_total_mb * 1024 * 1024)
            for ckpt_name, ckpt_vars in overhead.gpu_by_checkpoint_by_var.items():
                for var_name, mb in ckpt_vars.items():
                    gpu_checkpoint_vars[var_name] = gpu_checkpoint_vars.get(
                        var_name, 0
                    ) + int(mb * 1024 * 1024)

        return {
            "user_ns_bytes": ns_result.total_bytes,
            "gpu_bytes": gpu_bytes,
            "checkpoint_bytes": total_checkpoint_bytes,
            "checkpoint_vars": checkpoint_vars,
            "checkpoint_var_types": checkpoint_var_types,
            "gpu_checkpoint_bytes": gpu_checkpoint_bytes,
            "gpu_checkpoint_vars": gpu_checkpoint_vars,
        }
