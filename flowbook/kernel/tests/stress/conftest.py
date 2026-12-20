"""
Fixtures for the end-to-end rerun-consistency stress suite.

Each test gets a fresh ``flowbook_kernel`` subprocess (``nb`` fixture). A
small pool boots kernels in the background so the suite does not pay the
full start-up cost serially. Pool size: ``FLOWBOOK_STRESS_POOL`` (default 3).
"""

import os

import pytest

from flowbook.kernel.tests.stress.harness import KernelPool, Notebook

jupyter_client = pytest.importorskip("jupyter_client")


@pytest.fixture(scope="session")
def kernel_pool():
    from flowbook import make_kernels

    make_kernels()
    pool = KernelPool(int(os.environ.get("FLOWBOOK_STRESS_POOL", "3")))
    yield pool
    pool.close()


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "hangs_kernel: the scenario is known to wedge the kernel (no execute_reply); "
        "wait only a few seconds before giving up",
    )


@pytest.fixture
def nb(kernel_pool, request):
    handle = kernel_pool.acquire()
    try:
        notebook = Notebook(handle, spawn=kernel_pool.acquire)
        if request.node.get_closest_marker("hangs_kernel"):
            notebook.timeout = 8
        yield notebook
    finally:
        handle.shutdown()


@pytest.fixture
def nb_factory(kernel_pool):
    """Build a notebook on a dedicated kernel with extra environment variables
    (e.g. to flip an optimization flag). Not pooled."""
    from flowbook.kernel.tests.stress.harness import KernelHandle

    handles = []

    def make(**env):
        h = KernelHandle(env_overrides={k: str(v) for k, v in env.items()}).ready()
        handles.append(h)
        return Notebook(h, spawn=lambda: KernelHandle(
            env_overrides={k: str(v) for k, v in env.items()}).ready())

    yield make
    for h in handles:
        h.shutdown()
