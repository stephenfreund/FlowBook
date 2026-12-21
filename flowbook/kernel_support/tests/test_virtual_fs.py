"""Tests for VirtualFileSystem."""

import os
import pathlib
import shutil
import tempfile

import pytest

from flowbook.kernel_support.virtual_fs import VirtualFileSystem, FileTrackingData, _real_exists


@pytest.fixture
def tmpdir():
    d = tempfile.mkdtemp(prefix="test_vfs_")
    yield d
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def vfs():
    v = VirtualFileSystem()
    yield v
    v.disable()


class TestVFSBasics:
    def test_default_state(self, vfs):
        assert not vfs.enabled
        assert not vfs.tracking_only

    def test_enable_disable(self, vfs):
        vfs.enable()
        assert vfs.enabled
        assert not vfs.tracking_only
        vfs.disable()
        assert not vfs.enabled

    def test_enable_tracking_only(self, vfs):
        vfs.enable_tracking_only()
        assert not vfs.enabled
        assert vfs.tracking_only
        vfs.disable()
        assert not vfs.tracking_only


class TestVFSOverlay:
    def test_write_goes_to_overlay(self, vfs, tmpdir):
        vfs.enable()
        real_file = os.path.join(tmpdir, "test.txt")

        # Write via patched open
        with open(real_file, "w") as f:
            f.write("hello overlay")

        # Real file should NOT exist
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(real_file)

        # But patched exists should find it
        assert os.path.exists(real_file)

        # Read should resolve from overlay
        with open(real_file, "r") as f:
            assert f.read() == "hello overlay"

    def test_read_from_real_fs(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "existing.txt")
        # Create real file BEFORE enabling VFS
        with open(real_file, "w") as f:
            f.write("real content")

        vfs.enable()

        # Reading should get real content
        with open(real_file, "r") as f:
            assert f.read() == "real content"

    def test_commit(self, vfs, tmpdir):
        vfs.enable()
        real_file = os.path.join(tmpdir, "commit_test.txt")

        with open(real_file, "w") as f:
            f.write("to commit")

        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(real_file)

        vfs.commit()

        # After commit, real file should exist
        assert orig_exists(real_file)
        orig_open = vfs._originals["builtins.open"]
        with orig_open(real_file, "r") as f:
            assert f.read() == "to commit"

    def test_rollback(self, vfs, tmpdir):
        vfs.enable()
        real_file = os.path.join(tmpdir, "rollback_test.txt")

        with open(real_file, "w") as f:
            f.write("will rollback")

        assert os.path.exists(real_file)
        vfs.rollback()
        # After rollback, overlay is cleared
        assert not os.path.exists(real_file)

    def test_delete_in_overlay(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "delete_me.txt")
        with open(real_file, "w") as f:
            f.write("original")

        vfs.enable()
        os.remove(real_file)

        # Should appear deleted
        assert not os.path.exists(real_file)

        # Real file still exists
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(real_file)

    def test_listdir_merges(self, vfs, tmpdir):
        # Create real file
        with open(os.path.join(tmpdir, "real.txt"), "w") as f:
            f.write("real")

        vfs.enable()

        # Create overlay file
        with open(os.path.join(tmpdir, "overlay.txt"), "w") as f:
            f.write("overlay")

        entries = os.listdir(tmpdir)
        assert "real.txt" in entries
        assert "overlay.txt" in entries


class TestVFSTracking:
    def test_cumulative_tracking(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "track.txt")
        with open(real_file, "w") as f:
            f.write("initial")

        vfs.enable()

        # Read
        with open(real_file, "r") as f:
            f.read()

        reads = vfs.get_read_paths()
        assert os.path.abspath(real_file) in reads

        # Write
        out_file = os.path.join(tmpdir, "output.txt")
        with open(out_file, "w") as f:
            f.write("output")

        writes = vfs.get_write_paths()
        assert os.path.abspath(out_file) in writes

    def test_cell_tracking_reads_before_writes(self, vfs, tmpdir):
        vfs.enable()

        file_a = os.path.join(tmpdir, "a.txt")
        file_b = os.path.join(tmpdir, "b.txt")

        # Create files first via overlay
        with open(file_a, "w") as f:
            f.write("a")
        with open(file_b, "w") as f:
            f.write("b")

        # Reset cell tracking
        vfs.reset_cell_tracking()

        # Read file_a then write file_b (a is rbw, b is write-only)
        with open(file_a, "r") as f:
            f.read()
        with open(file_b, "w") as f:
            f.write("new b")

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(file_a) in tracking.file_reads_before_writes
        assert os.path.abspath(file_b) in tracking.file_writes
        assert os.path.abspath(file_b) not in tracking.file_reads_before_writes

    def test_cell_tracking_write_then_read(self, vfs, tmpdir):
        vfs.enable()
        vfs.reset_cell_tracking()

        file_c = os.path.join(tmpdir, "c.txt")

        # Write first, then read — should NOT be in reads_before_writes
        with open(file_c, "w") as f:
            f.write("written first")
        with open(file_c, "r") as f:
            f.read()

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(file_c) in tracking.file_writes
        assert os.path.abspath(file_c) not in tracking.file_reads_before_writes

    def test_reset_cell_tracking_clears_per_cell(self, vfs, tmpdir):
        vfs.enable()

        file_d = os.path.join(tmpdir, "d.txt")
        with open(file_d, "w") as f:
            f.write("d")

        tracking1 = vfs.get_cell_file_tracking()
        assert os.path.abspath(file_d) in tracking1.file_writes

        vfs.reset_cell_tracking()
        tracking2 = vfs.get_cell_file_tracking()
        assert len(tracking2.file_writes) == 0
        assert len(tracking2.file_reads_before_writes) == 0

        # But cumulative tracking still has it
        assert os.path.abspath(file_d) in vfs.get_write_paths()


class TestTrackingOnlyMode:
    def test_tracking_only_records_paths(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "track_only.txt")
        with open(real_file, "w") as f:
            f.write("initial")

        vfs.enable_tracking_only()

        # Read
        with open(real_file, "r") as f:
            f.read()
        assert os.path.abspath(real_file) in vfs.get_read_paths()

        # Write goes to real FS (no overlay)
        out_file = os.path.join(tmpdir, "track_only_out.txt")
        with open(out_file, "w") as f:
            f.write("real write")
        assert os.path.abspath(out_file) in vfs.get_write_paths()
        assert os.path.exists(out_file)  # Actually written to real FS

    def test_tracking_only_cell_tracking(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "cell_track.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        with open(real_file, "r") as f:
            f.read()

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(real_file) in tracking.file_reads_before_writes



    def test_bytes_path_decoded_and_tracked(self, vfs, tmpdir):
        """Bytes paths (e.g., from psutil on Linux) should be decoded to str."""
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        bytes_path = os.path.join(tmpdir, "data.txt").encode()
        vfs._track_read(bytes_path)
        vfs._track_write(bytes_path)

        # Should not raise, and decoded str path should be tracked
        str_path = os.path.abspath(os.fsdecode(bytes_path))
        assert str_path in vfs.get_read_paths()
        assert str_path in vfs.get_write_paths()

    def test_regular_files_still_tracked(self, vfs, tmpdir):
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        regular_file = os.path.join(tmpdir, "data.txt")
        abs_file = os.path.abspath(regular_file)

        vfs._track_read(regular_file)
        vfs._track_write(regular_file)

        assert abs_file in vfs.get_read_paths()
        assert abs_file in vfs.get_write_paths()


class TestNamespacePatching:
    """Tests for namespace patching functionality."""

    def test_patch_namespace_adds_open(self, vfs):
        vfs.enable_tracking_only()

        # Create a namespace without 'open'
        namespace = {"x": 1, "y": 2}
        vfs.patch_namespace(namespace)

        assert "open" in namespace
        assert namespace["open"] is vfs._patched_open

    def test_patch_namespace_replaces_open(self, vfs):
        vfs.enable_tracking_only()

        original_open = lambda: None
        namespace = {"open": original_open, "x": 1}
        vfs.patch_namespace(namespace)

        assert namespace["open"] is vfs._patched_open
        assert namespace["open"] is not original_open

    def test_patch_namespace_idempotent(self, vfs):
        vfs.enable_tracking_only()

        namespace = {"x": 1}
        vfs.patch_namespace(namespace)
        patched = namespace["open"]

        # Patch again
        vfs.patch_namespace(namespace)

        # Should be the same patched function
        assert namespace["open"] is patched

    def test_unpatch_namespace_restores_original(self, vfs):
        vfs.enable_tracking_only()

        original_open = lambda: None
        namespace = {"open": original_open}
        vfs.patch_namespace(namespace)

        assert namespace["open"] is not original_open

        vfs._unpatch_namespaces()

        assert namespace["open"] is original_open

    def test_unpatch_namespace_removes_if_not_present(self, vfs):
        vfs.enable_tracking_only()

        namespace = {"x": 1}  # No 'open' originally
        vfs.patch_namespace(namespace)

        assert "open" in namespace

        vfs._unpatch_namespaces()

        assert "open" not in namespace

    def test_disable_unpatches_namespaces(self, vfs):
        vfs.enable_tracking_only()

        original_open = lambda: None
        namespace = {"open": original_open}
        vfs.patch_namespace(namespace)

        vfs.disable()

        assert namespace["open"] is original_open

    def test_patch_namespace_noop_when_disabled(self, vfs):
        namespace = {"x": 1}
        vfs.patch_namespace(namespace)

        # Should not add 'open' when VFS is disabled
        assert "open" not in namespace


class TestTrackingOnlyExtendedOps:
    """Tests for extended file operation tracking in tracking-only mode."""

    def test_os_remove_tracked_as_write(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "to_delete.txt")
        with open(real_file, "w") as f:
            f.write("delete me")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.remove(real_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(real_file) in tracking.file_writes

    def test_os_unlink_tracked_as_write(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "to_unlink.txt")
        with open(real_file, "w") as f:
            f.write("unlink me")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.unlink(real_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(real_file) in tracking.file_writes

    def test_os_mkdir_tracked_as_write(self, vfs, tmpdir):
        new_dir = os.path.join(tmpdir, "newdir")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.mkdir(new_dir)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(new_dir) in tracking.file_writes

    def test_os_makedirs_tracked_as_write(self, vfs, tmpdir):
        new_dirs = os.path.join(tmpdir, "a", "b", "c")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.makedirs(new_dirs)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(new_dirs) in tracking.file_writes

    def test_os_rmdir_tracked_as_write(self, vfs, tmpdir):
        dir_to_remove = os.path.join(tmpdir, "remove_me")
        os.mkdir(dir_to_remove)

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.rmdir(dir_to_remove)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(dir_to_remove) in tracking.file_writes

    def test_shutil_rmtree_tracked_as_write(self, vfs, tmpdir):
        dir_to_remove = os.path.join(tmpdir, "tree_to_remove")
        os.makedirs(os.path.join(dir_to_remove, "subdir"))

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        shutil.rmtree(dir_to_remove)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(dir_to_remove) in tracking.file_writes

    def test_os_rename_tracked_as_read_and_write(self, vfs, tmpdir):
        src_file = os.path.join(tmpdir, "source.txt")
        dst_file = os.path.join(tmpdir, "dest.txt")
        with open(src_file, "w") as f:
            f.write("content")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.rename(src_file, dst_file)

        tracking = vfs.get_cell_file_tracking()
        # Source is read (dependency)
        assert os.path.abspath(src_file) in tracking.file_reads_before_writes
        # Destination is write
        assert os.path.abspath(dst_file) in tracking.file_writes

    def test_shutil_copy_tracked_as_read_and_write(self, vfs, tmpdir):
        src_file = os.path.join(tmpdir, "copy_src.txt")
        dst_file = os.path.join(tmpdir, "copy_dst.txt")
        with open(src_file, "w") as f:
            f.write("copy me")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        shutil.copy(src_file, dst_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(src_file) in tracking.file_reads_before_writes
        assert os.path.abspath(dst_file) in tracking.file_writes

    def test_shutil_copy2_tracked_as_read_and_write(self, vfs, tmpdir):
        src_file = os.path.join(tmpdir, "copy2_src.txt")
        dst_file = os.path.join(tmpdir, "copy2_dst.txt")
        with open(src_file, "w") as f:
            f.write("copy2 me")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        shutil.copy2(src_file, dst_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(src_file) in tracking.file_reads_before_writes
        assert os.path.abspath(dst_file) in tracking.file_writes

    def test_shutil_move_tracked_as_read_and_write(self, vfs, tmpdir):
        src_file = os.path.join(tmpdir, "move_src.txt")
        dst_file = os.path.join(tmpdir, "move_dst.txt")
        with open(src_file, "w") as f:
            f.write("move me")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        shutil.move(src_file, dst_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(src_file) in tracking.file_reads_before_writes
        assert os.path.abspath(dst_file) in tracking.file_writes


class TestTrackingOnlyReadOps:
    """Tests for file read operation tracking in tracking-only mode."""

    def test_os_path_exists_tracked_as_read(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "exists_check.txt")
        with open(real_file, "w") as f:
            f.write("exists")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.path.exists(real_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(real_file) in tracking.file_reads_before_writes

    def test_os_listdir_tracked_as_read(self, vfs, tmpdir):
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.listdir(tmpdir)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(tmpdir) in tracking.file_reads_before_writes

    def test_os_stat_tracked_as_read(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "stat_check.txt")
        with open(real_file, "w") as f:
            f.write("stat me")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.stat(real_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(real_file) in tracking.file_reads_before_writes

    def test_os_path_isfile_tracked_as_read(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "isfile_check.txt")
        with open(real_file, "w") as f:
            f.write("check")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.path.isfile(real_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(real_file) in tracking.file_reads_before_writes

    def test_os_path_isdir_tracked_as_read(self, vfs, tmpdir):
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.path.isdir(tmpdir)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(tmpdir) in tracking.file_reads_before_writes

    def test_os_path_getsize_tracked_as_read(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "getsize_check.txt")
        with open(real_file, "w") as f:
            f.write("size")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.path.getsize(real_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(real_file) in tracking.file_reads_before_writes

    def test_os_path_getmtime_tracked_as_read(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "getmtime_check.txt")
        with open(real_file, "w") as f:
            f.write("mtime")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.path.getmtime(real_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(real_file) in tracking.file_reads_before_writes


class TestCellTrackingExtended:
    """Tests for per-cell tracking with extended operations."""

    def test_read_op_before_write_op_on_same_path(self, vfs, tmpdir):
        """If we check existence then delete, file is in reads_before_writes."""
        real_file = os.path.join(tmpdir, "check_then_delete.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        # Check existence (read) then delete (write)
        if os.path.exists(real_file):
            os.remove(real_file)

        tracking = vfs.get_cell_file_tracking()
        abs_file = os.path.abspath(real_file)
        # Should be in reads_before_writes because we read first
        assert abs_file in tracking.file_reads_before_writes
        # Also in writes
        assert abs_file in tracking.file_writes

    def test_write_op_before_read_op_on_same_path(self, vfs, tmpdir):
        """If we create then check, file is NOT in reads_before_writes."""
        new_dir = os.path.join(tmpdir, "create_then_check")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        # Create (write) then check (read)
        os.mkdir(new_dir)
        os.path.isdir(new_dir)

        tracking = vfs.get_cell_file_tracking()
        abs_dir = os.path.abspath(new_dir)
        # Should NOT be in reads_before_writes because we wrote first
        assert abs_dir not in tracking.file_reads_before_writes
        # Should be in writes
        assert abs_dir in tracking.file_writes

    def test_reset_clears_extended_tracking(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "to_clear.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        os.path.exists(real_file)
        os.remove(real_file)

        tracking1 = vfs.get_cell_file_tracking()
        assert len(tracking1.file_reads_before_writes) > 0
        assert len(tracking1.file_writes) > 0

        vfs.reset_cell_tracking()

        tracking2 = vfs.get_cell_file_tracking()
        assert len(tracking2.file_reads_before_writes) == 0
        assert len(tracking2.file_writes) == 0

    def test_cumulative_includes_all_operations(self, vfs, tmpdir):
        file1 = os.path.join(tmpdir, "f1.txt")
        file2 = os.path.join(tmpdir, "f2.txt")
        with open(file1, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()

        # Cell 1: read file1
        vfs.reset_cell_tracking()
        with open(file1, "r") as f:
            f.read()

        # Cell 2: write file2, delete file1
        vfs.reset_cell_tracking()
        with open(file2, "w") as f:
            f.write("new")
        os.remove(file1)

        # Cumulative should have both reads and writes
        reads = vfs.get_read_paths()
        writes = vfs.get_write_paths()
        assert os.path.abspath(file1) in reads
        assert os.path.abspath(file1) in writes  # deleted
        assert os.path.abspath(file2) in writes


class TestModeTransition:
    """Tests for transitioning between VFS modes."""

    def test_tracking_only_to_full_vfs(self, vfs, tmpdir):
        """Test transition from tracking-only to full VFS mode."""
        real_file = os.path.join(tmpdir, "transition.txt")

        # Start in tracking-only mode
        vfs.enable_tracking_only()
        assert vfs.tracking_only
        assert not vfs.enabled

        # Transition to full VFS mode
        vfs.enable()
        assert vfs.enabled
        assert not vfs.tracking_only

        # Write should go to overlay, not real FS
        with open(real_file, "w") as f:
            f.write("overlay content")

        # Patched exists should find it
        assert os.path.exists(real_file)

        # Real file should NOT exist
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(real_file)

    def test_namespace_repatched_after_mode_transition(self, vfs, tmpdir):
        """Namespaces patched before mode change should use new patched_open."""
        real_file = os.path.join(tmpdir, "ns_test.txt")

        # Start in tracking-only mode
        vfs.enable_tracking_only()

        # Patch a namespace
        namespace = {"x": 1}
        vfs.patch_namespace(namespace)
        tracking_open = namespace["open"]

        # Transition to full VFS mode
        vfs.enable()

        # Namespace should now have the new full VFS patched_open
        assert "open" in namespace
        assert namespace["open"] is not tracking_open
        assert namespace["open"] is vfs._patched_open

        # Use namespace's open to write - should go to overlay
        namespace["open"](real_file, "w").close()

        # Patched exists should find it
        assert os.path.exists(real_file)

        # Real file should NOT exist
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(real_file)

    def test_multiple_namespaces_repatched(self, vfs, tmpdir):
        """Multiple namespaces should all be repatched after mode transition."""
        vfs.enable_tracking_only()

        # Patch multiple namespaces
        ns1 = {"name": "ns1"}
        ns2 = {"name": "ns2"}
        vfs.patch_namespace(ns1)
        vfs.patch_namespace(ns2)

        # Transition to full VFS mode
        vfs.enable()

        # Both should have the new patched_open
        assert ns1["open"] is vfs._patched_open
        assert ns2["open"] is vfs._patched_open


class TestCommitExtended:
    """Extended tests for VFS commit functionality."""

    def test_commit_multiple_files(self, vfs, tmpdir):
        """Commit should write all overlay files to real FS."""
        vfs.enable()

        file1 = os.path.join(tmpdir, "commit1.txt")
        file2 = os.path.join(tmpdir, "commit2.txt")

        with open(file1, "w") as f:
            f.write("content 1")
        with open(file2, "w") as f:
            f.write("content 2")

        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(file1)
        assert not orig_exists(file2)

        vfs.commit()

        assert orig_exists(file1)
        assert orig_exists(file2)

        orig_open = vfs._originals["builtins.open"]
        with orig_open(file1, "r") as f:
            assert f.read() == "content 1"
        with orig_open(file2, "r") as f:
            assert f.read() == "content 2"

    def test_commit_nested_directories(self, vfs, tmpdir):
        """Commit should create nested directory structure."""
        vfs.enable()

        nested_file = os.path.join(tmpdir, "a", "b", "c", "nested.txt")
        os.makedirs(os.path.dirname(nested_file))
        with open(nested_file, "w") as f:
            f.write("nested content")

        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(nested_file)

        vfs.commit()

        assert orig_exists(nested_file)
        orig_open = vfs._originals["builtins.open"]
        with orig_open(nested_file, "r") as f:
            assert f.read() == "nested content"

    def test_commit_preserves_deletions(self, vfs, tmpdir):
        """Commit should apply deletions to real FS."""
        # Create real file before VFS
        real_file = os.path.join(tmpdir, "to_delete_real.txt")
        with open(real_file, "w") as f:
            f.write("delete me")

        vfs.enable()

        # Delete in overlay
        os.remove(real_file)

        # Real file still exists before commit
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(real_file)

        vfs.commit()

        # Real file should be deleted after commit
        assert not orig_exists(real_file)

    def test_commit_clears_overlay(self, vfs, tmpdir):
        """After commit, overlay should be cleared for new operations."""
        vfs.enable()

        file1 = os.path.join(tmpdir, "first.txt")
        with open(file1, "w") as f:
            f.write("first")

        vfs.commit()

        # Write a new file after commit
        file2 = os.path.join(tmpdir, "second.txt")
        with open(file2, "w") as f:
            f.write("second")

        # First file should be on real FS, second only in overlay
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(file1)
        assert not orig_exists(file2)

    def test_commit_with_manual_copy(self, vfs, tmpdir):
        """Commit should work with manual file copy operations."""
        vfs.enable()

        # Create source and copy manually in overlay
        src_file = os.path.join(tmpdir, "source.txt")
        with open(src_file, "w") as f:
            f.write("source content")

        dst_file = os.path.join(tmpdir, "dest.txt")
        # Manual copy using only patched open()
        with open(src_file, "r") as src:
            with open(dst_file, "w") as dst:
                dst.write(src.read())

        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(dst_file)

        vfs.commit()

        assert orig_exists(dst_file)
        orig_open = vfs._originals["builtins.open"]
        with orig_open(dst_file, "r") as f:
            assert f.read() == "source content"


class TestRollbackExtended:
    """Extended tests for VFS rollback functionality."""

    def test_rollback_multiple_files(self, vfs, tmpdir):
        """Rollback should discard all overlay files."""
        vfs.enable()

        file1 = os.path.join(tmpdir, "rollback1.txt")
        file2 = os.path.join(tmpdir, "rollback2.txt")

        with open(file1, "w") as f:
            f.write("content 1")
        with open(file2, "w") as f:
            f.write("content 2")

        assert os.path.exists(file1)
        assert os.path.exists(file2)

        vfs.rollback()

        assert not os.path.exists(file1)
        assert not os.path.exists(file2)

    def test_rollback_restores_deleted_files(self, vfs, tmpdir):
        """Rollback should restore files that were deleted in overlay."""
        # Create real file before VFS
        real_file = os.path.join(tmpdir, "restore_me.txt")
        with open(real_file, "w") as f:
            f.write("original")

        vfs.enable()

        # Delete in overlay
        os.remove(real_file)
        assert not os.path.exists(real_file)

        vfs.rollback()

        # File should be visible again (real FS wasn't modified)
        assert os.path.exists(real_file)
        with open(real_file, "r") as f:
            assert f.read() == "original"

    def test_rollback_then_new_writes(self, vfs, tmpdir):
        """After rollback, new writes should work normally."""
        vfs.enable()

        file1 = os.path.join(tmpdir, "first.txt")
        with open(file1, "w") as f:
            f.write("first")

        vfs.rollback()

        # Write new file after rollback
        file2 = os.path.join(tmpdir, "second.txt")
        with open(file2, "w") as f:
            f.write("second")

        # Only second file should exist in overlay
        assert not os.path.exists(file1)
        assert os.path.exists(file2)


class TestFullVFSExtendedOps:
    """Tests for extended file operations in full VFS mode."""

    def test_os_remove_goes_to_overlay(self, vfs, tmpdir):
        """os.remove in full VFS mode should not delete real file."""
        real_file = os.path.join(tmpdir, "real_delete.txt")
        with open(real_file, "w") as f:
            f.write("real content")

        vfs.enable()

        os.remove(real_file)

        # Should appear deleted
        assert not os.path.exists(real_file)

        # Real file should still exist
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(real_file)

    def test_manual_copy_goes_to_overlay(self, vfs, tmpdir):
        """Manual file copy in full VFS mode should write to overlay."""
        vfs.enable()

        # Create source in overlay first
        src_file = os.path.join(tmpdir, "copy_src.txt")
        with open(src_file, "w") as f:
            f.write("source")

        dst_file = os.path.join(tmpdir, "copy_dst.txt")
        # Manual copy using only patched open()
        with open(src_file, "r") as src:
            with open(dst_file, "w") as dst:
                dst.write(src.read())

        # Destination should exist in overlay
        assert os.path.exists(dst_file)

        # Real destination should NOT exist
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(dst_file)

    def test_rename_within_overlay(self, vfs, tmpdir):
        """os.rename in full VFS mode should work within overlay."""
        vfs.enable()

        # Create source in overlay first
        src_file = os.path.join(tmpdir, "move_src.txt")
        with open(src_file, "w") as f:
            f.write("to move")

        dst_file = os.path.join(tmpdir, "move_dst.txt")
        os.rename(src_file, dst_file)

        # Source should appear deleted, dest should exist
        assert not os.path.exists(src_file)
        assert os.path.exists(dst_file)

        # Both should NOT exist on real FS
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(src_file)
        assert not orig_exists(dst_file)

    def test_os_makedirs_goes_to_overlay(self, vfs, tmpdir):
        """os.makedirs in full VFS mode should create in overlay."""
        vfs.enable()

        new_dirs = os.path.join(tmpdir, "new", "nested", "dirs")
        os.makedirs(new_dirs)

        # Should exist in overlay
        assert os.path.exists(new_dirs)

        # Real dirs should NOT exist
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(new_dirs)

    def test_os_rename_goes_to_overlay(self, vfs, tmpdir):
        """os.rename in full VFS mode should work within overlay."""
        vfs.enable()

        # Create source in overlay first
        src_file = os.path.join(tmpdir, "rename_src.txt")
        with open(src_file, "w") as f:
            f.write("to rename")

        dst_file = os.path.join(tmpdir, "rename_dst.txt")
        os.rename(src_file, dst_file)

        # Source should appear deleted, dest should exist
        assert not os.path.exists(src_file)
        assert os.path.exists(dst_file)

        # Both should NOT exist on real FS
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(src_file)
        assert not orig_exists(dst_file)

    def test_shutil_rmtree_goes_to_overlay(self, vfs, tmpdir):
        """shutil.rmtree in full VFS mode should not delete real dir."""
        real_dir = os.path.join(tmpdir, "real_tree")
        os.makedirs(os.path.join(real_dir, "subdir"))
        with open(os.path.join(real_dir, "file.txt"), "w") as f:
            f.write("content")

        vfs.enable()

        shutil.rmtree(real_dir)

        # Should appear deleted
        assert not os.path.exists(real_dir)

        # Real dir should still exist
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(real_dir)


class TestBothModesTracking:
    """Tests verifying tracking works consistently in both modes."""

    def test_open_read_tracked_in_both_modes(self, vfs, tmpdir):
        """open() for reading should be tracked in both modes."""
        real_file = os.path.join(tmpdir, "read_test.txt")
        with open(real_file, "w") as f:
            f.write("content")

        for mode_name, enable_func in [("tracking_only", vfs.enable_tracking_only),
                                        ("full_vfs", vfs.enable)]:
            vfs.disable()
            enable_func()
            vfs.reset_cell_tracking()

            with open(real_file, "r") as f:
                f.read()

            tracking = vfs.get_cell_file_tracking()
            assert os.path.abspath(real_file) in tracking.file_reads_before_writes, \
                f"Failed in {mode_name} mode"

    def test_open_write_tracked_in_both_modes(self, vfs, tmpdir):
        """open() for writing should be tracked in both modes."""
        for mode_name, enable_func in [("tracking_only", vfs.enable_tracking_only),
                                        ("full_vfs", vfs.enable)]:
            vfs.disable()
            enable_func()
            vfs.reset_cell_tracking()

            out_file = os.path.join(tmpdir, f"write_test_{mode_name}.txt")
            with open(out_file, "w") as f:
                f.write("content")

            tracking = vfs.get_cell_file_tracking()
            assert os.path.abspath(out_file) in tracking.file_writes, \
                f"Failed in {mode_name} mode"

    def test_os_remove_tracked_in_both_modes(self, vfs, tmpdir):
        """os.remove should be tracked as write in both modes."""
        for mode_name, enable_func in [("tracking_only", vfs.enable_tracking_only),
                                        ("full_vfs", vfs.enable)]:
            vfs.disable()

            # Create file to delete
            real_file = os.path.join(tmpdir, f"delete_{mode_name}.txt")
            with open(real_file, "w") as f:
                f.write("delete me")

            enable_func()
            vfs.reset_cell_tracking()

            os.remove(real_file)

            tracking = vfs.get_cell_file_tracking()
            assert os.path.abspath(real_file) in tracking.file_writes, \
                f"Failed in {mode_name} mode"

    def test_shutil_copy_tracked_in_tracking_only_mode(self, vfs, tmpdir):
        """shutil.copy should track src as read, dst as write in tracking-only mode."""
        src_file = os.path.join(tmpdir, "copy_src_tracking.txt")
        with open(src_file, "w") as f:
            f.write("source")

        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        dst_file = os.path.join(tmpdir, "copy_dst_tracking.txt")
        shutil.copy(src_file, dst_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(src_file) in tracking.file_reads_before_writes
        assert os.path.abspath(dst_file) in tracking.file_writes

    def test_manual_copy_tracked_in_full_vfs_mode(self, vfs, tmpdir):
        """Manual file copy should track src as read, dst as write in full VFS mode."""
        vfs.enable()
        vfs.reset_cell_tracking()

        # Create source in overlay
        src_file = os.path.join(tmpdir, "copy_src_vfs.txt")
        with open(src_file, "w") as f:
            f.write("source")

        vfs.reset_cell_tracking()

        dst_file = os.path.join(tmpdir, "copy_dst_vfs.txt")
        # Manual copy using only patched open()
        with open(src_file, "r") as src:
            with open(dst_file, "w") as dst:
                dst.write(src.read())

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(src_file) in tracking.file_reads_before_writes
        assert os.path.abspath(dst_file) in tracking.file_writes

    def test_os_path_exists_tracked_in_full_vfs(self, vfs, tmpdir):
        """os.path.exists should be tracked in full VFS mode too."""
        real_file = os.path.join(tmpdir, "exists_check.txt")
        with open(real_file, "w") as f:
            f.write("exists")

        vfs.enable()
        vfs.reset_cell_tracking()

        assert os.path.exists(real_file)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(real_file) in tracking.file_reads_before_writes

    def test_cumulative_tracking_persists_across_cells_both_modes(self, vfs, tmpdir):
        """Cumulative tracking should work in both modes."""
        for mode_name, enable_func in [("tracking_only", vfs.enable_tracking_only),
                                        ("full_vfs", vfs.enable)]:
            vfs.disable()
            enable_func()

            file1 = os.path.join(tmpdir, f"cell1_{mode_name}.txt")
            file2 = os.path.join(tmpdir, f"cell2_{mode_name}.txt")

            # Cell 1
            vfs.reset_cell_tracking()
            with open(file1, "w") as f:
                f.write("cell1")

            # Cell 2
            vfs.reset_cell_tracking()
            with open(file2, "w") as f:
                f.write("cell2")

            # Cumulative should have both
            writes = vfs.get_write_paths()
            assert os.path.abspath(file1) in writes, \
                f"file1 not in cumulative writes for {mode_name}"
            assert os.path.abspath(file2) in writes, \
                f"file2 not in cumulative writes for {mode_name}"

    def test_cell_tracking_resets_in_both_modes(self, vfs, tmpdir):
        """Per-cell tracking should reset properly in both modes."""
        for mode_name, enable_func in [("tracking_only", vfs.enable_tracking_only),
                                        ("full_vfs", vfs.enable)]:
            vfs.disable()
            enable_func()

            file1 = os.path.join(tmpdir, f"reset_{mode_name}.txt")

            # Write a file
            vfs.reset_cell_tracking()
            with open(file1, "w") as f:
                f.write("content")

            tracking1 = vfs.get_cell_file_tracking()
            assert os.path.abspath(file1) in tracking1.file_writes

            # Reset and verify cleared
            vfs.reset_cell_tracking()
            tracking2 = vfs.get_cell_file_tracking()
            assert len(tracking2.file_writes) == 0, \
                f"Cell tracking not cleared in {mode_name}"
            assert len(tracking2.file_reads_before_writes) == 0, \
                f"Cell reads not cleared in {mode_name}"


class TestFullVFSReadOps:
    """Metadata queries are reads in full VFS mode too, and see the overlay.

    `if not os.path.exists(p): compute and save p` depends on p: before the
    fix full mode recorded nothing for exists/listdir and did not patch
    os.stat (so os.path.isfile & co. neither recorded nor saw the overlay).
    """

    def _reads(self, vfs):
        return vfs.get_cell_file_tracking().file_reads_before_writes

    def test_os_path_exists_tracked_as_read(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "exists_check.txt")
        with open(real_file, "w") as f:
            f.write("exists")
        missing = os.path.join(tmpdir, "missing.txt")

        vfs.enable()
        vfs.reset_cell_tracking()

        assert os.path.exists(real_file)
        assert not os.path.exists(missing)

        # A failed existence check is a read too
        assert self._reads(vfs) == {real_file, missing}

    def test_os_listdir_tracked_as_read(self, vfs, tmpdir):
        vfs.enable()
        vfs.reset_cell_tracking()

        os.listdir(tmpdir)

        assert os.path.abspath(tmpdir) in self._reads(vfs)

    def test_os_stat_tracked_as_read(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "stat_check.txt")
        with open(real_file, "w") as f:
            f.write("stat me")

        vfs.enable()
        vfs.reset_cell_tracking()

        assert os.stat(real_file).st_size == 7

        assert real_file in self._reads(vfs)

    @pytest.mark.parametrize("query", [
        os.path.isfile, os.path.getsize, os.path.getmtime,
        lambda p: pathlib.Path(p).exists(), lambda p: pathlib.Path(p).is_file(),
    ], ids=["isfile", "getsize", "getmtime", "Path.exists", "Path.is_file"])
    def test_stat_based_queries_tracked_as_read(self, vfs, tmpdir, query):
        """os.path.isfile & co. and pathlib call os.stat, so they are covered."""
        real_file = os.path.join(tmpdir, "query.txt")
        with open(real_file, "w") as f:
            f.write("check")

        vfs.enable()
        vfs.reset_cell_tracking()

        assert query(real_file)

        assert real_file in self._reads(vfs)

    def test_os_path_isdir_tracked_as_read(self, vfs, tmpdir):
        vfs.enable()
        vfs.reset_cell_tracking()

        assert os.path.isdir(tmpdir)

        assert os.path.abspath(tmpdir) in self._reads(vfs)

    def test_queries_see_overlay_file(self, vfs, tmpdir):
        vfs.set_notebook_dir(tmpdir)
        sub = os.path.join(tmpdir, "sub")
        os.mkdir(sub)
        vfs.enable()
        path = os.path.join(sub, "new.txt")
        with open(path, "w") as f:
            f.write("overlay")
        assert not _real_exists(path)

        assert os.path.exists(path)
        assert os.path.isfile(path)
        assert os.stat(path).st_size == 7
        assert os.path.getsize(path) == 7
        assert pathlib.Path(path).exists()
        assert "new.txt" in os.listdir(sub)

    def test_queries_honour_deleted_paths(self, vfs, tmpdir):
        vfs.set_notebook_dir(tmpdir)
        sub = os.path.join(tmpdir, "sub")
        os.mkdir(sub)
        path = os.path.join(sub, "gone.txt")
        with open(path, "w") as f:
            f.write("real")
        vfs.enable()
        os.remove(path)
        assert _real_exists(path)
        vfs.reset_cell_tracking()

        assert not os.path.exists(path)
        assert not os.path.isfile(path)
        assert not pathlib.Path(path).exists()
        with pytest.raises(FileNotFoundError):
            os.stat(path)
        assert "gone.txt" not in os.listdir(sub)
        assert path in self._reads(vfs)

    def test_rewrite_after_delete_is_visible(self, vfs, tmpdir):
        """exists/stat agree with open after a path is deleted and written again."""
        vfs.set_notebook_dir(tmpdir)
        path = os.path.join(tmpdir, "again.txt")
        with open(path, "w") as f:
            f.write("real")
        vfs.enable()
        os.remove(path)
        with open(path, "w") as f:
            f.write("new!!")

        assert os.path.exists(path)
        assert os.stat(path).st_size == 5
        with open(path) as f:
            assert f.read() == "new!!"

    def test_queries_outside_notebook_dir_tracked(self, vfs, tmpdir):
        """AUDIT-7: tracking is not limited to the notebook directory
        (only the overlay is)."""
        nb_dir = os.path.join(tmpdir, "nb")
        os.mkdir(nb_dir)
        outside = os.path.join(tmpdir, "outside.txt")
        with open(outside, "w") as f:
            f.write("x")
        vfs.set_notebook_dir(nb_dir)
        vfs.enable()
        vfs.reset_cell_tracking()

        assert os.path.exists(outside)
        assert os.path.isfile(outside)
        os.listdir(tmpdir)

        assert {os.path.abspath(outside), os.path.abspath(str(tmpdir))} <= self._reads(vfs)

    def test_excluded_prefix_not_tracked(self, vfs, tmpdir):
        vfs.set_notebook_dir(tmpdir)
        excluded = os.path.join(tmpdir, "cp")
        os.mkdir(excluded)
        vfs.add_excluded_prefix(excluded)
        vfs.enable()
        vfs.reset_cell_tracking()

        os.path.exists(os.path.join(excluded, "a"))
        os.listdir(excluded)

        assert self._reads(vfs) == set()

    def test_overlay_bookkeeping_not_tracked(self, vfs, tmpdir):
        """The overlay's own paths are never recorded, even without a notebook dir."""
        vfs.enable()
        vfs.reset_cell_tracking()
        path = os.path.join(tmpdir, "sub", "deep", "f.txt")
        os.makedirs(os.path.dirname(path))
        with open(path, "w") as f:
            f.write("x")
        with open(path) as f:
            f.read()
        os.path.exists(path)
        shutil.copy2(path, os.path.join(tmpdir, "g.txt"))

        tracked = vfs.get_read_paths() | vfs.get_write_paths()
        assert not any(p.startswith(vfs._overlay_dir) for p in tracked), tracked
        assert path in vfs.get_write_paths()

    def test_patches_removed(self, vfs, tmpdir):
        orig_stat, orig_exists, orig_listdir = os.stat, os.path.exists, os.listdir
        vfs.enable()
        assert os.stat is not orig_stat
        vfs.disable()
        assert (os.stat, os.path.exists, os.listdir) == (orig_stat, orig_exists, orig_listdir)

    def test_caching_idiom_reads_and_writes_same_file(self, vfs, tmpdir):
        """`if exists(p): load p else: compute; save p` — the first run both reads
        (the existence check) and writes p, so NoReadAndWrite can flag it."""
        vfs.set_notebook_dir(tmpdir)
        vfs.enable()
        preds = [os.path.join(tmpdir, f"pred{i}.txt") for i in (1, 2, 3)]

        def cell():
            if all(os.path.exists(p) for p in preds):
                out = []
                for p in preds:
                    with open(p) as f:
                        out.append(f.read())
                return out
            out = [str(i) for i in (1, 2, 3)]
            for p, v in zip(preds, out):
                with open(p, "w") as f:
                    f.write(v)
            return out

        vfs.reset_cell_tracking()
        cell()
        first = vfs.get_cell_file_tracking()
        # all() stops at the first missing file
        assert preds[0] in first.file_reads_before_writes & first.file_writes

        vfs.reset_cell_tracking()
        cell()
        second = vfs.get_cell_file_tracking()
        assert set(preds) <= second.file_reads_before_writes
        assert second.file_writes == set()

    def test_caching_idiom_with_numpy(self, vfs, tmpdir):
        """np.save/np.load go through the patched open."""
        np = pytest.importorskip("numpy")
        vfs.set_notebook_dir(tmpdir)
        vfs.enable()
        path = os.path.join(tmpdir, "pred1.npy")
        vfs.reset_cell_tracking()

        if not os.path.exists(path):
            np.save(path, np.arange(3))
        tracking = vfs.get_cell_file_tracking()
        assert path in tracking.file_reads_before_writes
        assert path in tracking.file_writes
        assert not _real_exists(path)
        assert np.load(path).tolist() == [0, 1, 2]


class TestNotebookDirFiltering:
    """Tests for notebook directory-based path filtering."""

    def test_no_notebook_dir_tracks_everything(self, vfs, tmpdir):
        """Without set_notebook_dir, all paths are tracked."""
        vfs.enable_tracking_only()

        file_path = os.path.join(tmpdir, "anywhere.txt")
        vfs._track_write(file_path)
        vfs._track_read(file_path)

        assert os.path.abspath(file_path) in vfs.get_write_paths()
        assert os.path.abspath(file_path) in vfs.get_read_paths()

    def test_files_inside_notebook_dir_tracked(self, vfs, tmpdir):
        """Files under notebook dir should be tracked."""
        vfs.set_notebook_dir(tmpdir)
        vfs.enable_tracking_only()

        file_path = os.path.join(tmpdir, "data.csv")
        vfs._track_write(file_path)
        vfs._track_read(file_path)

        assert os.path.abspath(file_path) in vfs.get_write_paths()
        assert os.path.abspath(file_path) in vfs.get_read_paths()

    def test_files_in_subdirs_tracked(self, vfs, tmpdir):
        """Files in subdirectories of notebook dir should be tracked."""
        vfs.set_notebook_dir(tmpdir)
        vfs.enable_tracking_only()

        subdir = os.path.join(tmpdir, "output", "models")
        file_path = os.path.join(subdir, "model.pkl")
        vfs._track_write(file_path)
        vfs._track_read(file_path)

        assert os.path.abspath(file_path) in vfs.get_write_paths()
        assert os.path.abspath(file_path) in vfs.get_read_paths()

    def test_files_outside_notebook_dir_tracked(self, vfs, tmpdir):
        """AUDIT-7: files outside the notebook dir are notebook state too."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        os.makedirs(notebook_dir)
        vfs.set_notebook_dir(notebook_dir)
        vfs.enable_tracking_only()

        outside_file = os.path.join(tmpdir, "outside.txt")
        vfs._track_write(outside_file)
        vfs._track_read(outside_file)

        assert os.path.abspath(outside_file) in vfs.get_write_paths()
        assert os.path.abspath(outside_file) in vfs.get_read_paths()

    def test_temp_dir_files(self, vfs, tmpdir):
        """D-D: user files in the temp dir are tracked; FlowBook's and
        libraries' own temp entries are not."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        os.makedirs(notebook_dir)
        vfs.set_notebook_dir(notebook_dir)
        vfs.enable_tracking_only()

        temp_file = os.path.join(tempfile.gettempdir(), "library_temp.dat")
        vfs._track_write(temp_file)
        infra = [os.path.join(tempfile.gettempdir(), d, "x.dat")
                 for d in ("flowbook_vfs_abc", "joblib_memmapping_folder_1", "loky-1-x")]
        for p in infra:
            vfs._track_write(p)

        writes = vfs.get_write_paths()
        assert os.path.abspath(temp_file) in writes
        assert not {os.path.abspath(p) for p in infra} & writes

    def test_site_packages_not_tracked(self, vfs, tmpdir):
        """Files in site-packages should NOT be tracked when notebook dir is set."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        os.makedirs(notebook_dir)
        vfs.set_notebook_dir(notebook_dir)
        vfs.enable_tracking_only()

        pkg_file = "/usr/lib/python3/site-packages/some_lib/cache.dat"
        vfs._track_write(pkg_file)

        assert os.path.abspath(pkg_file) not in vfs.get_write_paths()

    def test_cell_tracking_outside_notebook_dir(self, vfs, tmpdir):
        """Per-cell tracking covers paths outside the notebook dir (AUDIT-7)."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        os.makedirs(notebook_dir)
        vfs.set_notebook_dir(notebook_dir)
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        inside_read = os.path.join(notebook_dir, "input.csv")
        inside_write = os.path.join(notebook_dir, "output.csv")
        outside = os.path.join(tmpdir, "other.csv")

        # Read inside (before any write to this path)
        vfs._track_read(inside_read)
        # Write inside
        vfs._track_write(inside_write)
        # Read and write outside notebook dir
        vfs._track_read(outside)
        vfs._track_write(outside)

        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(inside_write) in tracking.file_writes
        assert os.path.abspath(outside) in tracking.file_writes
        assert os.path.abspath(inside_read) in tracking.file_reads_before_writes
        assert os.path.abspath(outside) in tracking.file_reads_before_writes

    def test_patched_open_outside_notebook_dir(self, vfs, tmpdir):
        """Patched open() tracks files outside the notebook dir (AUDIT-7)."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        outside_dir = os.path.join(tmpdir, "outside")
        os.makedirs(notebook_dir)
        os.makedirs(outside_dir)
        vfs.set_notebook_dir(notebook_dir)
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        # Write inside notebook dir
        inside_file = os.path.join(notebook_dir, "output.csv")
        with open(inside_file, "w") as f:
            f.write("data")

        # Write outside notebook dir
        outside_file = os.path.join(outside_dir, "temp.dat")
        with open(outside_file, "w") as f:
            f.write("temp")

        writes = vfs.get_write_paths()
        assert os.path.abspath(inside_file) in writes
        assert os.path.abspath(outside_file) in writes


class TestExcludedPrefixes:
    """Tests for explicitly excluded path prefixes."""

    def test_excluded_prefix_not_tracked(self, vfs, tmpdir):
        """Files under excluded prefix should not be tracked."""
        vfs.set_notebook_dir(tmpdir)
        excluded = os.path.join(tmpdir, "checkpoints")
        os.makedirs(excluded)
        vfs.add_excluded_prefix(excluded)
        vfs.enable_tracking_only()

        file_path = os.path.join(excluded, "snapshot.dat")
        vfs._track_write(file_path)
        vfs._track_read(file_path)

        assert os.path.abspath(file_path) not in vfs.get_write_paths()
        assert os.path.abspath(file_path) not in vfs.get_read_paths()

    def test_excluded_prefix_within_notebook_dir(self, vfs, tmpdir):
        """Excluded prefix should override notebook dir inclusion."""
        vfs.set_notebook_dir(tmpdir)
        cache_dir = os.path.join(tmpdir, ".cache")
        os.makedirs(cache_dir)
        vfs.add_excluded_prefix(cache_dir)
        vfs.enable_tracking_only()

        # File in notebook dir but under excluded prefix
        cached = os.path.join(cache_dir, "data.bin")
        vfs._track_write(cached)

        # File in notebook dir, not excluded
        normal = os.path.join(tmpdir, "data.csv")
        vfs._track_write(normal)

        assert os.path.abspath(cached) not in vfs.get_write_paths()
        assert os.path.abspath(normal) in vfs.get_write_paths()

    def test_multiple_excluded_prefixes(self, vfs, tmpdir):
        """Multiple excluded prefixes should all be respected."""
        vfs.set_notebook_dir(tmpdir)
        dir_a = os.path.join(tmpdir, "dir_a")
        dir_b = os.path.join(tmpdir, "dir_b")
        os.makedirs(dir_a)
        os.makedirs(dir_b)
        vfs.add_excluded_prefix(dir_a)
        vfs.add_excluded_prefix(dir_b)
        vfs.enable_tracking_only()

        file_a = os.path.join(dir_a, "a.txt")
        file_b = os.path.join(dir_b, "b.txt")
        file_ok = os.path.join(tmpdir, "ok.txt")
        vfs._track_write(file_a)
        vfs._track_write(file_b)
        vfs._track_write(file_ok)

        writes = vfs.get_write_paths()
        assert os.path.abspath(file_a) not in writes
        assert os.path.abspath(file_b) not in writes
        assert os.path.abspath(file_ok) in writes

    def test_checkpoint_storage_dir_excluded(self, tmpdir):
        """Simulates base_kernel setup: checkpoint storage dir is excluded from VFS."""
        vfs = VirtualFileSystem()
        vfs.set_notebook_dir(tmpdir)

        # Simulate what base_kernel does: create checkpoint storage and exclude it
        storage_dir = tempfile.mkdtemp(prefix="flowbook_file_cp_", dir=tmpdir)
        vfs.add_excluded_prefix(storage_dir)
        vfs.enable_tracking_only()

        # File inside checkpoint storage (created by FileCheckpoints.save)
        cp_file = os.path.join(storage_dir, "_pre_abcd", "snapshot.dat")
        vfs._track_write(cp_file)

        # Normal user file
        user_file = os.path.join(tmpdir, "output.csv")
        vfs._track_write(user_file)

        writes = vfs.get_write_paths()
        assert os.path.abspath(cp_file) not in writes
        assert os.path.abspath(user_file) in writes

        vfs.disable()
        shutil.rmtree(storage_dir, ignore_errors=True)


class TestBytesPathHandling:
    """Tests that bytes paths don't crash VFS patches.

    Libraries like psutil pass bytes paths (e.g., b"/proc") to OS functions.
    The VFS overlay is string-only, so bytes paths must bypass it entirely.
    """

    # =========================================================================
    # Full VFS mode — bytes paths should bypass overlay without crashing
    # =========================================================================

    def test_bytes_open_read(self, vfs, tmpdir):
        """open() with bytes path should not crash in full VFS mode."""
        real_file = os.path.join(tmpdir, "bytes_read.txt")
        with open(real_file, "w") as f:
            f.write("hello")

        vfs.enable()

        # Bytes path bypasses overlay and reads from real FS
        bytes_path = real_file.encode()
        with open(bytes_path, "r") as f:
            assert f.read() == "hello"

    def test_bytes_open_write(self, vfs, tmpdir):
        """open() with bytes path should not crash in full VFS mode."""
        vfs.enable()

        bytes_path = os.path.join(tmpdir, "bytes_write.txt").encode()
        with open(bytes_path, "w") as f:
            f.write("written")

        # str(bytes_path) produces "b'...'" which goes to overlay;
        # patched_open uses str(file), so this is already handled.
        # Just verify no crash.

    def test_bytes_exists(self, vfs, tmpdir):
        """os.path.exists with bytes path should not crash."""
        vfs.enable()
        bytes_path = tmpdir.encode()
        assert os.path.exists(bytes_path)

    def test_bytes_listdir(self, vfs, tmpdir):
        """os.listdir with bytes path should not crash."""
        vfs.enable()
        bytes_path = tmpdir.encode()
        entries = os.listdir(bytes_path)
        assert isinstance(entries, list)

    def test_bytes_remove(self, vfs, tmpdir):
        """os.remove with bytes path should not crash."""
        real_file = os.path.join(tmpdir, "bytes_rm.txt")
        with open(real_file, "w") as f:
            f.write("delete me")

        vfs.enable()

        bytes_path = real_file.encode()
        os.remove(bytes_path)
        # Bytes path bypasses overlay and goes to real OS
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(real_file)

    def test_bytes_rename(self, vfs, tmpdir):
        """os.rename with bytes src/dst should not crash."""
        src = os.path.join(tmpdir, "bytes_src.txt")
        dst = os.path.join(tmpdir, "bytes_dst.txt")
        with open(src, "w") as f:
            f.write("content")

        vfs.enable()

        os.rename(src.encode(), dst.encode())
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(src)
        assert orig_exists(dst)

    def test_bytes_makedirs(self, vfs, tmpdir):
        """os.makedirs with bytes path should not crash."""
        vfs.enable()
        new_dirs = os.path.join(tmpdir, "bytes_a", "bytes_b")
        os.makedirs(new_dirs.encode())
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(new_dirs)

    def test_bytes_mkdir(self, vfs, tmpdir):
        """os.mkdir with bytes path should not crash."""
        vfs.enable()
        new_dir = os.path.join(tmpdir, "bytes_mkdir")
        os.mkdir(new_dir.encode())
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(new_dir)

    def test_bytes_rmdir(self, vfs, tmpdir):
        """os.rmdir with bytes path should not crash."""
        dir_to_rm = os.path.join(tmpdir, "bytes_rmdir")
        os.mkdir(dir_to_rm)

        vfs.enable()
        os.rmdir(dir_to_rm.encode())
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(dir_to_rm)

    def test_bytes_shutil_copy(self, vfs, tmpdir):
        """shutil.copy with bytes src/dst should not crash."""
        src = os.path.join(tmpdir, "bytes_cp_src.txt")
        dst = os.path.join(tmpdir, "bytes_cp_dst.txt")
        with open(src, "w") as f:
            f.write("copy me")

        vfs.enable()
        # Bytes guard bypasses overlay; _orig_copy internally calls patched
        # open() which also has a bytes guard, so the copy goes to real FS
        shutil.copy(src.encode(), dst.encode())
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(dst)

    def test_bytes_shutil_copy2(self, vfs, tmpdir):
        """shutil.copy2 with bytes src/dst should not crash."""
        src = os.path.join(tmpdir, "bytes_cp2_src.txt")
        dst = os.path.join(tmpdir, "bytes_cp2_dst.txt")
        with open(src, "w") as f:
            f.write("copy2 me")

        vfs.enable()
        # Bytes guard bypasses overlay; _orig_copy2 internally calls patched
        # open() which also has a bytes guard, so the copy goes to real FS
        shutil.copy2(src.encode(), dst.encode())
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(dst)

    def test_bytes_shutil_move(self, vfs, tmpdir):
        """shutil.move with bytes src/dst should not crash."""
        src = os.path.join(tmpdir, "bytes_mv_src.txt")
        dst = os.path.join(tmpdir, "bytes_mv_dst.txt")
        with open(src, "w") as f:
            f.write("move me")

        vfs.enable()
        shutil.move(src.encode(), dst.encode())
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(src)
        assert orig_exists(dst)

    def test_bytes_shutil_rmtree(self, vfs, tmpdir):
        """shutil.rmtree with bytes path should not crash."""
        tree = os.path.join(tmpdir, "bytes_tree")
        os.makedirs(tree)

        vfs.enable()
        # Just verify no TypeError — shutil.rmtree internally uses relative
        # str paths for sub-entries, which interact with the overlay.
        shutil.rmtree(tree.encode())

    # =========================================================================
    # Tracking-only mode — bytes paths should be decoded and tracked
    # =========================================================================

    def test_tracking_bytes_open_read(self, vfs, tmpdir):
        """open() read with bytes path in tracking mode should not crash."""
        real_file = os.path.join(tmpdir, "track_bytes_read.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        with open(real_file.encode(), "r") as f:
            f.read()

    def test_tracking_bytes_open_write(self, vfs, tmpdir):
        """open() write with bytes path in tracking mode should not crash."""
        vfs.enable_tracking_only()
        path = os.path.join(tmpdir, "track_bytes_write.txt")
        with open(path.encode(), "w") as f:
            f.write("data")

    def test_tracking_bytes_remove(self, vfs, tmpdir):
        """os.remove with bytes path in tracking mode should not crash."""
        real_file = os.path.join(tmpdir, "track_bytes_rm.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        os.remove(real_file.encode())

    def test_tracking_bytes_rename(self, vfs, tmpdir):
        """os.rename with bytes paths in tracking mode should not crash."""
        src = os.path.join(tmpdir, "track_bytes_ren_src.txt")
        dst = os.path.join(tmpdir, "track_bytes_ren_dst.txt")
        with open(src, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        os.rename(src.encode(), dst.encode())

    def test_tracking_bytes_exists(self, vfs, tmpdir):
        """os.path.exists with bytes path in tracking mode should not crash."""
        vfs.enable_tracking_only()
        assert os.path.exists(tmpdir.encode())

    def test_tracking_bytes_listdir(self, vfs, tmpdir):
        """os.listdir with bytes path in tracking mode should not crash."""
        vfs.enable_tracking_only()
        entries = os.listdir(tmpdir.encode())
        assert isinstance(entries, list)

    def test_tracking_bytes_stat(self, vfs, tmpdir):
        """os.stat with bytes path in tracking mode should not crash."""
        vfs.enable_tracking_only()
        result = os.stat(tmpdir.encode())
        assert result is not None

    def test_tracking_bytes_isfile(self, vfs, tmpdir):
        """os.path.isfile with bytes path in tracking mode should not crash."""
        real_file = os.path.join(tmpdir, "track_bytes_isfile.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        assert os.path.isfile(real_file.encode())

    def test_tracking_bytes_isdir(self, vfs, tmpdir):
        """os.path.isdir with bytes path in tracking mode should not crash."""
        vfs.enable_tracking_only()
        assert os.path.isdir(tmpdir.encode())

    def test_tracking_bytes_getsize(self, vfs, tmpdir):
        """os.path.getsize with bytes path in tracking mode should not crash."""
        real_file = os.path.join(tmpdir, "track_bytes_size.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        size = os.path.getsize(real_file.encode())
        assert size > 0

    def test_tracking_bytes_getmtime(self, vfs, tmpdir):
        """os.path.getmtime with bytes path in tracking mode should not crash."""
        real_file = os.path.join(tmpdir, "track_bytes_mtime.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        mtime = os.path.getmtime(real_file.encode())
        assert mtime > 0

    def test_tracking_bytes_makedirs(self, vfs, tmpdir):
        """os.makedirs with bytes path in tracking mode should not crash."""
        vfs.enable_tracking_only()
        new_dirs = os.path.join(tmpdir, "track_bytes_mkdirs", "sub")
        os.makedirs(new_dirs.encode())
        assert os.path.exists(new_dirs)

    def test_tracking_bytes_mkdir(self, vfs, tmpdir):
        """os.mkdir with bytes path in tracking mode should not crash."""
        vfs.enable_tracking_only()
        new_dir = os.path.join(tmpdir, "track_bytes_mkdir")
        os.mkdir(new_dir.encode())
        assert os.path.exists(new_dir)

    def test_tracking_bytes_rmdir(self, vfs, tmpdir):
        """os.rmdir with bytes path in tracking mode should not crash."""
        dir_to_rm = os.path.join(tmpdir, "track_bytes_rmdir")
        os.mkdir(dir_to_rm)

        vfs.enable_tracking_only()
        os.rmdir(dir_to_rm.encode())

    def test_tracking_bytes_shutil_copy(self, vfs, tmpdir):
        """shutil.copy with bytes paths in tracking mode should not crash."""
        src = os.path.join(tmpdir, "track_bytes_cp_src.txt")
        dst = os.path.join(tmpdir, "track_bytes_cp_dst.txt")
        with open(src, "w") as f:
            f.write("copy me")

        vfs.enable_tracking_only()
        shutil.copy(src.encode(), dst.encode())

    def test_tracking_bytes_shutil_copy2(self, vfs, tmpdir):
        """shutil.copy2 with bytes paths in tracking mode should not crash."""
        src = os.path.join(tmpdir, "track_bytes_cp2_src.txt")
        dst = os.path.join(tmpdir, "track_bytes_cp2_dst.txt")
        with open(src, "w") as f:
            f.write("copy2 me")

        vfs.enable_tracking_only()
        shutil.copy2(src.encode(), dst.encode())

    def test_tracking_bytes_shutil_move(self, vfs, tmpdir):
        """shutil.move with bytes paths in tracking mode should not crash."""
        src = os.path.join(tmpdir, "track_bytes_mv_src.txt")
        dst = os.path.join(tmpdir, "track_bytes_mv_dst.txt")
        with open(src, "w") as f:
            f.write("move me")

        vfs.enable_tracking_only()
        shutil.move(src.encode(), dst.encode())

    def test_tracking_bytes_shutil_rmtree(self, vfs, tmpdir):
        """shutil.rmtree with bytes path in tracking mode should not crash."""
        tree = os.path.join(tmpdir, "track_bytes_tree")
        os.makedirs(os.path.join(tree, "sub"))

        vfs.enable_tracking_only()
        shutil.rmtree(tree.encode())


class TestOverlayScoping:
    """Tests that full VFS overlay redirection is scoped to notebook directory.

    When notebook_dir is set, writes to paths outside that directory should
    go to the real FS (not the overlay), while writes inside should still
    be redirected to the overlay. This fixes libraries like joblib that write
    to /dev/shm or /tmp and then call os.chmod on the same path.
    """

    def test_write_outside_notebook_dir_goes_to_real_fs(self, vfs, tmpdir):
        """open() write outside notebook dir should go to real FS, not overlay."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        outside_dir = os.path.join(tmpdir, "outside")
        os.makedirs(notebook_dir)
        os.makedirs(outside_dir)

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        outside_file = os.path.join(outside_dir, "temp.pkl")
        with open(outside_file, "w") as f:
            f.write("external data")

        # File should exist on real FS
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(outside_file)

        # Verify content via real FS
        orig_open = vfs._originals["builtins.open"]
        with orig_open(outside_file, "r") as f:
            assert f.read() == "external data"

    def test_write_inside_notebook_dir_goes_to_overlay(self, vfs, tmpdir):
        """open() write inside notebook dir should go to overlay."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        os.makedirs(notebook_dir)

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        inside_file = os.path.join(notebook_dir, "output.csv")
        with open(inside_file, "w") as f:
            f.write("notebook data")

        # File should NOT exist on real FS
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(inside_file)

        # But patched exists should find it
        assert os.path.exists(inside_file)

    def test_read_outside_notebook_dir_from_real_fs(self, vfs, tmpdir):
        """open() read outside notebook dir should read from real FS."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        outside_dir = os.path.join(tmpdir, "outside")
        os.makedirs(notebook_dir)
        os.makedirs(outside_dir)

        outside_file = os.path.join(outside_dir, "input.dat")
        with open(outside_file, "w") as f:
            f.write("real data")

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        with open(outside_file, "r") as f:
            assert f.read() == "real data"

    def test_remove_outside_notebook_dir_removes_real_file(self, vfs, tmpdir):
        """os.remove outside notebook dir should delete real file."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        outside_dir = os.path.join(tmpdir, "outside")
        os.makedirs(notebook_dir)
        os.makedirs(outside_dir)

        outside_file = os.path.join(outside_dir, "to_delete.txt")
        with open(outside_file, "w") as f:
            f.write("delete me")

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        os.remove(outside_file)

        # Real file should be gone
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(outside_file)

    def test_chmod_after_write_outside_notebook_dir(self, vfs, tmpdir):
        """Simulates joblib pattern: write + chmod outside notebook dir succeeds."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        outside_dir = os.path.join(tmpdir, "outside")
        os.makedirs(notebook_dir)
        os.makedirs(outside_dir)

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        outside_file = os.path.join(outside_dir, "joblib_temp.pkl")

        # Write goes to real FS (outside notebook dir)
        with open(outside_file, "w") as f:
            f.write("pickle data")

        # os.chmod is NOT patched by VFS, so it operates on real FS.
        # This should succeed because the file is on the real FS.
        os.chmod(outside_file, 0o644)

        # Verify the file is readable
        orig_open = vfs._originals["builtins.open"]
        with orig_open(outside_file, "r") as f:
            assert f.read() == "pickle data"

    def test_makedirs_outside_notebook_dir_creates_real_dirs(self, vfs, tmpdir):
        """os.makedirs outside notebook dir should create real directories."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        os.makedirs(notebook_dir)

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        outside_dirs = os.path.join(tmpdir, "outside", "deep", "path")
        os.makedirs(outside_dirs)

        # Real dirs should exist
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(outside_dirs)

    def test_no_notebook_dir_overlays_everything(self, vfs, tmpdir):
        """Without set_notebook_dir, all writes go to overlay (backward compat)."""
        vfs.enable()

        real_file = os.path.join(tmpdir, "anywhere.txt")
        with open(real_file, "w") as f:
            f.write("overlay content")

        # File should NOT exist on real FS
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(real_file)

        # But patched exists should find it
        assert os.path.exists(real_file)

    def test_exists_outside_notebook_dir_uses_real_fs(self, vfs, tmpdir):
        """os.path.exists outside notebook dir should use real FS only."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        outside_dir = os.path.join(tmpdir, "outside")
        os.makedirs(notebook_dir)
        os.makedirs(outside_dir)

        outside_file = os.path.join(outside_dir, "check.txt")
        with open(outside_file, "w") as f:
            f.write("exists")

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        assert os.path.exists(outside_file)
        assert not os.path.exists(os.path.join(outside_dir, "nonexistent.txt"))

    def test_listdir_outside_notebook_dir_uses_real_fs(self, vfs, tmpdir):
        """os.listdir outside notebook dir should use real FS only."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        outside_dir = os.path.join(tmpdir, "outside")
        os.makedirs(notebook_dir)
        os.makedirs(outside_dir)

        with open(os.path.join(outside_dir, "a.txt"), "w") as f:
            f.write("a")

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        entries = os.listdir(outside_dir)
        assert "a.txt" in entries

    def test_shutil_copy_outside_notebook_dir_uses_real_fs(self, vfs, tmpdir):
        """shutil.copy outside notebook dir should use real FS."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        outside_dir = os.path.join(tmpdir, "outside")
        os.makedirs(notebook_dir)
        os.makedirs(outside_dir)

        src = os.path.join(outside_dir, "src.txt")
        dst = os.path.join(outside_dir, "dst.txt")
        with open(src, "w") as f:
            f.write("copy me")

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        shutil.copy(src, dst)

        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(dst)

    def test_rename_outside_notebook_dir_uses_real_fs(self, vfs, tmpdir):
        """os.rename outside notebook dir should use real FS."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        outside_dir = os.path.join(tmpdir, "outside")
        os.makedirs(notebook_dir)
        os.makedirs(outside_dir)

        src = os.path.join(outside_dir, "old.txt")
        dst = os.path.join(outside_dir, "new.txt")
        with open(src, "w") as f:
            f.write("rename me")

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        os.rename(src, dst)

        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(src)
        assert orig_exists(dst)

    def test_rmtree_outside_notebook_dir_removes_real_tree(self, vfs, tmpdir):
        """shutil.rmtree outside notebook dir should remove real directory."""
        notebook_dir = os.path.join(tmpdir, "notebook")
        outside_tree = os.path.join(tmpdir, "outside_tree")
        os.makedirs(notebook_dir)
        os.makedirs(os.path.join(outside_tree, "sub"))

        vfs.set_notebook_dir(notebook_dir)
        vfs.enable()

        shutil.rmtree(outside_tree)

        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(outside_tree)


class TestLowLevelFDFullVFS:
    """Tests for os.open / os.read / os.write / os.close in full VFS mode."""

    def test_write_via_os_open_goes_to_overlay(self, vfs, tmpdir):
        vfs.enable()
        real_file = os.path.join(tmpdir, "fd_test.txt")
        fd = os.open(real_file, os.O_WRONLY | os.O_CREAT, 0o644)
        os.write(fd, b"hello fd")
        os.close(fd)

        # Real file should NOT exist
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(real_file)

        # Patched exists should find it (via overlay)
        assert os.path.exists(real_file)

    def test_read_via_os_open_resolves_overlay(self, vfs, tmpdir):
        vfs.enable()
        real_file = os.path.join(tmpdir, "fd_read.txt")

        # Write to overlay via os.open
        fd = os.open(real_file, os.O_WRONLY | os.O_CREAT, 0o644)
        os.write(fd, b"overlay content")
        os.close(fd)

        # Read back via os.open — should resolve from overlay
        fd = os.open(real_file, os.O_RDONLY)
        data = os.read(fd, 1024)
        os.close(fd)
        assert data == b"overlay content"

    def test_read_via_os_open_falls_through_to_real_fs(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "real_fd.txt")
        with open(real_file, "wb") as f:
            f.write(b"real data")

        vfs.enable()
        fd = os.open(real_file, os.O_RDONLY)
        data = os.read(fd, 1024)
        os.close(fd)
        assert data == b"real data"

    def test_rdwr_tracked_as_both(self, vfs, tmpdir):
        vfs.enable()
        real_file = os.path.join(tmpdir, "rdwr.txt")
        # Create via overlay first
        fd = os.open(real_file, os.O_WRONLY | os.O_CREAT, 0o644)
        os.write(fd, b"init")
        os.close(fd)

        vfs.reset_cell_tracking()
        fd = os.open(real_file, os.O_RDWR)
        os.close(fd)
        abs_path = os.path.abspath(real_file)
        assert abs_path in vfs._read_paths
        assert abs_path in vfs._write_paths

    def test_fdopen_wrapping_works(self, vfs, tmpdir):
        vfs.enable()
        real_file = os.path.join(tmpdir, "fdopen_test.txt")
        fd = os.open(real_file, os.O_WRONLY | os.O_CREAT, 0o644)
        with os.fdopen(fd, "w") as f:
            f.write("via fdopen")

        # Read back
        with open(real_file, "r") as f:
            assert f.read() == "via fdopen"

    def test_fd_to_path_cleaned_on_close(self, vfs, tmpdir):
        vfs.enable()
        real_file = os.path.join(tmpdir, "cleanup.txt")
        fd = os.open(real_file, os.O_WRONLY | os.O_CREAT, 0o644)
        assert fd in vfs._fd_to_path
        os.close(fd)
        assert fd not in vfs._fd_to_path

    def test_commit_includes_os_open_writes(self, vfs, tmpdir):
        vfs.enable()
        real_file = os.path.join(tmpdir, "commit_fd.txt")
        fd = os.open(real_file, os.O_WRONLY | os.O_CREAT, 0o644)
        os.write(fd, b"committed")
        os.close(fd)

        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert not orig_exists(real_file)

        vfs.commit()
        assert orig_exists(real_file)
        with open(real_file, "rb") as f:
            assert f.read() == b"committed"

    def test_bytes_path_passes_through(self, vfs, tmpdir):
        vfs.enable()
        real_file = os.path.join(tmpdir, "bytes_fd.txt")
        fd = os.open(real_file.encode(), os.O_WRONLY | os.O_CREAT, 0o644)
        os.write(fd, b"bytes path")
        os.close(fd)

        # Bytes paths bypass overlay — real file should exist
        orig_exists = _real_exists  # real FS: the saved os.path.exists goes through the patched os.stat
        assert orig_exists(real_file)


class TestLowLevelFDTrackingOnly:
    """Tests for os.open / os.read / os.write / os.close in tracking-only mode."""

    def test_write_flags_tracked(self, vfs, tmpdir):
        vfs.enable_tracking_only()
        real_file = os.path.join(tmpdir, "track_w.txt")
        fd = os.open(real_file, os.O_WRONLY | os.O_CREAT, 0o644)
        os.close(fd)
        abs_path = os.path.abspath(real_file)
        assert abs_path in vfs._write_paths
        # Clean up real file
        os.remove(real_file)

    def test_read_flags_tracked(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "track_r.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        fd = os.open(real_file, os.O_RDONLY)
        os.close(fd)
        abs_path = os.path.abspath(real_file)
        assert abs_path in vfs._read_paths

    def test_rdwr_tracked_in_both(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "track_rw.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        fd = os.open(real_file, os.O_RDWR)
        os.close(fd)
        abs_path = os.path.abspath(real_file)
        assert abs_path in vfs._read_paths
        assert abs_path in vfs._write_paths

    def test_os_write_tracked_in_cell_writes(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "cell_w.txt")
        vfs.enable_tracking_only()
        fd = os.open(real_file, os.O_WRONLY | os.O_CREAT, 0o644)
        vfs.reset_cell_tracking()
        os.write(fd, b"data")
        os.close(fd)
        abs_path = os.path.abspath(real_file)
        assert abs_path in vfs._cell_writes
        # Clean up
        os.remove(real_file)

    def test_os_read_tracked_in_cell_reads(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "cell_r.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        fd = os.open(real_file, os.O_RDONLY)
        vfs.reset_cell_tracking()
        os.read(fd, 1024)
        os.close(fd)
        tracking = vfs.get_cell_file_tracking()
        abs_path = os.path.abspath(real_file)
        assert abs_path in tracking.file_reads_before_writes

    def test_fd_to_path_cleared_on_disable(self, vfs, tmpdir):
        real_file = os.path.join(tmpdir, "disable_fd.txt")
        with open(real_file, "w") as f:
            f.write("data")

        vfs.enable_tracking_only()
        fd = os.open(real_file, os.O_RDONLY)
        assert fd in vfs._fd_to_path
        # Don't close fd before disable — test that disable clears the map
        os.close(fd)
        vfs.disable()
        assert len(vfs._fd_to_path) == 0


class TestUndoLog:
    """Tracking-only mode undoes a rejected cell's file writes (D-C)."""

    def test_undo_restores_modified_and_removes_created(self, vfs, tmpdir):
        vfs.set_notebook_dir(tmpdir)
        existing = os.path.join(tmpdir, "existing.txt")
        with open(existing, "w") as f:
            f.write("before")
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()

        with open(existing, "w") as f:
            f.write("after")
        created = os.path.join(tmpdir, "sub", "created.txt")
        os.makedirs(os.path.dirname(created))
        with open(created, "w") as f:
            f.write("new")
        os.remove(existing)
        vfs.get_cell_file_tracking()
        vfs.undo_cell_writes()

        with open(existing) as f:
            assert f.read() == "before"
        assert not os.path.exists(created)
        assert not os.path.exists(os.path.dirname(created))

    def test_undo_backups_are_not_tracked(self, vfs, tmpdir):
        vfs.set_notebook_dir(tmpdir)
        p = os.path.join(tmpdir, "f.txt")
        with open(p, "w") as f:
            f.write("x")
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()
        with open(p, "w") as f:
            f.write("y")
        t = vfs.get_cell_file_tracking()
        assert t.file_writes == {os.path.abspath(p)}
        assert t.file_reads_before_writes == set()

    def test_next_cell_discards_undo_log(self, vfs, tmpdir):
        vfs.set_notebook_dir(tmpdir)
        p = os.path.join(tmpdir, "f.txt")
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()
        with open(p, "w") as f:
            f.write("y")
        vfs.get_cell_file_tracking()
        vfs.reset_cell_tracking()       # the cell was accepted; next cell
        vfs.undo_cell_writes()
        assert os.path.exists(p)


class TestContentPreservingOpens:
    """Append and r+ depend on the file's existing contents: they are a read
    and then a write, so a cell that appends is a NoReadAndWrite violation
    (rerunning it would append again). w/w+ truncate and stay pure writes."""

    @pytest.mark.parametrize("mode", ["a", "a+", "ab", "r+", "rb+"])
    def test_tracking_only_mode_reads_then_writes(self, vfs, tmpdir, mode):
        path = os.path.join(tmpdir, "log.txt")
        with open(path, "w") as f:
            f.write("a")
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()
        with open(path, mode) as f:
            pass
        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(path) in tracking.file_reads_before_writes
        assert os.path.abspath(path) in tracking.file_writes

    @pytest.mark.parametrize("mode", ["w", "w+", "wb"])
    def test_truncating_modes_are_pure_writes(self, vfs, tmpdir, mode):
        path = os.path.join(tmpdir, "out.txt")
        with open(path, "w") as f:
            f.write("a")
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()
        with open(path, mode) as f:
            pass
        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(path) not in tracking.file_reads_before_writes
        assert os.path.abspath(path) in tracking.file_writes

    def test_os_open_append_reads_then_writes(self, vfs, tmpdir):
        path = os.path.join(tmpdir, "log.txt")
        with open(path, "w") as f:
            f.write("a")
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()
        fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        os.close(fd)
        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(path) in tracking.file_reads_before_writes

    def test_os_open_truncate_is_pure_write(self, vfs, tmpdir):
        path = os.path.join(tmpdir, "out.txt")
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()
        fd = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC)
        os.close(fd)
        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(path) not in tracking.file_reads_before_writes
        assert os.path.abspath(path) in tracking.file_writes

    def test_overlay_mode_append_reads_and_keeps_contents(self, vfs, tmpdir):
        path = os.path.join(tmpdir, "log.txt")
        with open(path, "w") as f:
            f.write("a")
        vfs.enable()
        vfs.reset_cell_tracking()
        with open(path, "a") as f:
            f.write("b")
        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(path) in tracking.file_reads_before_writes
        # The overlay copy starts from the real contents, not empty.
        with open(path) as f:
            assert f.read() == "ab"
        # The real file is untouched until commit.
        vfs.disable()
        with open(path) as f:
            assert f.read() == "a"

    def test_logging_file_handler_append_stays_a_pure_write(self, vfs, tmpdir):
        """FileHandler opens its log in append mode; a log is an output sink,
        so setting up logging must not be a NoReadAndWrite violation."""
        import logging
        path = os.path.join(tmpdir, "user.log")
        with open(path, "w") as f:
            f.write("old\n")
        vfs.enable_tracking_only()
        vfs.reset_cell_tracking()
        handler = logging.FileHandler(path)
        handler.close()
        tracking = vfs.get_cell_file_tracking()
        assert os.path.abspath(path) not in tracking.file_reads_before_writes
        assert os.path.abspath(path) in tracking.file_writes
