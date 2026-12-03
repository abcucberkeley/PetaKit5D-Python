import ntpath
import os
import posixpath
import stat
import sys
from pathlib import PureWindowsPath

import pytest

from petakit5d.core import paths

POSIX = not sys.platform.startswith("win")


@pytest.mark.parametrize(
    "p,expected",
    [
        ("", ("", "", "")),
        ("a.b.c", ("", "a.b", ".c")),
        (".bashrc", ("", "", ".bashrc")),
        ("/a", ("/", "a", "")),
        ("/", ("/", "", "")),
        ("a/b/", ("a/b", "", "")),
        ("/a/b/c.tar.gz", ("/a/b", "c.tar", ".gz")),
        ("a.", ("", "a", ".")),
        ("x/..", ("x", ".", ".")),
    ],
)
@pytest.mark.skipif(not POSIX, reason="the POSIX rules of fileparts")
def test_fileparts(p, expected):
    assert paths.fileparts(p) == expected


@pytest.mark.parametrize(
    "p,expected",
    [
        ("C:\\x\\y.z", ("C:\\x", "y", ".z")),
        ("C:y.z", ("C:", "y", ".z")),
        ("C:\\y.z", ("C:\\", "y", ".z")),
        ("\\\\srv", ("\\\\srv", "", "")),
        ("a/b.c", ("a", "b", ".c")),
        ("\\a", ("\\", "a", "")),
    ],
)
def test_fileparts_windows_rules(p, expected):
    assert paths._fileparts_pc(p) == expected


def test_sort_key_is_utf16_code_units():
    names = ["b", "B", "a", "_x", "1", "\U0001f600", "\uffff", " "]
    assert sorted(names, key=paths.matlab_sort_key) == [
        " ",
        "1",
        "B",
        "_x",
        "a",
        "b",
        "\U0001f600",
        "\uffff",
    ]


def test_trailing_separators():
    assert paths.with_trailing_sep("/a/b") == "/a/b/" == paths.with_trailing_sep("/a/b//")
    assert paths.strip_trailing_sep("/a/b/") == "/a/b"
    assert paths.strip_trailing_sep("/") == "/"


def test_dir_simplify_and_recursive(tmp_path):
    (tmp_path / "sub" / "inner").mkdir(parents=True)
    (tmp_path / "sub" / "inner" / "deep.txt").write_text("x")
    (tmp_path / "B").write_text("x")
    (tmp_path / "a").write_text("x")
    root = str(tmp_path)
    names = [e.name for e in paths.matlab_dir(root)]
    assert names == [".", "..", "B", "a", "sub"]
    assert (
        paths.simplify_path(root + "/sub/") == os.path.join(root, "sub").replace("\\", "/")
        if POSIX
        else True
    )
    assert paths.simplify_path(os.path.join(root, "a")).endswith("a")
    assert paths.simplify_path(os.path.join(root, "missing")) == paths.filesep
    files = paths.dir_recursive(root)
    # (the given folder with '/' on every system, F10)
    r = paths.slash_path(root)
    assert files == [r + "/B", r + "/a", r + "/sub/inner/deep.txt"]
    assert paths.dir_recursive(root + os.sep, "folder") == [r + "/sub", r + "/sub/inner"]
    assert paths.dir_recursive(os.path.join(root, "nothing")) == []


@pytest.mark.skipif(not POSIX, reason="group permissions")
def test_mkdir_recursive_group_write(tmp_path):
    target = tmp_path / "x" / "y" / "z"
    old = os.umask(0o022)
    try:
        assert paths.mkdir_recursive(str(target), group_write=True) == 1
    finally:
        os.umask(old)
    assert target.is_dir()
    assert os.stat(target).st_mode & stat.S_IWGRP
    assert paths.mkdir_recursive(str(target)) == 1  # existing folders are fine


def test_mkdir_recursive_tolerates_a_folder_made_concurrently(tmp_path, monkeypatch):
    # another job makes the folder between the isdir check and the mkdir
    target = tmp_path / "a" / "b"
    real_isdir = os.path.isdir
    seen = set()

    def isdir_then_race(p):
        p = os.fspath(p)
        if p == os.fspath(target) and p not in seen:
            seen.add(p)
            os.makedirs(p)  # the other job's mkdir (its parents too, as on Windows)
            return False
        return real_isdir(p)

    monkeypatch.setattr(paths.os.path, "isdir", isdir_then_race)
    assert paths.mkdir_recursive(str(target)) == 1
    assert real_isdir(target)


def test_mkdir_recursive_makes_every_missing_folder(tmp_path):
    # on Windows the path has backslashes, so it is one part: its missing parents are made too
    target = tmp_path / "x" / "y" / "z"
    assert paths.mkdir_recursive(str(target)) == 1
    assert target.is_dir()
    assert paths.mkdir_recursive(str(target)) == 1


def test_mkdir_recursive_still_raises_when_a_file_is_in_the_way(tmp_path):
    (tmp_path / "f").write_text("x", newline="\n")
    with pytest.raises(FileExistsError):
        paths.mkdir_recursive(str(tmp_path / "f"))


def test_mkdir_recursive_relative_path_starts_at_the_current_folder(monkeypatch):
    # (until bef98d1 MATLAB's strjoin({'', 'rel'}, '/') made 'rel/sub' into '/rel', '/rel/sub')
    made = []
    monkeypatch.setattr(paths.os, "makedirs", lambda p: made.append(p))
    monkeypatch.setattr(paths.os.path, "isdir", lambda p: False)
    monkeypatch.setattr(paths, "_IS_PC", False)
    paths.mkdir_recursive("rel_f02/sub")
    assert made == ["./rel_f02", "./rel_f02/sub"]
    made.clear()
    # (an absolute path as before: strjoin({'', ''}, '/') is '/', then '//abs_f02', ...)
    paths.mkdir_recursive("/abs_f02/sub")
    assert made == ["/", "//abs_f02", "//abs_f02/sub"]


def test_mkdir_recursive_makes_a_relative_path_in_the_current_folder(tmp_path, monkeypatch):
    # (ZarrIOTest/relativePathsAreInTheCurrentFolder)
    monkeypatch.chdir(tmp_path)
    assert paths.mkdir_recursive("a/b") == 1
    assert (tmp_path / "a" / "b").is_dir()


# -- '/' as the separator on every system (F10) ------------------------------------------------


@pytest.fixture
def windows_rules(monkeypatch):
    """the helpers' Windows branch on any system (they ask core.paths._IS_PC at each call)"""
    monkeypatch.setattr(paths, "_IS_PC", True)


SLASHED = [
    ("C:\\data\\a.tif", "C:/data/a.tif"),
    ("C:/data\\sub/a.tif", "C:/data/sub/a.tif"),
    ("C:data\\a", "C:data/a"),
    ("c:\\", "c:/"),
    ("\\\\server\\share\\x\\", "//server/share/x/"),
    ("\\\\server\\share", "//server/share"),
    ("\\data\\", "/data/"),
    ("rel\\a\\b.tif", "rel/a/b.tif"),
    ("..\\up", "../up"),
    ("C:/already/slashed/", "C:/already/slashed/"),
    ("name.tif", "name.tif"),
    ("", ""),
    # device paths keep '\\' ('/' is no separator after their prefix; not supported as folders)
    ("\\\\.\\pipe\\x", "\\\\.\\pipe\\x"),
    ("\\\\?\\Volume{1234}\\x", "\\\\?\\Volume{1234}\\x"),
]
# the long-path prefix goes: the drive or share path it names, with '/'
LONG = [
    ("\\\\?\\C:\\long\\a.tif", "C:/long/a.tif"),
    ("\\\\?\\c:\\", "c:/"),
    ("\\\\?\\D:", "D:/"),
    ("\\\\?\\UNC\\server\\share\\a", "//server/share/a"),
    ("\\\\?\\unc\\server\\share", "//server/share"),
]


@pytest.mark.parametrize(("given", "expected"), SLASHED + LONG)
def test_slash_path_on_windows(windows_rules, given, expected):
    assert paths.slash_path(given) == expected


@pytest.mark.parametrize(("given", "expected"), SLASHED)
def test_slash_path_names_the_same_file_on_windows(windows_rules, given, expected):
    """Windows takes either separator outside device paths: the same drive, share and parts"""
    got = paths.slash_path(given)
    assert ntpath.normcase(ntpath.normpath(got)) == ntpath.normcase(ntpath.normpath(given))
    assert ntpath.splitdrive(got)[0].replace("/", "\\") == ntpath.splitdrive(given)[0]


def test_slash_path_takes_path_objects(windows_rules):
    assert paths.slash_path(PureWindowsPath("C:/data/a.tif")) == "C:/data/a.tif"
    assert paths.slash_path(PureWindowsPath("//server/share/a")) == "//server/share/a"


@pytest.mark.parametrize("given", ["a\\b", "/data/x\\y.tif", "\\\\server\\share", "C:\\x", ""])
def test_slash_path_is_the_identity_elsewhere(monkeypatch, given):
    """'\\' is a character of file names on Linux and macOS: never changed there"""
    monkeypatch.setattr(paths, "_IS_PC", False)
    assert paths.slash_path(given) == given


def test_slash_path_gives_text_of_path_objects_elsewhere(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "_IS_PC", False)
    assert paths.slash_path(tmp_path) == os.fspath(tmp_path)


@pytest.mark.parametrize(
    ("parts", "expected"),
    [
        (("C:/data", "a.tif"), "C:/data/a.tif"),
        (("C:\\data\\", "sub\\a.tif"), "C:/data/sub/a.tif"),
        (("C:/data", "D:\\other"), "D:/other"),
        (("\\\\server\\share", "x"), "//server/share/x"),
        (("rel", "a", "b"), "rel/a/b"),
        (("C:/data/",), "C:/data/"),
    ],
)
def test_join_path_on_windows(windows_rules, parts, expected):
    assert paths.join_path(*parts) == expected


@pytest.mark.parametrize(
    "parts", [("/data", "a.tif"), ("/data/", "x\\y"), ("a\\", "b"), ("/a", "/b"), ("x",)]
)
def test_join_path_is_os_path_join_elsewhere(monkeypatch, parts):
    monkeypatch.setattr(paths, "_IS_PC", False)
    assert paths.join_path(*parts) == posixpath.join(*parts)


def test_filesep_is_slash_on_every_system():
    assert paths.filesep == "/"


@pytest.mark.parametrize(
    ("p", "expected"),
    [
        ("C:\\x\\y.z", ("C:/x", "y", ".z")),
        ("C:\\y.z", ("C:/", "y", ".z")),
        ("\\\\srv\\share\\a.tif", ("//srv/share", "a", ".tif")),
        ("a\\b/c.d", ("a/b", "c", ".d")),
        ("C:y.z", ("C:", "y", ".z")),
    ],
)
def test_fileparts_folder_has_slashes_on_windows(windows_rules, p, expected):
    """MATLAB's Windows rules split the path; its folder is given with '/'"""
    assert paths.fileparts(p) == expected


@pytest.mark.skipif(not POSIX, reason="a '\\' in a file name (POSIX)")
def test_names_with_backslashes_are_kept_on_posix(tmp_path, monkeypatch):
    """Linux and macOS: a folder named 'a\\b' stays so in dir, dir_recursive, fileparts and
    simplify_path; with the Windows rules (forced) dir gives its '\\' as '/'"""
    monkeypatch.setattr(paths, "_IS_PC", False)
    odd = tmp_path / "a\\b"
    odd.mkdir()
    (odd / "f.txt").write_text("x")
    root = str(odd)
    assert {e.folder for e in paths.matlab_dir(root)} == {root}
    assert paths.dir_recursive(root) == [root + "/f.txt"]
    assert paths.fileparts(root + "/f.txt") == (root, "f", ".txt")
    assert paths.simplify_path(root + "/f.txt") == root + "/f.txt"
    monkeypatch.setattr(paths, "_IS_PC", True)
    slashed = root.replace("\\", "/")
    assert {e.folder for e in paths.matlab_dir(root)} == {slashed}


@pytest.mark.parametrize(("given", "expected"), LONG)
def test_long_paths_name_the_same_file_without_their_prefix(windows_rules, given, expected):
    """\\\\?\\C:\\x is C:\\x, \\\\?\\UNC\\s\\sh\\x is \\\\s\\sh\\x"""
    want = "\\\\" + given[8:] if given[:8].upper() == "\\\\?\\UNC\\" else given[4:]
    # (\\?\D: is the drive's root)
    want = want + "\\" if want.endswith(":") else want
    got = paths.slash_path(given)
    assert ntpath.normcase(ntpath.normpath(got)) == ntpath.normcase(ntpath.normpath(want))


class _FakeWindowsFolders:
    """isdir and makedirs of a Windows file system with some folders (keys with '/')"""

    def __init__(self, monkeypatch, existing):
        self.existing = {self.key(e) for e in existing}
        self.made = []
        monkeypatch.setattr(paths.os.path, "isdir", lambda p: self.key(p) in self.existing)
        monkeypatch.setattr(paths.os, "makedirs", self.makedirs)

    @staticmethod
    def key(p):
        p = os.fspath(p).replace("\\", "/")
        return p if p in ("/", "//") or p.endswith(":/") else p.rstrip("/")

    def makedirs(self, p, *args, **kwargs):
        if p == "":
            # (Windows' mkdir of '' fails)
            raise FileNotFoundError(3, "The system cannot find the path specified", "")
        self.made.append(p)
        self.existing.add(self.key(p))


@pytest.mark.parametrize(
    ("given", "existing", "made"),
    [
        # a UNC data folder, as given and as the port slashes it (with MATLAB's '//')
        ("\\\\server\\share\\data\\/matlab_stitch", ["//server/share/data"],
         ["//server/share/data/matlab_stitch"]),
        ("//server/share/data//matlab_stitch/sub", ["//server/share/data"],
         ["//server/share/data/matlab_stitch", "//server/share/data/matlab_stitch/sub"]),
        ("\\\\?\\UNC\\server\\share\\new", [], ["//server/share/new"]),
        ("C:\\a\\b", [], ["C:/a", "C:/a/b"]),
        ("C:/a//b/", ["C:/a"], ["C:/a/b"]),
        ("\\\\?\\C:\\long\\x", [], ["C:/long", "C:/long/x"]),
        ("C:a\\b", [], ["C:a", "C:a/b"]),
        ("\\top\\x", [], ["/top", "/top/x"]),
        ("rel\\x", [], ["rel", "rel/x"]),
    ],
)  # fmt: skip
def test_mkdir_recursive_under_windows_rules(windows_rules, monkeypatch, given, existing, made):
    """(Windows rules forced) the walk starts at the drive, the share or the root and skips
    empty parts: a UNC or drive path never asks for the folder ''"""
    fs = _FakeWindowsFolders(monkeypatch, existing)
    assert paths.mkdir_recursive(given) == 1
    assert fs.made == made


def test_helpers_take_unc_and_drive_paths_under_windows_rules(windows_rules):
    """fileparts, strip_trailing_sep, with_trailing_sep and join_path keep the share and drive
    of UNC and drive-relative paths"""
    assert paths.fileparts("//server/share/data/a.tif") == ("//server/share/data", "a", ".tif")
    assert paths.fileparts("\\\\server\\share\\a.tif")[0] == "//server/share"
    assert paths.fileparts("C:a.tif") == ("C:", "a", ".tif")
    assert paths.fileparts("C:x\\a.tif") == ("C:x", "a", ".tif")
    assert paths.with_trailing_sep("//server/share/data//") == "//server/share/data/"
    assert paths.join_path("//server/share", "data", "a.tif") == "//server/share/data/a.tif"
    assert paths.join_path("C:", "a.tif") == "C:a.tif"
    assert paths.join_path("C:x", "a.tif") == "C:x/a.tif"
