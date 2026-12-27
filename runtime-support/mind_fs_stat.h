// Copyright 2025-2026 STARGA Inc.
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at:
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// mind_fs_stat.h — the calls of std/fs.mind that depend on the layout or the
// constants of one system: file status, open flags and directory entries.
//
// The layout of `struct stat` differs between systems and processors, so MIND
// code never reads it: this function reads each field by its name and writes
// three 8-byte words. A part of mind_intrinsics.c (spliced in by the compiler),
// and complete enough to compile alone for a test. Guard: -DMIND_FS_STAT, which
// the compiler passes when the module names mind_fs_stat.
#ifndef MIND_FS_STAT_H
#define MIND_FS_STAT_H

#include <stdint.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#if defined(_WIN32)
#include <io.h>
#else
#include <dirent.h>
#include <unistd.h>
#endif

#ifndef MIND_EXPORT
#define MIND_EXPORT
#endif

#if defined(MIND_FS_STAT)
// out[0] = size in bytes, out[1] = st_mode (file type and permission bits),
// out[2] = last change of the content, in seconds since 1970. follow != 0
// reads the target of a symbolic link, follow == 0 the link itself. Returns 0,
// or -1 with all three words 0. Windows has no call for the link itself, so
// follow == 0 is refused there: a caller never mistakes a link for its target.
MIND_EXPORT int64_t mind_fs_stat(int64_t path_addr, int64_t follow, int64_t out_addr) {
    int64_t *out = (int64_t *)(uintptr_t)out_addr;
    if (out == 0) {
        return -1;
    }
    out[0] = 0;
    out[1] = 0;
    out[2] = 0;
    if (path_addr == 0) {
        return -1;
    }
    const char *path = (const char *)(uintptr_t)path_addr;
#if defined(_WIN32)
    struct _stat64 st;
    if (follow == 0 || _stat64(path, &st) != 0) {
        return -1;
    }
#else
    struct stat st;
    if ((follow != 0 ? stat(path, &st) : lstat(path, &st)) != 0) {
        return -1;
    }
#endif
    out[0] = (int64_t)st.st_size;
    out[1] = (int64_t)(st.st_mode & 0xFFFF);
    out[2] = (int64_t)st.st_mtime;
    return 0;
}

// how: 0 = read, 1 = write, created or truncated, 2 = write at the end, created
// when absent. The flag values differ between systems, so they are named here.
// A new file gets mode 0644. Returns the descriptor, or -1.
MIND_EXPORT int64_t mind_fs_open(int64_t path_addr, int64_t how) {
    if (path_addr == 0 || how < 0 || how > 2) {
        return -1;
    }
    const char *path = (const char *)(uintptr_t)path_addr;
#if defined(_WIN32)
    int flags = _O_BINARY | (how == 0 ? _O_RDONLY : _O_WRONLY | _O_CREAT | (how == 1 ? _O_TRUNC : _O_APPEND));
    return (int64_t)_open(path, flags, _S_IREAD | _S_IWRITE);
#else
    int flags = how == 0 ? O_RDONLY : O_WRONLY | O_CREAT | (how == 1 ? O_TRUNC : O_APPEND);
    return (int64_t)open(path, flags, 0644);
#endif
}

#if !defined(_WIN32)
MIND_EXPORT int64_t mind_fs_opendir(int64_t path_addr) {
    return path_addr == 0 ? 0 : (int64_t)(uintptr_t)opendir((const char *)(uintptr_t)path_addr);
}

// out[0] = 1 for a directory, 2 for a regular file, else 0. out[1] = address of
// the name, good until the next call. Returns 1, or 0 at the end.
MIND_EXPORT int64_t mind_fs_readdir(int64_t dirp, int64_t out_addr) {
    int64_t *out = (int64_t *)(uintptr_t)out_addr;
    struct dirent *entry = readdir((DIR *)(uintptr_t)dirp);
    if (entry == 0) {
        return 0;
    }
    out[0] = entry->d_type == DT_DIR ? 1 : (entry->d_type == DT_REG ? 2 : 0);
    out[1] = (int64_t)(uintptr_t)entry->d_name;
    return 1;
}

MIND_EXPORT int64_t mind_fs_closedir(int64_t dirp) {
    return (int64_t)closedir((DIR *)(uintptr_t)dirp);
}

// The calls of a removal of a tree. Each one names an entry of an open folder, so a
// folder that is replaced by a link in between is never followed. `dirfd` is a
// descriptor, or -100 for the working directory; -1, a closed folder, fails.
static int mind_fs_folder(int64_t dirfd) {
    return dirfd == -100 ? AT_FDCWD : (int)dirfd;
}

// Opens the folder `name` for a walk, never through a link. The descriptor, or -1.
MIND_EXPORT int64_t mind_fs_walk_open(int64_t dirfd, int64_t name_addr) {
    if (dirfd == -1 || name_addr == 0) {
        return -1;
    }
    int flags = O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW;
    return (int64_t)openat(mind_fs_folder(dirfd), (const char *)(uintptr_t)name_addr, flags);
}

// The listing of an open folder, for mind_fs_readdir; it owns `fd` when it is not 0.
MIND_EXPORT int64_t mind_fs_walk_list(int64_t fd) {
    return (int64_t)(uintptr_t)fdopendir((int)fd);
}

// out[0] = device, out[1] = inode of the open folder. Returns 0, or -1.
MIND_EXPORT int64_t mind_fs_walk_identity(int64_t fd, int64_t out_addr) {
    int64_t *out = (int64_t *)(uintptr_t)out_addr;
    struct stat st;
    if (fstat((int)fd, &st) != 0) {
        return -1;
    }
    out[0] = (int64_t)st.st_dev;
    out[1] = (int64_t)st.st_ino;
    return 0;
}

// Removes the entry `name`: an empty folder when is_dir != 0, else a file or a link
// itself. Returns 0, or -1.
MIND_EXPORT int64_t mind_fs_walk_remove(int64_t dirfd, int64_t name_addr, int64_t is_dir) {
    if (dirfd == -1 || name_addr == 0) {
        return -1;
    }
    int flags = is_dir != 0 ? AT_REMOVEDIR : 0;
    return (int64_t)unlinkat(mind_fs_folder(dirfd), (const char *)(uintptr_t)name_addr, flags);
}
#endif
#endif  /* MIND_FS_STAT */

#endif  /* MIND_FS_STAT_H */
