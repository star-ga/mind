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

// mind_fs_stat.h — size, mode and time of a file, for std/fs.mind.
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
#endif  /* MIND_FS_STAT */

#endif  /* MIND_FS_STAT_H */
