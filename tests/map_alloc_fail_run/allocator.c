// The allocator of the test of failed allocations. Each block of the program ends at a page that
// nobody can touch, and a freed block has no page: a read or a write behind the end, or of a
// freed block, is a signal. Call number `fail_at` after the arming gives no memory. At the stop
// with the status 70 the program itself says whether its map is whole: 71 when it is not.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#define PAGE 4096u
void __real__Exit(int) __attribute__((noreturn));
static long fail_at = -1, seen = 0;
static int armed = 0;
static size_t pages(size_t n) { return (n + PAGE - 1) / PAGE * PAGE; }
static size_t *head(void *p) { return (size_t *)(((uintptr_t)p & ~(uintptr_t)(PAGE - 1)) - PAGE); }
void *__wrap_malloc(size_t n) {
    if (armed && seen++ == fail_at) return NULL;
    size_t body = pages(n ? n : 1);
    if (body < n) return NULL;
    char *base = mmap(0, body + 2 * PAGE, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) return NULL;
    mprotect(base + PAGE + body, PAGE, PROT_NONE);
    // A block begins in its first page, behind the page with its size.
    ((size_t *)base)[0] = n;
    return base + PAGE + body - (n + 7) / 8 * 8;
}
void *__wrap_calloc(size_t a, size_t b) { return __wrap_malloc(a * b); }
void __wrap_free(void *p) {
    if (p) munmap(head(p), pages(*head(p) ? *head(p) : 1) + 2 * PAGE);
}
size_t __wrap_malloc_usable_size(void *p) { return *head(p); }
void *__wrap_realloc(void *p, size_t n) {
    void *q = __wrap_malloc(n);
    if (!q || !p) return q;
    memcpy(q, p, *head(p) < n ? *head(p) : n);
    __wrap_free(p);
    return q;
}

#define F(name, ...) int64_t name(__VA_ARGS__)
typedef int64_t W;
F(start_words, W); F(act_words, W, W); F(whole_words, W, W); F(start_texts, W); F(key_of, W);
F(act_texts, W, W, W); F(whole_texts, W, W); F(start_filled, W); F(change_first, W);
F(act_keys, W, W); F(act_values, W, W); F(act_new, void); F(start_set, W);
F(act_union, W, W, W); F(whole_set, W, W);

static W m, n, other;
static int kind;  // 0 no map, 1 words, 2 texts, 3 sets
static int whole(W len) {
    armed = 0;
    return kind == 0 || (kind == 1 ? whole_words(m, len)
                       : kind == 2 ? whole_texts(m, len)
                                   : whole_set(m, len) && whole_set(other, len + 2)) == 1;
}
void __wrap__Exit(int code) { __real__Exit(code == 70 && !whole(n) ? 71 : code); }

// LEG N K: the status 0 when no allocation failed and the call was right.
__attribute__((constructor)) static void go(int argc, char **argv) {
    if (argc < 4) __real__Exit(2);
    const char *leg = argv[1];
    n = atol(argv[2]);
    W key = 0, added = 0, ok;
#define IS(s) (strcmp(leg, s) == 0)
#define ARM() (fail_at = atol(argv[3]), armed = 1)
    if (IS("new")) { ARM(); ok = act_new(); }
    else if (IS("words")) { kind = 1; m = start_words(n); ARM(); ok = act_words(m, n); added = 1; }
    else if (IS("texts") || IS("filled")) {
        kind = 2; m = IS("texts") ? start_texts(n) : start_filled(n); key = key_of(n);
        ARM(); ok = act_texts(m, n, key); added = 1;
    }
    else if (IS("keys")) { kind = 2; m = start_texts(n); change_first(m); ARM(); ok = act_keys(m, n); }
    else if (IS("values")) { kind = 2; m = start_texts(n); ARM(); ok = act_values(m, n); }
    else if (IS("union")) {
        kind = 3; m = start_set(n); other = start_set(n + 2);
        ARM(); ok = act_union(m, other, n + 2);
    }
    else __real__Exit(3);
    __real__Exit(ok == 1 && whole(n + added) ? 0 : 1);
}
