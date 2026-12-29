// Standalone stress harness for the bounded-profile allocator blob (rt.bin).
// Maps a small arena + overflow window at fixed addresses, patches the blob's
// placeholders, then runs random alloc/free/realloc traces against a model
// and walks the heap after every operation to check its invariants.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <unistd.h>

static uint64_t A, AB, ST, OB, CAP;
static int capped;  // default layout: OB = A, no overflow region (a full arena exits 70)
typedef int64_t (*fn2)(int64_t, int64_t);
static fn2 f_alloc, f_free, f_realloc;

// One byte for each word of both regions: 1 = the walk met a free block there and the
// lists did not name it yet.
static uint8_t *free_p, *free_o;
static uint8_t *free_mark(uint64_t d) { return d < ST ? free_p + (d - A) / 8 : free_o + (d - OB) / 8; }

static void die(const char *m, long a, long b) {
    fprintf(stderr, "FAIL %s %ld %ld\n", m, a, b);
    exit(3);
}

static void setup(const char *bin, uint64_t arena_bytes) {
    A = 0x10000000ULL;
    AB = arena_bytes;
    ST = A + AB - 4096;
    OB = capped ? A : 0x200000000ULL;
    CAP = AB - 8 - 4096;
    void *ar = mmap((void *)A, AB, PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (ar != (void *)A) die("arena map", 0, 0);
    free_p = mmap(NULL, AB / 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    free_o = mmap(NULL, 1ULL << 31, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (free_p == MAP_FAILED || free_o == MAP_FAILED) die("mark map", 0, 0);
    FILE *f = fopen(bin, "rb");
    uint8_t buf[8192];
    size_t n = fread(buf, 1, sizeof buf, f);
    fclose(f);
    uint64_t vals[7] = {0, A, A + 8, ST, OB, A + 16, OB + 8};
    for (size_t i = 0; i + 8 <= n; i++) {
        if (buf[i] >= 1 && buf[i] <= 6) {
            int ok = 1;
            for (int j = 1; j < 8; j++) if (buf[i + j] != 0x11) ok = 0;
            if (ok) { memcpy(buf + i, &vals[buf[i]], 8); i += 7; }
        }
    }
    buf[n] = 0xC3;  // ret after rt_end
    uint8_t *code = mmap(NULL, 16384, PROT_READ | PROT_WRITE | PROT_EXEC,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    memcpy(code, buf, n + 1);
    ((void (*)(void))code)();
    f_alloc = (fn2)(*(uint64_t *)(ST + 536));
    f_free = (fn2)(*(uint64_t *)(ST + 544));
    f_realloc = (fn2)(*(uint64_t *)(ST + 552));
}

static int64_t top(void) { return (int64_t)(A + 8 + *(uint64_t *)A); }
static uint64_t W(uint64_t a) { return *(uint64_t *)a; }

// The free lists as the text above the code describes them, written a second time: below
// 1024 bytes list 320 + size/8 holds one size, from 1024 on list 438 + k the sizes with
// highest bit k. The first list in use is 323 (24 bytes), the last possible one 511.
enum { L0 = 320, LBIG = L0 + 128, LEND = 512, SMALL = 1024 };
static int list_of(uint64_t s) { return s < SMALL ? L0 + (int)(s / 8) : 438 + 63 - __builtin_clzll(s); }
static uint64_t head(int i) { return W(ST + 8 * (uint64_t)i); }
static int mapped(int i) { return (int)(W(ST + 8 * (uint64_t)(i / 64)) >> (i % 64) & 1); }
static uint64_t bound(int k) { return W(ST + 1024 + 8 * (uint64_t)k); }

// Walk one region [lo, end) of blocks; check headers, P bits, footers, and mark
// the free blocks for the lists. Returns number of free blocks seen.
static long walk(uint64_t lo, uint64_t end, int is_top_region) {
    uint64_t h = lo, prev_free = 0;
    long nfree = 0;
    while (h < end) {
        uint64_t hd = W(h), s = hd & ~7ULL;
        if (((hd & 2) != 0) != (prev_free != 0)) die("pbit", (long)h, (long)hd);
        if (h + 8 + s > end) die("overrun", (long)h, (long)s);
        if (hd & 1) {
            if (prev_free) die("adjacent free", (long)h, 0);
            if (s < 24) die("small free", (long)h, (long)s);
            if (W(h + s) != s) die("footer", (long)h, (long)s);
            *free_mark(h + 8) = 1;
            nfree++;
            if (is_top_region && h + 8 + s == end) die("free below top", (long)h, 0);
        }
        prev_free = hd & 1;
        h += 8 + s;
    }
    if (h != end) die("walk end", (long)h, (long)end);
    return nfree;
}

static void check(void) {
    uint64_t t = (uint64_t)top();
    long nf = 0;
    if (t <= ST) {
        nf += walk(A + 8, t, 1);
    } else {
        nf += walk(A + 8, ST, 0);
        nf += walk(OB, t, 1);
    }
    long nb = 0;
    for (int i = L0; i < LEND; i++) {
        uint64_t d = head(i), pv = 0;
        if (mapped(i) != (d != 0)) die("map bit against its list", i, 0);
        while (d) {
            uint64_t s = W(d - 8) & ~7ULL;
            if (W(d + 8) != pv) die("prev link", (long)d, (long)pv);
            if (!*free_mark(d)) die("listed two times, or no free block of the heap", (long)d, i);
            *free_mark(d) = 0;
            if (list_of(s) != i) die("wrong list", (long)d, i);
            if (s >= SMALL && s > bound(63 - __builtin_clzll(s))) die("bound below a listed size", (long)s, i);
            nb++;
            pv = d;
            d = W(d);
        }
    }
    if (nb != nf) die("free blocks in no list", nb, nf);
}

#define MAXL 4096
static int64_t lp[MAXL], ln[MAXL], lw[MAXL];
static uint8_t lseed[MAXL];
static int nl;
static uint64_t rng = 88172645463325252ULL;
static uint64_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static void fill(int64_t p, int64_t n, uint8_t seed) {
    for (int64_t i = 0; i < n; i++) ((uint8_t *)p)[i] = (uint8_t)(seed + i * 7);
}
static void verify(int64_t p, int64_t n, uint8_t seed, const char *m) {
    for (int64_t i = 0; i < n; i++)
        if (((uint8_t *)p)[i] != (uint8_t)(seed + i * 7)) die(m, p, i);
}
static void zero_ok(int64_t p, int64_t from, int64_t n, const char *m) {
    for (int64_t i = from; i < n; i++)
        if (((uint8_t *)p)[i] != 0) { fprintf(stderr, "from=%ld n=%ld ", (long)from, (long)n); die(m, p, i); }
}
static void overlap(int64_t p, int64_t n, int skip) {
    for (int i = 0; i < nl; i++) {
        if (i == skip) continue;
        if (p < lp[i] + ln[i] && lp[i] < p + n) die("overlap", p, lp[i]);
    }
}

// Mode 2: sizes around the borders of the exact lists, of the map words and of the bins.
static int64_t gen_size(int mode) {
    static const int64_t edge[] = {1, 24, 25, 496, 504, 505, 512, 520, 1008, 1016, 1017, 1024, 1032, 2040, 2048};
    uint64_t r = rnd() % 100;
    if (mode == 2) return r < 40 ? edge[rnd() % (sizeof edge / sizeof *edge)] : (int64_t)(rnd() % 1200) + 1;
    if (mode == 1) return (int64_t)(rnd() % 3000000) + 1;
    if (r < 50) return (int64_t)(rnd() % 64) + 1;
    if (r < 80) return (int64_t)(rnd() % 1024) + 1;
    if (r < 97) return (int64_t)(rnd() % 65536) + 1;
    return (int64_t)(rnd() % 4000000) + 1;
}

// Each address that the trace was given, folded into one number: equal in each run of a
// blob, and of two blobs that place blocks alike.
static uint64_t places = 14695981039346656037ULL;
static int64_t placed(int64_t p) { places = (places ^ (uint64_t)p) * 1099511628211ULL; return p; }

static void trace(long steps, int mode) {
    for (long st = 0; st < steps; st++) {
        uint64_t op = rnd() % 10;
        if ((op < 4 && nl < MAXL) || nl == 0) {
            int64_t n = gen_size(mode);
            int64_t p = placed(f_alloc(0, n));
            if (!p || (p & 7)) die("alloc ret", p, n);
            zero_ok(p, 0, n, "alloc not zero");
            overlap(p, n, -1);
            lw[nl] = n; lp[nl] = p; ln[nl] = n; lseed[nl] = (uint8_t)rnd(); fill(p, n, lseed[nl]); nl++;
        } else if (op < 7) {
            int i = (int)(rnd() % nl);
            verify(lp[i], ln[i], lseed[i], "before free");
            if (f_free(lp[i], 0) != 0) die("free ret", 0, 0);
            lp[i] = lp[nl - 1]; ln[i] = ln[nl - 1]; lw[i] = lw[nl - 1]; lseed[i] = lseed[nl - 1]; nl--;
        } else {
            int i = (int)(rnd() % nl);
            int64_t n = (rnd() % 3) ? ln[i] + gen_size(mode) / 4 + 1 : (int64_t)(rnd() % (ln[i] + 1)) + 1;
            verify(lp[i], ln[i], lseed[i], "before realloc");
            int64_t q = placed(f_realloc(lp[i], n));
            if (!q || (q & 7)) die("realloc ret", q, n);
            int64_t keep = n < ln[i] ? n : ln[i];
            verify(q, keep, lseed[i], "realloc kept");
            if (n > lw[i]) zero_ok(q, lw[i], n, q == lp[i] ? "inplace not zero" : "moved not zero");
            overlap(q, n, i);
            lp[i] = q; ln[i] = n; if (n > lw[i]) lw[i] = n; fill(q, n, lseed[i]);
        }
        check();
    }
    while (nl) {
        int i = nl - 1;
        verify(lp[i], ln[i], lseed[i], "drain");
        f_free(lp[i], 0);
        nl--;
        check();
    }
    if (top() <= (int64_t)ST) { if (*(uint64_t *)A != 0) die("cursor not back at 0", (long)*(uint64_t *)A, 0); }
    else {
        if ((uint64_t)top() != OB) die("O not empty", top(), 0);
        if ((W(A + 8) & ~7ULL) != ST - A - 16 || !(W(A + 8) & 1)) die("P not one free block", (long)W(A + 8), 0);
        printf("drained into O: P is one free block of %lu\n", (unsigned long)(W(A + 8) & ~7ULL));
    }
}

// A fitting block deep in the request's own bin must be found: bin 10 holds
// 2000 (head) then 2040; a 2040-byte request must reuse the second block
// instead of bumping the cursor.
static void bin_search_test(void) {
    int64_t a = f_alloc(0, 2040), s1 = f_alloc(0, 8), b = f_alloc(0, 2000), s2 = f_alloc(0, 8);
    f_free(a, 0);
    f_free(b, 0);
    uint64_t c0 = W(A);
    int64_t q = f_alloc(0, 2040);
    if (q != a) die("bin search missed a fitting block", q, a);
    if (W(A) != c0) die("bin search bumped", (long)W(A), (long)c0);
    f_free(q, 0); f_free(s1, 0); f_free(s2, 0);
    check();
    if (W(A) != 0) die("bin test not drained", (long)W(A), 0);
}

// Bin size bound: n 1600-byte blocks (bin 10) pinned apart and freed; 1920-byte
// requests (also bin 10) must skip the bin without walking it: the bound stays
// 1600, so every 1920-byte request bumps in O(1). A freed 1920-byte block raises
// the bound and is found; once it is taken the stale bound (1920) is lowered to
// 1600 by the next fruitless scan, and a block that fits is still found.
static void bin_bound_test(void) {
    enum { N = 300 };
    static int64_t a[N], pin[N];
    for (int i = 0; i < N; i++) { a[i] = f_alloc(0, 1600); pin[i] = f_alloc(0, 8); }
    int64_t big = f_alloc(0, 1920), sep = f_alloc(0, 8);
    for (int i = 0; i < N; i++) f_free(a[i], 0);
    check();
    if (bound(10) != 1600) die("bin 10 bound after frees", (long)bound(10), 1600);
    int64_t c0 = f_alloc(0, 1920);
    if (bound(10) != 1600) die("bin 10 bound after a 1920 request", (long)bound(10), 1600);
    for (int i = 0; i < N; i++) if (c0 == a[i]) die("1920 request reused a 1600 block", c0, 0);
    f_free(big, 0);
    if (bound(10) != 1920) die("bin 10 bound after a 1920 free", (long)bound(10), 1920);
    int64_t t1 = f_alloc(0, 1920);
    if (t1 != big) die("fitting block under the bound missed", t1, big);
    int64_t t2 = f_alloc(0, 1920);
    if (bound(10) != 1600) die("stale bound not lowered by a fruitless scan", (long)bound(10), 1600);
    int64_t t3 = f_alloc(0, 1500);
    int hit = 0;
    for (int i = 0; i < N; i++) hit |= (t3 == a[i]);
    if (!hit) die("1600 block not reused for a 1500 request", t3, 0);
    check();
    f_free(t3, 0); f_free(t2, 0); f_free(t1, 0); f_free(sep, 0); f_free(c0, 0);
    for (int i = 0; i < N; i++) f_free(pin[i], 0);
    check();
    if (W(A) != 0) die("bound test not drained", (long)W(A), 0);
}

// Exact lists: one free block of each size from 24 to 1016, and two of the bins (1024,
// 1104). A request of size s below 1024 gets the block of exactly s; with that one in use
// it gets the next larger one, across the border of the two map words (lists of 504 and
// 512 bytes) and of the bins (1016 and 1024), and never moves the cursor. The blocks were
// filled before they were freed: each byte of an answer has to read zero.
static void exact_list_test(void) {
    enum { N = 128 };
    static int64_t p[N], pin[N];
    for (int c = 3; c < N; c++) { p[c] = f_alloc(0, c * 8); pin[c] = f_alloc(0, 8); fill(p[c], c * 8, (uint8_t)c | 1); }
    int64_t b1 = f_alloc(0, 1024), p1 = f_alloc(0, 8), b2 = f_alloc(0, 1104), p2 = f_alloc(0, 8);
    fill(b1, 1024, 1); fill(b2, 1104, 1);
    for (int c = 3; c < N; c++) f_free(p[c], 0);
    f_free(b2, 0); f_free(b1, 0);         // the block freed last is the head: b1
    check();
    if (mapped(L0) || mapped(L0 + 1) || mapped(L0 + 2)) die("a list below 24 bytes is in use", 0, 0);
    if (!mapped(L0 + 63) || !mapped(L0 + 64) || !mapped(L0 + 127) || !mapped(LBIG)) die("a border list is empty", 0, 0);
    uint64_t c0 = W(A);
    for (int c = N - 1; c >= 3; c--) {  // from the top: the list above c is empty again each time
        for (int r = 7; r >= 0; r--) {  // each size that rounds up to c * 8
            if (c * 8 - r <= (c - 1) * 8 && c > 3) continue;
            int64_t q = f_alloc(0, c * 8 - r);
            if (q != p[c]) die("a request below 1024 did not get its own size", q, c * 8 - r);
            zero_ok(q, 0, c * 8, "exact block not zero");
            fill(q, c * 8, 3);
            f_free(q, 0);
        }
        int64_t q = f_alloc(0, c * 8);
        if (q != p[c]) die("the exact block was not reused", q, c * 8);
    }
    check();
    int64_t q1 = f_alloc(0, 1016);       // no exact list left: the lowest bin, taken whole
    if (q1 != b1) die("1016 with empty exact lists did not take the 1024 block", q1, b1);
    int64_t q2 = f_alloc(0, 1024);
    if (q2 != b2) die("1024 did not take the 1104 block", q2, b2);
    zero_ok(q1, 0, 1016, "1016 not zero"); zero_ok(q2, 0, 1024, "1024 not zero");
    check();
    if (W(A) != c0) die("an exact request moved the cursor", (long)W(A), (long)c0);
    // One free block of each size again: with list c taken, a request of c gets c + 1.
    for (int c = 3; c < N; c++) { fill(p[c], c * 8, 5); f_free(p[c], 0); }
    f_free(q2, 0); f_free(q1, 0);
    for (int c = 3; c < N; c++) {
        int64_t q = f_alloc(0, c * 8), n = f_alloc(0, c * 8);
        if (q != p[c]) die("exact block missed", q, c * 8);
        if (n != (c + 1 < N ? p[c + 1] : b1)) die("the next larger list was not taken", n, c * 8);
        zero_ok(n, 0, c * 8, "next larger block not zero");
        f_free(n, 0);
        check();
    }
    if (W(A) != c0) die("a next larger request moved the cursor", (long)W(A), (long)c0);
    for (int c = 3; c < N; c++) { f_free(p[c], 0); f_free(pin[c], 0); }
    f_free(p1, 0); f_free(p2, 0);
    check();
    if (W(A) != 0) die("exact test not drained", (long)W(A), 0);
}

// A large block freed at the top gives its pages back (madvise) and the next,
// larger block still reads zero everywhere.
static void big_top_test(void) {
    int64_t n = 100 << 20;
    if ((uint64_t)n * 2 > AB) return;
    int64_t p = f_alloc(0, n);
    memset((void *)p, 0x5a, (size_t)n);
    f_free(p, 0);
    check();
    if (W(ST + 560) > A + 8 + 4096) die("pages above the top not released", (long)W(ST + 560), 0);
    int64_t q = f_alloc(0, n + 4096);
    if (q != p) die("big block not reused at the top", q, p);
    zero_ok(q, 0, n + 4096, "big reuse not zero");
    f_free(q, 0);
    check();
}

// Default-layout (RECLAIM) mode: the arena is the only region. Frees must keep a loop that
// requests several arena sizes in total inside it, and a full arena must end the process
// with exit status 70 (the blob's own exit_group), never return 0 and never map more.
static void capped_test(void) {
    for (long i = 0; i < 40; i++) {
        int64_t p = f_alloc(0, AB / 4);
        if (p == 0) die("capped: alloc failed inside the arena", i, 0);
        if ((uint64_t)p + AB / 4 > ST) die("capped: block reaches the state page", i, 0);
        *(int64_t *)p = i;
        if (*(int64_t *)p != i) die("capped: read-back", i, 0);
        f_free(p, 0);
    }
    check();
    if (W(ST + 512) != 0) die("capped: overflow region in use", (long)W(ST + 512), 0);
    printf("CAP reclaim OK cursor=%lu\n", (unsigned long)*(uint64_t *)A);
    fflush(stdout);
    for (;;) {
        int64_t p = f_alloc(0, 1 << 20);
        if (p == 0) die("capped: alloc returned 0 instead of exit 70", 0, 0);
        *(int64_t *)p = 1;
    }
}

// Lists that grow by push, as a program that draws output after output makes them: while
// the output is live, texts are built: a record of 24 bytes, a buffer of 16, then buffers of
// 2n + 16 bytes (48, 112, 240, 496, 1008, ..) with a copy and a free of the old one. Three of
// four texts stay for good, so the freed buffers between them join to sizes (144, 208, ..)
// that no request has. One list with a bound collects them, and each request of its largest
// size walks over all of them. Prints the requests and the blocks that scans looked at (a
// blob that was assembled with STEPS=1 counts them), then those of the last tenth alone.
static uint64_t count_at(int j) { return W(ST + 600 + 8 * (uint64_t)j); }
static void grow_lists(int frames, int64_t longest) {
    uint64_t c[4], late[4];
    for (int j = 0; j < 4; j++) c[j] = late[j] = count_at(j);
    for (int f = 0; f < frames; f++) {
        if (f == frames - frames / 10) for (int j = 0; j < 4; j++) late[j] = count_at(j);
        int64_t pic = f_alloc(0, 691200), depth = f_alloc(0, 5120);
        for (int t = 0; t < 8; t++) {
            int64_t rec = f_alloc(0, 24), n = 16, b = f_alloc(0, n), to = longest >> ((t * 5 + f) % 4);
            *(int64_t *)rec = b;
            while (n < to) {
                int64_t q = f_alloc(0, 2 * n + 16);
                memcpy((void *)q, (void *)b, (size_t)n);
                f_free(b, 0);
                b = q;
                n = 2 * n + 16;
            }
            if (t % 4 == 3) f_free(b, 0);
        }
        f_free(depth, 0);
        f_free(pic, 0);
    }
    check();
    for (int j = 0; j < 4; j++) late[j] = count_at(j) - late[j], c[j] = count_at(j) - c[j];
    printf("lists to %ld bytes, %d frames: below 1024 %lu requests %lu steps (last tenth %lu, %lu); from 1024 on %lu requests %lu steps (last tenth %lu, %lu)\n",
           (long)longest, frames, c[0], c[2], late[0], late[2], c[1], c[3], late[1], late[3]);
    if (c[0] == 0) die("the blob does not count (assemble it with STEPS=1)", 0, 0);
}

int main(int argc, char **argv) {
    capped = argc > 6 && strcmp(argv[6], "cap") == 0;
    uint64_t ab = argc > 2 ? strtoull(argv[2], 0, 0) : (16u << 20);
    long steps = argc > 3 ? atol(argv[3]) : 20000;
    int mode = argc > 4 ? atoi(argv[4]) : 0;
    rng ^= argc > 5 ? strtoull(argv[5], 0, 0) : 0;
    setup(argv[1], ab);
    if (capped) capped_test();
    if (argc > 6 && strcmp(argv[6], "steps") == 0) {
        // Positive control: two free blocks of one bin, the head too small: two steps.
        int64_t a = f_alloc(0, 2040), s1 = f_alloc(0, 8), b = f_alloc(0, 2000), s2 = f_alloc(0, 8);
        f_free(a, 0); f_free(b, 0);
        uint64_t n0 = W(ST + 624);
        if (f_alloc(0, 2040) != a || W(ST + 624) != n0 + 2) die("the counter of the scans does not count", (long)W(ST + 624), (long)n0);
        if (s1 == s2) die("pins", s1, s2);
        f_free(a, 0); f_free(s1, 0); f_free(b, 0); f_free(s2, 0);
        exact_list_test();
        grow_lists((int)steps, 496);
        if (W(ST + 616) != 0) die("a request below 1024 bytes walked a list", (long)W(ST + 616), 0);
        grow_lists((int)steps, 8176);
        if (W(ST + 616) != 0) die("a request below 1024 bytes walked a list", (long)W(ST + 616), 0);
        printf("OK steps\n");
        return 0;
    }
    // edge cases (C runtime parity)
    if (f_alloc(0, 0) != 0 || f_alloc(0, -1) != 0 || f_alloc(0, INT64_MIN) != 0) die("alloc nonpos", 0, 0);
    int64_t z = f_realloc(0, 0);
    if (z == 0) die("realloc(0,0) null", 0, 0);
    if (f_realloc(0, -5) != 0) die("realloc(0,-5)", 0, 0);
    if (f_realloc(z, -5) != 0) die("realloc(p,-5)", 0, 0);
    if (f_realloc(z, 0) != 0) die("realloc(p,0)", 0, 0);
    if (f_free(0, 0) != 0 || f_free(12345, 0) != 0) die("free foreign", 0, 0);
    check();
    if (*(uint64_t *)A != 0) die("realloc(p,0) did not free", (long)*(uint64_t *)A, 0);
    bin_search_test();
    bin_bound_test();
    exact_list_test();
    big_top_test();
    trace(steps, mode);
    printf("trace of %ld operations, places %016lx\n", steps, places);
    // grow loops: in-place at top
    int64_t b = f_alloc(0, 8);
    for (int64_t i = 1; i < 30000; i++) {
        int64_t q = f_realloc(b, i * 8 + 8);
        if (q != b) die("grow8 moved", i, 0);
        *(int64_t *)(q + i * 8) = i;
    }
    f_free(b, 0);
    check();
    for (int64_t i = 1; i < 30000; i++) {
        int64_t p = f_alloc(0, i * 8);
        *(int64_t *)(p + i * 8 - 8) = i;
        f_free(p, 0);
    }
    check();
    if (top() != (int64_t)(A + 8) && top() != (int64_t)OB) die("afl_inc cursor", (long)*(uint64_t *)A, 0);
    // interleaved two-buffer growth
    int64_t x = 0, y = 0;
    for (int64_t i = 1; i < 20000; i++) {
        x = f_realloc(x, i * 8);
        *(int64_t *)(x + i * 8 - 8) = i;
        y = f_realloc(y, i * 16);
        *(int64_t *)(y + i * 16 - 8) = -i;
        if (i % 1000 == 0) {
            for (int64_t j = 1; j <= i; j++)
                if (*(int64_t *)(x + j * 8 - 8) != j) die("x lost", i, j);
            for (int64_t j = 1; j <= i; j++)
                if (*(int64_t *)(y + j * 16 - 8) != -j) die("y lost", i, j);
            check();
        }
    }
    printf("interleaved peak cursor=%lu top=%lx\n", (unsigned long)*(uint64_t *)A, (unsigned long)top());
    f_free(x, 0); f_free(y, 0);
    check();
    printf("OK cursor=%lu top=%lx ME=%lx\n", (unsigned long)*(uint64_t *)A, (unsigned long)top(), (unsigned long)W(ST + 512));
    return 0;
}
