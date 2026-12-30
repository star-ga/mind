// Model test of the allocator runtime (alloc_rt.s): BLOB ARENA MODE SEED STEPS [FLAGS]
// FLAGS: c = capped (default layout: OB = A, no overflow region, a full arena exits 70), r = the blob
// is the return-0 form and its user entries are called too, l = the whole heap is walked now and then only,
// k = the blob has the entry that keeps the first k bytes, and half of the requests go there.
// n = the form without realloc: nothing calls it.
// MODE: 0, 1, 6 random alloc / free / realloc with sizes of many kinds, 2 lists that grow in turn,
// 3 a stack, 4 a queue, 5 the growth gate (a blob assembled with STEPS=1), 7 what a realloc in place leaves behind the
// request, 9 the edges of each size.
// The model owns each word of each live block, knows which block the text of alloc_rt.s promises for a
// request, and checks every register, every zero and every byte of the contents.
#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <time.h>
#include <fcntl.h>
typedef uint64_t u; typedef int64_t i;
static u A, AB, ST, OB; static int cap, ret0, light, nore; static long step;
static u fa, ff, fr, ua, ur, fk, stood; static uint32_t *ownP, *ownO;
#define W(a) (*(volatile u *)(u)(a))
// words of the state page, as alloc_rt.s has them: the mapped end of the overflow region, the request, the way back of oom
enum { OPEN = 528, OEND = 80, REQ = 88, UNW = 96 };
#define FM 0xffffffffu
static void die(const char *m, u a, u b) { printf("RED step %ld: %s %lx %lx\n", step, m, a, b); fflush(stdout); _exit(3); }
static uint32_t *own(u a) { return a < ST ? ownP + (a - A) / 8 : ownO + (a - OB) / 8; }
static i rc(u fn, u d0, u s0) {
    u ax, c = 0x1234567811, d = 0x8765432122, S = s0, D = d0;
    register u r8 asm("r8") = 0x333333333, r9 asm("r9") = 0x444444444, r10 asm("r10") = 0x555555555, r11 asm("r11") = 0x666666666;
    asm volatile("call *%%rbx" : "=a"(ax), "+c"(c), "+d"(d), "+S"(S), "+D"(D), "+r"(r8), "+r"(r9), "+r"(r10), "+r"(r11) : "b"(fn) : "memory", "cc");
    if (c != 0x1234567811 || d != 0x8765432122 || S != s0 || D != d0 || r8 != 0x333333333 || r9 != 0x444444444 || r10 != 0x555555555 || r11 != 0x666666666) die("register lost", d0, s0);
    return (i)ax;
}
static u top(void) { return A + 8 + W(A); }
static int hb(u s) { return 63 - __builtin_clzll(s); }
static int li(u s) { return s < 1024 ? 80 + (int)(s / 8) : 8 * hb(s) + 120 + (int)(s >> (hb(s) - 3)); }
static int L0(void) { return 80; } static int LE(void) { return 512; }
static u hd(int k) { return W(ST + 8 * (u)k); }
static u rnd8(u n) { u r = (n + 7) & ~7ULL; return r < 24 ? 24 : r; }
// the size that a request r is served with: from 1024 on the next multiple of 1/8 of its power of two
static u up(u r) { if (r <= 1024) return r; u g = 1ULL << (hb(r - 1) - 3); return (r + g - 1) / g * g; }
static long nl; 
static void walk(u lo, u end, int t, long *fre, long *use) {
    u h = lo; int pf = 0;
    while (h < end) {
        u x = W(h), s = x & ~7ULL;
        if (!t && end - h - 8 < 24 && !(x & 1)) { if (end - h - 8 != s) die("dummy tail", h, x); if (!!(x & 2) != pf) die("dummy P", h, x); return; }
        if (x & 4) die("bit 2 of a header", h, x);
        if (!!(x & 2) != pf) die("P bit", h, x);
        if (s < 24 || h + 8 + s > end) die("size", h, x);
        if (x & 1) { if (pf) die("two free neighbours", h, x); if (W(h + s) != s) die("footer", h, W(h + s)); if (*own(h + 8)) die("free block owned", h, *own(h + 8)); *own(h + 8) = FM; ++*fre; if (t && h + 8 + s == end) die("free under the cursor", h, x); }
        else { uint32_t o = *own(h + 8); if (!o || o == FM) die("block in use that no one owns (lost)", h, x); ++*use; }
        pf = x & 1; h += 8 + s;
    }
    if (h != end) die("walk end", h, end);
}
static void chk(void) {
    long f = 0, us = 0, l = 0; u t = top(), e = W(ST + OPEN) + 4104;
    if (e != 4104 && e != AB && (e > AB || e % 0x200000)) die("the open end stands at no step", e, AB);
    if (t <= ST && W(A) && W(A) + 4104 > e) die("the cursor passed the open end", W(A), e);
    if (t <= ST) walk(A + 8, t, 1, &f, &us); else { walk(A + 8, ST, 0, &f, &us); walk(OB, t, 1, &f, &us); }
    if (us != nl) die("count of live blocks", us, nl);
    for (int k = L0(); k < LE(); k++) {
        u d = hd(k), pv = 0; int bit = W(ST + 8 * (u)(k / 64)) >> (k % 64) & 1;
        if (bit != (d != 0)) die("map bit", k, d);
        for (; d; pv = d, d = W(d)) {
            if (W(d + 8) != pv) die("prev", d, pv);
            if (d < A + 16 || (d >= ST && (cap || d < OB + 8 || d >= W(ST + OEND)))) die("list leaves the heap", d, k);
            if (*own(d) != FM) die("listed twice or not free", d, k);
            *own(d) = 0; l++; u s = W(d - 8) & ~7ULL;
            if (li(s) != k) die("in the wrong list", s, k);
        }
    }
    if (l != f) die("free blocks in no list", l, f);
    for (u k = 0; k < 64; k++) if ((W(ST) >> k & 1) != (k > 0 && k < 8 && W(ST + 8 * k))) die("bit of the word over the map", k, W(ST));
    for (int k = 8; k < 83; k++) if (k > (ret0 ? 12 : 11) && (k < 66 || k > 69) && (k < 72 || k > 73 || !ret0) && (k != 79 || !fk) && W(ST + 8 * (u)k)) die("word of the state page", k, W(ST + 8 * (u)k));
}
#define ML 300000
static u P[ML], N[ML], I[ML]; // address, size and number of each live block
static uint32_t *HI; // by the number of a block: the largest size asked for so far. Behind it the program never wrote: zero
static void slack(u p, u id, const char *m) { u hs = W(p - 8) & ~7ULL; for (u z = HI[id]; z < hs; z += z & 7 || z + 8 > hs ? 1 : 8) if (z & 7 ? *(uint8_t *)(p + z) != 0 : W(p + z) != 0) die(m, p, z); }
 static u nid = 1, x_ = 88172645463325252ULL; static u ops[4];
static u R(void) { x_ ^= x_ << 13; x_ ^= x_ >> 7; x_ ^= x_ << 17; return x_ * 2685821657736338717ULL >> 11; }
static u pat(u id, u k) { return (id * 0x9E3779B97F4A7C15ULL) ^ (k * 0xC2B2AE3D27D4EB4FULL) ^ 0x5bd1e995; }
static u places = 14695981039346656037ULL; // each address given out, folded: equal in each run
static void fil(u p, u n, u id, u from) { for (u k = from / 8; k < n / 8; k++) W(p + 8 * k) = pat(id, k); for (u k = n & ~7ULL; k < n; k++) *(uint8_t *)(p + k) = (uint8_t)(pat(id, k / 8) >> (k % 8 * 8)); }
static void ver(u p, u n, u id, const char *m) { for (u k = 0; k < n / 8; k++) if (W(p + 8 * k) != pat(id, k)) die(m, p, 8 * k); for (u k = n & ~7ULL; k < n; k++) if (*(uint8_t *)(p + k) != (uint8_t)(pat(id, k / 8) >> (k % 8 * 8))) die(m, p, k); }
static void take(u p, u n, u id) { u r = rnd8(n); places = (places ^ p) * 1099511628211ULL; if (p & 7) die("alignment", p, n); if (p < A + 16) die("below the arena", p, n);
    if (p < ST ? p + r > ST : (cap || p < OB + 8 || p + r > W(ST + OEND))) die("out of the arena", p, n);
    uint32_t *o = own(p - 8); for (u k = 0; k <= r / 8; k++) { if (o[k]) die("TWO LIVE BLOCKS MEET", p, I[0] * 0 + o[k]); o[k] = (uint32_t)id; } }
static void drop(u p, u n, u id) { u r = rnd8(n); uint32_t *o = own(p - 8); for (u k = 0; k <= r / 8; k++) { if (o[k] != (uint32_t)id) die("model", p, k); o[k] = 0; } }
// where the text says the block comes from: the first list from its own on; first fit inside a list with many sizes
static u want(u r) { u h = up(r); for (int k = li(h); k < LE(); k++) if (hd(k)) return hd(k); u t = top();
    if (t > ST || t + 8 + h <= ST || t + 8 + r <= ST) return 0; for (u d = hd(li(r)); d; d = W(d)) if ((W(d - 8) & ~7ULL) >= r) return d; return 0; }
static u snap[1 << 18], snl; static int small;
// the bytes of the primary region that have rights: whole steps of 2 MiB at least, 4 KiB further than the cursor may go
static u opened(void) { u e = W(ST + OPEN); return e ? e + 4104 : 4096; }
static void sn(void) { if (small) { snl = opened() < AB - 4096 ? opened() : AB - 4096; memcpy(snap, (void *)A, snl); memcpy(snap + (ST - A) / 8, (void *)ST, 4096); } }
static void same(const char *m) { if (small) for (u k = 0; k < AB / 8; k++) if ((A + 8 * k >= ST || 8 * k < snl) && snap[k] != W(A + 8 * k) && A + 8 * k != ST + UNW && A + 8 * k != ST + REQ) die(m, A + 8 * k, W(A + 8 * k)); }
static u al(u n, int user) {
    u r = rnd8(n), w = want(r), t = top(); if (user) sn();
    // k: a part of the block, all of it, nothing, and numbers that are no part of it (the whole block is cleared then)
    u kv = 0, z0 = 0; int kp = fk && !user && R() % 2; if (kp) { u q = R() % 8; kv = q < 3 ? n : q < 6 ? R() % (n + 1) : q == 6 ? 0 : R() % 2 ? n + 1 + R() % 9 : ~0ULL - R() % 99; z0 = kv <= n ? kv & ~7ULL : 0; }
    u p = (u)rc(kp ? fk : user ? ua : fa, kv, n); ops[0]++;
    if (!p) { if (!user) die("alloc gave 0", n, 0); if (w) die("0 with a free block that fits", n, w); if (t + 8 + r <= ST) die("0 with room at the cursor", n, t); same("0 but the heap changed"); ops[3]++; return 0; }
    if (w) { if (p != w) die("not the block of the first list", p, w); if (t <= ST && top() != t) die("cursor moved", t, top()); }
    else if (p != t + 8 && p != OB + 8) die("not at the cursor", p, t + 8);
    u hs = W(p - 8) & ~7ULL; if (hs < r) die("size of the block", hs, r); if (!w && hs != up(r) && !(t <= ST && t + 8 + up(r) > ST && hs == r)) die("size at the cursor", hs, up(r)); if (w && hs >= up(r) + 32) die("rest not split off", hs, up(r));
    for (u k = 0; k < z0; k += 8) stood += W(p + k) != 0;
    for (u k = z0; k < hs; k += 8) if (W(p + k)) die("alloc not zero", p, k);
    if (nid >> 26) die("more blocks than HI has room for", nid, 0); HI[nid] = n; P[nl] = p; N[nl] = n; I[nl] = nid++; take(p, n, I[nl]); fil(p, n, I[nl], 0); nl++; return p;
}
static void fre(long k) { ver(P[k], N[k], I[k], "DAMAGED before free"); drop(P[k], N[k], I[k]); if (rc(ff, P[k], 0x77)) die("free ret", 0, 0); ops[1]++; }
static void del(long k) { fre(k); nl--; P[k] = P[nl]; N[k] = N[nl]; I[k] = I[nl]; }
static int re(long k, u n, int user) {
    u p = P[k], r = rnd8(n), s = W(p - 8) & ~7ULL, t = top(), nx = p + s, inpl;
    ver(p, N[k], I[k], "DAMAGED before realloc");
    if (r <= s) inpl = 1; else if (nx == t) inpl = p < ST ? p + r <= ST : 1; else inpl = !(p < ST && nx >= ST) && (W(nx) & 1) && s + 8 + (W(nx) & ~7ULL) >= r;
    u w = want(r), ws = w ? W(w - 8) & ~7ULL : 0; if (user) sn(); 
    u q = (u)rc(user ? ur : fr, p, n); ops[2]++;
    if (!q) { if (!user) die("realloc gave 0", n, 0); if (inpl || w) die("realloc gave 0 with a block that fits", n, w); same("realloc 0 but the heap changed"); ver(p, N[k], I[k], "DAMAGED after a failed realloc"); ops[3]++; return 0; }
    if ((q == p) != inpl) die("in place or not", q, p);
    if (!inpl && (w ? q != w : q != t + 8 && q != OB + 8)) die("realloc: not the block of the first list", q, w);
    u hs = W(q - 8) & ~7ULL; if (hs < r || hs >= up(r) + 32) die("realloc: size of the block", hs, r);
    if (!inpl && ws >= up(r) && hs < up(r)) die("realloc: the block is cut below the bound of its list", hs, up(r));
    drop(p, N[k], I[k]); u keep = n < N[k] ? n : N[k]; ver(q, keep, I[k], "DAMAGED by realloc"); take(q, n, I[k]);
    if (n > HI[I[k]]) for (u z = HI[I[k]]; z < n; z++) if (*(uint8_t *)(q + z)) die("realloc not zero", q, z);
    if (HI[I[k]] < n) HI[I[k]] = n; if (HI[I[k]] > hs) HI[I[k]] = hs; slack(q, I[k], "realloc: the rest behind the request is not zero");
    P[k] = q; N[k] = n; fil(q, n, I[k], 0); return 1;
}
static u sz(int m) {
    static const u e[] = {1,7,8,9,16,17,24,25,32,33,496,497,503,504,505,511,512,513,519,520,521,528,1000,1008,1009,1015,1016,1017,1018,1019,1020,1021,1022,1023,1024,1025,1026,1027,1028,1029,1030,1031,1032,1033,1040,1048,1056,2040,2047,2048,2049,4088,4096};
    u r = R() % 100; if (m == 1) return r < 60 ? e[R() % (sizeof e / 8)] : R() % 1300 + 1;
    if (m == 6) return r < 90 ? 8 * (R() % 8 + 120) + R() % 8 : R() % 3000 + 1;
    return r < 45 ? R() % 128 + 1 : r < 80 ? R() % 1100 + 1 : r < 97 ? R() % 9000 + 1 : R() % 200000 + 1;
}
static void setup(const char *bin) {
    // as start_rt.s leaves the heap: no rights but for its first page and the state page; `open` has to give the rest
    if (mmap((void *)A, AB, 0, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE | MAP_FIXED_NOREPLACE, -1, 0) != (void *)A) die("map", A, AB);
    if (mprotect((void *)A, 4096, 3) || mprotect((void *)ST, 4096, 3)) die("rights", A, AB);
    ownP = mmap(0, AB / 2, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); ownO = mmap(0, 1UL << 32, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0); HI = mmap(0, 4UL << 26, 3, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    uint8_t *c = mmap(0, 16384, 7, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); FILE *f = fopen(bin, "rb"); size_t n = fread(c, 1, 16000, f); fclose(f);
    u v[7] = {0, A, A + 8, ST, OB, A + 16, OB + 8};
    for (size_t k = 0; k + 8 <= n; k++) if (c[k] >= 1 && c[k] <= 6 && !memcmp(c + k + 1, "\x11\x11\x11\x11\x11\x11\x11", 7)) { memcpy(c + k, v + c[k], 8); k += 7; }
    c[n] = 0xc3; u ax = 0; (void)ax; asm volatile("call *%%rbx" : "=a"(ax) : "b"(c) : "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11", "memory", "cc");
    fa = W(ST + 536); ff = W(ST + 544); fr = W(ST + 552); ua = W(ST + 576); ur = W(ST + 584); if (ret0 && !ua) die("no ret0 entries", 0, 0); if (fk) { fk = W(ST + 632); if (!fk) die("no entry that keeps", 0, 0); }
}
static int status(void (*f)(void)) { fflush(stdout); pid_t p = fork(); if (!p) { dup2(open("/dev/null", 1), 2); f(); _exit(0); } int s; waitpid(p, &s, 0); return WIFEXITED(s) ? WEXITSTATUS(s) : 1000 + WTERMSIG(s); }

static u gn; static void one(void) { u p = (u)rc(fa, 0, gn); _exit(p ? 1 : 2); }
// An address that no allocation gave: a free is ignored, a realloc gives a zero block. No memory without rights is read.
static u fp; static void ffree(void) { u t = top(); _exit(rc(ff, fp, 0) || top() != t); }
static void freal(void) { u p = (u)rc(fr, fp, 48), k = 0; while (p && k < 48 && !W(p + k)) k += 8; _exit(k != 48); }
static void foreign(void) {
    u e = A + 8 + W(ST + OPEN), w[] = {e + 8, e + 16, e + 4096, e + 4104, A + 4096, A + 4104, A + AB / 2, A + AB / 2 + 8, ST - 4096, ST - 8, ST, ST + 7, ST + 8, ST + 4088, ST + 4096, ST + 4103};
    for (int k = 0; k < 16; k++) { fp = w[k]; if (fp < top() + 8) continue; int s = status(ffree); // below the cursor stand the live blocks
        if (s) die("free of an address that no allocation gave", fp, s);
        if (!nore && (s = status(freal))) die("realloc of an address that no allocation gave", fp, s); }
}
// The system gives no rights for a step: the line and 70; a user entry gives 0 and changes nothing.
static void deny(void) { struct rlimit l = {0, 0}; if (setrlimit(RLIMIT_DATA, &l)) _exit(9); }
static void step70(void) { deny(); one(); }
static void step0(void) { deny(); sn(); if (rc(ua, 0, gn)) _exit(1); same("a refused step changed the heap"); _exit(0); }
static void grow70(void) { deny(); _exit(rc(fr, fp, gn) ? 1 : 2); }
static void reads(void) { _exit(W(fp) != 0); }
static void closed(void) {
    foreign(); gn = 8; if (status(step70) != 70) die("a refused step must end with 70", 0, status(step70)); if (ret0 && status(step0)) die("ret0: a refused step", 0, status(step0));
    if (AB < 0x1000000) return;
    // four blocks end 4 KiB in front of the first step of 2 MiB: no second step yet, and a read behind the last one is no fault
    u g[4] = {1966080, 114688, 11264, 984}, p = 0; for (int k = 0; k < 4; k++) p = al(g[k], 0);
    if (opened() != 0x200000 || p + 984 != A + 0x1ff000) die("the first step", opened(), p); chk(); foreign();
    fp = A + 0x1ffff8; if (status(reads)) die("a read behind the last block", fp, status(reads));
    gn = 24; if (status(step70) != 70) die("a refused second step must end with 70", 0, status(step70));
    if (!nore) { fp = p; gn = 5000; if (status(grow70) != 70) die("a refused step in a grow must end with 70", 0, status(grow70)); re(3, 5000, 0); if (P[3] != p) die("a grow at the end moved", P[3], p); chk(); }
    while (nl) del(0); chk();
}
// A block of the whole size goes to the overflow region, and the rest of the heap, closed until then, becomes a free block.
static void tail(void) {
    al(24, 0); al(AB, 0); if (P[1] != OB + 8) die("a block of the whole size", P[1], OB); chk();
    // The cursor stands in the overflow region now: an address between the two regions is no block, and no memory is read for it.
    { u w[] = {ST, ST + 8, ST + 4088, ST + 4096, ST + 4104, (ST + OB) / 2 & ~7ULL, OB - 4096, OB - 8, OB}; for (int k = 0; k < 9; k++) { fp = w[k]; int s = status(ffree); if (s) die("free of an address between the regions", fp, s); } }
    al(AB / 4, 0); if (P[2] > ST) die("the tail is no block", P[2], ST); chk(); while (nl) del(nl - 1); chk();
}
static void edge(void) {
    closed();
    static const u zero[] = {0, 1ULL << 63, ~0ULL, ~0ULL - 7, (1ULL << 63) + 1, ~0ULL << 46};
    for (int k = 0; k < 6; k++) { gn = zero[k]; if (status(one) != 2) die("n <= 0 must give 0", gn, status(one)); }
    static const u big[] = {(1ULL << 46) + 1, ~0ULL >> 1, (~0ULL >> 1) - 7, 1ULL << 62, 1ULL << 46, (1ULL << 46) - 8};
    for (int k = 0; k < 6; k++) { gn = big[k]; int s = status(one); if (s != 70) die("a huge request must end with 70", gn, s); if (ret0) { sn(); if (rc(ua, 0, big[k])) die("ret0 huge", big[k], 0); same("ret0 huge changed the heap"); } }
    for (u n = 1; n < 5000; n += n < 1100 ? 1 : 13) { u p = al(n, 0); u s = W(p - 8) & ~7ULL; if (s != up(rnd8(n))) die("header", n, s); if (n % 3 == 0) del(nl - 1); chk(); }
    while (nl) { del(R() % nl); chk(); } if (W(A) && top() <= ST) die("not drained", W(A), 0);
    if (nore) goto pairs;
    // realloc cases
    u z = (u)rc(fr, 0, 0); if (!z || (W(z - 8) & ~7ULL) != 24) die("realloc(0,0)", z, 0); if (rc(fr, z, 0) || W(A)) die("realloc(p,0)", 0, 0);
    if (rc(fr, 0, ~0ULL) || rc(fr, 0, 1ULL << 63)) die("realloc(0,neg)", 0, 0);
    for (u a = 1; a < 1100; a += 7) for (u b = 1; b < 1100; b += 61) { al(a, 0); if (R() & 1) al(R() % 100 + 1, 0); re(0, b, 0); chk(); if (nl > 1) del(1); chk(); re(0, a, 0); chk(); del(0); }
    chk();
pairs:
    // a second free of a block that stands alone: ignored
    for (u n = 24; n < 3000; n += 200) { al(n, 0); al(8, 0); u p = P[0]; del(0); sn(); if (rc(ff, p, 0)) die("free ret", p, 0); same("a second free changed the heap"); chk(); del(0); }
    // the pair of neighbours: free sizes around the borders joined, split
    for (u a = 24; a < 1100; a += 8) for (u b = 24; b < 1100; b += 40) { al(a, 0); al(b, 0); al(24, 0); fre(0); fre(1); P[0] = P[2]; N[0] = N[2]; I[0] = I[2]; nl = 1; if ((a + b) % 3 == 0) chk();
        u w = a + b + 8; if (R() & 1) { al(w - (R() % 6) * 8, 0); } else al(w / 2, 0); if (b % 3 == 0) chk(); while (nl) del(nl - 1); }
    chk();
    if (cap) { // full to the last byte
        u room = ST - top() - 8; u p = al(room, 0); if (p + room != ST) die("last byte", p, room); chk(); gn = 1; if (status(one) != 70) die("a full arena must end with 70", 0, status(one)); if (ret0) { if (al(1, 1)) die("full", 0, 0); if (re(0, room + 8, 1)) die("grow in a full arena", 0, 0); }
        del(0); gn = room + 8; if (status(one) != 70) die("8 bytes too many", 0, 0);
        if (!nore) { al(1000, 0); for (u n = 1000; P[0] + rnd8(n) + 4096 < ST; n += 4096 * 5) re(0, n, 0); re(0, ST - P[0], 0); if (P[0] + N[0] != ST) die("grow to the end", P[0], N[0]); chk(); if (ret0 && re(0, N[0] + 1, 1)) die("grow over the end", 0, 0); del(0); chk(); }
        al(504, 0); al(8, 0); al(ST - top() - 8, 0); del(0); chk(); { u q = al(497, 0); if (q != A + 16) die("reuse in a full arena", q, 0); } chk(); while (nl) del(0); chk(); }
    if (!cap) tail();
    printf("edge ok\n");
}
// A block grows into its free neighbour, and `left` bytes of that stay with it behind the request. The next realloc in
// place gives them out: zero, although the neighbour was full of data. The words are read here, without the model.
static void behind(void) {
    for (u b = 24; b <= 1000; b += 8) for (u left = 0; left <= 40 && left <= b; left += 8) {
        u a = (u)rc(fa, 0, 24), v = (u)rc(fa, 0, b), c = (u)rc(fa, 0, 24), all = 24 + 8 + b; for (u k = 0; k < b; k += 8) W(v + k) = 0x5EC2E7;
        rc(ff, v, 0); if ((u)rc(fr, a, all - left) != a) die("not in place", a, all - left);
        u hs = W(a - 8) & ~7ULL; if (hs != (left < 32 ? all : all - left)) die("size of the grown block", hs, all - left);
        if ((u)rc(fr, a, hs) != a) die("not in place", a, hs);
        for (u k = 24; k < hs; k += 8) if (W(a + k)) die("a realloc in place gives bytes that are not zero", k, W(a + k));
        rc(ff, a, 0); rc(ff, c, 0); if (W(A)) die("not drained", W(A), 0); }
    printf("GREEN mode 7: a realloc in place gives zeros\n");
}
struct lst { long k; u es, len, cp; };
// The growth gate. Tables of records grow in turn by push, twice the room each time, and one of four stays,
// as in a program that loads data: joined blocks of odd sizes pile up. A runtime that walks over them looks at
// more blocks for each request the longer the program runs, so twice the pushes take four times the time.
// [ST+600/608] requests below / from 1024 on, [ST+616/624] blocks looked at for them. No request may look at one.
static u cnt(int k) { return W(ST + 600 + 8 * (u)k); }
static u pushes(u es, long n) {
    static u p[64], s[64], l[64]; u q = cnt(0) + cnt(1), w = cnt(2) + cnt(3);
    for (long k = 0; k < 64; k++) p[k] = s[k] = l[k] = 0;
    for (long j = 0; j < n; j++) { int k = R() % 64; l[k] += 16;
        if (l[k] > s[k]) { u z = (u)rc(fa, 0, (s[k] ? 2 * s[k] : 16) * es); if (p[k]) rc(ff, p[k], 0); p[k] = z; s[k] = s[k] ? 2 * s[k] : 16; }
        if (l[k] >= 128 + (u)(k % 4) * 128) { if (R() % 4) rc(ff, p[k], 0); p[k] = s[k] = l[k] = 0; } }
    if (cnt(0) + cnt(1) == q) die("the blob does not count (STEPS=1)", 0, 0);
    printf("records of %lu bytes, %ld pushes: %lu requests looked at %lu blocks\n", es, n, cnt(0) + cnt(1) - q, cnt(2) + cnt(3) - w); return cnt(2) + cnt(3) - w;
}
static void growth(long n) {
    // The counter counts: in a region full to its last byte, 1064 bytes fit no list from their bound (1152) on; the list below is looked at.
    { u x = (u)rc(fa, 0, 504), y = (u)rc(fa, 0, 552), z = (u)rc(fa, 0, 8), f = (u)rc(fa, 0, ST - top() - 8), w0 = cnt(3); rc(ff, x, 0); rc(ff, y, 0);
      if ((u)rc(fa, 0, 1064) != x || cnt(3) != w0 + 1) die("the counter of the blocks looked at does not count", cnt(3), w0); rc(ff, x, 0); rc(ff, f, 0); rc(ff, z, 0); if (W(A)) die("not drained", W(A), 0); }
    // Pairs of buffers of near sizes, freed in the order of the requests, a block that stays behind each: no round takes new memory.
    static const u pair[][2] = {{1144, 1032}, {2040, 1800}, {5120, 5000}, {691200, 660000}, {1016, 1000}};
    for (int j = 0; j < 5; j++) { u a, b, t1 = 0; for (int k = 0; k < 400; k++) { a = (u)rc(fa, 0, pair[j][0]); if (k == 0) rc(fa, 0, 8); b = (u)rc(fa, 0, pair[j][1]); if (k == 0) rc(fa, 0, 8);
            rc(ff, a, 0); rc(ff, b, 0); if (k == 3) t1 = top(); } if (top() != t1) die("a steady pair of buffers takes new memory in each round", pair[j][0], top() - t1); }
    static const u es[] = {8, 24, 32, 40, 48, 56, 72, 100}; u w = 0;
    for (int j = 0; j < 8; j++) { w += pushes(es[j], n); w += pushes(es[j], 2 * n); }
    if (w) die("requests walked over free blocks", w, 0);
    printf("GREEN mode 5: no request looked at a free block\n");
}
int main(int c, char **v) {
    A = getenv("HA") ? strtoull(getenv("HA"), 0, 16) : 0x10000000; AB = strtoull(v[2], 0, 0); int mode = atoi(v[3]); x_ ^= strtoull(v[4], 0, 0) * 0x9E3779B97F4A7C15ULL; long steps = atol(v[5]);
    cap = c > 6 && strchr(v[6], 'c'); ret0 = c > 6 && strchr(v[6], 'r'); light = c > 6 && strchr(v[6], 'l'); nore = c > 6 && strchr(v[6], 'n'); fk = c > 6 && strchr(v[6], 'k'); ST = A + AB - 4096; OB = cap ? A : getenv("HOB") ? strtoull(getenv("HOB"), 0, 16) : 0x200000000ULL; small = AB <= sizeof snap; setup(v[1]); chk();
    if (mode == 9) { edge(); }
    if (mode == 5) { growth(steps); return 0; }
    if (mode == 7) { behind(); return 0; }
    int ev = light ? 499 : 1;
    if (mode == 0 || mode == 1 || mode == 6) { u lim = mode ? 300 : 1500; for (step = 1; step <= steps; step++) { u o = R() % 100; int us = ret0 && ((cap && small) || R() % 2); if (step % 20000 == 0) lim = 20 + R() % 1500;
            if (cap && small) { if (!ret0) { if (nl > 60) o = 60; } }
            if (nl == 0 || (o < 45 && (u)nl < lim)) al(sz(mode), us); else if (o < 75 || nore || (u)nl > lim) del(R() % nl); else { long k = R() % nl; u n = R() % 3 ? N[k] + sz(mode) / (1 + R() % 8) + 1 : R() % N[k] + 1; re(k, n, us); }
            if (step % ev == 0) chk(); } }
    if (mode == 2) { enum { K = 96 }; static struct lst L[K]; for (int k = 0; k < K; k++) { L[k].es = 8 * (1 + k % 8); L[k].k = -1; }
        for (step = 1; step <= steps; step++) { int k = R() % K; struct lst *l = L + k; if (l->k < 0) { l->cp = 1 + R() % 4; l->len = 0; l->k = nl; al(l->cp * l->es, 0); }
            else { l->len += l->cp / 2 + 1 + R() % 40; if (l->len > l->cp) { u nc = l->cp * 2; while (nc < l->len) nc *= 2; 
                    if (nc * l->es > 300000) { long g = l->k; del(g); l->k = -1; for (int j = 0; j < K; j++) if (L[j].k == nl) L[j].k = g; }
                    else if ((k & 1) && !nore) { re(l->k, nc * l->es, 0); l->cp = nc; }
                    else { al(nc * l->es, 0); long g = l->k; fre(g); nl--; P[g] = P[nl]; N[g] = N[nl]; I[g] = I[nl]; l->cp = nc; } } }
            if (step % ev == 0) chk(); } }
    if (mode == 3) for (step = 1; step <= steps; step++) { if (nl == 0 || (nl < 3000 && R() % 100 < 52)) al(sz(R() % 2), 0); else fre(--nl); if (step % ev == 0) chk(); }
    if (mode == 4) { static u q0; for (step = 1; step <= steps; step++) { if (nl < 200 || (nl < 2000 && R() % 100 < 50)) al(sz(1), 0); else { fre(0); nl--; memmove(P, P + 1, 8 * nl); memmove(N, N + 1, 8 * nl); memmove(I, I + 1, 8 * nl); } if (step % ev == 0) chk(); } (void)q0; }
    chk(); for (long k = 0; k < nl; k++) ver(P[k], N[k], I[k], "DAMAGED at the end"); while (nl) del(R() % nl), (nl % 50 == 0 ? chk() : (void)0); chk(); if (top() <= ST ? W(A) != 0 : top() != OB) die("cursor not back", W(A), 0);
    if (fk && steps && !stood) die("no old byte stood in any block: the entry clears all", 0, 0);
    printf("GREEN mode %d seed %s arena %lx flags %s: %ld steps, places %016lx, alloc %lu free %lu realloc %lu zero-answers %lu kept words %lu%s\n", mode, v[4], AB, c > 6 ? v[6] : "-", steps, places, ops[0], ops[1], ops[2], ops[3], stood,  W(ST + OEND) ? ", overflow used" : ""); return 0; }
