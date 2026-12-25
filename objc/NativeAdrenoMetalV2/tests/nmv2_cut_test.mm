// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_CUT_PASSES: a long render pass goes to the GPU in several submissions. The same pass is encoded whole and cut; the driver's command
// streams of both are read as the GPU reads them, and at every draw all registers, constants, descriptors and draw states must be the same. Where two
// addresses differ, what lies there counts. The mock GPU says that every draw took as long as the test wants. Counted pixels are counted along: every
// draw has a number of its own, and the visibility buffer must hold the same at the end.
// Arguments: ROUNDS SEED for the random passes. Under the name backboardd nothing may be cut.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurfaceRef.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "pm4_a740/pm4_a740_cabi.h"

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" id<MTLFunction> nm_v2_host_test_make_reflected_fn(id<MTLDevice> device, const char *name, NSUInteger fnType, const uint64_t slotMask[4], uint32_t maxSlot, BOOL fsUsesDescSet1);
extern "C" void nm_v2_host_test_set_shader(id<MTLFunction> fn, const uint8_t sourceHash[32], uint32_t reflFlags, uint32_t fetches, uint64_t textures);
extern "C" void nm_v2_host_test_set_vertex_reads(id<MTLFunction> fn, uint32_t slots, uint32_t uboSlot, uint32_t uboBytes, uint32_t writes);
extern "C" void nm_v2_host_test_cut_stats(id<MTLDevice> device, uint64_t out[19]);
extern "C" uint64_t nm_v2_host_test_cut_reason(const char *name);
extern "C" uint32_t nm_v2_host_test_texture_hw_sample_count(id<MTLTexture> tex);
extern "C" { extern id<MTLRenderPipelineState> nm_v2_host_test_video_draw[4]; }
extern "C" void nm_v2_test_us_per_draw(float us);
extern "C" void nm_v2_test_forget_batches(void);
extern "C" size_t nm_v2_test_batch(uint32_t at, uint8_t *to, size_t room, uint64_t about[2]);
extern "C" size_t nm_v2_test_batch_memory(uint32_t at, uint64_t va, uint8_t *to, size_t room);
extern "C" const char *nm_pm4_a740_last_error_detail(void);

enum Stat { kMeasured, kLong, kCut, kCuts, kRefused, kCutNs, kCommits, kCommitNs, kUnseen, kSmall, kFirst, kShort, kWhole, kEmpty, kTiled, kDiffers, kOdd, kNoRoom, kUnleased };
static const NSUInteger N = 1024;
static int sFailed, sMode;  // 0 off, 1 cut, 2 measured only
static void check(const std::string &what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str()); sFailed += !ok; }

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLTexture> color, deep, onlyDeep, onlyStencil, small, smallDeep, many, manyDeep, pictures[4];
static id<MTLSamplerState> samplers[2];
static std::vector<id<MTLRenderPipelineState>> pipes;
static id<MTLRenderPipelineState> fetching, samplePipe;
static id<MTLBuffer> counts;
static std::vector<id<MTLDepthStencilState>> tests;
static id<MTLBuffer> vertices, indices, arguments;

// ---- What the GPU reads
struct Words { uint64_t va = 0; std::vector<uint32_t> now; };  // at an address, or in the command itself
struct Shot {
    std::vector<uint32_t> draw;
    std::map<uint32_t, uint32_t> regs;
    std::map<uint64_t, Words> loads;
    uint32_t batch;
};
// The GPU's memory as far as the counting goes, the pixels counted so far, the draws, and the copies and clears of the 2D engine.
struct Counting { std::map<uint64_t, uint32_t> memory; uint64_t pixels = 0, draws = 0, blits = 0, films = 0, marks = 0; std::vector<std::map<uint32_t, uint32_t>> resolves; };
static const uint32_t kFilm[2][2] = {{320, 180}, {352, 176}};  // no pass and no scissor of the test has these sizes
static Counting sGpu;
static const uint64_t kScratch = 0x7100000000ull;
static uint64_t load64(uint64_t va) { return sGpu.memory[va] | (uint64_t)sGpu.memory[va + 4] << 32; }
static void store64(uint64_t va, uint64_t v) { sGpu.memory[va] = (uint32_t)v; sGpu.memory[va + 4] = (uint32_t)(v >> 32); }
// The registers of the resolve engine, which clears compressed targets: RB_RESOLVE_*, in Mesa's description for its own event only.
static bool of_resolves(uint32_t reg) { return (reg >= 0x88d0 && reg <= 0x88e3) || reg == 0x88f0 || reg == 0x88f1; }
static void run(uint32_t batch, const uint32_t *w, size_t count, Shot &now, std::vector<Shot> &out, int depth = 0) {
    for (size_t i = 0; i < count;) {
        const uint32_t type = w[i] >> 28;
        const size_t n = type == 7 ? w[i] & 0x3fff : w[i] & 0x7f;
        if ((type != 7 && type != 4) || i + n >= count + (n == 0)) { printf("FAIL: word %08x at %zu of %zu, depth %d, first %08x %08x\n", w[i], i, count, depth, w[0], w[1]); exit(1); }
        const uint32_t *p = w + i + 1;
        if (type == 4) {
            for (size_t k = 0; k < n; ++k) now.regs[(w[i] >> 8 & 0x3ffff) + (uint32_t)k] = p[k];
        } else {
            const uint32_t op = w[i] >> 16 & 0x7f;
            sGpu.marks += op == 0x3e;  // CP_REG_TO_MEM: the time or the clock of a pass is written down
            const auto follow = [&](uint64_t va, size_t words) {
                std::vector<uint32_t> in(words);
                if (depth < 3 && nm_v2_test_batch_memory(batch, va, (uint8_t *)in.data(), words * 4) == words * 4) run(batch, in.data(), words, now, out, depth + 1);
                else now.loads[1ull << 60 | va] = {va, {(uint32_t)words}};
            };
            if (op == 0x5c || op == 0x5d) for (size_t k = 0; k + 1 < n; k += 2) now.regs[p[k] & 0x3ffff] = p[k + 1];  // CP_CONTEXT_REG_BUNCH
            else if (op == 0x43) for (size_t k = 0; k + 2 < n; k += 3) {  // CP_SET_DRAW_STATE; the host build has no real pipeline state, what lies there only names the shaders
                if (p[k] & 1u << 18) { for (uint64_t g = 0; g < 32; ++g) now.loads.erase(1ull << 60 | g); continue; }
                now.loads[1ull << 60 | p[k] >> 24] = {p[k + 1] | (uint64_t)p[k + 2] << 32, {p[k] & 0xffff}};
            }
            else if (op == 0x3f) follow(p[0] | (uint64_t)p[1] << 32, p[2] & 0xfffff);
            else if (op == 0x32 || op == 0x34 || op == 0x36) {  // CP_LOAD_STATE6_*
                const uint32_t to = p[0] & 0x3fff, kind = p[0] >> 14 & 3, from = p[0] >> 16 & 3, block = p[0] >> 18 & 0xf, units = p[0] >> 22;
                const uint64_t key = (uint64_t)block << 32 | (uint64_t)kind << 28 | to;
                Words x;
                if (from == 0) x.now.assign(p + 3, p + n);
                else { x.va = p[1] | (uint64_t)p[2] << 32; x.now = {units, from}; }
                now.loads[key] = x;
            } else if (op == 0x38 || op == 0x2a || op == 0x22 || op == 0x28 || op == 0x29 || op == 0x3b) {  // the draws
                const uint32_t corner = now.regs[0x8241];
                if (corner == (kFilm[0][0] - 1 | (kFilm[0][1] - 1) << 16) || corner == (kFilm[1][0] - 1 | (kFilm[1][1] - 1) << 16)) {  // the driver's own, which makes the picture of a film
                    ++sGpu.films;
                    sGpu.pixels += 777;  // a query that is open here counts them
                    i += n + 1;
                    continue;
                }
                Shot s = now;
                s.batch = batch;
                s.draw.assign(p, p + n);
                s.draw.push_back(op);
                out.push_back(s);
                sGpu.pixels += 1000003ull * ++sGpu.draws % 100000 * (sGpu.draws % 3 != 0);  // some draws nothing is seen of
            } else if (op == 0x2c) ++sGpu.blits;
            else if (op == 0x46 && (p[0] & 0xff) == 30) {  // CCU_RESOLVE
                sGpu.resolves.emplace_back();
                for (const auto &x : now.regs) if (of_resolves(x.first)) sGpu.resolves.back().insert(x);
            }
            else if (op == 0x3d) for (size_t k = 2; k < n; ++k) sGpu.memory[(p[0] | (uint64_t)p[1] << 32) + 4 * (k - 2)] = p[k];  // CP_MEM_WRITE
            else if (op == 0x46 && n >= 3 && (p[0] & 0x1000)) {  // CP_EVENT_WRITE7 with the sample count: the start, or the end, which adds the difference
                const uint64_t at = p[1] | (uint64_t)p[2] << 32;
                if (p[0] & 0x4000) store64(at + 8, load64(at + 8) + sGpu.pixels - load64(at));
                else store64(at, sGpu.pixels);
            } else if (op == 0x73) {  // CP_MEM_TO_MEM
                uint64_t sum = 0;
                for (size_t k = 3; k + 1 < n; k += 2) sum += load64(p[k] | (uint64_t)p[k + 1] << 32);
                store64(p[1] | (uint64_t)p[2] << 32, sum);
            } else if (op == 0x45 && (p[0] & 7) == 4) {  // CP_COND_WRITE5, not equal
                if ((sGpu.memory[p[1] | (uint64_t)p[2] << 32] & p[4]) != p[3]) sGpu.memory[p[5] | (uint64_t)p[6] << 32] = p[7];
            }
        }
        i += n + 1;
    }
}
static uint32_t batches(void) { uint32_t n = 0; uint64_t about[2]; while (nm_v2_test_batch(n, nullptr, 0, about)) ++n; return n; }
static std::vector<Shot> shots(uint32_t at) {
    uint64_t about[2];
    std::vector<uint8_t> bytes(nm_v2_test_batch(at, nullptr, 0, about));
    nm_v2_test_batch(at, bytes.data(), bytes.size(), about);
    NmPm4EmitConfig config = {};
    config.max_dwords_per_ib = 1000000; config.max_bo_refs_per_ib = 65536; config.max_relocs_per_ib = 1048576; config.max_segments = 128;
    config.chip_id = (uint32_t)about[1];
    NmPm4SegmentedResult pm4 = {};
    const NmPm4OqConfig counting = {kScratch, 65536, 0, {}};
    const int status = (int)nm_pm4_a740_emit_batch_inprocess_with_oq(bytes.data(), bytes.size(), about[0], &config, &counting, &pm4);
    if (status) { printf("FAIL: the command stream: %d %s\n", status, nm_pm4_a740_last_error_detail()); exit(1); }
    std::vector<Shot> out;
    Shot now;
    run(at, pm4.words, pm4.word_count, now, out);
    nm_pm4_a740_result_free(&pm4);
    return out;
}
struct Seen { std::vector<Shot> shots; std::vector<size_t> parts; uint32_t first = 0; std::vector<uint32_t> counted; uint64_t blits = 0, films = 0, marks = 0; std::vector<std::map<uint32_t, uint32_t>> resolves; };
static Seen seen(uint32_t from) {
    Seen s;
    s.first = from;
    sGpu = {};
    const uint64_t base = counts.gpuAddress;
    for (uint64_t k = 0; k < counts.length; k += 4) sGpu.memory[base + k] = 77 + (uint32_t)k;  // what an earlier pass left
    for (uint32_t i = from; i < batches(); ++i) {
        std::vector<Shot> one = shots(i);
        s.parts.push_back(one.size());
        for (Shot &x : one) s.shots.push_back(std::move(x));
    }
    for (uint64_t k = 0; k < counts.length; k += 4) s.counted.push_back(sGpu.memory[base + k]);
    s.blits = sGpu.blits;
    s.resolves = sGpu.resolves;
    s.films = sGpu.films;
    s.marks = sGpu.marks;
    return s;
}
struct Pair { uint32_t i, j; };  // the two batches
static bool alike(const Pair &p, uint64_t x, uint64_t y, int depth);
static bool words(const Pair &p, const uint32_t *x, const uint32_t *y, size_t n, int depth) {
    for (size_t k = 0; k < n; ++k) {
        if (x[k] == y[k]) continue;
        if (k + 1 < n && alike(p, x[k] | (uint64_t)x[k + 1] << 32, y[k] | (uint64_t)y[k + 1] << 32, depth)) { ++k; continue; }
        return false;
    }
    return true;
}
// Two addresses are alike if 64 bytes there are; the lowest bits may be flags, the highest a size.
static bool alike(const Pair &p, uint64_t x, uint64_t y, int depth) {
    if (x == y) return true;
    if (x >> 48 != y >> 48 || depth < 0 || (x & 63) != (y & 63)) return false;
    uint32_t a[16], b[16];
    for (uint64_t low : {0x3full, 0ull}) {
        const uint64_t mask = 0xffffffffffffull & ~low;
        if (low && !(x & 3)) continue;
        if (nm_v2_test_batch_memory(p.i, x & mask, (uint8_t *)a, 64) == 64 && nm_v2_test_batch_memory(p.j, y & mask, (uint8_t *)b, 64) == 64) return words(p, a, b, 16, depth - 1);
    }
    return false;
}
// Registers that a draw does not read: those of the 2D engine and of the resolve engine, which clear the targets (compare() looks at the latter), the one that only says what to load again (SP_UPDATE_CNTL),
// the restart index without indices, how pixels are counted (RB_SAMPLE_COUNTER_CNTL, set where counting starts), with an indirect draw the two offsets that the command itself writes, and vertex buffers and formats if the pipeline has no
// vertex attributes.
static bool ignored(uint32_t reg, const Shot &s, bool attributes) {
    if (reg >= 0xa010 && reg < 0xa0f0) return !attributes;
    const uint32_t op = s.draw.back(), source = s.draw[0] >> 6 & 3;
    if (of_resolves(reg) || reg >> 4 == 0x850 || (reg >= 0x8c00 && reg < 0x8c30) || reg == 0xa9bf || reg == 0xb2d2 || reg == 0xab1f || reg == 0x8891) return true;
    if (reg == 0x9b15) return source == 2;  // DI_SRC_SEL_AUTO_INDEX
    return (reg == 0xa00e || reg == 0xa00f) && op == 0x2a;
}
static std::string differ(const Shot &x, const Shot &y, bool attributes) {
    const Pair p{x.batch, y.batch};
    char row[200];
    if (x.draw.size() != y.draw.size() || !words(p, x.draw.data(), y.draw.data(), x.draw.size(), 1)) return "the draw";
    for (auto r = x.regs.begin(); r != x.regs.end(); ++r) {
        if (ignored(r->first, x, attributes)) continue;
        const auto o = y.regs.find(r->first);
        if (o == y.regs.end()) { snprintf(row, sizeof row, "register %04x is not set (%08x)", r->first, r->second); return row; }
        if (o->second == r->second) continue;
        const auto h = x.regs.find(r->first + 1), k = y.regs.find(r->first + 1);
        if (h != x.regs.end() && k != y.regs.end() && alike(p, r->second | (uint64_t)h->second << 32, o->second | (uint64_t)k->second << 32, 2)) continue;
        snprintf(row, sizeof row, "register %04x: %08x %08x", r->first, r->second, o->second);
        return row;
    }
    for (const auto &r : y.regs) if (!ignored(r.first, x, attributes) && !x.regs.count(r.first)) { snprintf(row, sizeof row, "register %04x is only set in the part (%08x)", r.first, r.second); return row; }
    for (const auto &l : x.loads) {
        const auto o = y.loads.find(l.first);
        if (o == y.loads.end()) { snprintf(row, sizeof row, "load %010llx is not there", l.first); return row; }
        const Words &u = l.second, &v = o->second;
        if (u.now.size() != v.now.size() || !words(p, u.now.data(), v.now.data(), u.now.size(), 1) || !alike(p, u.va, v.va, 2)) { snprintf(row, sizeof row, "load %010llx: %llx %llx", l.first, u.va, v.va); return row; }
    }
    return "";
}

// ---- Passes
typedef id<MTLRenderCommandEncoder> Enc;
static MTLRenderPassDescriptor *targets(id<MTLTexture> c, id<MTLTexture> d) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = c;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    rp.depthAttachment.texture = rp.stencilAttachment.texture = d;
    rp.depthAttachment.loadAction = rp.stencilAttachment.loadAction = MTLLoadActionClear;
    rp.depthAttachment.storeAction = rp.stencilAttachment.storeAction = MTLStoreActionDontCare;
    return rp;
}
static void plainDraws(Enc e, int n) {
    [e setRenderPipelineState:pipes[0]];
    [e setVertexBuffer:vertices offset:0 atIndex:1];
    float m[16] = {1};
    for (int i = 0; i < n; ++i) {
        m[3] = i;
        [e setVertexBytes:m length:sizeof m atIndex:0];
        [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    }
}
static id<MTLCommandBuffer> pass(const std::function<void(Enc)> &body, MTLRenderPassDescriptor *rp = nil, int times = 1) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    for (int i = 0; i < times; ++i) {
        Enc e = [cb renderCommandEncoderWithDescriptor:rp ?: targets(color, deep)];
        body(e);
        [e endEncoding];
    }
    [cb commit];
    [cb waitUntilCompleted];
    return cb;
}
static std::vector<uint64_t> stats(void) {
    std::vector<uint64_t> s(19);
    nm_v2_host_test_cut_stats(dev, s.data());
    if (s[kUnleased]) { printf("FAIL: a part did not keep alive what its commands use\n"); exit(1); }
    return s;
}
// The driver goes by the longer one of the last two passes of a kind: this makes it take the next one for a short one.
static void calm(MTLRenderPassDescriptor *(^rp)(void) = nil) {
    nm_v2_test_us_per_draw(0.01f);
    for (int i = 0; i < 2; ++i) pass([](Enc e) { plainDraws(e, 2); }, rp ? rp() : nil, 2);
}
// The same twice: whole, because nothing long was seen yet, and after that as the driver likes. `us` for a draw.
static void twice(float us, const std::function<void(void)> &body, Seen &whole, Seen &after, MTLRenderPassDescriptor *(^rp)(void) = nil) {
    calm(rp);
    nm_v2_test_us_per_draw(us);
    nm_v2_test_forget_batches();
    body();
    whole = seen(0);
    nm_v2_test_us_per_draw(0.01f);
    (void)stats();
    const uint32_t from = batches();
    body();
    after = seen(from);
}
static std::vector<bool> sAttributes;  // of the draws of the last random pass
static std::vector<uint32_t> sTextures; // which textures the pipeline of each draw reads
// The descriptors of the textures. Of a film only the picture's address may be another one.
static std::string differTextures(const Shot &x, const Shot &y, uint32_t slots) {
    const auto set = [](const Shot &s) { return (s.regs.at(0xab0a) | (uint64_t)s.regs.at(0xab0b) << 32) & 0xffffffffffc0ull; };
    for (uint32_t k = 0; slots >> k; ++k) {
        if (!(slots >> k & 1)) continue;
        uint32_t a[16], b[16];
        char row[120];
        if (nm_v2_test_batch_memory(x.batch, set(x) + 64 * (32 + k), (uint8_t *)a, 64) != 64 || nm_v2_test_batch_memory(y.batch, set(y) + 64 * (32 + k), (uint8_t *)b, 64) != 64) { snprintf(row, sizeof row, "texture %u: no descriptor", k); return row; }
        const uint32_t w = a[2] & 0x7fff, h = a[2] >> 15 & 0x7fff;
        const bool film = (w == kFilm[0][0] && h == kFilm[0][1]) || (w == kFilm[1][0] && h == kFilm[1][1]);
        for (int i = 0; i < 16; ++i) if ((a[i] ^ b[i]) & ~(film ? i == 0 ? ~0u : i == 1 || i == 5 ? 0x1ffffu : i == 4 ? ~63u : 0u : 0u)) { snprintf(row, sizeof row, "texture %u, %ux%u, word %d: %08x %08x", k, w, h, i, a[i], b[i]); return row; }
    }
    return "";
}
static std::string compare(const Seen &a, const Seen &b) {
    if (a.shots.size() != b.shots.size()) return std::to_string(a.shots.size()) + " and " + std::to_string(b.shots.size()) + " draws";
    for (size_t i = 0; i < a.shots.size(); ++i) {
        std::string d = differ(a.shots[i], b.shots[i], i < sAttributes.size() && sAttributes[i]);
        if (d.empty() && i < sTextures.size()) d = differTextures(a.shots[i], b.shots[i], sTextures[i]);
        if (!d.empty()) return "draw " + std::to_string(i) + " (part " + std::to_string(b.shots[i].batch - b.first) + "): " + d;
    }
    if (a.blits != b.blits && !b.films) return std::to_string(a.blits) + " and " + std::to_string(b.blits) + " clears and copies";
    if (a.resolves.size() != b.resolves.size()) return std::to_string(a.resolves.size()) + " and " + std::to_string(b.resolves.size()) + " clears by the resolve engine";
    for (size_t k = 0; k < a.resolves.size(); ++k) if (a.resolves[k] != b.resolves[k]) return "clear " + std::to_string(k) + " by the resolve engine";
    for (size_t k = 0; k < a.counted.size(); ++k) if (a.counted[k] != b.counted[k]) return "counted at " + std::to_string(4 * k) + ": " + std::to_string(a.counted[k]) + " and " + std::to_string(b.counted[k]);
    return "";
}
static std::string sizes(const Seen &s) { std::string t; for (size_t n : s.parts) t += (t.empty() ? "" : " ") + std::to_string(n); return t; }

// Targets as an app may have them: depth and stencil in one texture, in two, and several samples that are resolved at the end.
enum Kind { kPlain, kTwoPlanes, kResolved };
static MTLRenderPassDescriptor *kindOf(Kind k, bool counted, bool adds) {
    MTLRenderPassDescriptor *rp = k == kResolved ? targets(many, manyDeep) : targets(color, deep);
    if (k == kTwoPlanes) { rp.depthAttachment.texture = onlyDeep; rp.stencilAttachment.texture = onlyStencil; }
    if (k == kResolved) { rp.colorAttachments[0].resolveTexture = color; rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve; }
    if (counted) { rp.visibilityResultBuffer = counts; if (adds) [(id)rp setValue:@1 forKey:@"visibilityResultType"]; }
    return rp;
}
static id<MTLTexture> films[2], plain[2];  // video, and pictures as the driver makes them of it
static uint32_t sBound;                     // which were bound
static void randomDraws(Enc e, int n, std::minstd_rand r, bool fetch = false, bool counted = false, id<MTLTexture> __strong *shown = nullptr) {
    std::vector<uint8_t> bytes(64);
    const auto put = [&](int stage) { for (auto &b : bytes) b = (uint8_t)r(); stage ? [e setFragmentBytes:bytes.data() length:64 atIndex:0] : [e setVertexBytes:bytes.data() length:64 atIndex:0]; };
    [e setRenderPipelineState:pipes[0]];
    [e setVertexBuffer:vertices offset:0 atIndex:1];
    [e setVertexBuffer:vertices offset:256 atIndex:2];
    put(0); put(1);
    for (int i = 0; i < 4; ++i) [e setFragmentTexture:pictures[i] atIndex:i];
    [e setFragmentSamplerState:samplers[0] atIndex:0];
    sAttributes.clear();
    sTextures.clear();
    size_t pipe = 0;
    for (int i = 0; i < n; ++i) {
        const int run = r() % 6 == 0 ? 1 + (int)(r() % 9) : 1;  // draws with nothing between them are put together
        for (int k = (int)(r() % 4); k > 0; --k) switch (r() % 17) {
            case 0: pipe = r() % pipes.size(); [e setRenderPipelineState:pipes[pipe]]; break;
            case 1: [e setDepthStencilState:tests[r() % tests.size()]]; break;
            case 2: [e setStencilFrontReferenceValue:r() % 256 backReferenceValue:r() % 256]; break;
            case 3: [e setViewport:(MTLViewport){(double)(r() % 100), (double)(r() % 100), 100.0 + r() % 800, 100.0 + r() % 800, 0, r() % 2 ? 1.0 : 0.5}]; break;
            case 4: [e setScissorRect:(MTLScissorRect){r() % 100, r() % 100, 100 + r() % 800, 100 + r() % 800}]; break;
            case 5: [e setCullMode:(MTLCullMode)(r() % 3)]; break;
            case 6: [e setFrontFacingWinding:(MTLWinding)(r() % 2)]; break;
            case 7: [e setDepthBias:r() % 5 slopeScale:r() % 3 clamp:0]; break;
            case 8: [e setBlendColorRed:(r() % 9) / 8.f green:0.5f blue:0 alpha:1]; break;
            case 9: [e setDepthClipMode:(MTLDepthClipMode)(r() % 2)]; break;
            case 10: [e setVertexBuffer:vertices offset:16 * (r() % 64) atIndex:1]; break;
            case 11: put(0); break;
            case 12: put(1); break;
            case 13: [e setFragmentTexture:pictures[r() % 4] atIndex:r() % 4]; break;
            case 14: [e setFragmentSamplerState:samplers[r() % 2] atIndex:0]; break;
            case 16: [e setVertexBufferOffset:16 * (r() % 64) atIndex:2]; break;
            case 15: [e setTriangleFillMode:(MTLTriangleFillMode)(r() % 2)]; break;
        }
        if (counted && r() % 6 == 0) {
            const uint32_t how = r() % 4;
            [e setVisibilityResultMode:how == 1 ? MTLVisibilityResultModeBoolean : how == 2 ? MTLVisibilityResultModeCounting : MTLVisibilityResultModeDisabled offset:how == 1 || how == 2 ? 16 * (r() % 6) + 8 * (how - 1) : 0];  // a place is for one of them
        }
        if (shown && r() % 12 == 0) { const uint32_t which = r() % 2; sBound |= 1u << which; [e setFragmentTexture:shown[which] atIndex:r() % 4]; }
        if (fetch && r() % 40 == 0) { pipe = 0; [e setRenderPipelineState:fetching]; }
        const uint32_t way = r() % 8;
        for (int k = 0; k < run; ++k) {
            sAttributes.push_back(pipe >= 4);
            sTextures.push_back((const uint32_t[]){0, 0, 3, 15, 0, 5}[pipe]);
            if (way < 4) [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:3 + 3 * (r() % 3) indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:12 * (r() % 50) instanceCount:1 + r() % 2 baseVertex:r() % 3 baseInstance:0];
            else if (way < 6) [e drawPrimitives:r() % 2 ? MTLPrimitiveTypeTriangle : MTLPrimitiveTypeTriangleStrip vertexStart:r() % 9 vertexCount:3 + r() % 6 instanceCount:1 baseInstance:r() % 2];
            else if (way == 6) [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:0 indirectBuffer:arguments indirectBufferOffset:0];
            else [e drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:arguments indirectBufferOffset:32];
        }
    }
}
static void randomPasses(int rounds, unsigned seed) {
    printf("== random passes\n");
    std::minstd_rand r(seed);
    size_t drawn = 0, parts = 0, bad = 0, uneven = 0, engine = 0, cutOf[3][2] = {};
    const bool several = nm_v2_host_test_texture_hw_sample_count(many) > 1, sums = [MTLRenderPassDescriptor instancesRespondToSelector:NSSelectorFromString(@"setVisibilityResultType:")];
    for (int round = 0; round < rounds; ++round) @autoreleasepool {
        const std::minstd_rand own(1 + r() % 1000000);
        const int n = 30 + (int)(r() % 120);
        const float us = 50.f + r() % 200;
        const bool fetch = r() % 5 == 0;
        Seen whole, after;
        const Kind kind = (Kind)(r() % 3);
        const bool counted = r() % 2, adds = sums && r() % 3 == 0;
        MTLRenderPassDescriptor *(^rp)(void) = ^{ return kindOf(kind, counted, adds); };
        twice(us, [&] { pass([&](Enc e) { randomDraws(e, n, own, fetch, counted); }, rp()); }, whole, after, rp);
        cutOf[kind][counted] += after.parts.size() > 1;
        const std::string d = compare(whole, after);
        drawn += whole.shots.size(); parts += after.parts.size(); engine += whole.resolves.size();
        if (whole.parts.size() != 1 || !d.empty()) { if (++bad <= 3) printf("  round %d (targets %d, counted %d%s): %s; %s\n", round, kind, counted, adds ? " and added" : "", d.c_str(), sizes(after).c_str()); }
        const float all = whole.shots.size() * us;
        const size_t want = sMode != 1 || all <= 6000 ? 1 : std::min<size_t>(8, std::max<size_t>(2, (size_t)ceilf(all / 4950)));
        if (!fetch && !counted && !(several && kind == kResolved) && after.parts.size() != want) { if (++uneven <= 3) printf("  round %d: %zu draws of %.0f us, %zu parts wanted: %s\n", round, whole.shots.size(), us, want, sizes(after).c_str()); }
    }
    printf("  %zu draws, %zu parts\n", drawn, parts);
    check(std::to_string(rounds) + " random passes: the same state at every draw", !bad);
    check("as many parts as the time asks for", !uneven);
    const char *fast = getenv("NATIVE_METAL_A810_FAST_CLEAR");
    printf("  %zu clears by the resolve engine\n", engine);
    check("compressed targets are cleared by the resolve engine unless switched off", !strcmp(fast ?: "1", "0") == !engine);
    printf("  cut: one texture %zu, counted %zu; two planes %zu, counted %zu; resolved %zu, counted %zu\n", cutOf[0][0], cutOf[0][1], cutOf[1][0], cutOf[1][1], cutOf[2][0], cutOf[2][1]);
    bool every = true;
    for (int k = 0; k < (several ? 2 : 3); ++k) for (size_t c : cutOf[k]) every = every && c;
    check("passes of every kind are cut", sMode != 1 || every);
    check(sMode == 1 ? "enough is cut to prove something" : "nothing is cut", sMode == 1 ? parts > 2u * (unsigned)rounds : parts == (unsigned)rounds);
}
// Video that is bound in the middle of a pass: the driver draws its picture first, in a pass of its own before this one. The program's pass must not
// notice: at every draw it has the state that it has with a plain picture, whole and cut, and counts the same pixels.
static void filmPasses(int rounds, unsigned seed) {
    printf("== video in the middle of a pass\n");
    std::minstd_rand r(seed);
    size_t bad = 0, parts = 0, made = 0, wrong = 0, elsewhere = 0, seenPasses = 0, marks = 0, marked = 0;
    for (int round = 0; round < rounds; ++round) @autoreleasepool {
        const std::minstd_rand own(1 + r() % 1000000);
        const int n = 60 + (int)(r() % 60);
        const Kind kind = (Kind)(r() % 2);
        const bool counted = r() % 2;
        MTLRenderPassDescriptor *(^rp)(void) = ^{ return kindOf(kind, counted, false); };
        const auto body = [&](id<MTLTexture> __strong *shown) { sBound = 0; pass([&](Enc e) { randomDraws(e, n, own, false, counted, shown); }, rp()); };
        Seen with[4];
        uint64_t begun[4];
        for (int k = 0; k < 4; ++k) {   // plain pictures, and again when the pass is known to be long, and so cut; the same with video
            if (k % 2 == 0) calm(rp);
            nm_v2_test_us_per_draw(150);
            if (!k) nm_v2_test_forget_batches();
            const uint32_t from = batches();
            (void)nm_v2_host_test_cut_reason("passes");
            body(k > 1 ? films : plain);
            begun[k] = nm_v2_host_test_cut_reason("passes");
            with[k] = seen(from);
        }
        elsewhere += with[1].parts != with[3].parts;
        for (int k = 0; k < 2; ++k) {
            seenPasses += begun[k] != begun[k + 2] || (sMode && !begun[k]);
            marks += with[k].marks != with[k + 2].marks;
            marked += with[k].marks;
        }
        nm_v2_test_us_per_draw(0.01f);
        (void)stats();
        parts += with[3].parts.size();
        for (int k = 2; k < 4; ++k) {
            made += with[k].films;
            wrong += with[k].films != (uint64_t)__builtin_popcount(sBound) || with[k - 2].films;
            const std::string d = compare(with[0], with[k]);
            if (!d.empty() && ++bad <= 3) printf("  round %d (targets %d, counted %d, %s): %s; %s\n", round, kind, counted, k == 2 ? "whole" : "cut", d.c_str(), sizes(with[k]).c_str());
        }
    }
    printf("  %zu pictures, %zu parts\n", made, parts);
    check("the same state and the same count as with a plain picture", !bad);
    check("one picture for every film", !wrong && made > (size_t)rounds);
    check("they are cut at the same draws", !elsewhere);
    check("the driver's own pass is not in the statistics", !seenPasses);
    printf("  %zu times written down\n", marked);
    check("nobody takes its time", !marks);
    check("these passes are cut as others are", sMode == 1 ? parts > 2u * (unsigned)rounds : parts == (unsigned)rounds);
}
static void cases(void) {
    printf("== which passes, and where\n");
    const bool on = sMode == 1;
    const auto one = [&](const char *what, float us, size_t parts, const std::function<void(void)> &body, MTLRenderPassDescriptor *(^rp)(void) = nil) {
        Seen whole, after;
        twice(us, body, whole, after, rp);
        const std::string d = compare(whole, after);
        const bool ok = whole.parts.size() == 1 && after.parts.size() == (on ? parts : 1) && d.empty();
        if (!ok) printf("  whole %s, then %s; %s\n", sizes(whole).c_str(), sizes(after).c_str(), d.c_str());
        check(what, ok);
        return after;
    };
    const Seen even = one("100 draws of 0.2 ms: five parts", 200, 5, [] { pass([](Enc e) { plainDraws(e, 100); }); });
    check("of the same length", !on || even.parts == std::vector<size_t>(5, 20));
    one("100 draws of 0.05 ms: short, whole", 50, 1, [] { pass([](Enc e) { plainDraws(e, 100); }); });
    one("no more than eight parts", 2000, 8, [] { pass([](Enc e) { plainDraws(e, 100); }); });
    one("a small target: whole", 200, 1, [] { pass([](Enc e) { plainDraws(e, 100); }, targets(small, smallDeep)); }, ^{ return targets(small, smallDeep); });
    one("several samples, if the driver has them: whole", 200, nm_v2_host_test_texture_hw_sample_count(many) > 1 ? 1 : 5, [] { pass([](Enc e) { [e setRenderPipelineState:samplePipe]; for (int i = 0; i < 100; ++i) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:i vertexCount:3]; }, targets(many, manyDeep)); },
        ^{ return targets(many, manyDeep); });
    one("a parallel encoder: whole", 200, 1, [] {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLParallelRenderCommandEncoder> p = [cb parallelRenderCommandEncoderWithDescriptor:targets(color, deep)];
        for (int i = 0; i < 2; ++i) { Enc e = [p renderCommandEncoder]; plainDraws(e, 50); [e endEncoding]; }
        [p endEncoding]; [cb commit]; [cb waitUntilCompleted]; });
    const Seen reads = one("the target is read from draw 50 on: only cut before", 200, 3, [] { pass([](Enc e) { plainDraws(e, 50); [e setRenderPipelineState:fetching]; for (int i = 0; i < 50; ++i) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3]; }); });
    check("the reading draws stay together", !on || (reads.parts.size() == 3 && reads.parts[2] == 60));
    one("depth and stencil in two textures", 200, 5, [] { pass([](Enc e) { plainDraws(e, 100); }, kindOf(kTwoPlanes, false, false)); }, ^{ return kindOf(kTwoPlanes, false, false); });
    one("several samples that are resolved, if the driver has them: whole", 200, nm_v2_host_test_texture_hw_sample_count(many) > 1 ? 1 : 5,
        [] { pass([](Enc e) { [e setRenderPipelineState:samplePipe]; for (int i = 0; i < 100; ++i) [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:i vertexCount:3]; }, kindOf(kResolved, false, false)); }, ^{ return kindOf(kResolved, false, false); });
    const auto query = [](int from, int to, MTLVisibilityResultMode mode) { return [=] { pass([=](Enc e) {
        plainDraws(e, from); [e setVisibilityResultMode:mode offset:16]; plainDraws(e, to - from); [e setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0]; plainDraws(e, 100 - to); }, kindOf(kPlain, true, false)); }; };
    MTLRenderPassDescriptor *(^counted)(void) = ^{ return kindOf(kPlain, true, false); };
    one("a visibility buffer and no query", 200, 5, [] { pass([](Enc e) { plainDraws(e, 100); }, kindOf(kPlain, true, false)); }, counted);
    one("a query from the first to the last draw: whole", 200, 1, query(0, 100, MTLVisibilityResultModeCounting), counted);
    const Seen late = one("a query of draws 10 to 50: the cut waits for its end, and two that waited are one", 200, 4, query(10, 50, MTLVisibilityResultModeCounting), counted);
    check("cut right after the query", !on || late.parts == std::vector<size_t>({50, 10, 20, 20}));
    one("the same, only seen or not", 200, 4, query(10, 50, MTLVisibilityResultModeBoolean), counted);
    one("the same place counted to in every part", 200, 5, [] { pass([](Enc e) { for (int i = 0; i < 10; ++i) {
        [e setVisibilityResultMode:MTLVisibilityResultModeCounting offset:24]; plainDraws(e, 5); [e setVisibilityResultMode:MTLVisibilityResultModeDisabled offset:0]; plainDraws(e, 5); } }, kindOf(kPlain, true, false)); }, counted);
    printf("== what the log line says\n");
    for (const char *n : {"passes", "parallel", "layers", "samples", "twin", "rows", "withquery", "withstencil", "withresolve", "counting", "reads", "nodevice"}) (void)nm_v2_host_test_cut_reason(n);
    calm(counted);
    (void)stats();
    nm_v2_test_us_per_draw(200);
    for (int i = 0; i < 3; ++i) query(0, 100, MTLVisibilityResultModeCounting)();
    pass([](Enc e) { plainDraws(e, 100); }, targets(small, smallDeep));
    { id<MTLCommandBuffer> cb = [queue commandBuffer]; id<MTLParallelRenderCommandEncoder> p = [cb parallelRenderCommandEncoderWithDescriptor:targets(color, deep)];
      Enc e = [p renderCommandEncoder]; plainDraws(e, 5); [e endEncoding]; [p endEncoding]; [cb commit]; [cb waitUntilCompleted]; }
    const auto why = [](const char *n) { return nm_v2_host_test_cut_reason(n); };
    const uint64_t all = why("passes"), queries = why("withquery"), waits = why("counting"), apart = why("parallel");
    const std::vector<uint64_t> told = stats();
    printf("  passes %llu withquery %llu counting %llu parallel %llu, small %llu first %llu short %llu whole %llu\n", all, queries, waits, apart, told[kSmall], told[kFirst], told[kShort], told[kWhole]);
    check("every pass is counted, and why it is whole", sMode == 0 ? all == 0 : queries == 7 && told[kSmall] == 1 && (sMode != 1 || waits >= 1));
    printf("== several passes in one command buffer\n");
    const auto two = [](int a, int b) { return [=] {
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        for (int n : {a, b}) { Enc e = [cb renderCommandEncoderWithDescriptor:targets(color, deep)]; plainDraws(e, n); [e endEncoding]; }
        [cb commit]; [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) check("completed", false); }; };
    const Seen tail = one("a short one and a long one", 100, 3, two(20, 100));
    printf("  %s\n", sizes(tail).c_str());
    const Seen edge = one("two of a part each: cut between them", 100, 2, two(43, 45));
    check("exactly between them", !on || edge.parts == std::vector<size_t>({43, 45}));
    Seen longs = one("two long ones", 100, 4, two(90, 90));
    printf("  %s\n", sizes(longs).c_str());
    printf("== the command buffer\n");
    calm();
    nm_v2_test_us_per_draw(200);
    pass([](Enc e) { plainDraws(e, 100); });
    (void)stats();
    __block int done = 0, scheduled = 0;
    id<MTLSharedEvent> event = [dev newSharedEvent];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    [cb addScheduledHandler:^(id<MTLCommandBuffer>) { ++scheduled; }];
    [cb addCompletedHandler:^(id<MTLCommandBuffer>) { ++done; }];
    nm_v2_test_forget_batches();
    Enc e = [cb renderCommandEncoderWithDescriptor:targets(color, deep)];
    plainDraws(e, 100);
    [e endEncoding];
    [cb encodeSignalEvent:event value:7];
    [cb commit];
    [cb waitUntilCompleted];
    for (int i = 0; i < 200 && !done; ++i) usleep(1000);
    const std::vector<uint64_t> s = stats();
    printf("  %u parts; measured %llu long %llu cut %llu cuts %llu refused %llu submissions %llu; a cut %.1f us, a submission %.1f us\n", batches(), s[kMeasured], s[kLong], s[kCut], s[kCuts],
           s[kRefused], s[kCommits], s[kCuts] ? s[kCutNs] / 1e3 / s[kCuts] : 0, s[kCommits] ? s[kCommitNs] / 1e3 / s[kCommits] : 0);
    check("one command buffer: completed once, no error", cb.status == MTLCommandBufferStatusCompleted && !cb.error && done == 1 && scheduled == 1);
    check("the counters", on ? s[kLong] == 1 && s[kCut] == 1 && s[kCuts] == 4 && s[kCommits] == 5 && s[kMeasured] == 5 && !s[kRefused] : !s[kCuts] && !s[kCommits] && s[kMeasured] == (sMode == 2));
}

static id<MTLRenderPipelineState> pipeline(const char *name, uint32_t flags, uint32_t fetches, uint64_t textures, bool blend, NSUInteger samples = 1, bool corners = false) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = nm_v2_host_test_make_reflected_fn(dev, "vs", MTLFunctionTypeVertex, nullptr, 0u, NO);
    d.fragmentFunction = nm_v2_host_test_make_reflected_fn(dev, name, MTLFunctionTypeFragment, nullptr, 0u, NO);
    nm_v2_host_test_set_shader(d.vertexFunction, nullptr, 1u, 0u, 0ULL);
    nm_v2_host_test_set_vertex_reads(d.vertexFunction, 3u, 0u, 64u, 0u);
    nm_v2_host_test_set_shader(d.fragmentFunction, nullptr, flags, fetches, textures);
    d.rasterSampleCount = samples;
    if (corners) {
        d.vertexDescriptor = [MTLVertexDescriptor vertexDescriptor];
        d.vertexDescriptor.attributes[0].format = MTLVertexFormatFloat4;
        d.vertexDescriptor.attributes[0].bufferIndex = 2;
        d.vertexDescriptor.layouts[2].stride = 16;
    }
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    d.colorAttachments[0].blendingEnabled = blend;
    d.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorBlendColor;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    d.depthAttachmentPixelFormat = d.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) { printf("FAIL: pipeline: %s\n", e.description.UTF8String); exit(1); }
    return p;
}
static id<MTLTexture> target(MTLPixelFormat f, NSUInteger size, NSUInteger samples = 1) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:size height:size mipmapped:NO];
    t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    t.storageMode = MTLStorageModePrivate;
    if (samples > 1) { t.textureType = MTLTextureType2DMultisample; t.sampleCount = samples; }
    return [dev newTextureWithDescriptor:t];
}
static id<MTLTexture> film(const uint32_t size[2]) {
    const uint32_t w = size[0], h = size[1], row = 384, second = (row * h + 16383) & ~16383u;
    const auto plane = [&](uint32_t pw, uint32_t ph, uint32_t bytes, uint32_t offset) {
        return @{(id)kIOSurfacePlaneWidth: @(pw), (id)kIOSurfacePlaneHeight: @(ph), (id)kIOSurfacePlaneBytesPerElement: @(bytes), (id)kIOSurfacePlaneBytesPerRow: @(row),
                 (id)kIOSurfacePlaneOffset: @(offset), (id)kIOSurfacePlaneSize: @(row * ph)};
    };
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfacePixelFormat: @((unsigned)'420v'),
        (id)kIOSurfacePlaneInfo: @[plane(w, h, 1, 0), plane(w / 2, h / 2, 2, second)], (id)kIOSurfaceAllocSize: @(second + ((row * h / 2 + 16383) & ~16383u))});
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:(MTLPixelFormat)500 width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d iosurface:s plane:0];
    if (!t) { printf("FAIL: a video texture\n"); exit(1); }
    return t;
}
int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        setenv("NATIVE_METAL_VIDEO_RGB", "1", 1);
        setenv("NATIVE_METAL_PREFER_SYSMEM_1X", "1", 1);  // as on iOS; what is drawn in tiles the phone never cuts, and the mock GPU does not know
        const char *mode = getenv("NATIVE_METAL_CUT_PASSES") ?: getenv("NATIVE_METAL_CUT_PASSES_DEFAULT");
        sMode = mode ? atoi(mode) : 1;  // on by default
        if (sMode >= 1000) sMode = 1;
        if (!strcmp(getprogname(), "backboardd")) sMode = 0;  // the compositor cuts nothing, whatever the variable says
        printf("NATIVE_METAL_CUT_PASSES=%s\n", mode ?: "");
        dev = nm_v2_create_host_test_device();
        queue = [dev newCommandQueue];
        color = target(MTLPixelFormatBGRA8Unorm, N); deep = target(MTLPixelFormatDepth32Float_Stencil8, N);
        small = target(MTLPixelFormatBGRA8Unorm, 512); smallDeep = target(MTLPixelFormatDepth32Float_Stencil8, 512);
        onlyDeep = target(MTLPixelFormatDepth32Float, N); onlyStencil = target(MTLPixelFormatStencil8, N);
        counts = [dev newBufferWithLength:256 options:0];
        many = target(MTLPixelFormatBGRA8Unorm, N, 4); manyDeep = target(MTLPixelFormatDepth32Float_Stencil8, N, 4);
        for (auto &p : pictures) p = target(MTLPixelFormatBGRA8Unorm, 64);
        for (int i = 0; i < 2; ++i) { MTLSamplerDescriptor *d = [MTLSamplerDescriptor new]; d.minFilter = i ? MTLSamplerMinMagFilterLinear : MTLSamplerMinMagFilterNearest; samplers[i] = [dev newSamplerStateWithDescriptor:d]; }
        const uint32_t kNoSideEffects = 1u << 23;  // NM_AIR_REFL_FS_NO_SIDE_EFFECTS
        pipes = {pipeline("plain", kNoSideEffects, 0, 0, false), pipeline("blend", kNoSideEffects, 0, 0, true), pipeline("picture", kNoSideEffects, 0, 3, true), pipeline("pictures", kNoSideEffects, 0, 15, false),
                 pipeline("corners", kNoSideEffects, 0, 0, false, 1, true), pipeline("corners and pictures", kNoSideEffects, 0, 5, true, 1, true)};
        fetching = pipeline("fetch", kNoSideEffects, 1, 0, false);
        samplePipe = pipeline("samples", kNoSideEffects, 0, 0, false, 4);
        for (int i = 0; i < 6; ++i) {
            MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
            d.depthCompareFunction = i % 2 ? MTLCompareFunctionLess : MTLCompareFunctionAlways;
            d.depthWriteEnabled = i % 3 == 1;
            if (i > 1) { d.frontFaceStencil.depthStencilPassOperation = (MTLStencilOperation)i; d.backFaceStencil.stencilCompareFunction = (MTLCompareFunction)i; d.frontFaceStencil.readMask = 0x7f; }
            tests.push_back([dev newDepthStencilStateWithDescriptor:d]);
        }
        vertices = [dev newBufferWithLength:1 << 16 options:0]; indices = [dev newBufferWithLength:4096 options:0]; arguments = [dev newBufferWithLength:256 options:0];
        for (int i = 0; i < 1 << 14; ++i) ((float *)vertices.contents)[i] = i;
        for (int i = 0; i < 2048; ++i) ((uint16_t *)indices.contents)[i] = (uint16_t)(i % 300);
        const MTLDrawIndexedPrimitivesIndirectArguments ix = {6, 1, 0, 0, 0};
        const MTLDrawPrimitivesIndirectArguments dr = {3, 1, 0, 0};
        memcpy(arguments.contents, &ix, sizeof ix); memcpy((uint8_t *)arguments.contents + 32, &dr, sizeof dr);
        {
            MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
            d.vertexFunction = nm_v2_host_test_make_reflected_fn(dev, "video_corners", MTLFunctionTypeVertex, nullptr, 0u, NO);
            d.fragmentFunction = nm_v2_host_test_make_reflected_fn(dev, "video_planes_drawn", MTLFunctionTypeFragment, nullptr, 0u, NO);
            nm_v2_host_test_set_shader(d.vertexFunction, nullptr, 1u, 0u, 0ULL);
            nm_v2_host_test_set_shader(d.fragmentFunction, nullptr, 0u, 0u, 3u);
            d.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            nm_v2_host_test_video_draw[0] = [dev newRenderPipelineStateWithDescriptor:d error:nil];
            for (int i = 0; i < 2; ++i) {
                films[i] = film(kFilm[i]);
                MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:kFilm[i][0] height:kFilm[i][1] mipmapped:NO];
                t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                t.storageMode = MTLStorageModePrivate;
                plain[i] = [dev newTextureWithDescriptor:t];
            }
        }
        const int rounds = argc > 1 ? atoi(argv[1]) : 300;
        const unsigned seed = argc > 2 ? (unsigned)atoi(argv[2]) : 1u;
        cases();
        randomPasses(rounds, seed);
        const char *drawn = getenv("NATIVE_METAL_VIDEO_DRAW");
        if (!drawn || drawn[0] != '0') filmPasses(rounds, seed + 100);
        printf(sFailed ? "%d FAILED\n" : "all passed\n", sFailed);
    }
    return sFailed ? 1 : 0;
}
