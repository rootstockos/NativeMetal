// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_CLEAR_LAST: a color that is cleared at the end, and only where the depth says that nothing was drawn. Every pass is recorded twice, without
// the driver's own draw (then nothing changes) and with it, whole and cut into several submissions. The command streams of both are read as the GPU reads
// them: a model of the depth test and of the color target draws them into memory that holds rubbish at first, and both have to give what the pass asks for.
// At every draw of the program all registers and loads must be the same in both. The model compares the 16 bits that the depth buffer stores; that the
// A810 does so too is for nm-gpubench (clear_last). A draw's place is its scissor, its depth the viewport's.
// Arguments: ROUNDS SEED for the random passes. Without the variable it is on; at 0 nothing may change.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>
#include "pm4_a740/pm4_a740_cabi.h"

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" id<MTLFunction> nm_v2_host_test_make_reflected_fn(id<MTLDevice> device, const char *name, NSUInteger fnType, const uint64_t slotMask[4], uint32_t maxSlot, BOOL fsUsesDescSet1);
extern "C" void nm_v2_host_test_set_shader(id<MTLFunction> fn, const uint8_t sourceHash[32], uint32_t reflFlags, uint32_t fetches, uint64_t textures);
extern "C" void nm_v2_host_test_set_vertex_reads(id<MTLFunction> fn, uint32_t slots, uint32_t uboSlot, uint32_t uboBytes, uint32_t writes);
extern "C" uint64_t nm_v2_host_test_pipeline_words(id<MTLRenderPipelineState> pso, BOOL once);
extern "C" { extern id<MTLRenderPipelineState> nm_v2_host_test_clear_last[2]; }
extern "C" void nm_v2_test_us_per_draw(float us);
extern "C" void nm_v2_test_forget_batches(void);
extern "C" size_t nm_v2_test_batch(uint32_t at, uint8_t *to, size_t room, uint64_t about[2]);
extern "C" size_t nm_v2_test_batch_memory(uint32_t at, uint64_t va, uint8_t *to, size_t room);
extern "C" const char *nm_pm4_a740_last_error_detail(void);

static int sFailed;
static void check(const std::string &what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str()); sFailed += !ok; }

// Kill ends every second pixel after its depth was written, as with [[early_fragment_tests]]. Deep writes a depth of its own.
enum Kind { kPetal, kOther, kBlend, kChannels, kKill, kDeep, kFetch, kReads, kWrites, kKinds, kNothing = kKinds, kBlack };
static const char *const kNames[kKinds] = {"petal", "other", "blend", "channels", "kill", "deep", "fetch", "reads", "writes"};
enum Test { kGreater, kLess, kGreaterEqual, kLessEqual, kAlways, kEqual, kNoWrite, kNoTest, kStencil, kTests };
static const uint32_t W = 1170, H = 2592, kX = 18, kY = 36, kCells = kX * kY;  // a cell is 65 by 72 pixels
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLRenderPipelineState> pipes[kKinds], own[2];
static id<MTLDepthStencilState> tests[kTests];
static id<MTLTexture> screen, deep, picture;
static id<MTLBuffer> vertices, indices, arguments;

struct Box { uint32_t x0, y0, x1, y1; };
static const Box kAll = {0, 0, kX, kY};
enum How { kDirect, kIndexed, kIndirect };
struct Draw { Kind kind; float z; Box r; Test test; How how; bool odd; };  // odd: culled, lined, biased and clamped, which the driver's draw must not be
struct Pass { bool black = true, far = false; std::vector<Draw> draws; };

// ---- The model
struct Picture {
    uint32_t color[kCells];
    uint16_t depth[kCells];
    void rubbish(void) { for (uint32_t i = 0; i < kCells; ++i) { color[i] = 0x5a000000u ^ i * 2654435761u; depth[i] = (uint16_t)(i * 40503u); } }
    void fill(uint32_t c) { for (uint32_t &x : color) x = c; }
    void clear(float z) { for (uint16_t &x : depth) x = (uint16_t)lrintf(z * 65535); }
};
static uint32_t mix(uint32_t a, uint32_t b) { a = (a ^ b) * 2654435761u; return a ^ a >> 15; }
static bool passes(uint32_t func, uint32_t a, uint32_t b) { return func >> (a < b ? 0 : a == b ? 1 : 2) & 1; }  // the hardware's numbers: less 1, equal 2, greater 4
static void draw(Picture &p, int kind, float z, const Box &r, bool test, bool write, uint32_t func) {
    const uint32_t mine = kind == kBlack ? 0xff000000u : kind == kNothing ? 0u : mix(mix((uint32_t)kind + 1, (uint32_t)lrintf(z * 1e6f)), r.x0 | r.y0 << 8 | r.x1 << 16 | r.y1 << 24);
    const Picture was = p;
    for (uint32_t y = r.y0; y < r.y1; ++y) for (uint32_t x = r.x0; x < r.x1; ++x) {
        const uint32_t i = y * kX + x, d = (uint32_t)lrintf((kind == kDeep ? z * 0.5f + 0.25f : z) * 65535);
        if (test && !passes(func, d, p.depth[i])) continue;
        if (test && write) p.depth[i] = (uint16_t)d;
        uint32_t &c = p.color[i];
        if (kind == kKill && (x ^ y) & 1) continue;
        c = kind == kBlend || kind == kFetch ? mix(c, mine) : kind == kReads ? mix(was.color[(i + 1) % kCells], mine) : kind == kChannels ? (c & 0xff000000u) | (mine & 0xffffffu) : mine;
    }
}

// ---- What the GPU reads
struct Words { uint64_t va = 0; std::vector<uint32_t> now; };
struct Shot { std::vector<uint32_t> draw; std::map<uint32_t, uint32_t> regs; std::map<uint64_t, Words> loads; uint32_t batch; int kind; bool blit, resolve; };  // resolve: a blit, but by the resolve engine
static void run(uint32_t batch, const uint32_t *w, size_t count, Shot &now, std::vector<Shot> &out) {
    for (size_t i = 0; i < count;) {
        const uint32_t type = w[i] >> 28, op = w[i] >> 16 & 0x7f;
        const size_t n = type == 7 ? w[i] & 0x3fff : w[i] & 0x7f;
        if (type != 7 && type != 4) { printf("FAIL: word %08x at %zu\n", w[i], i); exit(1); }
        const uint32_t *p = w + i + 1;
        if (type == 4) for (size_t k = 0; k < n; ++k) now.regs[(w[i] >> 8 & 0x3ffff) + (uint32_t)k] = p[k];
        else if (op == 0x5c || op == 0x5d) for (size_t k = 0; k + 1 < n; k += 2) now.regs[p[k] & 0x3ffff] = p[k + 1];  // CP_CONTEXT_REG_BUNCH
        else if (op == 0x43) for (size_t k = 0; k + 2 < n; k += 3) {  // CP_SET_DRAW_STATE; group 0 is the pipeline
            if (p[k] & 1u << 18) { for (uint64_t g = 0; g < 32; ++g) now.loads.erase(1ull << 60 | g); continue; }
            now.loads[1ull << 60 | p[k] >> 24] = {p[k + 1] | (uint64_t)p[k + 2] << 32, {p[k] & 0xffff}};
        } else if (op == 0x32 || op == 0x34 || op == 0x36) {  // CP_LOAD_STATE6_*
            const uint32_t to = p[0] & 0x3fff, state = p[0] >> 14 & 3, from = p[0] >> 16 & 3, block = p[0] >> 18 & 0xf, units = p[0] >> 22;
            Words x;
            if (from == 0) x.now.assign(p + 3, p + n);
            else { x.va = p[1] | (uint64_t)p[2] << 32; x.now = {units, from}; }
            now.loads[(uint64_t)block << 32 | (uint64_t)state << 28 | to] = x;
        } else if (op == 0x38 || op == 0x2a || op == 0x22 || op == 0x28 || op == 0x29 || op == 0x3b || op == 0x2c || (op == 0x46 && (p[0] & 0xff) == 30)) {  // the draws, CP_BLIT, and CP_EVENT_WRITE7 with CCU_RESOLVE
            Shot s = now;
            s.batch = batch; s.resolve = op == 0x46; s.blit = op == 0x2c || s.resolve; s.kind = -1;
            s.draw.assign(p, p + n);
            s.draw.push_back(op);
            const uint64_t at = now.loads.count(1ull << 60) ? now.loads[1ull << 60].va : 0;
            for (int k = 0; k < kKinds + 2 && at; ++k) if (at == nm_v2_host_test_pipeline_words(k < kKinds ? pipes[k] : own[k - kKinds], NO)) s.kind = k;
            if (!s.blit && s.kind < 0) { printf("FAIL: a draw of an unknown pipeline\n"); exit(1); }
            out.push_back(s);
        }
        i += n + 1;
    }
}
struct Seen { std::vector<Shot> shots; uint32_t parts = 0; };
static Seen seen(uint32_t from) {
    Seen s;
    uint64_t about[2];
    for (uint32_t at = from; size_t size = nm_v2_test_batch(at, nullptr, 0, about); ++at, ++s.parts) {
        std::vector<uint8_t> bytes(size);
        nm_v2_test_batch(at, bytes.data(), size, about);
        NmPm4EmitConfig config = {};
        config.max_dwords_per_ib = 1000000; config.max_bo_refs_per_ib = 65536; config.max_relocs_per_ib = 1048576; config.max_segments = 128;
        config.chip_id = (uint32_t)about[1];
        NmPm4SegmentedResult pm4 = {};
        const NmPm4OqConfig counting = {0x7100000000ull, 65536, 0, {}};
        const int status = (int)nm_pm4_a740_emit_batch_inprocess_with_oq(bytes.data(), size, about[0], &config, &counting, &pm4);
        if (status) { printf("FAIL: the command stream: %d %s\n", status, nm_pm4_a740_last_error_detail()); exit(1); }
        Shot now;
        run(at, pm4.words, pm4.word_count, now, s.shots);
        nm_pm4_a740_result_free(&pm4);
    }
    return s;
}
static uint64_t pair(const Shot &s, uint32_t reg) { return s.regs.count(reg) ? s.regs.at(reg) | (uint64_t)s.regs.at(reg + 1) << 32 : 0; }
// Two addresses are alike if 64 bytes there are; the lowest bits may be flags, the highest a size.
static bool alike(uint32_t i, uint64_t x, uint32_t j, uint64_t y, int depth) {
    if (x == y) return true;
    if (x >> 48 != y >> 48 || depth < 0 || (x & 63) != (y & 63)) return false;
    uint32_t a[16], b[16];
    if (nm_v2_test_batch_memory(i, x & 0xffffffffffc0ull, (uint8_t *)a, 64) != 64 || nm_v2_test_batch_memory(j, y & 0xffffffffffc0ull, (uint8_t *)b, 64) != 64) return false;
    for (int k = 0; k < 16; ++k) {
        if (a[k] == b[k]) continue;
        if (k == 15 || !alike(i, a[k] | (uint64_t)a[k + 1] << 32, j, b[k] | (uint64_t)b[k + 1] << 32, depth - 1)) return false;
        ++k;
    }
    return true;
}
static bool same(const Shot &x, const Shot &y, const std::vector<uint32_t> &a, const std::vector<uint32_t> &b) {
    if (a.size() != b.size()) return false;
    for (size_t k = 0; k < a.size(); ++k) {
        if (a[k] == b[k]) continue;
        if (k + 1 == a.size() || !alike(x.batch, a[k] | (uint64_t)a[k + 1] << 32, y.batch, b[k] | (uint64_t)b[k + 1] << 32, 1)) return false;
        ++k;
    }
    return true;
}
// Not read by a draw: the registers of the 2D engine and of the resolve engine, the one that says what to load again, vertex buffers of pipelines that have no
// attributes, the restart index without indices, what an indirect draw fills in itself, and how strictly draws wait for each other after one that reads the target (that goes
// also by what was recorded before).
static std::string differ(const Shot &x, const Shot &y) {
    const auto ignored = [&](uint32_t r) {
        return (r >= 0xa010 && r < 0xa0f0) || (r >= 0x88d0 && r <= 0x88e3) || r == 0x88f0 || r == 0x88f1 || r >> 4 == 0x850 || (r >= 0x8c00 && r < 0x8c30) || r == 0xa9bf || r == 0xb2d2 ||
               r == 0xab1f || r == 0x8891 || r == 0x8230 || (r == 0x9b15 && (x.draw[0] >> 6 & 3) == 2) || ((r == 0xa00e || r == 0xa00f) && x.draw.back() == 0x2a);
    };
    char row[120];
    if (x.kind != y.kind || !same(x, y, x.draw, y.draw)) return "the draw";
    for (int way = 0; way < 2; ++way) for (const auto &r : (way ? y : x).regs) {
        const auto &other = (way ? x : y).regs;
        if (ignored(r.first)) continue;
        const auto o = other.find(r.first);
        if (o != other.end() && (o->second == r.second || alike(x.batch, pair(x, r.first), y.batch, pair(y, r.first), 2))) continue;
        snprintf(row, sizeof row, "register %04x: %08x %s", r.first, r.second, o == other.end() ? "and none" : std::to_string(o->second).c_str());
        return row;
    }
    for (int way = 0; way < 2; ++way) for (const auto &l : (way ? y : x).loads) {
        const auto o = (way ? x : y).loads.find(l.first);
        const Words &u = l.second;
        if (o == (way ? x : y).loads.end() || !same(way ? y : x, way ? x : y, u.now, o->second.now) || !alike(way ? y.batch : x.batch, u.va, way ? x.batch : y.batch, o->second.va, 2)) {
            snprintf(row, sizeof row, "load %010llx", l.first);
            return row;
        }
    }
    return "";
}

// ---- Passes
static MTLRenderPassDescriptor *targets(const Pass &p) {
    MTLRenderPassDescriptor *d = [MTLRenderPassDescriptor renderPassDescriptor];
    d.colorAttachments[0].texture = screen;
    d.colorAttachments[0].loadAction = MTLLoadActionClear;
    d.colorAttachments[0].storeAction = MTLStoreActionStore;
    d.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, p.black);
    d.depthAttachment.texture = deep;
    d.depthAttachment.loadAction = MTLLoadActionClear;
    d.depthAttachment.storeAction = MTLStoreActionDontCare;
    d.depthAttachment.clearDepth = p.far;
    return d;
}
typedef void (^Change)(MTLRenderPassDescriptor *);
static bool sError;
static void record(const Pass &p, Change change = nil, id<MTLTexture> read = nil) {
    MTLRenderPassDescriptor *rp = targets(p);
    if (change) change(rp);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> e = [cb renderCommandEncoderWithDescriptor:rp];
    float m[16] = {1};
    [e setVertexBuffer:vertices offset:0 atIndex:1];
    [e setFragmentTexture:picture atIndex:1];
    [e setFragmentTexture:read ?: screen atIndex:0];
    int n = 0, was = -1, odd = -1;
    for (const Draw &d : p.draws) {
        m[3] = (float)(n / 2);  // often as before
        if (was != d.kind) [e setRenderPipelineState:pipes[d.kind]];
        was = d.kind;
        if (n % 2 == 0) { [e setVertexBytes:m length:sizeof m atIndex:0]; [e setFragmentBytes:m length:32 atIndex:0]; }
        if (n % 3 == 0) [e setVertexBufferOffset:(NSUInteger)n * 16 atIndex:1];
        ++n;
        [e setDepthStencilState:tests[d.test]];
        [e setViewport:(MTLViewport){(double)(n % 3), 0, W, H, d.z, d.z}];
        [e setScissorRect:(MTLScissorRect){d.r.x0 * 65, d.r.y0 * 72, (d.r.x1 - d.r.x0) * 65, (d.r.y1 - d.r.y0) * 72}];
        if (odd != d.odd) {
            odd = d.odd;
            [e setCullMode:odd ? MTLCullModeFront : MTLCullModeNone];
            [e setTriangleFillMode:odd ? MTLTriangleFillModeLines : MTLTriangleFillModeFill];
            [e setDepthBias:odd ? 3 : 0 slopeScale:odd ? 2 : 0 clamp:0];
            [e setDepthClipMode:odd ? MTLDepthClipModeClamp : MTLDepthClipModeClip];
            [e setBlendColorRed:odd green:0.5f blue:0 alpha:1];
        }
        if (d.how == kIndexed) [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:(NSUInteger)(n % 4) * 12];
        else if (d.how == kIndirect) [e drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:arguments indirectBufferOffset:0];
        else [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    sError |= !e || cb.status != MTLCommandBufferStatusCompleted;
}
struct Told { int cleared = 0, own = 0, at = -1; uint32_t parts = 0; Picture is; std::string wrong; };  // at: how many of the program's draws come before the driver's
static Told tell(const Pass &p, const Seen &s) {
    Told t;
    t.parts = s.parts;
    t.is.rubbish();
    uint64_t color = 0, depths = 0;
    int drawn = 0;
    for (const Shot &x : s.shots) if (!x.blit && !color) { color = pair(x, 0x8825); depths = pair(x, 0x8875); }  // RB_MRT[0].BASE, RB_DEPTH_BUFFER_BASE
    for (const Shot &x : s.shots) {
        if (x.resolve) {  // RB_RESOLVE_CNTL_1, SYSTEM_BUFFER_BASE, CLEAR_COLOR_DW0 and OPERATION: a compressed depth buffer
            if ((x.regs.at(0x88e3) & 0xf8) != 0xf8 || (color && pair(x, 0x88d8) != depths) || x.regs.at(0x88d1) || x.regs.at(0x88d2) != (W - 1 | (H - 1) << 16) ||
                x.regs.at(0x88df) != (p.far ? 0xffffu : 0u)) t.wrong = "the resolve engine does something else than clear the depth";
            t.is.clear(p.far);
            continue;
        }
        if (x.blit) {
            if (pair(x, 0x8c18) != color) { t.is.clear(p.far); continue; }  // RB_A2D_DEST_BUFFER_BASE; the depth, or a pass without a draw
            t.cleared += 1;
            if (x.regs.at(0x8505) || x.regs.at(0x8506) != (W - 1 | (H - 1) << 16)) t.wrong = "not the whole target is cleared";
            t.is.fill(p.black ? 0xff000000u : 0u);
            continue;
        }
        const uint32_t tl = x.regs.at(0x8240), br = x.regs.at(0x8241), z = x.regs.at(0x8871);  // GRAS_SC_SCREEN_SCISSOR, RB_DEPTH_CNTL
        const Box r = {(tl & 0xffff) / 65, (tl >> 16) / 72, ((br & 0xffff) + 1) / 65, ((br >> 16) + 1) / 72};
        float depth;
        memcpy(&depth, &x.regs.at(0x82d4), 4);  // GRAS_CL_VIEWPORT[0].ZOFFSET
        if (x.kind >= kNothing) {
            t.own += 1; t.at = drawn;
            if (x.regs.at(0x8209) & 3 || x.regs.at(0x808a) || x.regs.at(0x8270) || x.regs.at(0x8271) != (W - 1 | (H - 1) << 16) || r.x1 != kX || r.y1 != kY || r.x0 || r.y0) t.wrong = "the driver's draw is culled, biased or too small";
            if ((z & 0x1f) != (1 | 2 << 2)) t.wrong = "the driver's draw tests or writes the depth in another way";
        } else drawn += 1;
        draw(t.is, x.kind, depth, r, z & 1, z >> 1 & 1, z >> 2 & 7);
    }
    return t;
}
static Picture wanted(const Pass &p) {
    static const uint32_t func[kTests] = {4, 1, 6, 3, 7, 2, p.far ? 1u : 4u, 7, p.far ? 1u : 4u};
    Picture w;
    w.fill(p.black ? 0xff000000u : 0u);
    w.clear(p.far);
    for (const Draw &d : p.draws) draw(w, d.kind, d.z, d.r, d.test != kNoTest, d.test != kNoTest && d.test != kNoWrite, func[d.test]);
    return w;
}
static bool equal(const Picture &a, const Picture &b) { return !memcmp(a.color, b.color, sizeof a.color); }
static bool sOn;
// Records the pass without and with the driver's draw and compares. `us`: how long a draw took the last time; from 4500 for all on the pass is cut.
static Told both(const Pass &p, float us, std::string &wrong) {
    Told t[2];
    Seen s[2];
    nm_v2_test_us_per_draw(us);
    for (int k = 0; k < 3; ++k) @autoreleasepool {  // the first tells the driver how long such a pass takes
        nm_v2_host_test_clear_last[0] = k == 2 ? own[0] : nil;
        nm_v2_host_test_clear_last[1] = k == 2 ? own[1] : nil;
        uint32_t from = 0;
        uint64_t about[2];
        if (k < 2) nm_v2_test_forget_batches(); else while (nm_v2_test_batch(from, nullptr, 0, about)) ++from;
        record(p);
        if (k) { s[k - 1] = seen(from); t[k - 1] = tell(p, s[k - 1]); }
    }
    const Picture w = wanted(p);
    if (!equal(t[0].is, w)) wrong = "the model does not draw what was asked for";
    else if (t[0].own || t[0].cleared != 1) wrong = "something changed without the switch";
    else if (!equal(t[1].is, w)) wrong = "ANOTHER PICTURE";
    else if (!t[1].wrong.empty()) wrong = t[1].wrong;
    else if (t[1].cleared + t[1].own != 1) wrong = "neither or both ways of clearing";
    size_t j = 0;
    for (const Shot &x : s[0].shots) {
        if (x.blit) continue;
        while (j < s[1].shots.size() && (s[1].shots[j].blit || s[1].shots[j].kind >= kNothing)) ++j;
        const std::string d = j == s[1].shots.size() ? "a draw is missing" : differ(x, s[1].shots[j++]);
        if (!d.empty() && wrong.empty()) wrong = "a draw of the program: " + d;
    }
    if (sError) { wrong = "the command buffer failed"; sError = false; }
    return t[1];
}
static const int kStays = -1, kLate = -2;
// `at`: how many draws come before the driver's; kStays: the clear stays where it is.
static void expect(const std::string &what, const Pass &p, int whole, int cut) {
    for (int k = 0; k < 2; ++k) {
        std::string wrong;
        const Told t = both(p, k ? 1500 : 1, wrong);
        const int want = !sOn ? kStays : k ? cut : whole;
        const bool ok = wrong.empty() && t.at == want && t.own == (want != kStays) && (k && p.draws[0].kind != kFetch ? t.parts > 1 : t.parts == 1);  // nothing is cut after a draw that reads the target
        if (!ok) printf("  %s; the driver's draw after %d, %u parts, %d clears\n", wrong.c_str(), t.at, t.parts, t.cleared);
        check(what + (k ? ", cut" : ""), ok);
    }
}
static Draw petal(float z, Box r, Kind kind = kPetal, Test test = kGreater, How how = kDirect, bool odd = false) { return {kind, z, r, test, how, odd}; }
static std::vector<Draw> petals(int n, Test test = kGreater) {
    std::vector<Draw> d;
    for (int i = 0; i < n; ++i) d.push_back(petal(0.2f + 0.6f * (float)(i * 7 % n) / (float)n, {(uint32_t)i % 7, (uint32_t)i % 5 * 5, 8 + (uint32_t)i % 9, 9 + (uint32_t)i % 5 * 5}, i % 4 ? kPetal : kOther, test, i % 3 ? kIndexed : kDirect));
    return d;
}
static Pass with(int before, Draw d, int after, bool far = false) {
    Pass p;
    p.far = far;
    p.draws = petals(before + after, far ? kLess : kGreater);
    p.draws.insert(p.draws.begin() + before, d);
    return p;
}
static void cases(void) {
    printf("== the color is cleared last\n");
    for (bool far : {false, true}) for (bool black : {false, true}) {
        Pass p;
        p.far = far; p.black = black; p.draws = petals(12, far ? kLess : kGreater);
        expect(std::string("petals, cleared to ") + (black ? "black" : "nothing") + (far ? ", the depth to 1" : ", the depth to 0"), p, 12, 12);
    }
    { Pass p; for (int i = 0; i < 10; ++i) p.draws.push_back(petal(0.5f, kAll)); expect("the first covers everything", p, 10, 10); }
    { Pass p = with(6, petal(0, kAll), 6); expect("one that lies where the depth was cleared to", p, 13, 13); }
    { Pass p = with(6, petal(1e-6f, kAll), 6); expect("one that is as far as nothing for 16 bits", p, 13, 13); }
    { Pass p = with(6, petal(1 - 1e-6f, kAll, kPetal, kLess), 6, true); expect("the same with the depth cleared to 1", p, 13, 13); }
    { Pass p = with(11, petal(0.9f, {3, 3, 9, 9}, kPetal, kGreater, kDirect, true), 0); expect("culled, lined, biased and clamped at the end", p, 12, 12); }
    { Pass p = with(11, petal(0.95f, {3, 3, 9, 9}, kPetal, kStencil), 2); expect("a stencil test, for which there is no buffer", p, 14, 14); }
    printf("== a draw that does not fit: the clear stays, or is made up for before it\n");
    const auto odd = [](const char *what, Draw d, bool far = false) {
        expect(std::string(what) + ", the first", with(0, d, 12, far), kStays, kStays);
        expect(std::string(what) + ", the last", with(12, d, 0, far), kStays, 12);
        expect(std::string(what) + ", in the middle", with(8, d, 4, far), kStays, 8);
    };
    const Box r = {5, 5, 16, 30};
    odd("blended", petal(0.95f, r, kBlend));
    odd("without the alpha", petal(0.95f, r, kChannels));
    odd("pixels end in the shader", petal(0.95f, r, kKill));
    odd("the shader writes the depth", petal(0.6f, r, kDeep));
    odd("the shader reads the pixel", petal(0.95f, r, kFetch));
    odd("the target is a texture", petal(0.95f, r, kReads));
    odd("the shader writes memory", petal(0.95f, r, kWrites));
    odd("it does not write the depth", petal(0.95f, r, kPetal, kNoWrite));
    odd("no test", petal(0.95f, r, kPetal, kNoTest));
    odd("always", petal(0, r, kPetal, kAlways));
    odd("greater or equal", petal(0, r, kPetal, kGreaterEqual));
    odd("less or equal", petal(1, r, kPetal, kLessEqual), true);
    odd("equal", petal(0, r, kPetal, kEqual));
    odd("the other way", petal(0.1f, r, kPetal, kLess));
    odd("indirect", petal(0.95f, r, kPetal, kGreater, kIndirect));
    odd("indirect, and set up in an odd way", petal(0.95f, r, kPetal, kGreater, kIndirect, true));
}
static id<MTLTexture> texture(MTLPixelFormat f, NSUInteger w, NSUInteger h, MTLTextureUsage use, NSUInteger samples = 1, MTLStorageMode mode = MTLStorageModePrivate) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:w height:h mipmapped:NO];
    t.usage = use; t.storageMode = mode;
    if (samples > 1) { t.textureType = MTLTextureType2DMultisample; t.sampleCount = samples; }
    id<MTLTexture> x = [dev newTextureWithDescriptor:t];
    if (!x) { printf("FAIL: a texture\n"); exit(1); }
    return x;
}
static id<MTLTexture> surface(size_t w, size_t h, uint32_t code, MTLPixelFormat format) {
    const size_t row = (w * 4 + 255) & ~(size_t)255;
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @(row),
        (id)kIOSurfaceAllocSize: @(row * h), (id)kIOSurfacePixelFormat: @(code)});
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead; d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = s ? [dev newTextureWithDescriptor:d iosurface:s plane:0] : nil;
    if (!t) { printf("FAIL: a surface\n"); exit(1); }
    return t;
}
// Other passes: whether the driver's draw is there.
static void other(const char *what, bool want, Change change, const Pass &p) {
    nm_v2_test_us_per_draw(1);
    nm_v2_host_test_clear_last[0] = own[0]; nm_v2_host_test_clear_last[1] = own[1];
    nm_v2_test_forget_batches();
    record(p, change, picture);
    const Seen s = seen(0);
    int mine = 0;
    for (const Shot &x : s.shots) mine += x.kind >= kNothing;
    check(what, mine == (want && sOn) && !sError);
    sError = false;
}
static void passes(void) {
    printf("== passes\n");
    const MTLTextureUsage draws = MTLTextureUsageRenderTarget;
    Pass p, none;
    p.draws = petals(6);
    other("the pass as it is", true, nil, p);
    other("without a draw", false, nil, none);
    id<MTLTexture> many = texture(MTLPixelFormatBGRA8Unorm, W, H, draws, 4, MTLStorageModeMemoryless), manyDeep = texture(MTLPixelFormatDepth16Unorm, W, H, draws, 4, MTLStorageModeMemoryless);
    other("as the wallpaper: 4 samples are asked for and go to the surface", true, ^(MTLRenderPassDescriptor *d) {
        d.colorAttachments[0].texture = many; d.colorAttachments[0].resolveTexture = screen; d.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve; d.depthAttachment.texture = manyDeep; }, p);
    id<MTLTexture> tiles = texture(MTLPixelFormatBGRA8Unorm, W, H, draws), small = surface(512, 512, 'BGRA', MTLPixelFormatBGRA8Unorm), ten = surface(W, H, 'l10r', MTLPixelFormatBGR10A2Unorm);
    other("not into rows", false, ^(MTLRenderPassDescriptor *d) { d.colorAttachments[0].texture = tiles; }, p);
    other("10 bits", false, ^(MTLRenderPassDescriptor *d) { d.colorAttachments[0].texture = ten; }, p);
    other("a small target", false, ^(MTLRenderPassDescriptor *d) { d.colorAttachments[0].texture = small; d.depthAttachment.texture = texture(MTLPixelFormatDepth16Unorm, 512, 512, draws); }, none);
    other("a small part of the target", false, ^(MTLRenderPassDescriptor *d) { d.renderTargetWidth = 600; d.renderTargetHeight = 900; }, p);
    other("another color", false, ^(MTLRenderPassDescriptor *d) { d.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 1, 1); }, p);
    other("half black", false, ^(MTLRenderPassDescriptor *d) { d.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 0.5); }, p);
    other("the color is loaded", false, ^(MTLRenderPassDescriptor *d) { d.colorAttachments[0].loadAction = MTLLoadActionLoad; }, p);
    other("the color may be anything", false, ^(MTLRenderPassDescriptor *d) { d.colorAttachments[0].loadAction = MTLLoadActionDontCare; }, p);
    other("nobody wants the color", false, ^(MTLRenderPassDescriptor *d) { d.colorAttachments[0].storeAction = MTLStoreActionDontCare; }, p);
    other("the depth is cleared to another value", false, ^(MTLRenderPassDescriptor *d) { d.depthAttachment.clearDepth = 0.25; }, p);
    other("the depth is loaded", false, ^(MTLRenderPassDescriptor *d) { d.depthAttachment.loadAction = MTLLoadActionLoad; }, p);
    other("the depth has 32 bits", false, ^(MTLRenderPassDescriptor *d) { d.depthAttachment.texture = texture(MTLPixelFormatDepth32Float, W, H, draws); }, p);
    other("no depth", false, ^(MTLRenderPassDescriptor *d) { d.depthAttachment.texture = nil; }, p);
    other("a stencil", false, ^(MTLRenderPassDescriptor *d) { d.stencilAttachment.texture = d.depthAttachment.texture = texture(MTLPixelFormatDepth32Float_Stencil8, W, H, draws); }, p);
    other("two targets", false, ^(MTLRenderPassDescriptor *d) { d.colorAttachments[1].texture = tiles; }, p);
    other("somebody counts pixels", false, ^(MTLRenderPassDescriptor *d) { d.visibilityResultBuffer = [dev newBufferWithLength:64 options:0]; }, p);
}
static void random(int rounds, unsigned seed) {
    std::mt19937 rnd(seed);
    const auto upTo = [&](uint32_t n) { return (uint32_t)(rnd() % n); };
    int wrong = 0, last = 0, middle = 0, stays = 0, cut = 0;
    for (int round = 0; round < rounds && wrong < 5; ++round) {
        Pass p;
        p.far = upTo(2); p.black = upTo(2);
        const uint32_t odds = upTo(3) ? 40 : 6;
        for (uint32_t n = 4 + upTo(20); n; --n) {
            Box r = {upTo(kX), upTo(kY), 0, 0};
            r.x1 = r.x0 + 1 + upTo(kX - r.x0); r.y1 = r.y0 + 1 + upTo(kY - r.y0);
            const float z = upTo(6) ? (float)upTo(1000) / 1000 : upTo(2) ? (float)upTo(3) * 0.5f : (float)upTo(4) / 262144;
            Draw d = petal(p.far ? 1 - z : z, r, upTo(3) ? kPetal : kOther, p.far ? kLess : kGreater, upTo(2) ? kDirect : kIndexed, !upTo(5));
            if (!upTo(odds)) d.kind = (Kind)upTo(kKinds);
            if (!upTo(odds)) d.test = (Test)upTo(kTests);
            if (!upTo(odds * 2)) d.how = kIndirect;
            p.draws.push_back(d);
        }
        std::string why;
        const Told t = both(p, upTo(5) ? 1500 : 1, why);
        if (!why.empty() || (!sOn && t.own)) {
            wrong += 1;
            printf("  round %d: %s\n", round, why.c_str());
            for (const Draw &d : p.draws) printf("    %s z %g test %d how %d odd %d, %u,%u to %u,%u\n", kNames[d.kind], d.z, d.test, d.how, d.odd, d.r.x0, d.r.y0, d.r.x1, d.r.y1);
        }
        cut += t.parts > 1;
        stays += !t.own; last += t.at == (int)p.draws.size(); middle += t.own && t.at < (int)p.draws.size();
    }
    printf("random passes: %d, %d cut; cleared last %d, in the middle %d, first %d\n", rounds, cut, last, middle, stays);
    check("random passes: the same picture and the same state", !wrong);
    check("random passes: they say something", cut > rounds / 3 && (sOn ? last > rounds / 5 && middle > rounds / 20 && stays > rounds / 5 : stays == rounds));
}
static id<MTLRenderPipelineState> pipeline(const char *name, int kind) {
    const uint32_t kKill = 1u << 4 | 1u << 12, kDepth = 1u << 15, kNoSideEffects = 1u << 23;  // NM_AIR_REFL_*
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = nm_v2_host_test_make_reflected_fn(dev, kind < kKinds ? "vs" : "last_corners", MTLFunctionTypeVertex, nullptr, 0u, NO);
    d.fragmentFunction = nm_v2_host_test_make_reflected_fn(dev, name, MTLFunctionTypeFragment, nullptr, 0u, NO);
    nm_v2_host_test_set_shader(d.vertexFunction, nullptr, 1u, 0u, 0ULL);
    nm_v2_host_test_set_vertex_reads(d.vertexFunction, kind < kKinds ? 3u : 0u, 0u, kind < kKinds ? 64u : 0u, 0u);
    nm_v2_host_test_set_shader(d.fragmentFunction, nullptr, kind == ::kKill ? kNoSideEffects | kKill : kind == kDeep ? kNoSideEffects | kDepth : kind == kWrites ? 0u : kNoSideEffects, kind == kFetch,
                               kind >= kKinds ? 0u : kind == kReads ? 1u : 2u);
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    d.colorAttachments[0].blendingEnabled = kind == kBlend;
    d.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    if (kind == kChannels) d.colorAttachments[0].writeMask = MTLColorWriteMaskRed | MTLColorWriteMaskGreen | MTLColorWriteMaskBlue;
    d.depthAttachmentPixelFormat = MTLPixelFormatDepth16Unorm;
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) { printf("FAIL: pipeline: %s\n", e.description.UTF8String); exit(1); }
    return p;
}
int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("NATIVE_METAL_PREFER_SYSMEM_1X", "1", 1);  // as on iOS
    sOn = strcmp(getenv("NATIVE_METAL_CLEAR_LAST") ?: "", "0") != 0;
    @autoreleasepool {
        dev = nm_v2_create_host_test_device();
        queue = [dev newCommandQueue];
        screen = surface(W, H, 'BGRA', MTLPixelFormatBGRA8Unorm);
        deep = texture(MTLPixelFormatDepth16Unorm, W, H, MTLTextureUsageRenderTarget, 1, MTLStorageModeMemoryless);
        picture = texture(MTLPixelFormatBGRA8Unorm, 64, 64, MTLTextureUsageShaderRead);
        vertices = [dev newBufferWithLength:4096 options:0]; indices = [dev newBufferWithLength:4096 options:0]; arguments = [dev newBufferWithLength:256 options:0];
        for (int i = 0; i < 1024; ++i) ((float *)vertices.contents)[i] = (float)i;
        for (int i = 0; i < 2048; ++i) ((uint16_t *)indices.contents)[i] = (uint16_t)(i % 100);
        const MTLDrawPrimitivesIndirectArguments six = {6, 1, 0, 0};
        memcpy(arguments.contents, &six, sizeof six);
        for (int k = 0; k < kKinds; ++k) pipes[k] = pipeline(kNames[k], k);
        own[0] = pipeline("last_nothing", kNothing); own[1] = pipeline("last_black", kBlack);
        const MTLCompareFunction f[kTests] = {MTLCompareFunctionGreater, MTLCompareFunctionLess, MTLCompareFunctionGreaterEqual, MTLCompareFunctionLessEqual, MTLCompareFunctionAlways,
                                              MTLCompareFunctionEqual, MTLCompareFunctionGreater, MTLCompareFunctionAlways, MTLCompareFunctionGreater};
        for (int k = 0; k < kTests; ++k) {
            MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
            d.depthCompareFunction = f[k];
            d.depthWriteEnabled = k != kNoWrite && k != kNoTest;
            if (k == kStencil) d.frontFaceStencil.depthStencilPassOperation = MTLStencilOperationReplace;
            tests[k] = [dev newDepthStencilStateWithDescriptor:d];
        }
        printf("NATIVE_METAL_CLEAR_LAST=%s\n", getenv("NATIVE_METAL_CLEAR_LAST") ?: "(not set)");
        cases();
        passes();
        random(argc > 1 ? atoi(argv[1]) : 400, argc > 2 ? (unsigned)atoi(argv[2]) : 5u);
    }
    printf(sFailed ? "CLEAR LAST TEST FAILED: %d\n" : "CLEAR LAST TEST PASSED\n", sFailed);
    return sFailed != 0;
}
