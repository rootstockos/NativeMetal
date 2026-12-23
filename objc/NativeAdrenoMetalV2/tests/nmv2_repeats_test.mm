// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_DROP_REPEATS: stencil draws that repeat the draw before them, and draws that change nothing, are left out. The driver encodes a pass
// and commits it; the draws that are left are read from the command stream it writes for the GPU; the Mac's own GPU then draws the pass once with
// all draws and once with those that are left, and color and stencil must be the same, bit for bit. With 2 or 0 in the variable all stay; without it it is on.
// Arguments: ROUNDS SEED for the random passes.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>
#include "pm4_a740/pm4_a740_cabi.h"

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" id<MTLFunction> nm_v2_host_test_make_reflected_fn(id<MTLDevice> device, const char *name, NSUInteger fnType, const uint64_t slotMask[4], uint32_t maxSlot, BOOL fsUsesDescSet1);
extern "C" void nm_v2_host_test_set_shader(id<MTLFunction> fn, const uint8_t sourceHash[32], uint32_t reflFlags, uint32_t fetches, uint64_t textures);
extern "C" void nm_v2_host_test_set_vertex_reads(id<MTLFunction> fn, uint32_t slots, uint32_t uboSlot, uint32_t uboBytes, uint32_t writes);
extern "C" NSDictionary<NSString *, NSNumber *> *nm_v2_host_test_repeat_counts(void);
extern "C" uint32_t nm_v2_host_test_stencil_twice(id<MTLDepthStencilState> state, uint32_t frontRef, uint32_t backRef);
extern "C" size_t nm_v2_test_last_batch(uint8_t *to, size_t room, uint64_t about[2]);
extern "C" const char *nm_pm4_a740_last_error_detail(void);

static const uint32_t kNoSideEffects = 1u << 23, kDiscard = 1u << 4, kKill = 1u << 12, kWritesDepth = 1u << 15, kSampleMask = 1u << 16;  // NM_AIR_REFL_*
static const NSUInteger N = 64;
static int sFailed, sMode;
static void check(const std::string &what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str()); sFailed += !ok; }

static id<MTLDevice> dev, mac;
static id<MTLCommandQueue> queue, macQueue;
static id<MTLTexture> color, deep, macColor, macDeep;
enum Kind { kFlat, kPaint, kKinds };           // the pixel shader's color is written or not
static id<MTLRenderPipelineState> pipes[kKinds], macPipes[kKinds];

struct Side { MTLCompareFunction test; MTLStencilOperation fail, deepFail, pass; uint32_t read, write; };
struct State { Side front, back; MTLCompareFunction depth; bool depthWrite; };
static id<MTLDepthStencilState> make(id<MTLDevice> d, const State &s) {
    MTLDepthStencilDescriptor *x = [MTLDepthStencilDescriptor new];
    x.depthCompareFunction = s.depth;
    x.depthWriteEnabled = s.depthWrite;
    for (int i = 0; i < 2; ++i) {
        const Side &f = i ? s.back : s.front;
        MTLStencilDescriptor *t = [MTLStencilDescriptor new];
        t.stencilCompareFunction = f.test; t.stencilFailureOperation = f.fail; t.depthFailureOperation = f.deepFail; t.depthStencilPassOperation = f.pass;
        t.readMask = f.read; t.writeMask = f.write;
        if (i) x.backFaceStencil = t; else x.frontFaceStencil = t;
    }
    return [d newDepthStencilStateWithDescriptor:x];
}
static const Side kFill = {MTLCompareFunctionGreaterEqual, MTLStencilOperationKeep, MTLStencilOperationKeep, MTLStencilOperationReplace, 0x7f, 0xff};  // VectorKit's
static const Side kPlain = {MTLCompareFunctionAlways, MTLStencilOperationKeep, MTLStencilOperationKeep, MTLStencilOperationReplace, 0xff, 0xff};
static const Side kFlip = {MTLCompareFunctionAlways, MTLStencilOperationKeep, MTLStencilOperationKeep, MTLStencilOperationInvert, 0xff, 0x40};
static const Side kCount = {MTLCompareFunctionAlways, MTLStencilOperationKeep, MTLStencilOperationKeep, MTLStencilOperationIncrementClamp, 0xff, 0xff};
static const Side kKeep = {MTLCompareFunctionAlways, MTLStencilOperationKeep, MTLStencilOperationKeep, MTLStencilOperationKeep, 0xff, 0xff};
static const Side kMasked = {MTLCompareFunctionAlways, MTLStencilOperationReplace, MTLStencilOperationInvert, MTLStencilOperationReplace, 0xff, 0};
static const Side kTests = {MTLCompareFunctionEqual, MTLStencilOperationKeep, MTLStencilOperationKeep, MTLStencilOperationKeep, 0x7f, 0xff};
static State both(const Side &s) { return {s, s, MTLCompareFunctionAlways, false}; }

typedef struct { float at[4]; } Corner;
enum Way { kBytes, kSamePlace, kNewPlace };       // how the matrix gets to the vertex shader
struct Draw {
    Kind kind = kFlat;
    State state = both(kFill);
    uint32_t ref = 3, backRef = 3;
    float rect[4] = {4, 4, 50, 40}, z = 0.5f, move[2] = {0, 0};
    bool turned = false;                          // the back faces
    MTLViewport view = {0, 0, (double)N, (double)N, 0, 1};
    MTLScissorRect clip = {0, 0, N, N};
    MTLCullMode cull = MTLCullModeNone;
    float bias = 0;
    Way way = kBytes;
    bool sameShape(const Draw &o) const { return kind == o.kind && !memcmp(rect, o.rect, sizeof rect) && z == o.z && turned == o.turned; }
};
static id<MTLRenderPipelineState> pipeline(const char *name, uint32_t flags, MTLColorWriteMask mask, bool coverage = false, uint32_t vertexWrites = 0, uint32_t known = 64) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = nm_v2_host_test_make_reflected_fn(dev, "vs", MTLFunctionTypeVertex, nullptr, 0u, NO);
    d.fragmentFunction = nm_v2_host_test_make_reflected_fn(dev, name, MTLFunctionTypeFragment, nullptr, 0u, NO);
    nm_v2_host_test_set_shader(d.vertexFunction, nullptr, 1u, 0u, 0ULL);
    nm_v2_host_test_set_vertex_reads(d.vertexFunction, 3u, 0u, known, vertexWrites);
    nm_v2_host_test_set_shader(d.fragmentFunction, nullptr, flags, 0u, 0ULL);
    d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    d.colorAttachments[0].writeMask = mask;
    d.depthAttachmentPixelFormat = d.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
    d.alphaToCoverageEnabled = coverage;
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) { printf("FAIL: pipeline: %s\n", e.description.UTF8String); exit(1); }
    return p;
}
static id<MTLTexture> target(id<MTLDevice> d, MTLPixelFormat f) {
    MTLTextureDescriptor *t = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:N height:N mipmapped:NO];
    t.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    t.storageMode = MTLStorageModePrivate;
    return [d newTextureWithDescriptor:t];
}
static void makeMac(void) {
    NSError *e = nil;
    id<MTLLibrary> lib = [mac newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        vertex float4 vs(uint i [[vertex_id]], constant float4x4 &m [[buffer(0)]], const device float4 *v [[buffer(1)]]) { return m * v[i]; }
        fragment float4 fs(constant float4 &c [[buffer(0)]]) { return c; })" options:nil error:&e];
    for (int k = 0; k < kKinds; ++k) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"vs"];
        d.fragmentFunction = [lib newFunctionWithName:@"fs"];
        d.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        d.colorAttachments[0].writeMask = k == kPaint ? MTLColorWriteMaskAll : MTLColorWriteMaskNone;
        d.depthAttachmentPixelFormat = d.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        macPipes[k] = [mac newRenderPipelineStateWithDescriptor:d error:&e];
        if (!macPipes[k]) { printf("FAIL: the Mac's pipeline: %s\n", e.description.UTF8String); exit(1); }
    }
}
static void matrix(float *m, const Draw &d) { const float v[16] = {2.0f / N, 0, 0, 0, 0, -2.0f / N, 0, 0, 0, 0, 1, 0, -1 + d.move[0] * 2 / N, 1 - d.move[1] * 2 / N, 0, 1}; memcpy(m, v, sizeof v); }

struct Pass {
    std::vector<Draw> draws;
    std::vector<uint32_t> shapes;                 // the place of each draw's indices
    std::vector<Draw> known;                      // one per shape
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> enc;
    id<MTLBuffer> corners = [dev newBufferWithLength:1 << 16 options:0], indices = [dev newBufferWithLength:1 << 16 options:0], ring = [dev newBufferWithLength:1 << 16 options:0];
    NSUInteger ringAt = 0;
    id<MTLRenderPipelineState> instead = nil;
    id<MTLBuffer> counted = nil;
    explicit Pass(bool count = false, std::function<void(Pass &)> first = nullptr) {
        if (first) first(*this);
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = rp.stencilAttachment.texture = deep;
        rp.depthAttachment.loadAction = rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = rp.stencilAttachment.storeAction = MTLStoreActionStore;
        rp.stencilAttachment.clearStencil = 2;
        if (count) rp.visibilityResultBuffer = counted = [dev newBufferWithLength:256 options:0];
        enc = [cb renderCommandEncoderWithDescriptor:rp];
    }
    // Every draw that is not the same as an earlier one gets indices of its own: their address tells it in the command stream.
    uint32_t shapeOf(const Draw &d, bool own) {
        if (!own) for (uint32_t i = 0; i < known.size(); ++i) if (known[i].sameShape(d)) return i;
        known.push_back(d);
        const uint32_t n = (uint32_t)known.size() - 1;
        const float *r = d.rect;
        const Corner c[4] = {{{r[0], r[1], d.z, 1}}, {{r[2], r[1], d.z, 1}}, {{r[2], r[3], d.z, 1}}, {{r[0], r[3], d.z, 1}}};
        memcpy((Corner *)corners.contents + n * 4, c, sizeof c);
        const uint16_t f[6] = {0, 1, 2, 0, 2, 3}, b[6] = {0, 2, 1, 0, 3, 2};
        for (int i = 0; i < 6; ++i) ((uint16_t *)indices.contents)[n * 6 + i] = (uint16_t)(n * 4 + (d.turned ? b : f)[i]);
        return n;
    }
    void draw(const Draw &d, bool own = false) {
        const uint32_t shape = shapeOf(d, own);
        [enc setRenderPipelineState:instead ?: pipes[d.kind]];
        [enc setDepthStencilState:make(dev, d.state)];  // a new object each time: only what is in it may count
        [enc setStencilFrontReferenceValue:d.ref backReferenceValue:d.backRef];
        [enc setViewport:d.view];
        [enc setScissorRect:d.clip];
        [enc setCullMode:d.cull];
        [enc setDepthBias:d.bias slopeScale:0 clamp:0];
        [enc setVertexBuffer:corners offset:0 atIndex:1];
        float m[16];
        matrix(m, d);
        if (d.way == kBytes) [enc setVertexBytes:m length:sizeof m atIndex:0];
        else {
            if (d.way == kNewPlace) ringAt += 256;
            memcpy((uint8_t *)ring.contents + ringAt, m, sizeof m);
            [enc setVertexBuffer:ring offset:ringAt atIndex:0];
        }
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:indices indexBufferOffset:shape * 12 instanceCount:1 baseVertex:0 baseInstance:0];
        draws.push_back(d);
        shapes.push_back(shape);
    }
    NSDictionary<NSString *, NSNumber *> *end(void) {
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return nm_v2_host_test_repeat_counts();
    }
    std::vector<uint32_t> left(size_t *all = nullptr) {  // the shapes the GPU is told to draw; `all`: how many draws of any kind
        uint64_t about[2];
        std::vector<uint8_t> batch(nm_v2_test_last_batch(nullptr, 0, about));
        nm_v2_test_last_batch(batch.data(), batch.size(), about);
        NmPm4EmitConfig config = {};
        config.max_dwords_per_ib = 1000000; config.max_bo_refs_per_ib = 65536; config.max_relocs_per_ib = 1048576; config.max_segments = 128;
        config.chip_id = (uint32_t)about[1];
        NmPm4SegmentedResult pm4 = {};
        const int status = (int)nm_pm4_a740_emit_batch_inprocess(batch.data(), batch.size(), about[0], &config, &pm4);
        if (status) { printf("FAIL: the command stream: %d %s\n", status, nm_pm4_a740_last_error_detail()); exit(1); }
        std::vector<uint32_t> out;
        const uint64_t base = indices.gpuAddress;
        for (size_t i = 0; i < pm4.word_count;) {
            const uint32_t w = pm4.words[i], type = w >> 28;
            const size_t count = type == 7 ? w & 0x3fff : w & 0x7f;
            if (all && type == 7 && ((w >> 16 & 0x7f) == 0x38 || (w >> 16 & 0x7f) == 0x2a)) ++*all;  // CP_DRAW_INDX_OFFSET, CP_DRAW_INDIRECT_MULTI
            if (type == 7 && (w >> 16 & 0x7f) == 0x38 && count == 7) {
                const uint64_t at = pm4.words[i + 5] | (uint64_t)pm4.words[i + 6] << 32;
                if (at >= base && at < base + indices.length) out.push_back((uint32_t)((at - base) / 12));
            }
            i += count + 1;
        }
        nm_pm4_a740_result_free(&pm4);
        return out;
    }
    // Which draws those are. Of two that follow each other and are drawn alike it does not matter which one is taken.
    bool match(const std::vector<uint32_t> &left, std::vector<size_t> &which) const {
        size_t d = 0;
        for (uint32_t s : left) {
            while (d < shapes.size() && shapes[d] != s) ++d;
            if (d == shapes.size()) return false;
            which.push_back(d++);
        }
        return true;
    }
    std::vector<uint8_t> show(const std::vector<size_t> &which) const {
        id<MTLCommandBuffer> c = [macQueue commandBuffer];
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = macColor;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = rp.stencilAttachment.texture = macDeep;
        rp.depthAttachment.loadAction = rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = rp.stencilAttachment.storeAction = MTLStoreActionStore;
        rp.stencilAttachment.clearStencil = 2;
        id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:rp];
        id<MTLBuffer> v = [mac newBufferWithBytes:corners.contents length:corners.length options:0], x = [mac newBufferWithBytes:indices.contents length:indices.length options:0];
        [e setVertexBuffer:v offset:0 atIndex:1];
        for (size_t i : which) {
            const Draw &d = draws[i];
            float m[16];
            matrix(m, d);
            const float paint[4] = {(shapes[i] * 37 % 255) / 255.f, (d.ref * 11 % 255) / 255.f, (i * 53 % 255) / 255.f, 1};
            [e setRenderPipelineState:macPipes[d.kind]];
            [e setDepthStencilState:make(mac, d.state)];
            [e setStencilFrontReferenceValue:d.ref backReferenceValue:d.backRef];
            [e setViewport:d.view];
            [e setScissorRect:d.clip];
            [e setCullMode:d.cull];
            [e setDepthBias:d.bias slopeScale:0 clamp:0];
            [e setVertexBytes:m length:sizeof m atIndex:0];
            [e setFragmentBytes:paint length:sizeof paint atIndex:0];
            [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:6 indexType:MTLIndexTypeUInt16 indexBuffer:x indexBufferOffset:shapes[i] * 12];
        }
        [e endEncoding];
        id<MTLBuffer> out = [mac newBufferWithLength:N * N * 5 options:0];
        id<MTLBlitCommandEncoder> b = [c blitCommandEncoder];
        [b copyFromTexture:macColor sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(N, N, 1) toBuffer:out destinationOffset:0
            destinationBytesPerRow:N * 4 destinationBytesPerImage:N * N * 4];
        [b copyFromTexture:macDeep sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(N, N, 1) toBuffer:out destinationOffset:N * N * 4
            destinationBytesPerRow:N destinationBytesPerImage:N * N options:MTLBlitOptionStencilFromDepthStencil];
        [b endEncoding];
        [c commit];
        [c waitUntilCompleted];
        if (c.status != MTLCommandBufferStatusCompleted) { printf("FAIL: the Mac's GPU: %s\n", c.error.description.UTF8String); exit(1); }
        return {(const uint8_t *)out.contents, (const uint8_t *)out.contents + out.length};
    }
    std::vector<size_t> all(void) const { std::vector<size_t> a(draws.size()); for (size_t i = 0; i < a.size(); ++i) a[i] = i; return a; }
};
static uint64_t of(NSDictionary<NSString *, NSNumber *> *d, NSString *k) { return d[k].unsignedLongLongValue; }

// Passes that count pixels: the host cannot write their command stream, so only the counters tell. The random passes prove that these say what is left out.
static void expectCounted(const std::string &what, Pass &p) {
    NSDictionary *got = p.end();
    check(what, !of(got, @"none") && !of(got, @"same") && !of(got, @"bytes") && p.cb.status == MTLCommandBufferStatusCompleted);
}
// `gone`: how many draws must be left out. The picture is compared where the Mac's shaders do the same as the made-up ones (`plain`).
static void expect(const std::string &what, Pass &p, size_t gone, NSString *why = nil, bool plain = true) {
    NSDictionary *got = p.end();
    const std::vector<uint32_t> left = p.left();
    std::vector<size_t> which;
    const bool order = p.match(left, which);
    const size_t want = sMode == 1 ? gone : 0;
    const bool same = !plain || (order && p.show(p.all()) == p.show(which));
    const bool counted = !sMode || !why || of(got, why) >= 1;
    const bool ok = order && p.draws.size() - left.size() == want && same && counted && p.cb.status == MTLCommandBufferStatusCompleted;
    if (!ok) printf("  %zu of %zu draws left, wanted %zu gone, picture %s, %s, status %ld\n", left.size(), p.draws.size(), want, same ? "the same" : "DIFFERENT", got.description.UTF8String, (long)p.cb.status);
    check(what, ok);
}
static void pair(const std::string &what, const std::function<void(Draw &)> &change, size_t gone, NSString *why = nil, Draw a = {}) {
    Pass p;
    Draw b = a;
    change(b);
    p.draw(a);
    p.draw(b);
    expect(what, p, gone, why);
}
static void cases(void) {
    printf("== one draw and the next, with one difference\n");
    pair("the same draw twice", [](Draw &) {}, 1, @"same");
    { Draw a; a.way = kSamePlace; pair("the same draw twice, the matrix in a buffer", [](Draw &) {}, 1, @"same", a); }
    { Draw a; a.way = kSamePlace; pair("the same matrix at another place", [](Draw &d) { d.way = kNewPlace; }, 1, @"bytes", a); }
    { Draw a; a.way = kSamePlace; pair("the same matrix, once from a buffer and once from setVertexBytes", [](Draw &d) { d.way = kBytes; }, 1, @"bytes", a); }
    { Draw a; a.way = kSamePlace; pair("another matrix at another place", [](Draw &d) { d.way = kNewPlace; d.move[0] = 9; }, 0, @"differ", a); }
    pair("another matrix", [](Draw &d) { d.move[1] = 7; }, 0, @"first");
    pair("other corners", [](Draw &d) { d.rect[2] = 60; }, 0, @"first");
    pair("another reference", [](Draw &d) { d.ref = d.backRef = 9; }, 0, @"first");
    pair("another reference for the back", [](Draw &d) { d.backRef = 9; }, 0, @"first");
    pair("another read mask", [](Draw &d) { d.state = both(kPlain); d.state.front.read = 0x3f; }, 0, @"first");
    pair("another write mask", [](Draw &d) { d.state = both(kFill); d.state.front.write = d.state.back.write = 0x0f; }, 0, @"first");
    pair("another scissor", [](Draw &d) { d.clip.width = 30; }, 0, @"first");
    pair("another viewport", [](Draw &d) { d.view.originX = 5; }, 0, @"first");
    pair("another culling", [](Draw &d) { d.cull = MTLCullModeBack; }, 0, @"first");
    pair("another depth bias", [](Draw &d) { d.bias = 4; }, 0, @"first");
    printf("== the operation\n");
    const struct { const char *name; Side side; size_t gone; NSString *why; } ops[] = {
        {"replace, always", kPlain, 1, @"same"}, {"invert", kFlip, 0, nil}, {"count up", kCount, 0, nil}, {"keep", kKeep, 2, @"none"}, {"write mask 0", kMasked, 2, @"none"},
        {"zero", {MTLCompareFunctionAlways, MTLStencilOperationKeep, MTLStencilOperationKeep, MTLStencilOperationZero, 0xff, 0xff}, 1, @"same"},
        {"never, replace on failure", {MTLCompareFunctionNever, MTLStencilOperationReplace, MTLStencilOperationKeep, MTLStencilOperationInvert, 0xff, 0xff}, 1, @"same"},
        {"equal, to another value by the write mask", {MTLCompareFunctionEqual, MTLStencilOperationZero, MTLStencilOperationKeep, MTLStencilOperationReplace, 0xff, 0xff}, 1, @"same"},
        {"equal to zero, or else replace", {MTLCompareFunctionNotEqual, MTLStencilOperationZero, MTLStencilOperationKeep, MTLStencilOperationReplace, 0xff, 0xff}, 0, nil},
    };
    for (const auto &o : ops) { Draw a; a.state = both(o.side); pair(std::string("twice: ") + o.name, [](Draw &) {}, o.gone, o.why, a); }
    { Draw a; a.state = {kPlain, kKeep, MTLCompareFunctionLess, false}; pair("twice: with a depth test, no depth written", [](Draw &) {}, 1, @"same", a); }
    { Draw a; a.state = {kPlain, kPlain, MTLCompareFunctionLess, true}; pair("twice: writes depth", [](Draw &) {}, 0, nil, a); }
    { Draw a; a.state = {kPlain, kPlain, MTLCompareFunctionAlways, false}; a.backRef = 200; pair("twice: front and back write different values", [](Draw &) {}, 0, nil, a); }
    { Draw a; a.state = both(kKeep); a.state.depth = MTLCompareFunctionLess; pair("nothing but a depth test", [](Draw &) {}, 2, @"none", a); }
    printf("== the pixel shader and the pass\n");
    const auto with = [](const char *name, id<MTLRenderPipelineState> pipe, size_t gone, NSString *why = nil) { Pass p; p.instead = pipe; p.draw({}); p.draw({}); expect(name, p, gone, why, false); };
    with("twice: writes color", pipeline("color", kNoSideEffects, MTLColorWriteMaskAll), 0);
    with("twice: writes alpha only", pipeline("alpha", kNoSideEffects, MTLColorWriteMaskAlpha), 0);
    with("twice: discards", pipeline("discards", kNoSideEffects | kDiscard, 0), 0);
    with("twice: kills", pipeline("kills", kNoSideEffects | kKill, 0), 0);
    with("twice: writes depth in the shader", pipeline("depth", kNoSideEffects | kWritesDepth, 0), 0);
    with("twice: writes the sample mask", pipeline("mask", kNoSideEffects | kSampleMask, 0), 0);
    with("twice: may write memory", pipeline("writes", 0, 0), 0);
    with("twice: alpha to coverage", pipeline("coverage", kNoSideEffects, 0, true), 0);
    with("twice: the vertex shader writes memory", pipeline("vertexwrites", kNoSideEffects, 0, false, 2u), 0);
    with("twice: nobody knows how much of the matrix is read, but it is at the same place", pipeline("unknown", kNoSideEffects, 0, false, 0u, 0u), 1, @"same");
    { Pass p; p.instead = pipeline("unknown", kNoSideEffects, 0, false, 0u, 0u); Draw a; a.way = kNewPlace; p.draw(a); p.draw(a); expect("twice: the same at another place, and nobody knows how much is read", p, 0, @"unknown", false); }
    { Pass p(true); p.draw({}); p.draw({}); NSDictionary *got = p.end(); check("the pass can count, but these two draws do not", !sMode || of(got, @"same") == 1); }
    { Pass p(true); [p.enc setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0]; p.draw({}); p.draw({}); expectCounted("twice: the pixels are counted", p); }
    { Pass p(true); p.draw({}); [p.enc setVisibilityResultMode:MTLVisibilityResultModeBoolean offset:8]; p.draw({}); expectCounted("the second one's pixels are counted", p); }
    { Pass p(true); Draw k; k.state = both(kKeep); [p.enc setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0]; p.draw(k); expectCounted("changes nothing, but its pixels are counted", p); }
    printf("== what lies in between\n");
    Draw paint; paint.kind = kPaint; paint.state = both(kTests);
    Draw other; other.ref = other.backRef = 9; other.rect[0] = 20;
    Draw flip; flip.state = both(kFlip); flip.rect[0] = 30;
    Draw none; none.state = both(kKeep);
    { Pass p; p.draw({}); p.draw(paint); p.draw({}); expect("a draw that tests the stencil in between: kept, though it would do no harm", p, 0); }
    { Pass p; p.draw({}); p.draw(other); p.draw({}); expect("a higher value in between", p, 0); }
    { Pass p; p.draw({}); p.draw(flip); p.draw({}); expect("an inversion in between", p, 0); }
    { Pass p; p.draw({}); p.draw(none); p.draw({}); expect("a draw that changes nothing in between", p, 2, @"none"); }
    { Pass p; for (int i = 0; i < 4; ++i) p.draw({}); p.draw(paint); for (int i = 0; i < 4; ++i) p.draw(other); p.draw(paint); expect("VectorKit's order: four times each, and a draw after them", p, 6, @"same"); }
    { Pass p; Draw a; a.way = kNewPlace; for (int i = 0; i < 4; ++i) p.draw(a); p.draw(paint); for (int i = 0; i < 3; ++i) p.draw(other); expect("the same with a matrix of its own for each", p, 5, @"bytes"); }
    printf("== the bytes, and who writes them when\n");
    { Pass p; Draw a; a.way = kNewPlace; p.draw(a); p.draw(a); ((float *)((uint8_t *)p.ring.contents + p.ringAt))[12] += 0.25f; expect("the CPU changes the second matrix before the commit", p, 0, @"differ", false); }
    { Pass p; Draw a, b; a.way = b.way = kNewPlace; b.move[0] = 9; p.draw(a); p.draw(b); memcpy((uint8_t *)p.ring.contents + p.ringAt, (uint8_t *)p.ring.contents + p.ringAt - 256, 64); expect("the CPU makes them the same before the commit", p, 1, @"bytes", false); }
    { Pass p; Draw a; a.way = kSamePlace; p.draw(a); ((float *)p.ring.contents)[12] += 0.25f; Draw b = a; b.move[0] = 8; p.draw(b); expect("the CPU changes the one matrix that both read: both see the last one", p, 1, @"same", false); }
    { Pass p(false, [](Pass &q) { id<MTLBlitCommandEncoder> b = [q.cb blitCommandEncoder]; [b fillBuffer:q.ring range:NSMakeRange(512, 256) value:0]; [b endEncoding]; });
      Draw a; a.way = kNewPlace; p.draw(a); p.draw(a); expect("the GPU writes to the second matrix before it is read", p, 0, @"written", false); }
}
// The other ways to draw: how many draws are left, of any kind.
static void ways(void) {
    printf("== the other ways to draw\n");
    typedef id<MTLRenderCommandEncoder> Enc;
    const auto run = [](const char *what, size_t drawn, size_t gone, const std::function<void(Pass &, Enc)> &body) {
        Pass p;
        const uint32_t at = p.shapeOf({}, true);
        (void)at;
        float m[16];
        matrix(m, {});
        [p.enc setRenderPipelineState:pipes[kFlat]];
        [p.enc setDepthStencilState:make(dev, both(kFill))];
        [p.enc setStencilReferenceValue:3];
        [p.enc setVertexBuffer:p.corners offset:0 atIndex:1];
        [p.enc setVertexBytes:m length:sizeof m atIndex:0];
        body(p, p.enc);
        NSDictionary *got = p.end();
        size_t left = 0;
        p.left(&left);
        const size_t want = drawn - (sMode == 1 ? gone : 0);
        if (left != want) printf("  %zu left, wanted %zu, %s\n", left, want, got.description.UTF8String);
        check(what, left == want && p.cb.status == MTLCommandBufferStatusCompleted);
    };
    const MTLPrimitiveType tri = MTLPrimitiveTypeTriangle, strip = MTLPrimitiveTypeTriangleStrip;
    const MTLIndexType u16 = MTLIndexTypeUInt16;
    run("unindexed, twice", 2, 1, [=](Pass &, Enc e) { for (int i = 0; i < 2; ++i) [e drawPrimitives:tri vertexStart:0 vertexCount:3]; });
    run("unindexed, another start", 2, 0, [=](Pass &, Enc e) { for (int i = 0; i < 2; ++i) [e drawPrimitives:tri vertexStart:i vertexCount:3]; });
    run("unindexed, another count", 2, 0, [=](Pass &, Enc e) { for (int i = 0; i < 2; ++i) [e drawPrimitives:strip vertexStart:0 vertexCount:3 + i]; });
    run("unindexed, another primitive", 2, 0, [=](Pass &, Enc e) { for (int i = 0; i < 2; ++i) [e drawPrimitives:i ? tri : strip vertexStart:0 vertexCount:3]; });
    run("unindexed, more instances", 2, 0, [=](Pass &, Enc e) { for (int i = 0; i < 2; ++i) [e drawPrimitives:tri vertexStart:0 vertexCount:3 instanceCount:1 + i]; });
    run("unindexed, another first instance", 2, 0, [=](Pass &, Enc e) { for (int i = 0; i < 2; ++i) [e drawPrimitives:tri vertexStart:0 vertexCount:3 instanceCount:1 baseInstance:i]; });
    const auto ix = [=](Pass &p, Enc e, NSUInteger count, NSUInteger offset, NSUInteger inst, NSInteger bv, NSUInteger bi) {
        [e drawIndexedPrimitives:tri indexCount:count indexType:u16 indexBuffer:p.indices indexBufferOffset:offset instanceCount:inst baseVertex:bv baseInstance:bi]; };
    run("indexed, twice", 2, 1, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); ix(p, e, 6, 0, 1, 0, 0); });
    run("indexed, fewer", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); ix(p, e, 3, 0, 1, 0, 0); });
    run("indexed, other indices", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 3, 0, 1, 0, 0); ix(p, e, 3, 6, 1, 0, 0); });
    run("indexed, more instances", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); ix(p, e, 6, 0, 2, 0, 0); });
    run("indexed, another base", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); ix(p, e, 6, 0, 1, 1, 0); });
    run("indexed, another first instance", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); ix(p, e, 6, 0, 1, 0, 1); });
    run("indexed after unindexed", 2, 0, [=](Pass &p, Enc e) { [e drawPrimitives:tri vertexStart:0 vertexCount:6]; ix(p, e, 6, 0, 1, 0, 0); });
    run("the vertices from another place", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); [e setVertexBufferOffset:16 atIndex:1]; ix(p, e, 6, 0, 1, 0, 0); });
    run("the vertices from another buffer", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); [e setVertexBuffer:p.ring offset:0 atIndex:1]; ix(p, e, 6, 0, 1, 0, 0); });
    run("another buffer that nobody reads: kept, though it would do no harm", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); [e setVertexBuffer:p.ring offset:0 atIndex:9]; ix(p, e, 6, 0, 1, 0, 0); });
    run("an indirect draw in between", 3, 0, [=](Pass &p, Enc e) {
        const MTLDrawIndexedPrimitivesIndirectArguments a = {6, 1, 0, 0, 0};
        id<MTLBuffer> args = [dev newBufferWithBytes:&a length:sizeof a options:0];
        ix(p, e, 6, 0, 1, 0, 0);
        [e drawIndexedPrimitives:tri indexType:u16 indexBuffer:p.indices indexBufferOffset:0 indirectBuffer:args indirectBufferOffset:0];
        ix(p, e, 6, 0, 1, 0, 0); });
    run("wireframe the second time", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); [e setTriangleFillMode:MTLTriangleFillModeLines]; ix(p, e, 6, 0, 1, 0, 0); });
    run("the other side is the front", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); [e setFrontFacingWinding:MTLWindingCounterClockwise]; ix(p, e, 6, 0, 1, 0, 0); });
    run("the depth is clamped the second time", 2, 0, [=](Pass &p, Enc e) { ix(p, e, 6, 0, 1, 0, 0); [e setDepthClipMode:MTLDepthClipModeClamp]; ix(p, e, 6, 0, 1, 0, 0); });
    run("only the front has a stencil state: Metal gives the back one that keeps", 2, 1, [=](Pass &p, Enc e) {
        MTLDepthStencilDescriptor *d = [MTLDepthStencilDescriptor new];
        d.frontFaceStencil = [MTLStencilDescriptor new];
        d.frontFaceStencil.depthStencilPassOperation = MTLStencilOperationReplace;
        d.backFaceStencil = nil;
        [e setDepthStencilState:[dev newDepthStencilStateWithDescriptor:d]];
        ix(p, e, 6, 0, 1, 0, 0); ix(p, e, 6, 0, 1, 0, 0); });
    // The next pass clears the stencil: the same draw there is no repeat.
    { Pass p; p.draw({}); [p.enc endEncoding];
      MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
      rp.colorAttachments[0].texture = color; rp.depthAttachment.texture = rp.stencilAttachment.texture = deep;
      rp.stencilAttachment.loadAction = MTLLoadActionClear;
      p.enc = [p.cb renderCommandEncoderWithDescriptor:rp];
      p.draw({});
      NSDictionary *got = p.end();
      check("the same draw in the next pass", !of(got, @"same") && !of(got, @"bytes") && !of(got, @"none")); }
}
static Side randomSide(std::minstd_rand &r) {
    static const uint32_t masks[] = {0xff, 0xff, 0x7f, 0x80, 0x0f, 0x40, 0};
    const auto op = [&] { return (MTLStencilOperation)(r() % 3 ? r() % 3 : r() % 8); };
    return {(MTLCompareFunction)(r() % 8), op(), op(), op(), masks[r() % 7], masks[r() % 7]};
}
// The proof against another way to work it out: what a pixel can go through under a draw, step by step, for up to three triangles.
static void proof(std::minstd_rand &r) {
    printf("== twice is once: all 256 values\n");
    const auto after = [](const Side &s, uint32_t ref, uint32_t old, bool deep) {
        const uint32_t a = ref & s.read, b = old & s.read;
        bool ok = false;
        switch (s.test) {
            case MTLCompareFunctionNever: break;
            case MTLCompareFunctionLess: ok = a < b; break;
            case MTLCompareFunctionEqual: ok = a == b; break;
            case MTLCompareFunctionLessEqual: ok = a <= b; break;
            case MTLCompareFunctionGreater: ok = a > b; break;
            case MTLCompareFunctionNotEqual: ok = a != b; break;
            case MTLCompareFunctionGreaterEqual: ok = a >= b; break;
            case MTLCompareFunctionAlways: ok = true; break;
        }
        uint32_t to = old;
        switch (!ok ? s.fail : deep ? s.pass : s.deepFail) {
            case MTLStencilOperationKeep: break;
            case MTLStencilOperationZero: to = 0; break;
            case MTLStencilOperationReplace: to = ref; break;
            case MTLStencilOperationIncrementClamp: to = std::min(old + 1, 255u); break;
            case MTLStencilOperationDecrementClamp: to = old ? old - 1 : 0; break;
            case MTLStencilOperationInvert: to = ~old & 255; break;
            case MTLStencilOperationIncrementWrap: to = (old + 1) & 255; break;
            case MTLStencilOperationDecrementWrap: to = (old - 1) & 255; break;
        }
        return (old & ~s.write & 255) | (to & s.write);
    };
    uint32_t wrong = 0, missed = 0, said[3] = {};
    for (int round = 0; round < 6000; ++round) @autoreleasepool {
        State s = both(randomSide(r));
        if (r() % 2) s.back = randomSide(r);
        if (r() % 2) s.depth = MTLCompareFunctionLess;
        static const uint32_t refs[] = {0, 1, 3, 14, 71, 127, 128, 200, 255};
        const uint32_t front = refs[r() % 9], back = r() % 2 ? front : refs[r() % 9];
        const uint32_t says = nm_v2_host_test_stencil_twice(make(dev, s), front, back);
        const int steps = s.depth == MTLCompareFunctionLess ? 4 : 2;
        const auto step = [&](int k, uint32_t v) { return after(k & 1 ? s.back : s.front, k & 1 ? back : front, v, !(k & 2)); };
        bool nothing = true, once = true;
        for (uint32_t v = 0; v < 256; ++v) for (int a = 0; a < steps; ++a) {
            nothing &= step(a, v) == v;
            for (int b = 0; b < steps; ++b) for (int c = 0; c < steps; ++c) {
                const auto draw = [&](uint32_t x) { return step(c, step(b, step(a, x))); };
                once &= draw(draw(v)) == draw(v);
            }
        }
        ++said[says];
        wrong += (says == 0 && !nothing) || (says == 1 && !once);
        missed += (says != 0 && nothing) || (says == 2 && once);
    }
    printf("  %u change nothing, %u the same twice, %u not; %u harmless ones not seen as such\n", said[0], said[1], said[2], missed);
    check("6000 random states: no false claim", !wrong && said[0] > 50 && said[1] > 200 && said[2] > 200);
    bool vk = true;
    for (uint32_t ref = 0; ref < 128; ++ref) vk &= nm_v2_host_test_stencil_twice(make(dev, both(kFill)), ref, ref) == 1u;
    check("VectorKit's fill with every reference from 0 to 127", vk);
}
static void randomPasses(int rounds, std::minstd_rand &r) {
    printf("== random passes\n");
    size_t gone = 0, drawn = 0, differ = 0, bad = 0, content = 0;
    for (int round = 0; round < rounds; ++round) @autoreleasepool {
        Pass p;
        std::vector<Draw> pool;
        for (int i = 0; i < 5; ++i) {
            Draw d;
            static const Side sides[] = {kFill, kFill, kPlain, kFlip, kCount, kKeep, kTests, kMasked};
            d.kind = r() % 4 ? kFlat : kPaint;
            d.state = r() % 3 ? both(sides[r() % 8]) : State{randomSide(r), randomSide(r), MTLCompareFunctionAlways, false};
            if (r() % 3 == 0) { d.state.depth = (MTLCompareFunction)(r() % 8); d.state.depthWrite = r() % 3 == 0; }
            d.ref = d.backRef = r() % 20;
            if (r() % 6 == 0) d.backRef = r() % 256;
            const float x = r() % 40, y = r() % 40;
            const float at[4] = {x, y, x + 8 + r() % 40, y + 8 + r() % 40};
            memcpy(d.rect, at, sizeof at);
            d.z = 0.1f * (1 + r() % 8);
            d.turned = r() % 3 == 0;
            if (r() % 4 == 0) d.clip = {r() % 20, r() % 20, 20 + r() % 20, 20 + r() % 20};
            if (r() % 5 == 0) d.cull = r() % 2 ? MTLCullModeBack : MTLCullModeFront;
            d.way = (Way)(r() % 3);
            if (d.way == kSamePlace) d.way = kBytes;  // the matrix of all would change under them
            pool.push_back(d);
        }
        const int n = 4 + r() % 24;
        for (int i = 0; i < n; ++i) {
            Draw d = i && r() % 2 ? p.draws.back() : pool[r() % 5];
            if (r() % 12 == 0) d.move[r() % 2] = r() % 9;
            if (r() % 12 == 0) d.ref = d.backRef = r() % 20;
            // Draws that are not alike need shapes of their own to be told apart in the command stream.
            const bool like = i && !memcmp(&d.state, &p.draws.back().state, sizeof(State)) && d.ref == p.draws.back().ref && d.backRef == p.draws.back().backRef &&
                              !memcmp(d.move, p.draws.back().move, sizeof d.move) && d.kind == p.draws.back().kind && d.sameShape(p.draws.back()) && !memcmp(&d.clip, &p.draws.back().clip, sizeof d.clip) && d.cull == p.draws.back().cull;
            if (like) { p.known.back() = d; p.draw(d); } else p.draw(d, true);
        }
        NSDictionary *got = p.end();
        const std::vector<uint32_t> left = p.left();
        std::vector<size_t> which;
        const bool order = p.match(left, which);
        const size_t out = p.draws.size() - left.size(), said = of(got, @"none") + of(got, @"same") + of(got, @"bytes");
        const std::vector<uint8_t> all = p.show(p.all());
        gone += out; drawn += p.draws.size(); content += of(got, @"bytes");
        if (!order || out != (sMode == 1 ? said : 0)) ++bad;
        else if (all != p.show(which)) ++differ;
    }
    printf("  %zu of %zu draws left out, %zu of them after a comparison of bytes\n", gone, drawn, content);
    check(std::to_string(rounds) + " random passes: color and stencil the same", !differ);
    check("what is left out is what the counters say", !bad);
    check(sMode == 1 ? "enough is left out to prove something" : "nothing is left out", sMode == 1 ? gone > drawn / 10 && content > 0 : !gone);
}
int main(int argc, char **argv) {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        const char *mode = getenv("NATIVE_METAL_DROP_REPEATS");
        sMode = mode ? atoi(mode) : 1;
        printf("NATIVE_METAL_DROP_REPEATS=%s\n", mode ?: "");
        const int rounds = argc > 1 ? atoi(argv[1]) : 1500;
        std::minstd_rand r(argc > 2 ? (unsigned)atoi(argv[2]) : 1u);
        dev = nm_v2_create_host_test_device();
        mac = MTLCreateSystemDefaultDevice();
        queue = [dev newCommandQueue];
        macQueue = [mac newCommandQueue];
        color = target(dev, MTLPixelFormatBGRA8Unorm); deep = target(dev, MTLPixelFormatDepth32Float_Stencil8);
        macColor = target(mac, MTLPixelFormatBGRA8Unorm); macDeep = target(mac, MTLPixelFormatDepth32Float_Stencil8);
        pipes[kFlat] = pipeline("stencil", kNoSideEffects, MTLColorWriteMaskNone);
        pipes[kPaint] = pipeline("color", kNoSideEffects, MTLColorWriteMaskAll);
        makeMac();
        cases();
        ways();
        proof(r);
        randomPasses(rounds, r);
        printf(sFailed ? "%d FAILED\n" : "all passed\n", sFailed);
    }
    return sFailed ? 1 : 0;
}
