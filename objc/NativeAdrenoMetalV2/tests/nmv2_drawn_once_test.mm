// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_DRAWN_ONCE: a picture that is drawn opaque and then blended over itself is drawn once. The screen must stay the same, bit for bit. The
// driver encodes a command buffer; what the GPU would draw, and with which pipeline, is read from the command stream; the Mac's own GPU then draws the
// job once as it was asked for and once like that. An Adreno 810 rounds a color to 8 bits before it blends, a Mac does not, so here a shader blends as the
// Adreno does. The color is not multiplied by the alpha, or a second layer would hardly show. That the one shader's formula is right is for test_drawn_once.cpp and nm-gpubench; this is about when it may be used. Each case that must
// stay as it is says whether the shortcut would show.
// With NM_DISABLE_SDS=1 the pipelines' registers are in the command stream; without it the stream says which prepared state a draw uses.
// Runs as a program named backboardd. Arguments: ROUNDS SEED for the random jobs. Without the variable it is on; at 0 nothing may change.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <vector>
#include "pm4_a740/pm4_a740_cabi.h"
extern "C" const char *nm_pm4_a740_last_error_detail(void);
extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" id<MTLFunction> nm_v2_host_test_make_reflected_fn(id<MTLDevice> device, const char *name, NSUInteger fnType, const uint64_t slotMask[4],
                                                             uint32_t maxSlot, BOOL fsUsesDescSet1);
extern "C" void nm_v2_host_test_set_shader(id<MTLFunction> fn, const uint8_t sourceHash[32], uint32_t reflFlags, uint32_t fetches, uint64_t textures);
extern "C" void nm_v2_host_test_set_vertex_reads(id<MTLFunction> fn, uint32_t slots, uint32_t uboSlot, uint32_t uboBytes, uint32_t writes);
extern "C" void nm_v2_host_test_set_samplers(id<MTLFunction> fn, uint32_t slots);
extern "C" void nm_v2_host_test_set_inline_samplers(id<MTLFunction> fn, uint32_t count);
extern "C" id (*nm_v2_host_test_drawn_once)(id function, uint64_t *color, BOOL *opaque);
extern "C" NSDictionary<NSString *, NSNumber *> *nm_v2_host_test_drop_counts(void);
extern "C" void nm_v2_host_test_refuse_draws(int count);
extern "C" uint64_t nm_v2_host_test_pipeline_words(id<MTLRenderPipelineState> pso, BOOL once);
extern "C" size_t nm_v2_test_last_batch(uint8_t *out, size_t cap, uint64_t about[2]);
static const uint32_t kNoSideEffects = 1u << 23;
static const uint8_t kSpc[32] = {0x46, 0xc5, 0xdf, 0xec, 0x46, 0xcc, 0x9f, 0x9e, 0xa7, 0x81, 0xc8, 0x6d, 0xd1, 0xbb, 0xbd, 0xfe,
                                 0x63, 0x21, 0x7d, 0x01, 0xc2, 0x19, 0x34, 0x49, 0x57, 0x9e, 0xd7, 0x68, 0xbb, 0x05, 0x6d, 0x6b};
static const uint8_t kGen[32] = {0xe2, 0x33, 0x2a, 0xc9, 0xde, 0xad, 0x8f, 0xf8, 0x02, 0x25, 0x1e, 0xe6, 0x45, 0xfa, 0x4e, 0x64,
                                 0xb8, 0xf9, 0xa2, 0xb3, 0xfb, 0xbd, 0x64, 0x0a, 0xc9, 0xe5, 0x00, 0x79, 0xa9, 0xe5, 0x23, 0xe8};
static int sFailed;
static bool sOn, sPrepared;
static void check(const char *what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what); sFailed += !ok; }

// First and Over are the two draws. Dark: opaque, but of another color. Clear: like First, but its alpha is not 1. Strange: like Over, and the compiler
// has no number for it. Multiply: Over with another way of blending.
enum Kind { kFill, kFirst, kOver, kDark, kClear, kStrange, kMultiply, kKinds };
enum Tex { kScreen, kSide, kPic, kPic2, kHalf, kLevels, kTexs };
enum Smp { kLinear, kLinear2, kNearest, kMixed, kAniso, kSmps };  // Linear2: another object with the same settings
static const NSUInteger N = 64;
static id<MTLDevice> dev, mac;
static id<MTLCommandQueue> queue, macQueue;
static id<MTLTexture> texs[kTexs], macTexs[kTexs];
static id<MTLSamplerState> smps[kSmps], macSmps[kSmps];
static id<MTLRenderPipelineState> pipes[2][kKinds], otherVertex, macPipes[kKinds], macOnce;
static const char *const kNames[kKinds] = {"fill", "first", "over", "dark", "clear", "strange", "multiply"};
static bool blends(int k) { return k == kOver || k == kStrange || k == kMultiply; }

static id<MTLFunction> pixels(const char *name, bool picture) {
    id<MTLFunction> f = nm_v2_host_test_make_reflected_fn(dev, name, MTLFunctionTypeFragment, nullptr, 0u, NO);
    nm_v2_host_test_set_shader(f, nullptr, kNoSideEffects, 0u, picture);
    nm_v2_host_test_set_samplers(f, picture);
    if (picture) nm_v2_host_test_set_inline_samplers(f, 2u);  // as QuartzCore's shader
    return f;
}
static id compiler(id function, uint64_t *color, BOOL *opaque) {
    NSString *n = [function name];
    *opaque = [n isEqual:@"first"] || [n isEqual:@"dark"];
    *color = [n isEqual:@"strange"] ? 0 : [n isEqual:@"dark"] ? 8 : 7;
    return pixels([n stringByAppendingString:@" once"].UTF8String, true);
}
static id<MTLRenderPipelineState> pipeline(Kind k, bool gen, const char *vertex = nullptr) {
    MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
    d.vertexFunction = nm_v2_host_test_make_reflected_fn(dev, vertex ?: gen ? "gen" : "spc", MTLFunctionTypeVertex, nullptr, 0u, NO);
    nm_v2_host_test_set_shader(d.vertexFunction, gen ? kGen : kSpc, 1u, 0u, 0ULL);
    nm_v2_host_test_set_vertex_reads(d.vertexFunction, gen ? 15u : 12u, 2u, 64u, 0u);  // buffer 3 is read as well, nobody knows how much of it
    d.fragmentFunction = pixels(kNames[k], k != kFill);
    MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[0];
    c.pixelFormat = MTLPixelFormatBGRA8Unorm;
    c.blendingEnabled = blends(k);
    c.sourceRGBBlendFactor = c.sourceAlphaBlendFactor = k == kMultiply ? MTLBlendFactorDestinationColor : MTLBlendFactorOne;
    c.destinationRGBBlendFactor = c.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
    if (!gen) {
        MTLVertexDescriptor *v = [MTLVertexDescriptor vertexDescriptor];
        const struct { MTLVertexFormat format; NSUInteger offset; } at[4] = {{MTLVertexFormatFloat4, 0}, {MTLVertexFormatFloat2, 16}, {MTLVertexFormatFloat2, 24}, {MTLVertexFormatHalf4, 32}};
        for (NSUInteger i = 0; i < 4; ++i) { v.attributes[i].format = at[i].format; v.attributes[i].offset = at[i].offset; v.attributes[i].bufferIndex = 1; }
        v.layouts[1].stride = 48;
        d.vertexDescriptor = v;
    }
    NSError *e = nil;
    id<MTLRenderPipelineState> p = [dev newRenderPipelineStateWithDescriptor:d error:&e];
    if (!p) { printf("FAIL: pipeline: %s\n", e.description.UTF8String); exit(1); }
    return p;
}
static void makeMac(void) {
    NSError *e = nil;
    id<MTLLibrary> lib = [mac newLibraryWithSource:@R"(
        #include <metal_stdlib>
        using namespace metal;
        struct V { float4 at; float2 tex, more; packed_half4 color; float2 rest; };
        struct O { float4 at [[position]]; float2 tex; half4 color; };
        vertex O vs(uint i [[vertex_id]], const device V *v [[buffer(1)]], constant float4x4 &m [[buffer(2)]], constant float4 &t [[buffer(3)]]) {
            return {m * v[i].at, v[i].tex * t.xy + t.zw, half4(v[i].color)};
        }
        #define READ O v [[stage_in]], texture2d<half> t [[texture(0)]], sampler s [[sampler(0)]]
        static half4 look(O v, texture2d<half> t, sampler s) { return t.sample(s, v.tex) * v.color; }
        static float4 steps(half4 c) { return rint(saturate(float4(c)) * 255.0f); }
        static float4 blend(float4 s, float3 l) { return float4((255.0f * s.rgb + l * (255.0f - s.a)) / 65025.0f, 1.0f); }
        fragment half4 fill(O v [[stage_in]]) { return v.color; }
        fragment float4 first(READ) { return float4(steps(look(v, t, s)).rgb / 255.0f, 1.0f); }  // a Mac rounds some half floats the other way
        fragment float4 dark(READ) { return float4(steps(look(v, t, s) * 0.5h).rgb / 255.0f, 1.0f); }
        fragment float4 clear(READ) { return steps(look(v, t, s)) / 255.0f; }
        fragment half4 plain(READ) { return look(v, t, s); }
        fragment float4 over(READ, float4 to [[color(0)]]) {  // as the Adreno: rounded, then blended
            const float4 q = steps(look(v, t, s)), d = rint(to * 255.0f);
            return float4(blend(q, d.rgb).rgb, (255.0f * q.a + d.a * (255.0f - q.a)) / 65025.0f);
        }
        fragment float4 once(READ) { const float4 q = steps(look(v, t, s)); return blend(q, q.rgb); })" options:nil error:&e];
    if (!lib) { printf("FAIL: the Mac's shaders: %s\n", e.description.UTF8String); exit(1); }
    NSArray *fs = @[@"fill", @"first", @"over", @"dark", @"clear", @"over", @"plain", @"once"];
    for (int k = 0; k <= kKinds; ++k) {
        MTLRenderPipelineDescriptor *d = [MTLRenderPipelineDescriptor new];
        d.vertexFunction = [lib newFunctionWithName:@"vs"];
        d.fragmentFunction = [lib newFunctionWithName:fs[(NSUInteger)k]];
        MTLRenderPipelineColorAttachmentDescriptor *c = d.colorAttachments[0];
        c.pixelFormat = MTLPixelFormatBGRA8Unorm;
        c.blendingEnabled = k == kMultiply;
        c.sourceRGBBlendFactor = c.sourceAlphaBlendFactor = MTLBlendFactorDestinationColor;
        c.destinationRGBBlendFactor = c.destinationAlphaBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
        (k == kKinds ? macOnce : macPipes[k]) = [mac newRenderPipelineStateWithDescriptor:d error:&e];
        if (e) { printf("FAIL: the Mac's pipeline: %s\n", e.description.UTF8String); exit(1); }
    }
}
struct Quad { float x0, y0, x1, y1; };
static const Quad kAll = {0, 0, (float)N, (float)N};
struct Vertex { float at[4], tex[2], junk[2]; __fp16 color[4]; float rest[2]; };
static_assert(sizeof(Vertex) == 48);
struct Color { float r, g, b, a; };
static const Color kOnes = {1, 1, 1, 1};
struct Numbers { float m[16], t[4]; };
enum Way { kBytes, kSame16, kPlaces };  // the matrices: setVertexBytes, one place in a buffer, or a new place each time (then also the texture's)
struct Draw { Kind kind; int target, texture, sampler; MTLScissorRect clip; MTLViewport view; size_t first, count, base; bool indexed, refused; Numbers n; long place; id<MTLRenderPipelineState> pipe; };
struct Item { size_t draw; bool once; };

struct Job {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLRenderCommandEncoder> enc = nil;
    id<MTLBuffer> vb, ib, nb;
    std::vector<Draw> draws;
    size_t vertices = 0, indices = 0, places = 0;
    int target = kScreen, sampler = kLinear;
    Way way = kBytes;
    bool gen = false, indexed = true, again = false;  // again: the corners of the draw before
    float shift = 0, junk = 0;
    Numbers n = {{2.0f / N, 0, 0, 0, 0, -2.0f / N, 0, 0, 0, 0, 1, 0, -1, 1, 0, 1}, {1.0f / (N + 2), 1.0f / (N + 2), 0, 0}};
    MTLScissorRect clip = {0, 0, N, N};
    MTLViewport view = {0, 0, (double)N, (double)N, 0, 1};
    id<MTLRenderPipelineState> instead = nil;

    Job() {
        vb = [dev newBufferWithLength:512 * sizeof(Vertex) options:0]; ib = [dev newBufferWithLength:4096 options:0]; nb = [dev newBufferWithLength:16384 options:0];
        open(kScreen);
    }
    MTLRenderPassDescriptor *pass(id<MTLTexture> to) {
        MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = to;
        rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        return rp;
    }
    void close() { [enc endEncoding]; enc = nil; }
    void open(int to) {
        if (enc) close();
        target = to;
        enc = [cb renderCommandEncoderWithDescriptor:pass(texs[to])];
    }
    Vertex *corner(size_t i) { return (Vertex *)vb.contents + i; }
    void draw(Kind kind, std::vector<Quad> quads, Color c = kOnes, int texture = kPic, bool refused = false) {
        Draw d = {kind, target, kind == kFill ? -1 : texture, sampler, clip, view, indices, quads.size() * 6, vertices, indexed, refused, n, -1, instead ?: pipes[gen][kind]};
        if (again) { d.first = draws.back().first; d.base = draws.back().base; }
        else {
            Vertex *v = corner(vertices);
            uint16_t *x = (uint16_t *)ib.contents + indices;
            for (const Quad &q : quads) {
                const float p[4][2] = {{q.x0, q.y0}, {q.x1, q.y0}, {q.x1, q.y1}, {q.x0, q.y1}};
                for (int i = 0; i < (indexed ? 4 : 6); ++i) {
                    const float *a = p[indexed ? i : (int[]){0, 1, 2, 0, 2, 3}[i]];
                    *v++ = Vertex{{a[0], a[1], 0, 1}, {a[0] + shift, a[1]}, {junk, junk}, {(__fp16)c.r, (__fp16)c.g, (__fp16)c.b, (__fp16)c.a}, {junk, 0}};
                }
            }
            for (size_t q = 0; q < quads.size(); ++q) for (uint16_t k : {0, 1, 2, 0, 2, 3}) *x++ = (uint16_t)(q * 4 + k);
            vertices += quads.size() * (indexed ? 4 : 6); indices += quads.size() * 6;
        }
        [enc setRenderPipelineState:d.pipe];
        [enc setFragmentTexture:texs[d.texture < 0 ? kPic : d.texture] atIndex:0];
        [enc setFragmentSamplerState:smps[sampler] atIndex:0];
        [enc setViewport:view];
        [enc setScissorRect:clip];
        const uint8_t config[4] = {};
        if (gen) [enc setVertexBytes:config length:4 atIndex:0];
        [enc setVertexBytes:n.t length:sizeof n.t atIndex:3];
        if (way == kBytes) [enc setVertexBytes:n.m length:sizeof n.m atIndex:2];
        else {
            if (way == kPlaces || !places) { memcpy((uint8_t *)nb.contents + 256 * places, n.m, sizeof n.m); places += 1; }
            d.place = (long)(256 * (places - 1));
            [enc setVertexBuffer:nb offset:(NSUInteger)d.place atIndex:2];
        }
        [enc setVertexBuffer:vb offset:0 atIndex:1];
        if (indexed) [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:d.count indexType:MTLIndexTypeUInt16 indexBuffer:ib indexBufferOffset:d.first * 2
                                  instanceCount:1 baseVertex:(NSInteger)d.base baseInstance:0];
        else [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:d.base vertexCount:d.count];
        draws.push_back(d);
    }
    NSDictionary<NSString *, NSNumber *> *end() {
        if (enc) close();
        [cb commit]; [cb waitUntilCompleted];
        return nm_v2_host_test_drop_counts();
    }
    // What the GPU gets, in this order; `once`: with the pipeline that draws once. Draws with the same corners are told apart by their order.
    std::vector<Item> left() {
        uint64_t about[2];
        std::vector<uint8_t> batch(nm_v2_test_last_batch(nullptr, 0, about));
        nm_v2_test_last_batch(batch.data(), batch.size(), about);
        NmPm4EmitConfig config = {};
        config.max_dwords_per_ib = 1000000; config.max_bo_refs_per_ib = 65536; config.max_relocs_per_ib = 1048576; config.max_segments = 128;
        config.chip_id = (uint32_t)about[1];
        NmPm4SegmentedResult pm4 = {};
        const int status = (int)nm_pm4_a740_emit_batch_inprocess(batch.data(), batch.size(), about[0], &config, &pm4);
        if (status) { printf("FAIL: the command stream: %d %s\n", status, nm_pm4_a740_last_error_detail()); exit(1); }
        const std::vector<uint32_t> s(pm4.words, pm4.words + pm4.word_count);
        nm_pm4_a740_result_free(&pm4);
        std::map<uint32_t, uint32_t> reg;
        uint64_t prepared = 0;
        std::vector<Item> out;
        for (size_t i = 0; i < s.size();) {
            const uint32_t type = s[i] >> 28, op = s[i] >> 16 & 0x7f;
            const size_t count = type == 7 ? s[i] & 0x3fff : s[i] & 0x7f;
            if (type != 7 && type != 4) { printf("FAIL: not a packet at %zu: %08x\n", i, s[i]); exit(1); }
            if (type == 4) for (size_t k = 0; k < count; ++k) reg[(s[i] >> 8 & 0x3ffff) + (uint32_t)k] = s[i + 1 + k];
            if (type == 7 && op == 0x5c) for (size_t k = 0; k + 1 < count; k += 2) reg[s[i + 1 + k] & 0x3ffff] = s[i + 2 + k];  // CP_CONTEXT_REG_BUNCH
            if (type == 7 && op == 0x43) for (size_t k = 1; k + 2 < count + 1; k += 3) {  // CP_SET_DRAW_STATE, group 0 is the pipeline
                if (s[i + k] & 1u << 18) prepared = 0;
                else if (s[i + k] >> 24 == 0) prepared = s[i + k] & 1u << 17 ? 0 : s[i + k + 1] | (uint64_t)s[i + k + 2] << 32;
            }
            const bool withIndex = type == 7 && op == 0x38 && count == 7;
            if (withIndex || (type == 7 && op == 0x38 && count == 3)) {
                const uint64_t at = withIndex ? (s[i + 5] | (uint64_t)s[i + 6] << 32) - ib.gpuAddress : 0;
                const bool blended = reg[0x8865] & 1;
                for (size_t d = out.empty() ? 0 : out.back().draw + 1; d < draws.size(); ++d) {
                    const Draw &a = draws[d];
                    if (a.refused || a.indexed != withIndex || (withIndex ? at != a.first * 2 : s[i + 3] != a.count)) continue;
                    // Prepared states name the pipeline. Registers only say whether it blends: one of the kinds that do is the one draw if it does not.
                    bool once = blends(a.kind) && !blended;
                    if (sPrepared) {
                        once = prepared && prepared == nm_v2_host_test_pipeline_words(a.pipe, YES);
                        if (!prepared || (!once && prepared != nm_v2_host_test_pipeline_words(a.pipe, NO))) continue;  // the next one with these corners
                    } else if (blended != blends(a.kind) && !once) continue;
                    else if ((reg[0xa989] & 1) != blended) { printf("  draw %zu: RB_BLEND_CNTL %08x SP_BLEND_CNTL %08x\n", d, reg[0x8865], reg[0xa989]); sFailed += 1; }
                    out.push_back({d, once});
                    break;
                }
            }
            i += count + 1;
        }
        return out;
    }
    std::vector<Item> asked() { std::vector<Item> a; for (size_t i = 0; i < draws.size(); ++i) if (!draws[i].refused) a.push_back({i, false}); return a; }
    std::vector<uint32_t> show(const std::vector<Item> &which) {  // the screen and then the side picture
        id<MTLBuffer> v = [mac newBufferWithBytes:vb.contents length:vb.length options:0], x = [mac newBufferWithBytes:ib.contents length:ib.length options:0];
        id<MTLCommandBuffer> c = [macQueue commandBuffer];
        for (int to : {kScreen, kSide}) {
            MTLRenderPassDescriptor *rp = pass(macTexs[to]);
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.4, 0.6, 0.8);
            [[c renderCommandEncoderWithDescriptor:rp] endEncoding];
        }
        for (const Item &i : which) {
            const Draw &d = draws[i.draw];
            id<MTLRenderCommandEncoder> e = [c renderCommandEncoderWithDescriptor:pass(macTexs[d.target])];
            [e setRenderPipelineState:i.once ? macOnce : macPipes[d.kind]];
            [e setScissorRect:d.clip];
            [e setViewport:d.view];
            [e setVertexBuffer:v offset:0 atIndex:1];
            [e setVertexBytes:d.place < 0 ? (const void *)d.n.m : (const uint8_t *)nb.contents + d.place length:sizeof d.n.m atIndex:2];
            [e setVertexBytes:d.n.t length:sizeof d.n.t atIndex:3];
            [e setFragmentTexture:macTexs[d.texture < 0 ? kPic : d.texture] atIndex:0];
            [e setFragmentSamplerState:macSmps[d.sampler] atIndex:0];
            if (d.indexed) [e drawIndexedPrimitives:MTLPrimitiveTypeTriangle indexCount:d.count indexType:MTLIndexTypeUInt16 indexBuffer:x indexBufferOffset:d.first * 2
                                      instanceCount:1 baseVertex:(NSInteger)d.base baseInstance:0];
            else [e drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:d.base vertexCount:d.count];
            [e endEncoding];
        }
        [c commit]; [c waitUntilCompleted];
        if (c.status != MTLCommandBufferStatusCompleted) { printf("FAIL: the Mac's GPU: %s\n", c.error.description.UTF8String); exit(1); }
        std::vector<uint32_t> px(N * N * 2);
        for (int to : {kScreen, kSide}) [macTexs[to] getBytes:&px[(size_t)to * N * N] bytesPerRow:N * 4 fromRegion:MTLRegionMake2D(0, 0, N, N) mipmapLevel:0];
        return px;
    }
};
static uint64_t of(NSDictionary<NSString *, NSNumber *> *d, NSString *k) { return d[k].unsignedLongLongValue; }
static void say(NSDictionary *got) {
    printf("  ");
    for (NSString *k in @[@"once", @"onceasked", @"oncebound", @"onceshader", @"oncelate", @"onceplace", @"removed", @"unread"]) printf("%s %llu ", k.UTF8String, of(got, k));
    printf("\n");
}
enum Expect { kOnce, kWouldShow, kSame };  // or both stay: and the shortcut would give another picture, or the same one
// The two draws are `below` and `over`. `why`: the counter that has to say why they stay.
static void expect(const char *what, Job &j, Expect want, NSString *why = nil, size_t below = 0, size_t over = 1) {
    NSDictionary *got = j.end();
    const std::vector<Item> left = j.left(), asked = j.asked();
    bool there = false, once = false, others = true;
    for (const Item &i : left) { there |= i.draw == below; if (i.draw == over) once = i.once; else others &= !i.once; }
    std::vector<Item> swapped;
    for (const Item &i : asked) if (i.draw != below) swapped.push_back({i.draw, i.draw == over});
    const std::vector<uint32_t> want0 = j.show(asked);
    const bool shows = want0 != j.show(swapped), same = want0 == j.show(left), yes = want == kOnce && sOn;
    const bool said = !sOn ? !of(got, @"onceasked") : yes ? of(got, @"onceasked") == 1 : why ? of(got, why) == 1 : !of(got, @"onceasked");
    const bool ok = same && others && said && once == yes && there == !yes && left.size() == asked.size() - yes && of(got, @"once") == yes && shows == (want == kWouldShow) &&
                    j.cb.status == MTLCommandBufferStatusCompleted;
    if (!ok) {
        printf("  the first %s, the second %s, %zu of %zu draws, screen %s; the shortcut %s, status %ld\n", there ? "there" : "gone", once ? "drawn once" : "blended", left.size(), asked.size(),
               same ? "the same" : "DIFFERENT", shows ? "would show" : "would not show", (long)j.cb.status);
        say(got);
    }
    check(what, ok);
}
static void cases(void) {
    printf("== drawn once\n");
    { Job j; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); expect("a picture over itself", j, kOnce); }
    { Job j; j.gen = true; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); expect("the shader that reads the corners itself", j, kOnce); }
    { Job j; j.draw(kFirst, {{3, 4, 30, 40}}); j.draw(kOver, {{3, 4, 30, 40}}); expect("a part of the screen", j, kOnce); }
    { Job j; j.draw(kFirst, {{-1, -1, 65.5f, 65.25f}}); j.draw(kOver, {{-1, -1, 65.5f, 65.25f}}); expect("it reaches beyond the screen", j, kOnce); }
    { Job j; j.shift = .37f; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); expect("it is filtered", j, kOnce); }
    { Job j; j.draw(kFirst, {kAll}, {.5f, .7f, .9f, .6f}); j.draw(kOver, {kAll}, {.5f, .7f, .9f, .6f}); expect("its color is changed", j, kOnce); }
    // Registers alone cannot tell which of two draws with the same indices is there.
    if (sPrepared) { Job j; j.indexed = false; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); expect("without indices", j, kOnce); }
    if (sPrepared) { Job j; j.draw(kFirst, {kAll}); j.again = true; j.draw(kOver, {kAll}); expect("both with the same corners", j, kOnce); }
    { Job j; j.junk = 5; j.draw(kFirst, {kAll}); j.junk = 7; j.draw(kOver, {kAll}); expect("something else in what nobody reads", j, kOnce); }
    { Job j; j.way = kSame16; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); expect("one matrix in a buffer", j, kOnce); }
    { Job j; j.way = kPlaces; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); expect("the same matrix at two places", j, kOnce); }
    { Job j; j.draw(kFirst, {kAll}); j.sampler = kLinear2; j.draw(kOver, {kAll}); expect("another sampler with the same settings", j, kOnce); }
    { Job j; j.draw(kFirst, {{0, 0, 40, 40}}); j.draw(kOver, {{0, 0, 40, 40}}); j.draw(kOver, {{5, 5, 50, 50}}, kOnes, kPic2); expect("something above", j, kOnce); }
    { Job j; j.draw(kFill, {{0, 0, 64, 20}}, {0, .5f, 0, 1}); j.draw(kFirst, {{0, 10, 64, 50}}); j.draw(kOver, {{0, 10, 64, 50}}); expect("something below", j, kOnce, nil, 1, 2); }
    { Job j; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); j.draw(kOver, {kAll}); expect("blended twice: the first two", j, kOnce); }
    { Job j; j.draw(kFirst, {kAll}); j.draw(kOver, {{0, 0, 64, 60}}); j.corner(6)->at[1] = j.corner(7)->at[1] = 64; j.corner(6)->tex[1] = j.corner(7)->tex[1] = 64;
      expect("the corners become the same before the commit", j, kOnce); }

    printf("== the corners\n");
    { Job j; j.draw(kFirst, {kAll}); j.draw(kOver, {{0, 0, 64, 63}}); expect("one row smaller", j, kWouldShow, @"onceplace"); }
    { Job j; j.draw(kFirst, {{0, 0, 63, 64}}); j.draw(kOver, {kAll}); expect("one column larger", j, kWouldShow, @"onceplace"); }
    { Job j; j.draw(kFirst, {kAll}); j.shift = 1; j.draw(kOver, {kAll}); expect("shifted by a texel", j, kWouldShow, @"onceplace"); }
    { Job j; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}, {1, 1, 1, .5f}); expect("another alpha: the compiler's formula would even be right", j, kSame, @"onceplace"); }
    { Job j; j.draw(kFirst, {kAll}, {1, .5f, 1, 1}); j.draw(kOver, {kAll}); expect("another color", j, kWouldShow, @"onceplace"); }
    { Job j; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); j.corner(6)->color[1] = .25f; expect("one corner becomes another color before the commit", j, kWouldShow, @"onceplace"); }
    { Job j; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); j.corner(2)->tex[0] = 9; expect("one corner of the first becomes another place", j, kWouldShow, @"onceplace"); }
    { Job j; j.draw(kFirst, {kAll}, {INFINITY, 1, 1, 1}); j.draw(kOver, {kAll}, {INFINITY, 1, 1, 1}); NSDictionary *got = j.end();
      check("a color without an end", !of(got, @"once") && of(got, @"onceplace") == sOn && j.left().size() == 2); }
    { Job j; j.draw(kFirst, {kAll}); j.again = true; j.draw(kOver, {kAll}); uint16_t *x = (uint16_t *)j.ib.contents; x[3] = 0; x[4] = 1; x[5] = 2;
      expect("a triangle twice", j, kWouldShow, @"onceplace"); }
    { Job j; j.draw(kFirst, {{0, 0, 40, 64}, {20, 0, 64, 64}}); j.draw(kOver, {{0, 0, 40, 64}, {20, 0, 64, 64}}); expect("two rectangles, one on the other", j, kWouldShow); }
    { Job j; j.draw(kFirst, {{0, 0, 30, 64}, {30, 0, 64, 64}}); j.draw(kOver, {{0, 0, 30, 64}, {30, 0, 64, 64}}); expect("two rectangles side by side: not looked at", j, kSame); }

    printf("== what is bound\n");
    { Job j; j.draw(kFirst, {kAll}, kOnes, kPic2); j.draw(kOver, {kAll}); expect("another picture", j, kWouldShow); }
    { Job j; j.shift = .4f; j.draw(kFirst, {kAll}); j.sampler = kNearest; j.draw(kOver, {kAll}); expect("another sampler", j, kWouldShow, @"oncebound"); }
    { Job j; j.sampler = kMixed; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); expect("one filter to make larger and one to make smaller", j, kSame, @"oncebound"); }
    { Job j; j.sampler = kAniso; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); expect("an anisotropic sampler", j, kSame, @"oncebound"); }
    { Job j; j.draw(kFirst, {kAll}, kOnes, kHalf); j.draw(kOver, {kAll}, kOnes, kHalf); expect("a picture with half floats", j, kSame, @"oncebound"); }
    { Job j; j.draw(kFirst, {kAll}, kOnes, kLevels); j.draw(kOver, {kAll}, kOnes, kLevels); expect("a picture with levels", j, kSame, @"oncebound"); }
    { Job j; j.draw(kFirst, {kAll}); j.n.t[2] = .1f; j.draw(kOver, {kAll}); expect("another matrix of the texture", j, kWouldShow, @"oncebound"); }
    { Job j; j.draw(kFirst, {kAll}); j.n.m[12] = -.9f; j.draw(kOver, {kAll}); expect("another matrix", j, kWouldShow, @"oncebound"); }
    { Job j; j.way = kPlaces; j.draw(kFirst, {kAll}); j.n.m[12] = -.9f; j.draw(kOver, {kAll}); expect("another matrix in a buffer", j, kWouldShow, @"onceplace"); }
    { Job j; j.way = kPlaces; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); ((float *)j.nb.contents)[13] = .8f; expect("the first matrix changes before the commit", j, kWouldShow, @"onceplace"); }
    { Job j; j.draw(kFirst, {kAll}); j.clip = {0, 0, 50, 64}; j.draw(kOver, {kAll}); expect("another scissor", j, kWouldShow, @"oncebound"); }
    { Job j; j.draw(kFirst, {kAll}); j.view.width = 60; j.draw(kOver, {kAll}); expect("another viewport", j, kWouldShow, @"oncebound"); }
    { Job j; j.instead = otherVertex; j.draw(kFirst, {kAll}); j.instead = nil; j.draw(kOver, {kAll}); expect("another vertex shader", j, kSame, @"oncebound"); }

    printf("== the pixel shaders\n");
    { Job j; j.draw(kDark, {kAll}); j.draw(kOver, {kAll}); expect("the first makes another color", j, kWouldShow, @"onceshader"); }
    { Job j; j.draw(kClear, {kAll}); j.draw(kOver, {kAll}); expect("the first is not opaque", j, kWouldShow, @"onceshader"); }
    { Job j; j.draw(kFirst, {kAll}); j.draw(kStrange, {kAll}); expect("the compiler does not know the second", j, kSame, @"onceshader"); }
    { Job j; j.draw(kFirst, {kAll}); j.draw(kMultiply, {kAll}); expect("another way of blending", j, kWouldShow); }
    { Job j; j.draw(kOver, {kAll}); j.draw(kOver, {kAll}); expect("the first blends as well", j, kWouldShow); }

    printf("== in between\n");
    { Job j; j.draw(kFirst, {kAll}); j.draw(kFill, {{5, 5, 9, 9}}, {0, 1, 0, 1}); j.draw(kOver, {kAll}); expect("something is drawn on the first", j, kWouldShow, nil, 0, 2); }
    { Job j; j.draw(kFirst, {kAll}); j.open(kSide); j.draw(kFirst, {{0, 0, 9, 9}}, kOnes, kScreen); j.open(kScreen); j.draw(kOver, {kAll}); expect("another pass that reads the screen", j, kWouldShow, nil, 0, 2); }
    { Job j; j.draw(kFirst, {kAll}); j.open(kScreen); j.draw(kOver, {kAll}); expect("another pass on the same screen: not looked at", j, kSame); }
    { Job j; j.draw(kFirst, {kAll}); id<MTLBuffer> args = [dev newBufferWithLength:64 options:0]; [j.enc drawPrimitives:MTLPrimitiveTypeTriangle indirectBuffer:args indirectBufferOffset:0];
      j.draw(kOver, {kAll}); NSDictionary *got = j.end(); check("an indirect draw", !of(got, @"once") && !of(got, @"onceasked")); }
    { Job j; id<MTLBuffer> count = [dev newBufferWithLength:64 options:0]; j.close(); MTLRenderPassDescriptor *rp = j.pass(texs[kScreen]); rp.visibilityResultBuffer = count;
      j.enc = [j.cb renderCommandEncoderWithDescriptor:rp]; [j.enc setVisibilityResultMode:MTLVisibilityResultModeCounting offset:0]; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll});
      NSDictionary *got = j.end(); check("somebody counts the pixels", !of(got, @"once") && !of(got, @"onceasked")); }
    { Job j; j.draw(kFirst, {kAll}); nm_v2_host_test_refuse_draws(1); j.draw(kFill, {{0, 0, 40, 40}}, kOnes, kPic, true); j.draw(kOver, {kAll}); expect("the driver refused something in between: not looked at", j, kSame, nil, 0, 2); }
    { Job j; j.close(); id<MTLBuffer> from = [dev newBufferWithLength:4096 options:0]; id<MTLBlitCommandEncoder> b = [j.cb blitCommandEncoder];
      [b copyFromBuffer:from sourceOffset:0 toBuffer:j.vb destinationOffset:j.vb.length - 64 size:64]; [b endEncoding]; j.open(kScreen);
      j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); expect("the GPU writes into the buffer with the corners", j, kSame, @"onceplace"); }

    printf("== what else is taken out\n");
    { Job j; j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); j.draw(kFirst, {kAll}, kOnes, kPic2); NSDictionary *got = j.end(); const std::vector<Item> left = j.left();
      check("both are hidden: neither is drawn", left.size() == 1 && left[0].draw == 2 && !of(got, @"once") && of(got, @"removed") == 2 && j.show(left) == j.show(j.asked())); }
    { Job j; j.draw(kFill, {kAll}); j.draw(kFirst, {kAll}); j.draw(kOver, {kAll}); NSDictionary *got = j.end(); const std::vector<Item> left = j.left();
      check("a fill below goes as before", left.size() == (sOn ? 1 : 2) && of(got, @"once") == sOn && of(got, @"removed") == 1 && j.show(left) == j.show(j.asked())); }
}
static void compare(int rounds, unsigned seed) {
    std::mt19937 rnd(seed);
    auto upTo = [&](uint32_t n) { return (uint32_t)(rnd() % n); };
    int wrong = 0, visible = 0;
    uint64_t onces = 0, asked = 0, removed = 0;
    for (int round = 0; round < rounds && wrong < 5; ++round) @autoreleasepool {
        Job j;
        const Quad common[4] = {kAll, {0, 0, 64, 40}, {8, 8, 56, 56}, {-1, -1, 66, 66}};
        Quad q = kAll;
        Color c = kOnes;
        int texture = kPic;
        j.gen = upTo(2); j.way = (Way)upTo(3);
        for (uint32_t n = 2 + upTo(7); n; --n) {
            if (!upTo(12)) j.open(upTo(3) ? kScreen : kSide);
            // Mostly the same as before, often with one thing changed.
            const bool second = !j.draws.empty() && j.draws.back().kind == kFirst && upTo(4);
            const uint32_t change = second && upTo(3) ? 20 : upTo(20);
            const Numbers old = j.n;
            if (!second && !upTo(4)) { q = common[upTo(4)]; j.shift = upTo(2) ? 0 : .4f; }
            if (change == 0) (upTo(2) ? q.x0 : q.y1) += upTo(2) ? 1 : -.5f;
            if (change == 1) j.shift += 1;
            if (change == 2) c = {upTo(2) ? 1 : .5f, 1, .75f, upTo(2) ? 1 : .5f};
            if (change == 3) texture = upTo(3) ? kPic2 : kHalf;
            if (change == 4) j.sampler = (int)upTo(kSmps);
            if (change == 5) j.clip = {upTo(3), 0, 50 + upTo(10), 64};
            if (change == 6 && j.way != kSame16) j.n.m[12] += .1f;
            if (change == 7) j.n.t[3] += .01f;
            if (change == 8) j.gen = !j.gen;
            if (change == 9) { c = kOnes; texture = kPic; j.sampler = kLinear; j.clip = {0, 0, N, N}; }
            if (change == 10 && !j.gen) j.instead = otherVertex;
            static const Kind often[12] = {kFirst, kFirst, kFirst, kFirst, kOver, kOver, kOver, kOver, kDark, kStrange, kMultiply, kFill};
            const Kind kind = second ? kOver : often[upTo(12)];
            if (j.instead) j.draw(kFirst, {q}, c, texture); else j.draw(kind, {q}, c, texture);
            j.instead = nil;
            if (change == 6 || change == 7) j.n = old;
        }
        if (!upTo(6)) { Vertex *v = j.corner(upTo((uint32_t)j.vertices)); if (upTo(2)) v->tex[1] += 3; else v->color[2] = .3f; }
        NSDictionary *got = j.end();
        const std::vector<Item> left = j.left(), all = j.asked();
        size_t once = 0;
        for (const Item &i : left) once += i.once;
        const std::vector<uint32_t> want = j.show(all);
        const bool same = want == j.show(left), counts = once == of(got, @"once") && left.size() == all.size() - of(got, @"removed") - of(got, @"once");
        if (!same || !counts || j.cb.status != MTLCommandBufferStatusCompleted) {
            wrong += 1;
            printf("  round %d: %s, %zu of %zu draws, %zu once\n", round, same ? "the same" : "DIFFERENT", left.size(), all.size(), once);
            say(got);
            for (size_t i = 0; i < j.draws.size(); ++i) printf("    %zu %s target %d texture %d\n", i, kNames[j.draws[i].kind], j.draws[i].target, j.draws[i].texture);
        }
        onces += once; asked += of(got, @"onceasked"); removed += of(got, @"removed");
        if (once) {  // blended, but without the first: does it show?
            std::vector<Item> half = left;
            for (Item &i : half) i.once = false;
            visible += want != j.show(half);
        }
    }
    printf("random jobs: %d, %llu pictures drawn once of %llu asked, %llu other draws gone, %d jobs would show a fault\n", rounds, onces, asked, removed, visible);
    check("random jobs: the same picture", !wrong);
    check("random jobs: they say something", !sOn ? !onces && !asked : (int)onces > rounds / 4 && visible > rounds / 8 && asked > onces + (uint64_t)rounds / 8);
}
int main(int argc, char **argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    sOn = strcmp(getenv("NATIVE_METAL_DRAWN_ONCE") ?: "", "0") != 0;
    sPrepared = strcmp(getenv("NM_DISABLE_SDS") ?: "", "1") != 0;
    setenv("NATIVE_METAL_DROP_HIDDEN", "4", 1);
    setenv("NM_MOCK_CHIP_ID", "44010000", 1);
    nm_v2_host_test_drawn_once = compiler;
    @autoreleasepool {
        dev = nm_v2_create_host_test_device(); queue = [dev newCommandQueue];
        mac = MTLCreateSystemDefaultDevice(); macQueue = [mac newCommandQueue];
        if (!mac) { printf("FAIL: this Mac has no GPU to draw with\n"); return 1; }
        printf("the switch at %d, %s, drawn by %s\n", sOn, sPrepared ? "prepared states" : "registers in the stream", mac.name.UTF8String);
        std::minstd_rand r(3);
        for (int t = 0; t < kTexs; ++t) {
            const NSUInteger n = t <= kSide ? N : N + 2;
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:t == kHalf ? MTLPixelFormatRGBA16Float : MTLPixelFormatBGRA8Unorm width:n height:n mipmapped:t == kLevels];
            d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            d.storageMode = MTLStorageModePrivate; texs[t] = [dev newTextureWithDescriptor:d];
            d.storageMode = MTLStorageModeShared; macTexs[t] = [mac newTextureWithDescriptor:d];
            std::vector<uint8_t> px(n * n * 4); std::vector<__fp16> half(n * n * 4);
            for (size_t i = 0; i < px.size(); ++i) { px[i] = (uint8_t)(r() >> 7); half[i] = (__fp16)(px[i] / 255.0f); }
            [macTexs[t] replaceRegion:MTLRegionMake2D(0, 0, n, n) mipmapLevel:0 withBytes:t == kHalf ? (void *)half.data() : px.data() bytesPerRow:n * (t == kHalf ? 8 : 4)];
        }
        for (int s = 0; s < kSmps; ++s) {
            MTLSamplerDescriptor *d = [MTLSamplerDescriptor new];
            d.minFilter = s == kNearest ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
            d.magFilter = s == kNearest || s == kMixed ? MTLSamplerMinMagFilterNearest : MTLSamplerMinMagFilterLinear;
            d.maxAnisotropy = s == kAniso ? 4 : 1;
            macSmps[s] = [mac newSamplerStateWithDescriptor:d];
            if (s == kLinear2) d.label = @"another";
            smps[s] = [dev newSamplerStateWithDescriptor:d];
        }
        for (int g = 0; g < 2; ++g) for (int k = 0; k < kKinds; ++k) pipes[g][k] = pipeline((Kind)k, g);
        otherVertex = pipeline(kFirst, false, "another");
        makeMac();
        cases();
        compare(argc > 1 ? atoi(argv[1]) : 1500, argc > 2 ? (unsigned)atoi(argv[2]) : 7u);
    }
    printf(sFailed ? "DRAWN ONCE TEST FAILED: %d\n" : "DRAWN ONCE TEST PASSED\n", sFailed);
    return sFailed != 0;
}
