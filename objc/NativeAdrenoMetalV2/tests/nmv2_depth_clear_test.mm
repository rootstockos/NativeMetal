// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_A810_DEPTH_UBWC: which depth buffers are compressed (memoryless ones of 16 bits, on the A810, and no others), and that a pass which clears one
// lets the resolve engine do it. The last pass is made like the wallpaper's: 4 samples asked for, resolved into a surface, the depth cleared to 0 and forgotten.
// Built for the A810 and run by tools/run_objc_tests.py without the variable and with 0 and 1. Reads the command stream; nothing is drawn.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "native_metal/command_batch.h"
#include "pm4_a740/pm4_a740_cabi.h"

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" uint16_t nm_v2_host_test_texture_layout(id<MTLTexture> tex);
extern "C" void nm_v2_test_forget_batches(void);
extern "C" size_t nm_v2_test_batch(uint32_t at, uint8_t *to, size_t room, uint64_t about[2]);
extern "C" const char *nm_pm4_a740_last_error_detail(void);

static int sFailed;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static void check(const std::string &what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str()); sFailed += !ok; }

// How often the resolve engine clears a depth buffer in the command buffers made since the last call, and how often a compressed one is drawn to.
struct Seen { uint32_t clears = 0, compressed = 0, passes = 0; };
static Seen engine(void) {
    Seen seen;
    uint64_t about[2];
    for (uint32_t n = 0; size_t size = nm_v2_test_batch(n, nullptr, 0, about); ++n) {
        std::vector<uint8_t> bytes(size);
        nm_v2_test_batch(n, bytes.data(), size, about);
        NmPm4EmitConfig config = {};
        config.max_dwords_per_ib = 1000000; config.max_bo_refs_per_ib = 65536; config.max_relocs_per_ib = 1048576; config.max_segments = 128;
        config.chip_id = (uint32_t)about[1];
        NmPm4SegmentedResult pm4 = {};
        const NmPm4OqConfig counting = {0x7000000000ull, 65536, 0, {}};
        const int status = (int)nm_pm4_a740_emit_batch_inprocess_with_oq(bytes.data(), size, about[0], &config, &counting, &pm4);
        if (status) { check(std::string("the command stream: ") + nm_pm4_a740_last_error_detail(), false); continue; }
        bool deep = false;
        for (size_t i = 0; i < pm4.word_count;) {
            const uint32_t w = pm4.words[i];
            const size_t length = w >> 28 == 7 ? w & 0x3fff : w & 0x7f;
            if (w >> 28 == 4) for (size_t k = 0; k < length; ++k) {
                const uint32_t reg = (w >> 8 & 0x3ffff) + (uint32_t)k, v = pm4.words[i + 1 + k];
                if (reg == 0x88e3) deep = (v & 8) != 0;  // RB_RESOLVE_OPERATION
                if (reg == 0x8872) {  // RB_DEPTH_BUFFER_INFO: format, compressed
                    seen.passes += (v & 7) != 0; seen.compressed += (v & 7) != 0 && (v & 0x80); }
            }
            if (w >> 28 == 7 && (w >> 16 & 0x7f) == 0x46 && (pm4.words[i + 1] & 0xff) == 30) seen.clears += deep;  // CP_EVENT_WRITE7, CCU_RESOLVE
            i += length + 1;
        }
        nm_pm4_a740_result_free(&pm4);
    }
    nm_v2_test_forget_batches();
    return seen;
}

static id<MTLTexture> texture(MTLPixelFormat format, NSUInteger w, NSUInteger h, MTLStorageMode mode, NSUInteger samples = 1, MTLTextureUsage use = MTLTextureUsageRenderTarget) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.textureType = samples > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    d.sampleCount = samples; d.usage = use; d.storageMode = mode;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d];
    if (!t) abort();
    return t;
}
static id<MTLTexture> surface(size_t w, size_t h) {
    const size_t row = (w * 4 + 255) & ~(size_t)255;
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @(row),
        (id)kIOSurfaceAllocSize: @(row * h), (id)kIOSurfacePixelFormat: @((unsigned)'BGRA')});
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget; d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = s ? [dev newTextureWithDescriptor:d iosurface:s plane:0] : nil;
    if (!t) abort();
    return t;
}
struct Pass { MTLLoadAction load = MTLLoadActionClear; NSUInteger w = 0, h = 0; int times = 1; };
static Seen drawn(id<MTLTexture> color, id<MTLTexture> resolve, id<MTLTexture> depth, const Pass &how = {}) {
    (void)engine();
    MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
    p.colorAttachments[0].texture = color;
    p.colorAttachments[0].resolveTexture = resolve;
    p.colorAttachments[0].loadAction = MTLLoadActionClear;
    p.colorAttachments[0].storeAction = resolve ? MTLStoreActionMultisampleResolve : MTLStoreActionStore;
    p.depthAttachment.texture = depth;
    p.depthAttachment.loadAction = how.load;
    p.depthAttachment.storeAction = MTLStoreActionDontCare;
    p.depthAttachment.clearDepth = 0;
    p.renderTargetWidth = how.w; p.renderTargetHeight = how.h;
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    for (int i = 0; i < how.times; ++i) [[cb renderCommandEncoderWithDescriptor:p] endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) check(cb.error.description.UTF8String, false);
    return engine();
}
static std::string told(const Seen &s) { return " (" + std::to_string(s.clears) + " clears, " + std::to_string(s.compressed) + " of " + std::to_string(s.passes) + " compressed)"; }

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const char *e = getenv("NATIVE_METAL_A810_DEPTH_UBWC"), *f = getenv("NATIVE_METAL_A810_FAST_CLEAR");
    const bool on = !(e && !strcmp(e, "0"));
    const uint32_t fast = on && !(f && !strcmp(f, "0"));
    @autoreleasepool {
        dev = nm_v2_create_host_test_device();
        queue = [dev newCommandQueue];
        const MTLStorageMode gone = MTLStorageModeMemoryless, kept = MTLStorageModePrivate;
        const auto compressed = [](id<MTLTexture> t) { return nm_v2_host_test_texture_layout(t) == NM_LAYOUT_UBWC_4; };
        id<MTLTexture> depth = texture(MTLPixelFormatDepth16Unorm, 1170, 2592, gone);
        check("a memoryless depth buffer of 16 bits is compressed unless the switch says no", compressed(depth) == on);
        check("again, from the pool of released ones", compressed(texture(MTLPixelFormatDepth16Unorm, 1170, 2592, gone)) == on);
        check("one that stays: never", !compressed(texture(MTLPixelFormatDepth16Unorm, 1170, 2592, kept)));
        check("one that a shader reads: never", !compressed(texture(MTLPixelFormatDepth16Unorm, 1170, 2592, kept, 1, MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead)));
        check("one of 32 bits: never", !compressed(texture(MTLPixelFormatDepth32Float, 1170, 2592, gone)));
        check("one with a stencil: never", !compressed(texture(MTLPixelFormatDepth32Float_Stencil8, 1170, 2592, gone)));
        id<MTLTexture> color = texture(MTLPixelFormatBGRA8Unorm, 1170, 2592, kept), screen = surface(1170, 2592);

        Seen s = drawn(screen, nil, depth);
        check("cleared: once by the resolve engine" + told(s), s.clears == fast && s.passes == 1 && s.compressed == on);
        s = drawn(color, nil, depth, {.times = 3});
        check("three passes in a row" + told(s), s.clears == 3 * fast && s.passes == 3 && s.compressed == 3 * on);
        s = drawn(color, nil, depth, {.load = MTLLoadActionDontCare});
        check("not cleared: nothing for the engine" + told(s), s.clears == 0 && s.compressed == on);
        s = drawn(color, nil, depth, {.w = 600, .h = 900});
        check("only a part is cleared: not by the engine" + told(s), s.clears == 0 && s.compressed == on);
        s = drawn(color, nil, texture(MTLPixelFormatDepth16Unorm, 1170, 2592, kept));
        check("one that stays, cleared: as before" + told(s), s.clears == 0 && s.compressed == 0 && s.passes == 1);

        id<MTLTexture> deep = texture(MTLPixelFormatDepth16Unorm, 1170, 2592, gone, 4), many = texture(MTLPixelFormatBGRA8Unorm_sRGB, 1170, 2592, gone, 4);
        check("4 samples asked for, drawn with one: compressed too", compressed(deep) == on);
        s = drawn(many, screen, deep);
        check("the wallpaper's pass" + told(s), s.clears == fast && s.passes == 1 && s.compressed == on);
    }
    printf(sFailed ? "DEPTH CLEAR TEST FAILED: %d\n" : "DEPTH CLEAR TEST PASSED\n", sFailed);
    return sFailed != 0;
}
