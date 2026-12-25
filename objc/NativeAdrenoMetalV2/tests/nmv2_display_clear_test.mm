// SPDX-License-Identifier: BSD-2-Clause-Patent
// No fast clear for a picture the display reads: every compressed screen buffer (twin) of the render server, in both directions, after a change of
// its size, through every view, as any color target. A private picture of the same size gets one, so the test sees that there would be one.
// Built for the A810 and run by tools/run_objc_tests.py as a program called backboardd. Counts the resolve engine's events in the command stream.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "pm4_a740/pm4_a740_cabi.h"

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" int32_t nm_v2_host_test_scan_answer;
extern "C" BOOL nm_v2_host_test_has_twin(id<MTLTexture> tex);
extern "C" uint32_t nm_v2_host_test_twin_clears(void);
extern "C" uint16_t nm_v2_host_test_texture_layout(id<MTLTexture> tex);
extern "C" void nm_v2_test_forget_batches(void);
extern "C" size_t nm_v2_test_batch(uint32_t at, uint8_t *to, size_t room, uint64_t about[2]);
extern "C" const char *nm_pm4_a740_last_error_detail(void);

static int sFailed;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static void check(const std::string &what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str()); sFailed += !ok; }

static IOSurfaceRef surface(size_t w, size_t h) {
    const size_t row = (w * 4 + 255) & ~(size_t)255;
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{
        (id)kIOSurfaceWidth: @(w), (id)kIOSurfaceHeight: @(h), (id)kIOSurfaceBytesPerElement: @4, (id)kIOSurfaceBytesPerRow: @(row),
        (id)kIOSurfaceAllocSize: @(row * h), (id)kIOSurfacePixelFormat: @((unsigned)'BGRA')});
    if (!s) abort();
    return s;
}
static MTLTextureDescriptor *described(size_t w, size_t h, MTLPixelFormat format) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format width:w height:h mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsagePixelFormatView;
    d.storageMode = MTLStorageModePrivate;
    return d;
}
static id<MTLTexture> on(IOSurfaceRef s, MTLPixelFormat format = MTLPixelFormatBGRA8Unorm) {
    MTLTextureDescriptor *d = described(IOSurfaceGetWidth(s), IOSurfaceGetHeight(s), format);
    d.storageMode = MTLStorageModeShared;
    id<MTLTexture> t = [dev newTextureWithDescriptor:d iosurface:s plane:0];
    if (!t) abort();
    return t;
}
// How many clears of screen buffers the driver has counted since the last call.
static uint32_t counted(void) {
    static uint32_t before;
    const uint32_t now = nm_v2_host_test_twin_clears(), n = now - before;
    before = now;
    return n;
}
// How often the resolve engine writes a picture in the command buffers made since the last call.
static uint32_t engine(void) {
    uint32_t events = 0;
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
        for (size_t i = 0; i < pm4.word_count;) {
            const uint32_t w = pm4.words[i];
            const size_t length = w >> 28 == 7 ? w & 0x3fff : w & 0x7f;
            if (w >> 28 == 7 && (w >> 16 & 0x7f) == 0x46 && (pm4.words[i + 1] & 0xff) == 30) ++events;  // CP_EVENT_WRITE7, CCU_RESOLVE
            i += length + 1;
        }
        nm_pm4_a740_result_free(&pm4);
    }
    nm_v2_test_forget_batches();
    return events;
}
static uint32_t cleared(NSArray<id<MTLTexture>> *targets, MTLLoadAction load = MTLLoadActionClear) {
    (void)engine();
    MTLRenderPassDescriptor *p = [MTLRenderPassDescriptor renderPassDescriptor];
    for (NSUInteger i = 0; i < targets.count; ++i) {
        p.colorAttachments[i].texture = targets[i];
        p.colorAttachments[i].loadAction = load;
        p.colorAttachments[i].storeAction = MTLStoreActionStore;
        p.colorAttachments[i].clearColor = MTLClearColorMake(0, 0, 0, 1);
    }
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    [[cb renderCommandEncoderWithDescriptor:p] endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) check(cb.error.description.UTF8String, false);
    return engine();
}

int main() {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("NATIVE_METAL_SCANOUT_TWIN_DEFAULT", "1", 1);
    const char *e = getenv("NATIVE_METAL_A810_FAST_CLEAR");
    const uint32_t fast = !(e && !strcmp(e, "0"));
    @autoreleasepool {
        dev = nm_v2_create_host_test_device();
        queue = [dev newCommandQueue];
        const size_t sizes[][2] = {{1170, 2592}, {2592, 1170}, {1080, 2392}, {2392, 1080}, {1290, 2796}, {1170, 2592}};
        for (int32_t shows = 0; shows < 2; ++shows) for (const auto &s : sizes) {
            nm_v2_host_test_scan_answer = shows;
            const std::string name = std::to_string(s[0]) + "x" + std::to_string(s[1]) + (shows ? ", shown: " : ", not shown yet: ");
            id<MTLTexture> own = [dev newTextureWithDescriptor:described(s[0], s[1], MTLPixelFormatBGRA8Unorm)];
            (void)counted();
            check(name + "a private picture has a fast clear", cleared(@[own]) == fast);
            check(name + "which is not counted", counted() == 0);
            NSMutableArray<id<MTLTexture>> *screens = [NSMutableArray array];
            for (int k = 0; k < 3; ++k) [screens addObject:on(surface(s[0], s[1]))];
            bool twins = true, none = true;
            for (id<MTLTexture> t in screens) {
                twins = twins && nm_v2_host_test_has_twin(t) && nm_v2_host_test_texture_layout(t) == nm_v2_host_test_texture_layout(own);
                none = none && !cleared(@[t]) && !cleared(@[t]);
            }
            check(name + "three screen buffers are compressed twins", twins);
            check(name + "none has a fast clear", none);
            check(name + "each clear is counted", counted() == 6);
            id<MTLTexture> view = [screens[0] newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
            id<MTLTexture> second = [view newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm];
            check(name + "a view, and a view of it", view && second && nm_v2_host_test_has_twin(view) && !cleared(@[view]) && !cleared(@[second]));
            IOSurfaceRef again = screens[1].iosurface;
            check(name + "a second texture on the same surface", !cleared(@[on(again)]) && !cleared(@[on(again, MTLPixelFormatBGRA8Unorm_sRGB)]));
            check(name + "beside a private one, which keeps its own", cleared(@[own, screens[0]]) == fast && cleared(@[screens[0], own]) == fast);
            (void)counted();
            check(name + "loaded: nothing to clear or count", !cleared(@[screens[0]], MTLLoadActionLoad) && counted() == 0);
        }
        // Surfaces of programs, which the display could be given as they are: linear, so without a fast clear anyway.
        for (const auto &s : {std::pair<size_t, size_t>{1170, 1000}, {600, 900}}) {
            id<MTLTexture> t = on(surface(s.first, s.second));
            check("a surface of " + std::to_string(s.first) + "x" + std::to_string(s.second) + ": linear, no fast clear",
                  !nm_v2_host_test_has_twin(t) && nm_v2_host_test_texture_layout(t) == 0 && !cleared(@[t]));
        }
    }
    printf(sFailed ? "DISPLAY CLEAR TEST FAILED: %d\n" : "DISPLAY CLEAR TEST PASSED\n", sFailed);
    return sFailed != 0;
}
