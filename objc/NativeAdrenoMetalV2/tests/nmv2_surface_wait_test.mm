// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_SURFACE_WAIT: when a command buffer in which the GPU writes an IOSurface counts as scheduled. A program hands the surface to the compositor at
// that moment, so the GPU has to be done. The GPU of this test finishes when it is told to. With 0, and in the compositor, everything is as Metal says it.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <functional>
#include <memory>
#include <vector>

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" id<MTLFunction> nm_v2_host_test_make_reflected_fn(id<MTLDevice> device, const char *name, NSUInteger fnType, const uint64_t slotMask[4],
                                                              uint32_t maxSlot, BOOL fsUsesDescSet1);
extern "C" void nm_v2_host_test_set_shader(id<MTLFunction> fn, const uint8_t sourceHash[32], uint32_t reflFlags, uint32_t fetchMask, uint64_t textures);
extern "C" void nm_v2_host_test_set_written_textures(id<MTLFunction> fn, uint64_t slots);
extern "C" NSArray<id<MTLComputePipelineState>> *nm_v2_host_test_xr_pipelines;
extern "C" void nm_v2_host_test_gpu(int32_t state);   // 1: does not finish, 0: does, below 0: every wait ends with this error
extern "C" BOOL nm_v2_host_test_texture_backing_info(id<MTLTexture> tex, BOOL *outIsShadow, BOOL *outIsRo, uint64_t *outToken);
@protocol Submitted
- (BOOL)commitAndWaitUntilSubmitted;
@end

static int sFailed;
static bool sOn = true;
static void check(const std::string &what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str()); sFailed += !ok; }
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLTexture> hidden, shown, shownToo, tenBits, reader, copied;   // copied: the GPU writes a copy, and the driver brings it into the surface
static id<MTLBuffer> bytes;
static id<MTLComputePipelineState> writes;

static id<MTLTexture> texture(bool surface, MTLPixelFormat f = MTLPixelFormatBGRA8Unorm, uint32_t code = 0x42475241) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:f width:256 height:64 mipmapped:NO];
    d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    if (!surface) { d.storageMode = MTLStorageModePrivate; return [dev newTextureWithDescriptor:d]; }
    IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth : @256, (id)kIOSurfaceHeight : @64, (id)kIOSurfaceBytesPerElement : @4, (id)kIOSurfaceBytesPerRow : @1024,
                                                                 (id)kIOSurfacePixelFormat : @(code)});
    return [dev newTextureWithDescriptor:d iosurface:s plane:0];
}
static void pass(id<MTLCommandBuffer> cb, id<MTLTexture> into, id<MTLTexture> resolve = nil) {
    MTLRenderPassDescriptor *rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = into;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = resolve ? MTLStoreActionStoreAndMultisampleResolve : MTLStoreActionStore;
    rp.colorAttachments[0].resolveTexture = resolve;
    [[cb renderCommandEncoderWithDescriptor:rp] endEncoding];
}
static void copy(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> to) {
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    [e copyFromTexture:from sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(256, 64, 1) toTexture:to destinationSlice:0 destinationLevel:0
        destinationOrigin:MTLOriginMake(0, 0, 0)];
    [e endEncoding];
}
static void compute(id<MTLCommandBuffer> cb, id<MTLTexture> from, id<MTLTexture> to) {
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:writes];
    [e setTexture:from atIndex:0];
    [e setTexture:to atIndex:1];
    [e dispatchThreadgroups:MTLSizeMake(4, 1, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
    [e endEncoding];
}
// Whoever gets a surface to show: here the program's own code, which may ask for something when it does.
@interface Shower : NSObject <MTLDrawable>
@property id<MTLTexture> texture;
@property (copy) dispatch_block_t what;
@end
@implementation Shower
- (CFTimeInterval)presentedTime { return 0; }
- (NSUInteger)drawableID { return 1; }
- (void)addPresentedHandler:(MTLDrawablePresentedHandler)block { (void)block; }
- (void)present { if (self.what) self.what(); }
- (void)presentAtTime:(CFTimeInterval)t { (void)t; [self present]; }
- (void)presentAfterMinimumDuration:(CFTimeInterval)t { (void)t; [self present]; }
@end
static uint64_t now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW) / 1000000ULL; }
static bool within(int ms, const std::function<bool()> &what) {
    for (const uint64_t end = now() + (uint64_t)ms; now() < end; usleep(500)) if (what()) return true;
    return what();
}
// Something that may wait, on a thread of its own.
struct Waiter {
    dispatch_semaphore_t done = dispatch_semaphore_create(0);
    bool over = false;
    Waiter(dispatch_block_t what) { dispatch_semaphore_t d = done; [NSThread detachNewThreadWithBlock:^{ @autoreleasepool { what(); } dispatch_semaphore_signal(d); }]; }
    bool ends(int ms) { return over = over || !dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, ms * 1000000LL)); }
};
constexpr int kStill = 60, kSoon = 5000;  // ms: long enough to see that something waits; and what has to come may take that long on a busy Mac, for the GPU does not go on by itself

// A command buffer that does this: is it held back until the GPU is done? In every way a program can ask.
static void one(const std::string &name, bool surface, void (^encode)(id<MTLCommandBuffer>)) {
    const bool waits = surface && sOn;
    for (int handler = 0; handler < 2; ++handler) for (int how = 0; how < 2; ++how) @autoreleasepool {
        const std::string what = name + (handler ? ", with a handler" : "") + (how ? ", commitAndWaitUntilSubmitted" : ", waitUntilScheduled");
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        auto scheduled = std::make_shared<std::atomic<int>>(0), early = std::make_shared<std::atomic<int>>(0), completed = std::make_shared<std::atomic<int>>(0);
        if (handler) {
            [cb addScheduledHandler:^(id<MTLCommandBuffer> b) { *early += b.status < MTLCommandBufferStatusScheduled; ++*scheduled; }];
            [cb addCompletedHandler:^(id<MTLCommandBuffer>) { *early += !scheduled->load(); ++*completed; }];
        }
        encode(cb);
        nm_v2_host_test_gpu(1);
        if (!how) {
            Waiter commit(^{ [cb commit]; });
            check(what + ": commit does not wait for the GPU", commit.ends(kSoon));
        }
        Waiter w(^{ if (how) [(id<Submitted>)cb commitAndWaitUntilSubmitted]; else [cb waitUntilScheduled]; });
        if (waits) {
            check(what + ": the program waits while the GPU draws", !w.ends(kStill));
            check(what + ": it does not count as scheduled", cb.status == MTLCommandBufferStatusCommitted && !scheduled->load());
        } else {
            check(what + ": the program goes on while the GPU draws", w.ends(kSoon) && (!handler || within(kSoon, [&] { return scheduled->load() == 1; })));
            check(what + ": it counts as scheduled", cb.status == MTLCommandBufferStatusScheduled);
        }
        nm_v2_host_test_gpu(0);
        check(what + ": the program goes on when the GPU is done", w.ends(kSoon) && cb.status >= MTLCommandBufferStatusScheduled);
        Waiter all(^{ [cb waitUntilCompleted]; });
        check(what + ": it completes without an error", all.ends(kSoon) && cb.status == MTLCommandBufferStatusCompleted && !cb.error);
        if (handler) check(what + ": every handler once, the scheduled one first", within(kSoon, [&] { return completed->load() == 1; }) && scheduled->load() == 1 && !early->load());
    }
}
static void more() {
    @autoreleasepool {   // the queue does not stand still meanwhile
        nm_v2_host_test_gpu(1);
        id<MTLCommandBuffer> a = [queue commandBuffer], b = [queue commandBuffer];
        pass(a, shown); pass(b, hidden);
        [a commit]; [b commit];
        Waiter w(^{ [b waitUntilScheduled]; });
        check("a command buffer behind a held one is sent and counts as scheduled", w.ends(kSoon) && b.status == MTLCommandBufferStatusScheduled);
        nm_v2_host_test_gpu(0);
        [b waitUntilCompleted];
        check("nobody waited for the held one, it completes too", within(kSoon, [&] { return a.status == MTLCommandBufferStatusCompleted; }));
    }
    const bool compositor = !strcmp(getprogname(), "backboardd");   // its commit waits until the surface is on its way: not for one that comes later
    for (const bool joined : {false, true}) for (int second = 0; second < (joined && compositor ? 0 : 2); ++second) @autoreleasepool {   // each stands for itself, also when one submission carries them all
        nm_v2_host_test_gpu(1);
        std::vector<id<MTLCommandBuffer>> cbs;
        for (int i = 0; i < 6; ++i) { cbs.push_back([queue commandBuffer]); pass(cbs.back(), i % 2 == second ? shown : hidden); }
        const std::string what = joined ? "six in one submission" : "six one after the other";
        if (joined) {   // the first one comes last, and then all are ready at once
            for (id<MTLCommandBuffer> cb : cbs) [cb enqueue];
            std::reverse(cbs.begin(), cbs.end());
        }
        for (id<MTLCommandBuffer> cb : cbs) [cb commit];
        if (joined) std::reverse(cbs.begin(), cbs.end());
        bool right = true;
        std::vector<Waiter> all;
        for (id<MTLCommandBuffer> cb : cbs) all.emplace_back(^{ [cb waitUntilScheduled]; });
        for (int i = 0; i < 6; ++i) {
            const bool waits = sOn && i % 2 == second;
            right &= all[i].ends(waits ? kStill : kSoon) == !waits && cbs[i].status == (waits ? MTLCommandBufferStatusCommitted : MTLCommandBufferStatusScheduled);
        }
        check(what + ", every other one with a surface", right);
        nm_v2_host_test_gpu(0);
        for (id<MTLCommandBuffer> cb : cbs) { Waiter w(^{ [cb waitUntilScheduled]; [cb waitUntilCompleted]; }); right &= w.ends(kSoon) && cb.status == MTLCommandBufferStatusCompleted; }
        check(what + ": all of them complete", right);
    }
    @autoreleasepool {   // several threads, a handler that comes late, and a wait for the end
        nm_v2_host_test_gpu(1);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        pass(cb, shown);
        [cb commit];
        auto late = std::make_shared<std::atomic<int>>(0), over = std::make_shared<std::atomic<int>>(0);
        within(kSoon, [&] { return cb.status >= MTLCommandBufferStatusCommitted; });
        usleep(20000);
        [cb addScheduledHandler:^(id<MTLCommandBuffer>) { ++*late; }];
        std::vector<Waiter> all;
        for (int i = 0; i < 8; ++i) all.emplace_back(^{ if (i % 2) [cb waitUntilScheduled]; else [cb waitUntilCompleted]; ++*over; });
        if (sOn) usleep(kStill * 1000); else within(kSoon, [&] { return late->load() == 1 && over->load() == 4; });
        check("a handler added after the commit", late->load() == !sOn);
        check("eight threads wait", over->load() == (sOn ? 0 : 4));
        nm_v2_host_test_gpu(0);
        bool ok = true;
        for (Waiter &w : all) ok &= w.ends(kSoon);
        check("eight threads go on, the late handler ran once", ok && within(kSoon, [&] { return late->load() == 1; }));
        [cb addScheduledHandler:^(id<MTLCommandBuffer>) { ++*late; }];
        check("a handler added after the end", within(kSoon, [&] { return late->load() == 2; }));
    }
    // Asked from the program's code on the driver's own queues, once for a surface and once for one with a copy, which is only right when the driver has brought it there.
    for (id<MTLTexture> into in @[ shown, copied ]) for (const char *where : {"a handler", "a present", "a deallocator"}) for (int how = 0; how < 2; ++how) @autoreleasepool {
        const std::string what = std::string("asked from ") + where + (into == copied ? ", a surface with a copy" : "") + (how ? ", a handler tells" : "");
        dispatch_semaphore_t inside = dispatch_semaphore_create(0), out = dispatch_semaphore_create(0);
        id<MTLCommandQueue> other = [dev newCommandQueue];
        auto status = std::make_shared<std::atomic<int>>(0);
        const uint32_t seed = IOSurfaceGetSeed(into.iosurface);
        auto there = std::make_shared<std::atomic<bool>>(false);
        __block id<MTLCommandBuffer> b = [other commandBuffer];
        dispatch_block_t ask = ^{
            nm_v2_host_test_gpu(1);
            pass(b, into);
            dispatch_semaphore_t told = dispatch_semaphore_create(0);
            [b addScheduledHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(told); }];
            [b commit];
            dispatch_semaphore_signal(inside);
            if (how) dispatch_semaphore_wait(told, DISPATCH_TIME_FOREVER); else [b waitUntilScheduled];
            *there = IOSurfaceGetSeed(into.iosurface) != seed;
            *status = (int)b.status;
            dispatch_semaphore_signal(out);
        };
        @autoreleasepool {
            id<MTLCommandBuffer> a = [queue commandBuffer];
            pass(a, hidden);
            if (!strcmp(where, "a handler")) [a addCompletedHandler:^(id<MTLCommandBuffer>) { ask(); }];
            if (!strcmp(where, "a present")) { Shower *s = [Shower new]; s.what = ask; [a presentDrawable:s]; }
            if (!strcmp(where, "a deallocator")) {
                void *own = nullptr;
                posix_memalign(&own, 16384, 16384);
                id<MTLBuffer> last = [dev newBufferWithBytesNoCopy:own length:16384 options:MTLResourceStorageModeShared deallocator:^(void *q, NSUInteger) { ask(); free(q); }];
                id<MTLBlitCommandEncoder> e = [a blitCommandEncoder];
                [e copyFromBuffer:last sourceOffset:0 toBuffer:bytes destinationOffset:0 size:1024];
                [e endEncoding];
            }
            [a commit];
        }
        if (dispatch_semaphore_wait(inside, dispatch_time(DISPATCH_TIME_NOW, kSoon * 1000000LL))) { check(what + ": it is called", false); continue; }
        const bool still = dispatch_semaphore_wait(out, dispatch_time(DISPATCH_TIME_NOW, (sOn ? kStill : kSoon) * 1000000LL)) != 0;
        nm_v2_host_test_gpu(0);
        const bool ends = !still || !dispatch_semaphore_wait(out, dispatch_time(DISPATCH_TIME_NOW, kSoon * 1000000LL));
        check(what + ": waits for the GPU", still == sOn);
        check(what + ": goes on then", ends && *status >= (int)MTLCommandBufferStatusScheduled);
        if (!ends) { printf("the program hangs here\n"); exit(1); }
        if (into == copied && sOn) check(what + ": the picture is in the surface", *there);
        [b waitUntilCompleted];
        check(what + ": and completes", b.status == MTLCommandBufferStatusCompleted && !b.error);
    }
    @autoreleasepool {   // cut in two by an event in its middle: the surface is in the first half
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLSharedEvent> event = [dev newSharedEvent];
        event.signaledValue = 1;
        pass(cb, shown);
        [cb encodeWaitForEvent:event value:1];
        pass(cb, hidden);
        nm_v2_host_test_gpu(1);
        [cb commit];
        Waiter w(^{ [cb waitUntilScheduled]; });
        const bool still = !w.ends(kStill);
        nm_v2_host_test_gpu(0);
        check("an event in the middle", (still || !sOn) && w.ends(kSoon));  // a half with a surface is waited for in any case
        [cb waitUntilCompleted];
    }
    // A GPU that fails or never answers: whoever waits gets free, and the command buffer says what happened. Each on a device of its own, for a device remembers it.
    for (const bool never : {false, true}) for (int handler = 0; handler < 2; ++handler) @autoreleasepool {
        const std::string what = std::string(never ? "a GPU that never answers" : "a GPU that fails") + (handler ? ", with a handler" : "");
        dev = nm_v2_create_host_test_device();
        queue = [dev newCommandQueue];
        id<MTLTexture> into = texture(true);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        auto scheduled = std::make_shared<std::atomic<int>>(0);
        if (handler) [cb addScheduledHandler:^(id<MTLCommandBuffer>) { ++*scheduled; }];
        pass(cb, into);
        nm_v2_host_test_gpu(1);
        [cb commit];
        Waiter w(^{ [cb waitUntilScheduled]; }), end(^{ [cb waitUntilCompleted]; });
        check(what + ": first the program waits", w.ends(sOn ? kStill : kSoon) != sOn);
        if (!never) nm_v2_host_test_gpu(-6);
        const bool free = w.ends(3000);
        check(what + ": the waiting thread gets free", free);
        check(what + ": the command buffer ends with an error", end.ends(3000) && cb.status == MTLCommandBufferStatusError && cb.error);
        if (handler) check(what + ": the handler ran once", within(kSoon, [&] { return scheduled->load() == 1; }));
        nm_v2_host_test_gpu(0);
    }
}

int main() {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
        setenv("NATIVE_METAL_FENCE_WAIT_TIMEOUT_MS", "1000", 1);  // the shortest there is
        setenv("NATIVE_METAL_XR10", "1", 1);                      // as on iOS
        setenv("NM_MOCK_CHIP_ID", "44010000", 1);
        const char *mode = getenv("NATIVE_METAL_SURFACE_WAIT") ?: getenv("NATIVE_METAL_SURFACE_WAIT_DEFAULT");
        const char *expect = getenv("TEST_EXPECTS");              // to see the test fail with the driver switched off
        sOn = expect ? atoi(expect) : (!mode || atoi(mode)) && strcmp(getprogname(), "backboardd");
        printf("%s, NATIVE_METAL_SURFACE_WAIT=%s: held back %s\n", getprogname(), mode ?: "", sOn ? "yes" : "no");
        setenv("NATIVE_METAL_DISABLE_CAPTURE_SYNC", "1", 1);      // the compositor's own rule for pictures that others read, see NMV2ScreenRules.h
        dev = nm_v2_create_host_test_device();
        queue = [dev newCommandQueue];
        NSMutableArray *p = [NSMutableArray array];
        for (NSString *n in @[ @"xr_unpack32", @"xr_pack32", @"xr_unpack64", @"xr_pack64", @"write" ]) {
            id<MTLFunction> f = nm_v2_host_test_make_reflected_fn(dev, n.UTF8String, MTLFunctionTypeKernel, nullptr, 0, NO);
            nm_v2_host_test_set_shader(f, nullptr, 0, 0, 3);
            nm_v2_host_test_set_written_textures(f, 2);
            [p addObject:[dev newComputePipelineStateWithFunction:f error:nil]];
        }
        writes = p[4];
        [p removeLastObject];
        nm_v2_host_test_xr_pipelines = p;
        hidden = texture(false); shown = texture(true); shownToo = texture(true);
        tenBits = texture(true, (MTLPixelFormat)555, 'w30r');
        {   // a surface that a reading texture already holds: one that is written as well gets a copy
            IOSurfaceRef s = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth : @256, (id)kIOSurfaceHeight : @64, (id)kIOSurfaceBytesPerElement : @4, (id)kIOSurfaceBytesPerRow : @1024,
                                                                         (id)kIOSurfacePixelFormat : @((uint32_t)'BGRA')});
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:64 mipmapped:NO];
            d.storageMode = MTLStorageModeShared;
            d.usage = MTLTextureUsageShaderRead;
            reader = [dev newTextureWithDescriptor:d iosurface:s plane:0];
            d.usage |= MTLTextureUsageRenderTarget;
            copied = [dev newTextureWithDescriptor:d iosurface:s plane:0];
            BOOL copy = NO, ro = NO;
            uint64_t token = 0;
            if (!copied || !nm_v2_host_test_texture_backing_info(copied, &copy, &ro, &token) || !copy) { printf("FAIL: setup, no copy\n"); return 1; }
        }
        bytes = [dev newBufferWithLength:65536 options:MTLResourceStorageModeShared];
        id<MTLTexture> view = [shown newTextureViewWithPixelFormat:MTLPixelFormatBGRA8Unorm_sRGB];
        if (!hidden || !shown || !shownToo || !tenBits || !view || !writes) { printf("FAIL: setup\n"); return 1; }
        one("a pass into a surface", true, ^(id<MTLCommandBuffer> cb) { pass(cb, shown); });
        one("a pass into a view of a surface", true, ^(id<MTLCommandBuffer> cb) { pass(cb, view); });
        one("a pass into a surface, then one that is not", true, ^(id<MTLCommandBuffer> cb) { pass(cb, shown); pass(cb, hidden); });
        one("a pass into a surface with 10 bits", true, ^(id<MTLCommandBuffer> cb) { pass(cb, tenBits); });
        one("a pass into a surface with a copy", true, ^(id<MTLCommandBuffer> cb) { pass(cb, copied); });
        one("a compute shader writes a surface", true, ^(id<MTLCommandBuffer> cb) { compute(cb, hidden, shown); });
        one("a copy into a surface", true, ^(id<MTLCommandBuffer> cb) { copy(cb, hidden, shown); });
        one("a copy from a surface into another", true, ^(id<MTLCommandBuffer> cb) { copy(cb, shown, shownToo); });
        one("a copy from a buffer into a surface", true, ^(id<MTLCommandBuffer> cb) {
            id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
            [e copyFromBuffer:bytes sourceOffset:0 sourceBytesPerRow:1024 sourceBytesPerImage:65536 sourceSize:MTLSizeMake(256, 64, 1) toTexture:shown destinationSlice:0 destinationLevel:0
                destinationOrigin:MTLOriginMake(0, 0, 0)];
            [e endEncoding];
        });
        one("a pass into a private texture", false, ^(id<MTLCommandBuffer> cb) { pass(cb, hidden); });
        one("a compute shader reads a surface", false, ^(id<MTLCommandBuffer> cb) { compute(cb, shown, hidden); });
        one("a copy from a surface", false, ^(id<MTLCommandBuffer> cb) { copy(cb, shown, hidden); });
        one("nothing", false, ^(id<MTLCommandBuffer>) {});
        more();
    }
    printf("%d failed\n", sFailed);
    return sFailed ? 1 : 0;
}
