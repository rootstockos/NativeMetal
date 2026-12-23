// SPDX-License-Identifier: BSD-2-Clause-Patent
// NATIVE_METAL_CLEAN_CPU_WRITES: surfaces that the CPU writes while a texture on them stays alive, on a board where nobody looks into the CPU's cache for the
// GPU. The test holds what the memory behind the cache would hold in the worst case: only what the driver wrote back. When a commit returns, that must be the
// frame of every surface the command buffer reads (1), and without the switch it is the old one (0 and 2), which 2 has counted like 1.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" void nm_v2_host_test_set_clean_note(void (*note)(uintptr_t at, size_t bytes));
extern "C" void nm_v2_host_test_iosurface_idle_stats(id<MTLDevice> device, uint64_t *outIdleHits, uint64_t *outMisses, uint64_t *outIdleCount);
extern "C" void nm_v2_host_test_cpu_writes(uint64_t out[3]);   // surfaces, of them once more, bytes

static int sFailed, sMode;
static void check(const std::string &what, bool ok) { printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str()); sFailed += !ok; }

struct Surface {
    IOSurfaceRef s;
    uint8_t *at;
    std::vector<uint8_t> memory;
    size_t written = 0;   // bytes written back
    Surface() {
        s = IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth : @256, (id)kIOSurfaceHeight : @64, (id)kIOSurfaceBytesPerElement : @4, (id)kIOSurfaceBytesPerRow : @1024,
                                                        (id)kIOSurfacePixelFormat : @(0x42475241)});
        at = (uint8_t *)IOSurfaceGetBaseAddress(s);
        memory.assign(IOSurfaceGetAllocSize(s), 0);
    }
    void fill(uint8_t v, size_t from = 0, size_t to = 65536) { memset(at + from, v, to - from); }
    void frame(uint8_t v) { IOSurfaceLock(s, 0, nullptr); fill(v); IOSurfaceUnlock(s, 0, nullptr); }
    bool fresh() const { return !memcmp(at, memory.data(), 65536); }
};
static std::vector<Surface *> sAll;
static void note(uintptr_t at, size_t bytes) {
    for (Surface *s : sAll) {
        const uintptr_t from = std::max(at, (uintptr_t)s->at), to = std::min(at + bytes, (uintptr_t)s->at + s->memory.size());
        if (from >= to) continue;
        memcpy(&s->memory[from - (uintptr_t)s->at], (void *)from, to - from);
        s->written += to - from;
    }
}
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLTexture> to;
static id<MTLTexture> on(const Surface &s, MTLTextureUsage usage) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:64 mipmapped:NO];
    d.usage = usage;
    return [dev newTextureWithDescriptor:d iosurface:s.s plane:0];
}
static void read(NSArray<id<MTLTexture>> *all) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> e = [cb blitCommandEncoder];
    for (id<MTLTexture> t in all) [e copyFromTexture:t sourceSlice:0 sourceLevel:0 sourceOrigin:MTLOriginMake(0, 0, 0) sourceSize:MTLSizeMake(256, 64, 1) toTexture:to
                                    destinationSlice:0 destinationLevel:0 destinationOrigin:MTLOriginMake(0, 0, 0)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) check(std::string("a command buffer: ") + (cb.error.description.UTF8String ?: "?"), false);
}
struct Counts { uint64_t surfaces, again, bytes; };
static Counts counted() {   // since the last call
    static uint64_t was[3];
    uint64_t now[3];
    nm_v2_host_test_cpu_writes(now);
    const Counts c = {now[0] - was[0], now[1] - was[1], now[2] - was[2]};
    memcpy(was, now, sizeof was);
    return c;
}
// `surfaces` and `again`: what the driver should have found.
static void expect(const std::string &what, const Surface &s, uint64_t surfaces, uint64_t again) {
    const Counts c = counted();
    const bool right = sMode ? c.surfaces == surfaces && c.again == again && c.bytes == surfaces * s.memory.size() : !c.surfaces && !c.again && !c.bytes;
    check(what + (s.fresh() ? ": the new frame" : ": the old frame"), s.fresh() == (sMode == 1));
    if (!right) printf("found %llu, %llu once more, %llu bytes\n", c.surfaces, c.again, c.bytes);
    check(what + ": found", right);
}
int main() {
    setenv("NM_MOCK_CHIP_ID", "44010000", 1);
    setenv("NM_MOCK_NO_COHERENCE", "1", 1);
    const char *m = getenv("NATIVE_METAL_CLEAN_CPU_WRITES");
    sMode = m ? atoi(m) : 0;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    nm_v2_host_test_set_clean_note(note);
    @autoreleasepool {
        dev = nm_v2_create_host_test_device();
        queue = [dev newCommandQueue];
        MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm width:256 height:64 mipmapped:NO];
        d.storageMode = MTLStorageModePrivate;
        to = [dev newTextureWithDescriptor:d];
        for (MTLTextureUsage usage : {(MTLTextureUsage)MTLTextureUsageShaderRead, (MTLTextureUsage)(MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget)}) @autoreleasepool {
            const std::string kind = usage == MTLTextureUsageShaderRead ? "only read, " : "read or drawn into, ";
            Surface a, b;
            sAll = {&a, &b};
            a.frame(1);
            b.frame(2);
            id<MTLTexture> ta = on(a, usage), tb = on(b, usage);
            read(@[ ta, tb ]);
            check(kind + "the first frame arrives with and without the switch", a.fresh() && b.fresh());
            counted();
            for (int i = 0; i < 3; ++i) {
                a.frame((uint8_t)(10 + i));
                read(@[ ta ]);
                expect(kind + "frame " + std::to_string(i + 1), a, 1, 0);
            }
            {   // nothing new: once more, and then never again
                size_t was = a.written;
                read(@[ ta ]);
                Counts c = counted();
                check(kind + "the same frame is written back once more", sMode ? c.surfaces == 1 && c.again == 1 && (a.written != was) == (sMode == 1) : !c.surfaces && a.written == was);
                was = a.written;
                for (int i = 0; i < 3; ++i) read(@[ ta, tb ]);
                IOSurfaceLock(a.s, kIOSurfaceLockReadOnly, nullptr);
                IOSurfaceUnlock(a.s, kIOSurfaceLockReadOnly, nullptr);
                read(@[ ta ]);
                c = counted();
                check(kind + "and not again without a write, nor after a lock to read", !c.surfaces && a.written == was);
            }
            {   // a commit while the CPU still writes
                IOSurfaceLock(a.s, 0, nullptr);
                a.fill(20, 0, 30000);
                read(@[ ta ]);
                a.fill(20, 30000);
                IOSurfaceUnlock(a.s, 0, nullptr);
                counted();
                read(@[ ta ]);
                expect(kind + "the rest of a frame written during a commit", a, 1, 1);
            }
            {   // a surface this command buffer does not use is left for the one that does
                b.frame(30);
                const size_t was = b.written;
                read(@[ ta ]);
                check(kind + "a surface that is not used is left alone", !counted().surfaces && b.written == was);
                read(@[ ta, tb ]);
                expect(kind + "until it is used", b, 1, 0);
            }
            {   // two textures on one surface, the write between their making
                a.frame(40);
                id<MTLTexture> second = on(a, usage);
                read(@[ second, ta ]);
                expect(kind + "a second texture on the surface", a, 1, 0);
            }
            sAll = {};
            ta = tb = nil;
            CFRelease(a.s);
            CFRelease(b.s);
        }
        // The driver writes back by itself when a texture is made on a surface that had none and was written: the switch and the counting leave that alone.
        for (MTLTextureUsage usage : {(MTLTextureUsage)MTLTextureUsageShaderRead, (MTLTextureUsage)(MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget)}) for (bool used : {false, true}) {
            Surface a;
            sAll = {&a};
            __weak id<MTLTexture> old;
            uint64_t hits[2];
            a.frame(1);
            @autoreleasepool {
                id<MTLTexture> t = on(a, usage);
                old = t;
                read(@[ t ]);
                a.frame(2);
                if (used) read(@[ t ]);
            }
            check("the old texture is gone", !old);
            nm_v2_host_test_iosurface_idle_stats(dev, &hits[0], nullptr, nullptr);
            @autoreleasepool { read(@[ on(a, usage) ]); }
            nm_v2_host_test_iosurface_idle_stats(dev, &hits[1], nullptr, nullptr);
            printf("the mapping was kept: %s\n", hits[1] != hits[0] ? "yes" : "no");
            check(std::string(usage == MTLTextureUsageShaderRead ? "only read, " : "read or drawn into, ") + "a new texture on a surface without one" +
                  (used ? ", the frame already read through the old one" : ""), a.fresh());
            sAll = {};
            CFRelease(a.s);
        }
    }
    printf("%d failed\n", sFailed);
    return sFailed ? 1 : 0;
}
