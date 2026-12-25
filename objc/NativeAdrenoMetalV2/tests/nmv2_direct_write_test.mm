// SPDX-License-Identifier: BSD-2-Clause-Patent
// Which pipeline a dispatch runs when its kernel only fills an imageblock and stores it (NATIVE_METAL_DIRECT_WRITE): the one that stores without the block, once
// it is made, but only for whole groups of the size it was made for, a block as large as the group, and a texture whose memory the kernel does not read
// through another slot. That both store the same: test_direct_write.cpp. 0: always the pipeline of the program.
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>
#include "../../../cpp/air-to-nir/tests/direct_write_fixture.hpp"

extern "C" id<MTLDevice> nm_v2_create_host_test_device(void);
extern "C" NSArray<NSString *> *nm_v2_host_test_compile_rows(void);
extern "C" BOOL nm_v2_host_test_direct_write(id<MTLComputeCommandEncoder> encoder, uint32_t *local, NSData **code);
extern "C" uint32_t nm_v2_host_test_direct_write_asked(id<MTLComputePipelineState> pipeline);

static int sFailed;
static void check(const std::string &what, bool ok) {
    printf("%s: %s\n", ok ? "PASS" : "FAIL", what.c_str());
    sFailed += !ok;
}
int main() {
    @autoreleasepool {
        setvbuf(stdout, nullptr, _IOLBF, 0);
#ifdef NM_V2_NO_AIR_COMPILER
        printf("SKIP: no shader compiler in this build\n");
#else
        const char *set = getenv("NATIVE_METAL_DIRECT_WRITE");
        const bool on = !set || strcmp(set, "0");
        printf("NATIVE_METAL_DIRECT_WRITE=%s\n", set ?: "(not set)");
        setenv("NATIVE_METAL_LOG_COMPILES", "1", 1);
        NSString *cache = [NSTemporaryDirectory() stringByAppendingPathComponent:[NSString stringWithFormat:@"nmv2-direct-write-%d", getpid()]];
        setenv("NATIVE_METAL_CACHE_DIR", cache.UTF8String, 1);
        id<MTLDevice> dev = nm_v2_create_host_test_device();
        id<MTLLibrary> lib = [dev newLibraryWithData:dispatch_data_create(kDirectWrite, kDirectWriteSize, nil, DISPATCH_DATA_DESTRUCTOR_DEFAULT) error:nil];
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        const auto pipeline = [&](const char *name) {
            MTLFunctionConstantValues *c = [MTLFunctionConstantValues new];
            const bool also = true;
            [c setConstantValue:&also type:MTLDataTypeBool atIndex:0];
            NSError *e = nil;
            id<MTLFunction> f = [lib newFunctionWithName:@(name) constantValues:c error:&e];
            id<MTLComputePipelineState> p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!p) { printf("FAIL: %s: %s\n", name, e.description.UTF8String); exit(1); }
            return p;
        };
        const auto made = [] {   // how many second pipelines were asked of the compiler since the last call
            int n = 0;
            for (NSString *s in nm_v2_host_test_compile_rows()) n += [s containsString:@" direct "];
            return n;
        };
        const auto decided = [&](id<MTLComputePipelineState> p) {
            for (int n = 0; n < 6000 && nm_v2_host_test_direct_write_asked(p) == 1u; ++n) usleep(10000);
            return nm_v2_host_test_direct_write_asked(p) == (on ? 2u : 0u);
        };
        const auto descriptor = [](NSUInteger w, NSUInteger h) {
            MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float width:w height:h mipmapped:NO];
            d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
            d.storageMode = MTLStorageModePrivate;
            return d;
        };
        const auto texture = [&] { return [dev newTextureWithDescriptor:descriptor(128, 96)]; };
        const auto surface = [] {
            return IOSurfaceCreate((__bridge CFDictionaryRef)@{(id)kIOSurfaceWidth: @128, (id)kIOSurfaceHeight: @96, (id)kIOSurfaceBytesPerElement: @8, (id)kIOSurfaceBytesPerRow: @1024,
                                                                (id)kIOSurfaceAllocSize: @(1024 * 96), (id)kIOSurfacePixelFormat: @((unsigned)'RGhA')});
        };
        const auto shared = [&](IOSurfaceRef s) {
            MTLTextureDescriptor *d = descriptor(128, 96);
            d.storageMode = MTLStorageModeShared;
            return [dev newTextureWithDescriptor:d iosurface:s plane:0];
        };
        const struct { uint16_t to[2]; float gain; uint32_t keep; } where = {{0, 0}, 1, 0};
        id<MTLTexture> to = texture(), from = texture();
        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> e = nil;
        uint32_t local = 0;
        NSData *code = nil;
        const auto begin = [&](id<MTLComputePipelineState> p) {
            cb = [queue commandBuffer];
            e = [cb computeCommandEncoder];
            [e setBytes:&where length:sizeof where atIndex:0];
            [e setTexture:to atIndex:0]; [e setTexture:from atIndex:1];
            [e setComputePipelineState:p];
        };
        const auto end = [&] { [e endEncoding]; [cb commit]; [cb waitUntilCompleted]; return cb.status == MTLCommandBufferStatusCompleted; };
        const auto ran = [&] { return (int)nm_v2_host_test_direct_write(e, &local, &code); };
        const auto groups = [&](MTLSize group, NSUInteger x = 3, NSUInteger y = 2) { [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:group]; return ran(); };
        const auto threads = [&](NSUInteger x, NSUInteger y, MTLSize group) { [e dispatchThreads:MTLSizeMake(x, y, 1) threadsPerThreadgroup:group]; return ran(); };
        const MTLSize k32 = MTLSizeMake(32, 32, 1), k16 = MTLSizeMake(16, 16, 1);

        id<MTLComputePipelineState> plain = pipeline("plain");
        (void)made();
        begin(plain);
        check("the first dispatch does not wait for the compiler", groups(k32) == 0 && local != 0);
        NSData *const usual = code;
        check("  the second pipeline is made in the background", decided(plain) && made() == on);
        check("  the next dispatch has it", groups(k32) == on);
        check("  it has no local memory", !on || (!local && ![code isEqualToData:usual]));
        check("a grid in threads, whole groups", threads(96, 64, k32) == on);
        check("the last groups only partly full: the first one", threads(96, 40, k32) == 0 && threads(40, 64, k32) == 0 && local);
        check("and back", groups(k32) == on);
        check("groups of another size: the first one", groups(k16) == 0 && groups(MTLSizeMake(32, 16, 1)) == 0 && groups(k32) == on && made() == 0);
        [e setImageblockWidth:64 height:32];
        check("a block larger than the group: the first one", groups(k32) == 0);
        [e setImageblockWidth:32 height:32];
        check("a block as large as the group", groups(k32) == on);
        check("they run", end());
        begin(plain);
        check("in the next command buffer", groups(k32) == on && made() == 0);

        // The kernel must not read through one slot what it writes through the other.
        const auto pair = [&](const char *what, id<MTLTexture> a, id<MTLTexture> b, bool apart) {
            if (!a || !b) { check(std::string(what) + ": no texture", false); return; }
            [e setTexture:a atIndex:0]; [e setTexture:b atIndex:1];
            check(std::string(what) + (apart ? "" : ": the first one"), groups(k32) == (on && apart));
        };
        pair("read and written: the same texture", to, to, false);
        pair("a view of it", to, [to newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float], false);
        pair("two views", [to newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float], [to newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float], false);
        pair("a view of another one", to, [from newTextureViewWithPixelFormat:MTLPixelFormatRGBA16Float], true);
        IOSurfaceRef one = surface(), two = surface();
        pair("two textures of one surface", shared(one), shared(one), false);
        pair("of two surfaces", shared(one), shared(two), true);
        const NSUInteger align = [dev minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatRGBA16Float], row = (1024 + align - 1) / align * align;
        id<MTLBuffer> memory = [dev newBufferWithLength:row * 96 * 2 options:MTLResourceStorageModePrivate], other = [dev newBufferWithLength:row * 96 * 2 options:MTLResourceStorageModePrivate];
        const auto rows = [&](id<MTLBuffer> b, NSUInteger at) { return [b newTextureWithDescriptor:descriptor(128, 96) offset:at bytesPerRow:row]; };
        pair("two textures of one buffer", rows(memory, 0), rows(memory, 0), false);
        pair("of two buffers", rows(memory, 0), rows(other, 0), true);
        MTLHeapDescriptor *hd = [MTLHeapDescriptor new];
        hd.size = 4 << 20; hd.storageMode = MTLStorageModePrivate;
        id<MTLHeap> heap = [dev newHeapWithDescriptor:hd];
        pair("two textures of one heap", [heap newTextureWithDescriptor:descriptor(128, 96)], [heap newTextureWithDescriptor:descriptor(128, 96)], false);
        [e setTexture:rows(memory, 0) atIndex:0]; [e setTexture:from atIndex:1];
        [e setBuffer:memory offset:row * 96 atIndex:0];
        check("the numbers lie in the buffer that is written: the first one", groups(k32) == 0);
        [e setBuffer:other offset:0 atIndex:0];
        check("in another one", groups(k32) == on);
        [e setBuffer:memory offset:0 atIndex:5];
        check("a buffer that the kernel does not use does not matter", groups(k32) == on);
        [e setTexture:to atIndex:9];
        check("nor does such a texture", groups(k32) == on);
        check("they run", end());
        CFRelease(one); CFRelease(two);

        for (const char *name : {"whole", "last", "second", "wide", "reads_if", "sometimes"}) {
            id<MTLComputePipelineState> p = pipeline(name);
            begin(p);
            const bool first = groups(k32) == 0;
            check(std::string(name) + ": the second one, when it is there", first && decided(p) && groups(k32) == on && (!on || !local) && end());
        }
        for (const char *name : {"no_turned", "no_two", "no_late", "no_count"}) {
            id<MTLComputePipelineState> p = pipeline(name);
            (void)made();
            begin(p);
            bool never = true;
            if (!strcmp(name, "no_count")) [e setBuffer:other offset:0 atIndex:1];
            for (int n = 0; n < 3; ++n) never &= groups(k32) == 0 && decided(p);
            check(std::string(name) + ": stays with the first one, and the compiler is asked once", never && made() == on);
            (void)end();
        }

        id<MTLComputePipelineState> part = pipeline("part");
        (void)made();
        std::atomic<int> done{0};
        const auto many = [&] {
            std::vector<std::thread> all;
            std::atomic<int> second{0};
            for (int k = 0; k < 8; ++k) all.emplace_back([&] { @autoreleasepool {
                id<MTLCommandBuffer> c = [queue commandBuffer];
                id<MTLComputeCommandEncoder> x = [c computeCommandEncoder];
                [x setBytes:&where length:sizeof where atIndex:0];
                [x setTexture:to atIndex:0]; [x setTexture:from atIndex:1];
                [x setComputePipelineState:part];
                for (int n = 0; n < 20; ++n) {
                    [x dispatchThreadgroups:MTLSizeMake(3, 2, 1) threadsPerThreadgroup:k32];
                    second += nm_v2_host_test_direct_write(x, nullptr, nullptr);
                }
                [x endEncoding]; [c commit]; [c waitUntilCompleted];
                done += c.status == MTLCommandBufferStatusCompleted;
            } });
            for (auto &t : all) t.join();
            return second.load();
        };
        const int early = many();
        const bool there = decided(part);
        const int late = many();
        printf("  eight threads: %d of 160 dispatches with the second pipeline, then %d, %d of 16 command buffers done\n", early, late, done.load());
        check("eight threads at once, one pipeline is made", there && (on || !early) && late == (on ? 160 : 0) && done == 16 && made() == on);

        [NSFileManager.defaultManager removeItemAtPath:cache error:nil];
        printf(sFailed ? "DIRECT WRITE TEST FAILED: %d\n" : "DIRECT WRITE TEST PASSED\n", sFailed);
#endif
    }
    return sFailed != 0;
}
